"""Stage 4 - 60-action contextual bandit for send-time and trigger-lag routing (everything on the GPU).

Actions: arms 0-27 = Leisure (day x daypart) slots, 28-55 = F&B / Spa slots, 56-59 = booking-recovery trigger lags 15 / 60 / 240 / 1440
min after abandonment.  A guest may only receive an ELIGIBLE arm (`truth_surface.npz` `elig`: Destination planner -> Leisure arms;
VIP / Local / Spa -> Leisure + F&B arms; Cart abandoner -> Leisure arms + the 4 trigger arms) - every policy selects under the mask.

Context = standardised `domain.design_matrix` (pre-campaign covariates only, plus a bias) - the truth columns are NEVER an input.
Environment: reward of guest i taking arm a = Bernoulli(conv[i, a]) x booking value, value = rpe[i, a] / conv[i, a] x mean-1 lognormal
(sigma 0.5), so E[reward] = rpe[i, a] (the simulator truth surface).  The uniforms / normals are shared across policies (common random
numbers).  Feedback is batched / delayed: every `cfg["bandits"]["batch"]` rounds, for `n_rounds` rounds; the first batch is a cold-start
random-eligible batch for every learner.

Policies (identical contexts and randomness):
  random_eligible    uniform over the eligible arms
  thursday_batch     THE BASELINE: arm 12 = Leisure Thursday-Morning (the uniform Thursday-10:00 batch) for every guest
  thursday_native_stream  reference only: Thursday-Morning of the guest's OWN stream (arm 12 Leisure, arm 40 F&B; cart abandoners have no
                     Thursday-batch arm in the 60, so they stay on arm 12) - shows how much the arm-12-for-everyone baseline overstates the gap
  wednesday_for_all  the hindsight-best FIXED arm of each native stream (Wednesday for Leisure / F&B, the 15-min trigger for abandoners):
                     the intent-aligned window with no personalisation - the fair "just move the batch to Wednesday" comparator
  linucb             disjoint-arm ridge LinUCB (bonus = alpha x residual sd x sqrt(x' A^-1 x), alpha = cfg bandits.linucb_alpha)
  linear_ts          disjoint-arm linear Thompson sampling (same posterior scale)
  linucb_shared /    the same two algorithms with ONE parameter vector over context x arm-feature interactions (stream, day, daypart,
  linear_ts_shared   lag one-hots of the arm), so the 60 arms share statistical strength instead of each learning 31 weights alone
  neural_ts          shared MLP, per-arm booking-logit and per-stream log-value heads, MC-dropout Thompson sampling + a decaying
                     epsilon floor, replay-buffer training
  oracle             argmax of the true expected RPE over the eligible arms

Result dict (`run`):
  policies           {name: {cumulative_regret, mean_expected_rpe, mean_expected_rpe_last20pct, regret_curve{round, cumulative_regret}
                     (<= 200 points), holdout_value (greedy decisions on a DISJOINT holdout of guests, expected RPE from the truth
                     surface), holdout_value_by_stream, pct_gap_oracle_vs_thursday_captured, pct_headroom_vs_wednesday_captured,
                     holdout_lift_vs_thursday, train_time_s, ...}}
  holdout            sizes and the value of the reference policies
  learned_policy     best learner (by online expected RPE over the last 20% of rounds - no holdout peeking): arm / day / daypart / lag
                     shares of its greedy decisions, value by stream, the Leisure (day x daypart) choice heat-map vs the oracle's
  long_run           sensitivity run with `cfg.bandits.long_run_rounds` (default 240,000) rounds on the SAME holdout and seeds:
                     {n_rounds, holdout_value{policy}, policies{policy: holdout_value, pct_gap..., pct_headroom..., vs_wednesday_for_all_usd},
                     holdout_value_curve{round, learner...}, time_s}.  The headline stays the n_rounds run.
  ipw                self-normalised IPW value of the learner's (native-stream-restricted) greedy policy from the LOGGED randomised data
                     (assign_propensity, observed revenue) vs the truth-surface value of the same policy, with bootstrap CIs
  notes              honesty notes
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("bandits.contextual_bandits")
TRUTH_PATH = ROOT / "data" / "truth_surface.npz"
NA = D.N_ARMS                                   # 60
THURSDAY_ARM = D.CONTROL_SLOT                   # 12 = Leisure Thursday Morning (the uniform Thursday-10:00 batch)
VALUE_SIGMA = 0.5                               # lognormal spread of a single booking value (cfg generator.value_sigma)
LEARNERS = ["linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"]
POLICIES = ["random_eligible", "thursday_batch", "wednesday_for_all", "thursday_native_stream"] + LEARNERS


def _stream_arms(stream: str) -> np.ndarray:
    return np.arange(*{D.LEISURE: (0, D.ARM_FNB0), D.FNB: (D.ARM_FNB0, D.ARM_TRIG0), D.TRIGGER: (D.ARM_TRIG0, NA)}[stream])


# ---------------------------------------------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------------------------------------------
class Env:
    """Guests' contexts and the simulator's expected reward / booking probability / eligibility of every arm."""

    def __init__(self, df: pd.DataFrame, truth: dict, dev: torch.device, vsigma: float = VALUE_SIGMA) -> None:
        X, _ = D.design_matrix(df)
        sd = np.where(X.std(0) < 1e-6, 1.0, X.std(0))
        X = (X - X.mean(0)) / sd
        self.X = torch.as_tensor(np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], 1), device=dev, dtype=torch.float32)
        self.rpe = torch.as_tensor(truth["rpe"], device=dev)
        self.conv = torch.as_tensor(truth["conv"], device=dev)
        self.elig = torch.as_tensor(truth["elig"], device=dev)
        self.value = self.rpe / self.conv.clamp_min(1e-9)                      # booking value given a booking (mean of the lognormal)
        self.vsigma, self.dim, self.dev, self.n = vsigma, self.X.shape[1], dev, len(df)
        self.rpe_m = torch.where(self.elig, self.rpe, torch.full_like(self.rpe, -1.0))
        self.stream_id = torch.as_tensor(df.campaign_stream.map(D.STREAM_ID).to_numpy(), device=dev)

    def reward(self, g: torch.Tensor, a: torch.Tensor, u: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(reward, booked) of guests g taking arms a, given the shared uniforms u and normals z of those rounds (row-aligned)."""
        ar = torch.arange(len(g), device=self.dev)
        booked = (u[ar, a] < self.conv[g, a]).float()
        val = self.value[g, a] * torch.exp(self.vsigma * z[ar, a] - 0.5 * self.vsigma ** 2)
        return booked * val, booked


# ---------------------------------------------------------------------------------------------------------------
# policies.  select(X, elig) -> arms (exploring); greedy(X, elig) -> arms (exploiting); update(X, a, r, booked)
# ---------------------------------------------------------------------------------------------------------------
NEG = -1e30


def _mask(s: torch.Tensor, elig: torch.Tensor) -> torch.Tensor:
    return s.masked_fill(~elig, NEG)


class FixedArms:
    """Deterministic policy: `arms` is a per-guest-stream lookup (3,) or a single arm; None = random eligible."""

    def __init__(self, dev: torch.device, seed: int, arm: int | None = None, per_stream: dict[int, int] | None = None) -> None:
        self.dev, self.arm = dev, arm
        self.lookup = None if per_stream is None else torch.as_tensor([per_stream[i] for i in range(3)], device=dev)
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def _pick(self, X: torch.Tensor, elig: torch.Tensor, stream: torch.Tensor | None) -> torch.Tensor:
        if self.lookup is not None:
            return self.lookup[stream]
        if self.arm is not None:
            return torch.full((len(X),), self.arm, device=self.dev, dtype=torch.long)
        return torch.multinomial(elig.float(), 1, generator=self.g).squeeze(1)

    def select(self, X, elig, stream=None):
        return self._pick(X, elig, stream)

    greedy = select

    def update(self, X, a, r, booked) -> None: ...

    def scores(self, X, elig):                                                 # pragma: no cover - fixed policies have no scores
        raise NotImplementedError


class LinearBandit:
    """Disjoint-arm ridge regression bandit on r / rscale.  mode 'ucb' = LinUCB, 'ts' = linear Thompson sampling."""

    def __init__(self, dim: int, mode: str, alpha: float, dev: torch.device, seed: int, lam: float = 1.0) -> None:
        self.mode, self.alpha, self.dev = mode, alpha, dev
        f64 = torch.float64
        self.A = lam * torch.eye(dim, device=dev, dtype=f64).repeat(NA, 1, 1)
        self.Ainv = torch.eye(dim, device=dev, dtype=f64).repeat(NA, 1, 1) / lam
        self.b = torch.zeros(NA, dim, device=dev, dtype=f64)
        self.sd, self.ss, self.n_seen = 1.0, 0.0, 0                              # residual sd of the normalised reward (the noise scale)
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def _theta(self) -> torch.Tensor:
        return torch.einsum("aij,aj->ai", self.Ainv, self.b)

    def scores(self, X: torch.Tensor, elig: torch.Tensor) -> torch.Tensor:
        return _mask((X.double() @ self._theta().T).float(), elig)

    def greedy(self, X, elig, stream=None):
        return self.scores(X, elig).argmax(1)

    def select(self, X, elig, stream=None):
        Xd = X.double()
        if self.mode == "ucb":
            var = torch.einsum("bi,aij,bj->ba", Xd, self.Ainv, Xd).clamp_min(0)
            return _mask(((Xd @ self._theta().T) + self.alpha * self.sd * var.sqrt()).float(), elig).argmax(1)
        L = torch.linalg.cholesky(self.Ainv + 1e-9 * torch.eye(X.shape[1], device=self.dev, dtype=torch.float64))
        eps = torch.randn(len(X), NA, X.shape[1], generator=self.g, device=self.dev, dtype=torch.float64)
        theta = self._theta()[None] + self.alpha * self.sd * torch.einsum("aij,baj->bai", L, eps)
        return _mask(torch.einsum("bi,bai->ba", Xd, theta).float(), elig).argmax(1)

    def update(self, X, a, r, booked) -> None:
        Xd, oh = X.double(), F.one_hot(a, NA).double()
        resid = r.double() - (self._theta()[a] * Xd).sum(1)                    # prediction error BEFORE seeing the batch
        self.ss += float((resid ** 2).sum())
        self.n_seen += len(r)
        self.sd = float(np.sqrt(self.ss / self.n_seen))
        self.A += torch.einsum("ba,bi,bj->aij", oh, Xd, Xd)
        self.b += torch.einsum("ba,b,bi->ai", oh, r.double(), Xd)
        self.Ainv = torch.linalg.inv(self.A)


class SharedLinearBandit:
    """Feature-sharing linear bandit: Q(x, a) = theta . vec(x (x) phi_a) with phi_a = [1, stream one-hot, day one-hot (slot arms),
    daypart one-hot (slot arms), lag one-hot (trigger arms)].  One ridge regression (UCB bonus or Thompson sample) over 31 x 19 = 589 weights."""

    def __init__(self, dim: int, mode: str, alpha: float, dev: torch.device, seed: int, lam: float = 1.0) -> None:
        self.mode, self.alpha, self.dev, self.dim = mode, alpha, dev, dim
        phi = torch.zeros(NA, 1 + 3 + D.N_DAYS + D.N_PARTS + D.N_LAGS, dtype=torch.float64)
        for a in range(NA):
            phi[a, 0] = 1.0
            if a < D.ARM_TRIG0:
                slot = a % D.N_SLOTS
                phi[a, 1 + (0 if a < D.ARM_FNB0 else 1)] = 1.0
                phi[a, 4 + slot // D.N_PARTS] = 1.0
                phi[a, 4 + D.N_DAYS + slot % D.N_PARTS] = 1.0
            else:
                phi[a, 3] = 1.0
                phi[a, 4 + D.N_DAYS + D.N_PARTS + (a - D.ARM_TRIG0)] = 1.0
        self.phi = phi.to(dev)
        self.k = self.phi.shape[1]
        p = dim * self.k
        self.A = lam * torch.eye(p, device=dev, dtype=torch.float64)
        self.Ainv = torch.eye(p, device=dev, dtype=torch.float64) / lam
        self.b = torch.zeros(p, device=dev, dtype=torch.float64)
        self.sd, self.ss, self.n_seen = 1.0, 0.0, 0
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def _feat(self, X: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
        """vec(x (x) phi_a): (B, 589) for chosen arms, or (B, 60, 589) for every arm."""
        Xd = X.double()
        if a is not None:
            return (Xd[:, :, None] * self.phi[a][:, None, :]).reshape(len(X), -1)
        return (Xd[:, None, :, None] * self.phi[None, :, None, :]).reshape(len(X), NA, -1)

    def _theta(self) -> torch.Tensor:
        return self.Ainv @ self.b

    def scores(self, X: torch.Tensor, elig: torch.Tensor) -> torch.Tensor:
        th = self._theta().reshape(self.dim, self.k)
        return _mask(((X.double() @ th) @ self.phi.T).float(), elig)

    def greedy(self, X, elig, stream=None):
        return self.scores(X, elig).argmax(1)

    def select(self, X, elig, stream=None):
        if self.mode == "ucb":
            Fa = self._feat(X)
            var = torch.einsum("bap,pq,baq->ba", Fa, self.Ainv, Fa).clamp_min(0)
            mean = torch.einsum("bap,p->ba", Fa, self._theta())
            return _mask((mean + self.alpha * self.sd * var.sqrt()).float(), elig).argmax(1)
        L = torch.linalg.cholesky(self.Ainv + 1e-9 * torch.eye(self.A.shape[0], device=self.dev, dtype=torch.float64))
        eps = torch.randn(len(X), self.A.shape[0], generator=self.g, device=self.dev, dtype=torch.float64)
        th = (self._theta()[None] + self.alpha * self.sd * eps @ L.T).reshape(len(X), self.dim, self.k)   # one posterior draw per decision
        return _mask(torch.einsum("bi,bik,ak->ba", X.double(), th, self.phi).float(), elig).argmax(1)

    def update(self, X, a, r, booked) -> None:
        Fb = self._feat(X, a)
        resid = r.double() - Fb @ self._theta()
        self.ss += float((resid ** 2).sum())
        self.n_seen += len(r)
        self.sd = float(np.sqrt(self.ss / self.n_seen))
        self.A += Fb.T @ Fb
        self.b += Fb.T @ r.double()
        self.Ainv = torch.linalg.inv(self.A)


ARM_STREAM = torch.as_tensor([0] * D.ARM_FNB0 + [1] * (D.ARM_TRIG0 - D.ARM_FNB0) + [2] * D.N_LAGS)    # stream index of each arm


class NeuralBandit:
    """Shared MLP with 60 booking-logit heads and 3 log-value heads (one per arm stream: a booking's value depends on the guest and the
    stream, not on the send slot); MC-dropout Thompson sampling plus a decaying epsilon-greedy floor; replay-buffer training.

    Defects fixed after a 240k-round run showed the policy collapsing (60k: $19, 240k: $10.6): (1) Adam with COUPLED L2 weight decay drove the
    value head of any stream with no booked rows in a minibatch to 0 (Adam normalises the tiny decay gradient to a full lr-sized step), after
    which that stream's arms looked ~100x worthless and were never played again - weight decay removed; (2) the hand-set output priors
    over-/under-stated some streams - replaced by priors measured on the cold-start batch; (3) dropout noise alone does not explore arms the
    net currently believes are bad: across 4 seeds the 60k-round value was bimodal ($12 vs $18.6), a lock-in; an epsilon-greedy floor
    (0.2 decaying to 0.02, over eligible arms) removes it (4 of 4 seeds at $18.1-18.8).

    Score of an arm = sigmoid(logit_a) x exp(logvalue_stream(a))  (an estimate of E[reward]).  Selection uses ONE stochastic forward pass
    with dropout ON (a Thompson-style sample from the approximate posterior); greedy uses dropout OFF."""

    def __init__(self, dim: int, dev: torch.device, seed: int, drop: float = 0.15, lr: float = 2e-3, steps: int = 25,
                 eps0: float = 0.2, eps_min: float = 0.02, tau: float = 8000.0) -> None:
        torch.manual_seed(seed)
        self.dev, self.steps, self.eps0, self.eps_min, self.tau, self.t = dev, steps, eps0, eps_min, tau, 0
        nn = torch.nn
        self.net = nn.Sequential(nn.Linear(dim, 96), nn.ReLU(), nn.Dropout(drop), nn.Linear(96, 96), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(96, NA + 3)).to(dev)
        self.astream = ARM_STREAM.to(dev)
        self.primed = False
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=0.0)
        self.bx, self.ba, self.bb, self.bv = [], [], [], []
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def _score(self, X: torch.Tensor) -> torch.Tensor:
        o = self.net(X)
        return torch.sigmoid(o[:, :NA]) * torch.exp(o[:, NA:].clamp(-8, 8))[:, self.astream]

    def select(self, X, elig, stream=None):
        self.net.train()
        with torch.no_grad():
            a = _mask(self._score(X), elig).argmax(1)
        eps = max(self.eps_min, self.eps0 / (1.0 + self.t / self.tau))
        if eps > 0:                                                            # exploration floor: a random ELIGIBLE arm with probability eps
            rnd = torch.rand(len(X), generator=self.g, device=self.dev) < eps
            ra = torch.multinomial(elig.float(), 1, generator=self.g).squeeze(1)
            a = torch.where(rnd, ra, a)
        return a

    def scores(self, X: torch.Tensor, elig: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with torch.no_grad():
            return _mask(self._score(X), elig)

    def greedy(self, X, elig, stream=None):
        return self.scores(X, elig).argmax(1)

    def _prime(self, r: torch.Tensor, booked: torch.Tensor) -> None:
        """Data-driven output priors from the cold-start batch: booking logit = observed booking rate, log-value = observed mean log booking
        value (the same for every stream).  A hand-set prior favoured the streams it overstated and starved the others of data."""
        with torch.no_grad():
            p = float(booked.mean().clamp(1e-3, 0.5))
            nb = int(booked.sum())
            lv = float(torch.log(r[booked > 0].clamp_min(1e-6)).mean()) if nb else 3.0
            self.net[-1].bias[:NA] = float(np.log(p / (1 - p)))
            self.net[-1].bias[NA:] = lv
        self.primed = True

    def update(self, X, a, r, booked) -> None:
        if not self.primed:
            self._prime(r, booked)
        self.t += len(X)
        self.bx.append(X), self.ba.append(a), self.bb.append(booked), self.bv.append(torch.log(r.clamp_min(1e-6)))
        BX, BA, BB, BV = torch.cat(self.bx), torch.cat(self.ba), torch.cat(self.bb), torch.cat(self.bv)
        self.net.train()
        for _ in range(self.steps):
            ix = torch.randint(0, len(BX), (min(8192, len(BX)),), generator=self.g, device=self.dev)
            o = self.net(BX[ix])
            lg = o[:, :NA].gather(1, BA[ix, None]).squeeze(1)
            lv = o[:, NA:].gather(1, self.astream[BA[ix]][:, None]).squeeze(1)
            bk = BB[ix]
            l_book = F.binary_cross_entropy_with_logits(lg, bk)
            l_val = (F.smooth_l1_loss(lv, BV[ix], reduction="none") * bk).sum() / bk.sum().clamp_min(1.0)
            loss = l_book + 0.5 * l_val
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()


# ---------------------------------------------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------------------------------------------
def _best_fixed_per_stream(env: Env, pool: torch.Tensor, stream_ids: torch.Tensor) -> dict[int, int]:
    """Hindsight-best FIXED arm of each native stream: argmax of mean expected RPE over arms eligible for every guest of the stream."""
    out = {}
    for si, s in enumerate(D.STREAMS):
        g = pool[stream_ids[pool] == si]
        ok = env.elig[g].all(0)
        m = env.rpe[g].mean(0).masked_fill(~ok, NEG)
        out[si] = int(m.argmax().item())
    return out


def _shares(a: np.ndarray) -> dict:
    """Arm / day / daypart / lag shares of a decision vector."""
    n = len(a)
    arm_share = np.bincount(a, minlength=NA) / n
    slot_arm = a[a < D.ARM_TRIG0]
    slot = np.where(slot_arm < D.ARM_FNB0, slot_arm, slot_arm - D.ARM_FNB0)
    day_s = np.bincount(slot // D.N_PARTS, minlength=D.N_DAYS) / max(len(slot), 1)
    part_s = np.bincount(slot % D.N_PARTS, minlength=D.N_PARTS) / max(len(slot), 1)
    lag_s = np.bincount(a[a >= D.ARM_TRIG0] - D.ARM_TRIG0, minlength=D.N_LAGS) / max(int((a >= D.ARM_TRIG0).sum()), 1)
    top = np.argsort(-arm_share)[:10]
    return {"top_arms": [{"arm": int(i), "name": D.arm_name(int(i)), "share": float(arm_share[i])} for i in top if arm_share[i] > 0],
            "stream_share": {"Leisure": float(arm_share[:D.ARM_FNB0].sum()), "FnB": float(arm_share[D.ARM_FNB0:D.ARM_TRIG0].sum()),
                             "Trigger": float(arm_share[D.ARM_TRIG0:].sum())},
            "day_share": {d: float(v) for d, v in zip(D.DAYS, day_s)}, "daypart_share": {p: float(v) for p, v in zip(D.DAYPARTS, part_s)},
            "lag_share": {f"{l}m": float(v) for l, v in zip(D.LAGS, lag_s)}, "n_distinct_arms": int((arm_share > 0).sum())}


def _day_code(a: np.ndarray) -> np.ndarray:
    """Day-of-week of a slot arm (0-6); trigger arms get 100 + lag index so a match means the same day / the same lag."""
    return np.where(a >= D.ARM_TRIG0, 100 + (a - D.ARM_TRIG0), (a % D.N_SLOTS) // D.N_PARTS)


def _leisure_heat(a: np.ndarray) -> list[list[float]]:
    """7x4 share of the Leisure-slot decisions falling in each (day, daypart)."""
    la = a[a < D.ARM_FNB0]
    h = np.bincount(la, minlength=D.N_SLOTS).astype(float)
    return (h / max(h.sum(), 1)).reshape(D.N_DAYS, D.N_PARTS).tolist()


def _snipw(match: np.ndarray, p: np.ndarray, r: np.ndarray, rng: np.random.Generator, n_boot: int = 200) -> dict:
    """Self-normalised IPW value and a bootstrap 95% CI.  w_i = 1[pi(x_i) = a_i] / propensity_i."""
    w = match / p
    est = float((w * r).sum() / w.sum()) if w.sum() > 0 else float("nan")
    boots = []
    n = len(r)
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        ws = w[ix].sum()
        boots.append((w[ix] * r[ix]).sum() / ws if ws > 0 else np.nan)
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return {"value": est, "ci_low": float(lo), "ci_high": float(hi), "n_matched": int(match.sum()), "effective_n": float(w.sum() ** 2 / (w ** 2).sum()) if w.sum() > 0 else 0.0}


def simulate(df: pd.DataFrame, cfg: dict, n_rounds: int | None = None, full: bool = True) -> dict:
    """One 60-action simulation.  `full=False` (the long-run sensitivity) keeps only holdout values, the holdout learning curve and the
    capture percentages; the holdout split and every policy's seed are identical to the main run, only the number of rounds differs."""
    dev, seed = get_device(), cfg["experiment"]["seed"]
    bc = cfg["bandits"]
    T, B, alpha = int(n_rounds or bc["n_rounds"]), int(bc["batch"]), float(bc["linucb_alpha"])
    vsig = float(cfg.get("generator", {}).get("value_sigma", VALUE_SIGMA))
    t_load = time.time()
    truth = dict(np.load(TRUTH_PATH))
    env = Env(df, truth, dev, vsig)
    n = env.n
    g = torch.Generator(device=dev).manual_seed(seed)
    perm = torch.randperm(n, generator=g, device=dev)
    n_hold = n // 5
    hold, pool = perm[:n_hold], perm[n_hold:]
    rounds = pool[torch.randint(0, len(pool), (T,), generator=g, device=dev)]
    U = torch.rand(T, NA, generator=g, device=dev)                                         # common random numbers: booking uniforms ...
    Z = torch.randn(T, NA, generator=g, device=dev)                                        # ... and booking-value noise
    best_fixed = _best_fixed_per_stream(env, pool, env.stream_id)
    log.info("env ready in %.1fs | hold %d | best fixed arm per stream: %s", time.time() - t_load, n_hold,
             {D.STREAMS[i][:4]: D.arm_name(a) for i, a in best_fixed.items()})

    pols = {"random_eligible": FixedArms(dev, seed), "thursday_batch": FixedArms(dev, seed, arm=THURSDAY_ARM),
            "wednesday_for_all": FixedArms(dev, seed, per_stream=best_fixed),
            "thursday_native_stream": FixedArms(dev, seed, per_stream={0: THURSDAY_ARM, 1: D.ARM_FNB0 + THURSDAY_ARM, 2: THURSDAY_ARM}),
            "linucb": LinearBandit(env.dim, "ucb", alpha, dev, seed), "linear_ts": LinearBandit(env.dim, "ts", alpha, dev, seed + 1),
            "linucb_shared": SharedLinearBandit(env.dim, "ucb", alpha, dev, seed + 3),
            "linear_ts_shared": SharedLinearBandit(env.dim, "ts", alpha, dev, seed + 4),
            "neural_ts": NeuralBandit(env.dim, dev, seed + 2)}
    names = POLICIES + ["oracle"]
    exp_r = {k: np.zeros(T) for k in names}                                                # expected RPE of each round's decision
    real_r = {k: np.zeros(T) for k in POLICIES}                                            # realised reward
    on_oracle = {k: np.zeros(T) for k in POLICIES}
    tic = {k: 0.0 for k in POLICIES}
    rscale = None
    Xh, Eh, Sh = env.X[hold], env.elig[hold], env.stream_id[hold]
    arh = torch.arange(len(hold), device=dev)
    Rh = env.rpe[hold]
    n_batches = int(np.ceil(T / B))
    ck_every = max(1, n_batches // 12)
    curve: dict = {"round": []} | {k: [] for k in LEARNERS}                                # greedy holdout value as the learners train
    for s in range(0, T, B):
        idx = rounds[s:s + B]
        X, E = env.X[idx], env.elig[idx]
        st = env.stream_id[idx]
        ar = torch.arange(len(idx), device=dev)
        best_v, best_a = env.rpe_m[idx].max(1)
        u, z = U[s:s + B], Z[s:s + B]
        for name, pol in pols.items():
            t0 = time.time()
            cold = s == 0 and name in LEARNERS
            a = FixedArms(dev, seed + 5).select(X, E) if cold else pol.select(X, E, st)
            r, bk = env.reward(idx, a, u, z)
            if name in LEARNERS:
                if rscale is None:                                                              # normalise rewards by the cold-start mean
                    rscale = float(max(r.mean().item(), 1e-3))
                pol.update(X, a, r / rscale, bk)
            tic[name] += time.time() - t0
            if full:
                exp_r[name][s:s + B] = env.rpe[idx, a].cpu().numpy()
                real_r[name][s:s + B] = r.cpu().numpy()
                on_oracle[name][s:s + B] = (a == best_a).float().cpu().numpy()
        if full:
            exp_r["oracle"][s:s + B] = best_v.cpu().numpy()
        if (s // B + 1) % ck_every == 0 or s + B >= T:
            curve["round"].append(min(s + B, T))
            for k in LEARNERS:
                curve[k].append(float(Rh[arh, pols[k].greedy(Xh, Eh, Sh)].mean()))
    log.info("simulation done: %s s", {k: round(v, 1) for k, v in tic.items()})

    # ---- greedy value of every policy on the DISJOINT holdout (expected RPE from the truth surface) --------------------------------
    oracle_a = env.rpe_m[hold].argmax(1)
    dec: dict[str, torch.Tensor] = {nm: (pols[nm].greedy(Xh, Eh, Sh) if nm not in ("random_eligible",) else None) for nm in POLICIES}
    dec["oracle"] = oracle_a
    holdout_v: dict[str, float] = {}
    by_stream: dict[str, dict[str, float]] = {}
    for nm in POLICIES + ["oracle"]:
        if nm == "random_eligible":                                                         # expected value of a uniformly random eligible arm
            e = Eh.float()
            per = (Rh * e).sum(1) / e.sum(1)
        else:
            per = Rh[arh, dec[nm]]
        holdout_v[nm] = float(per.mean())
        by_stream[nm] = {D.STREAMS[i]: float(per[Sh == i].mean()) for i in range(3)}
    v_thu, v_wed, v_or = holdout_v["thursday_batch"], holdout_v["wednesday_for_all"], holdout_v["oracle"]
    if not full:
        return {"n_rounds": T, "batch": B, "holdout_n": int(n_hold), "holdout_value": holdout_v, "holdout_value_by_stream": by_stream,
                "holdout_value_curve": curve,
                "policies": {nm: {"holdout_value": holdout_v[nm], "pct_gap_oracle_vs_thursday_captured": 100 * (holdout_v[nm] - v_thu) / max(v_or - v_thu, 1e-12),
                                  "pct_headroom_vs_wednesday_captured": 100 * (holdout_v[nm] - v_wed) / max(v_or - v_wed, 1e-12),
                                  "vs_wednesday_for_all_usd": holdout_v[nm] - v_wed, "train_time_s": tic.get(nm, 0.0)} for nm in POLICIES + ["oracle"]}}
    keep = np.unique(np.linspace(0, T - 1, 200).astype(int))
    tail = slice(int(0.8 * T), T)
    out_pol: dict = {}
    for nm in names:
        reg = exp_r["oracle"] - exp_r[nm]
        cum = np.cumsum(reg)
        v = holdout_v[nm]
        out_pol[nm] = {"cumulative_regret": float(cum[-1]), "mean_regret": float(reg.mean()), "mean_regret_last20pct": float(reg[tail].mean()),
                       "mean_expected_rpe": float(exp_r[nm].mean()), "mean_expected_rpe_last20pct": float(exp_r[nm][tail].mean()),
                       "mean_realised_reward": float(real_r[nm].mean()) if nm in real_r else float("nan"),
                       "pct_oracle_arm_last20pct": float(100 * on_oracle[nm][tail].mean()) if nm in on_oracle else 100.0,
                       "regret_curve": {"round": (keep + 1).tolist(), "cumulative_regret": cum[keep].tolist()},
                       "holdout_value": v, "holdout_value_by_stream": by_stream[nm],
                       "holdout_lift_vs_thursday": v / v_thu - 1,
                       "pct_gap_oracle_vs_thursday_captured": 100 * (v - v_thu) / max(v_or - v_thu, 1e-12),
                       "pct_headroom_vs_wednesday_captured": 100 * (v - v_wed) / max(v_or - v_wed, 1e-12),
                       "train_time_s": tic.get(nm, 0.0)}
    # ---- learned policy = best learner by ONLINE expected RPE in the last 20% of rounds (no holdout peeking) ------------------------------
    best = max(LEARNERS, key=lambda k: out_pol[k]["mean_expected_rpe_last20pct"])
    a_best = dec[best].cpu().numpy()
    a_or = oracle_a.cpu().numpy()
    shares = _shares(a_best)
    learned = {"name": best, "selected_by": "mean expected RPE over the last 20% of rounds (online, includes exploration)", **shares,
               "holdout_value": holdout_v[best], "holdout_value_by_stream": by_stream[best],
               "leisure_choice_heatmap": _leisure_heat(a_best), "oracle_leisure_choice_heatmap": _leisure_heat(a_or),
               "oracle_shares": _shares(a_or), "agreement_with_oracle_arm": float((a_best == a_or).mean()),
               "same_day_as_oracle_share": float((_day_code(a_best) == _day_code(a_or)).mean()),
               "days": list(D.DAYS), "dayparts": list(D.DAYPARTS)}

    # ---- off-policy cross-check: SNIPW on the LOGGED randomised data ---------------------------------------------------------------
    ipw = _ipw_check(df, env, pols[best], hold.cpu().numpy(), seed)

    return {"n_rounds": T, "batch": B, "n_arms": NA, "alpha": alpha, "reward_scale": rscale, "holdout_n": int(n_hold), "pool_n": int(len(pool)),
            "arm_names": [D.arm_name(a) for a in range(NA)], "thursday_arm": THURSDAY_ARM, "thursday_arm_name": D.arm_name(THURSDAY_ARM),
            "wednesday_for_all_arms": {D.STREAMS[i]: {"arm": a, "name": D.arm_name(a)} for i, a in best_fixed.items()},
            "holdout": {"n": int(n_hold), "value": holdout_v,
                        "oracle_vs_thursday_gap_usd": v_or - v_thu, "oracle_vs_wednesday_headroom_usd": v_or - v_wed,
                        "wednesday_vs_thursday_gap_usd": v_wed - v_thu},
            "holdout_value_curve": curve, "policies": out_pol, "learned_policy": learned, "ipw": ipw}


def _ipw_check(df: pd.DataFrame, env: Env, pol, hold_idx: np.ndarray, seed: int) -> dict:
    """SNIPW value of the learner's NATIVE-STREAM-restricted greedy policy on the logged randomised treated rows vs its truth-surface value."""
    dev = env.dev
    trt = (df[M.ARM] == 1).to_numpy()
    rows = np.nonzero(trt)[0]
    stream = df.campaign_stream.to_numpy()[rows]
    logged = np.where(stream == D.LEISURE, df.slot_id.to_numpy()[rows],
                      np.where(stream == D.FNB, D.ARM_FNB0 + df.slot_id.to_numpy()[rows],
                               D.ARM_TRIG0 + df.trigger_lag_minutes.fillna(15).map({l: i for i, l in enumerate(D.LAGS)}).to_numpy()[rows])).astype(int)
    prop = df.assign_propensity.to_numpy()[rows]
    r = df.revenue_usd.to_numpy()[rows]
    ti = torch.as_tensor(rows, device=dev)
    native = torch.zeros(len(rows), NA, dtype=torch.bool, device=dev)
    for si, s in enumerate(D.STREAMS):
        native[torch.as_tensor(stream == s, device=dev)] = torch.as_tensor(np.isin(np.arange(NA), _stream_arms(s)), device=dev)
    sc = pol.scores(env.X[ti], env.elig[ti])
    pi_native = sc.masked_fill(~native, NEG).argmax(1)                                      # best arm within the logged (native) support
    pi_free = sc.argmax(1)
    truth_native = env.rpe[ti, pi_native].cpu().numpy()
    truth_free = env.rpe[ti, pi_free].cpu().numpy()
    rng = np.random.default_rng(seed)
    in_hold = np.isin(rows, hold_idx)
    res: dict = {"policy": "greedy decisions of the learned policy restricted to the guest's native-stream arms (the logged support)",
                 "unrestricted_in_support_share": float((pi_free == pi_native).float().mean())}
    for lab, msk in (("all_treated_rows", np.ones(len(rows), bool)), ("holdout_treated_rows", in_hold)):
        match = (pi_native.cpu().numpy() == logged)[msk].astype(float)
        est = _snipw(match, prop[msk], r[msk], rng)
        mean_logged = float(r[msk].mean())
        res[lab] = {"n_rows": int(msk.sum()), "snipw_value": est, "truth_surface_value": float(truth_native[msk].mean()),
                    "logged_random_policy_mean_revenue": mean_logged,
                    "snipw_within_ci_of_truth": bool(est["ci_low"] <= truth_native[msk].mean() <= est["ci_high"]),
                    "unrestricted_truth_value": float(truth_free[msk].mean())}
    return res


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Stage 4 entry point: simulate the 60-arm routing problem for all policies and score them against the truth surface."""
    log_acceleration_status("bandits.contextual_bandits")
    t0 = time.time()
    res = simulate(df, cfg)
    pol, ho = res["policies"], res["holdout"]
    v = ho["value"]
    ln = res["learned_policy"]
    best = ln["name"]
    notes = [
        "Rewards are simulated from the truth surface: Bernoulli(conv) x booking value (mean-1 lognormal noise, sigma 0.5), so E[reward] = RPE; "
        "policies see only pre-campaign context and observed rewards.",
        f"Baseline 'thursday_batch' = arm {THURSDAY_ARM} ({D.arm_name(THURSDAY_ARM)}) for every guest. 'wednesday_for_all' is the hindsight-best FIXED arm per "
        "native stream - the aligned window with no personalisation.",
        f"Arm 12 is a LEISURE offer even for F&B-native and cart-abandoner guests, so it understates a native-stream Thursday batch: the "
        f"'thursday_native_stream' reference is ${v['thursday_native_stream']:.2f} per email vs ${v['thursday_batch']:.2f} (the Thursday gap is overstated by "
        f"${v['thursday_native_stream'] - v['thursday_batch']:.2f} per email - small, because Thursday is weak in every stream).",
        f"Per-guest personalisation headroom (oracle vs wednesday_for_all) is ${ho['oracle_vs_wednesday_headroom_usd']:.2f} per email "
        f"({100 * ho['oracle_vs_wednesday_headroom_usd'] / v['wednesday_for_all']:.1f}% of the Wednesday value) versus ${ho['wednesday_vs_thursday_gap_usd']:.2f} "
        "for simply moving off Thursday: the guest tilt is modest by design.",
        f"Learned policy ({best}) captures {pol[best]['pct_gap_oracle_vs_thursday_captured']:.1f}% of the oracle-vs-Thursday gap and "
        f"{pol[best]['pct_headroom_vs_wednesday_captured']:.1f}% of the oracle-vs-Wednesday headroom (holdout, expected RPE).",
    ]
    if pol[best]["pct_headroom_vs_wednesday_captured"] < 25:
        notes.append("The learner recovers little of the per-guest headroom beyond the Wednesday-for-all window: most of the value is the population-level move.")
    if pol[best]["pct_headroom_vs_wednesday_captured"] < 0:
        notes.append("The learned policy is WORSE than the best fixed Wednesday window on the holdout.")
    ip = res["ipw"]["all_treated_rows"]
    if ip["snipw_value"]["effective_n"] < 200:
        notes.append(f"IPW effective sample is only {ip['snipw_value']['effective_n']:.0f} matched rows: the off-policy estimate is a noisy cross-check (see CI).")
    # ---- long-run sensitivity: same holdout / seeds, more rounds (holdout values + learning curves only) ----------------------------------
    n_long = int(cfg.get("bandits", {}).get("long_run_rounds", 240000))
    if n_long > res["n_rounds"]:
        t1 = time.time()
        lr_ = simulate(df, cfg, n_rounds=n_long, full=False)
        lr_["time_s"] = time.time() - t1
        res["long_run"] = lr_
        wed = lr_["holdout_value"]["wednesday_for_all"]
        lrn = {k: lr_["holdout_value"][k] for k in LEARNERS}
        beat = [k for k, x in lrn.items() if x >= wed]
        short_v = {k: res["policies"][k]["holdout_value"] for k in LEARNERS}
        notes.append(f"Long-run sensitivity ({n_long:,} rounds, same holdout): learners ${min(lrn.values()):.2f}-${max(lrn.values()):.2f} vs Wednesday-for-all "
                     f"${wed:.2f} and oracle ${lr_['holdout_value']['oracle']:.2f}; " +
                     (f"{', '.join(beat)} reach or beat Wednesday-for-all" if beat else "no learner reaches Wednesday-for-all") +
                     f" (at {res['n_rounds']:,} rounds the best learner had ${max(short_v.values()):.2f}). The best learner ends ${max(lrn.values()) - wed:+.2f} "
                     f"vs Wednesday-for-all: with 4x the data the learners recover the population-level window but little or none of the "
                     f"${lr_['holdout_value']['oracle'] - wed:.2f} per-guest headroom above it.")
        worse = [k for k in LEARNERS if lrn[k] < short_v[k] - 0.25]
        if worse:
            notes.append(f"Learners whose holdout value FELL with more rounds: {', '.join(worse)} - check for instability.")
    res["notes"] = notes
    res["time_s"] = time.time() - t0
    return res


if __name__ == "__main__":
    import json
    import warnings
    warnings.filterwarnings("ignore")
    from src.utils.gpu_backend import load_config
    data = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    r = run(data, load_config())
    for k, v in r["policies"].items():
        print(f"{k:18s} regret {v['cumulative_regret']:12.0f}  holdout ${v['holdout_value']:.3f}  gap% {v['pct_gap_oracle_vs_thursday_captured']:.1f}  "
              f"head% {v['pct_headroom_vs_wednesday_captured']:.1f}")
    print(json.dumps(r["ipw"], indent=1, default=float))
