"""Stage 4 - contextual bandits for dynamic offer / send-slot / subject-line routing (all on the GPU).

Action = (experiential offer k in 6) x (send slot s in 3) x (subject style j in 2) = 36 arms.  A guest's reward probability for an
arm is  p_act[k] * slot_mult[s] * subj_mult[j]  with the generator's per-offer primary-outcome probabilities (offer 0 = the
generic "10% off" batch-and-blast creative, whose probability equals the control probability) and guest-specific send-slot /
subject preferences.  The policies only ever see the pre-campaign CRM context, never these ground-truth columns.

Policies, run on IDENTICAL contexts and identical reward uniforms (common random numbers):
  random | blast (always generic offer, morning slot, name subject) | LinUCB | linear Thompson sampling | neural bandit
  (MC-dropout Thompson MLP) | oracle.   Updates are batched (delayed feedback): every `batch` rounds.
Reported: cumulative expected regret, average expected reward, % of rounds on the oracle arm, and the value of each policy's
GREEDY decision on a disjoint holdout of guests.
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
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("bandits.contextual_bandits")
N_OFF, N_SLOT, N_SUBJ = len(D.OFFERS), len(D.SLOTS), len(D.SUBJECTS)
N_ARMS = N_OFF * N_SLOT * N_SUBJ


def arm_name(a: int) -> str:
    k, r = divmod(a, N_SLOT * N_SUBJ)
    s, j = divmod(r, N_SUBJ)
    return f"{D.OFFERS[k]} | {D.SLOTS[s]} | {D.SUBJECTS[j]}"


# ---------------------------------------------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------------------------------------------
class Env:
    def __init__(self, d: pd.DataFrame, dev: torch.device) -> None:
        X, _ = D.design_matrix(d)
        X = (X - X.mean(0)) / np.where(X.std(0) < 1e-6, 1.0, X.std(0))
        self.X = torch.as_tensor(np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], 1), device=dev, dtype=torch.float32)
        t = lambda cols: torch.as_tensor(d[cols].to_numpy(dtype=np.float32), device=dev)               # noqa: E731
        self.p_act = t([f"p_act{k}" for k in range(N_OFF)])                                           # (n, 6)
        self.slot = 0.85 + 0.6 * t([f"slot_pref{s}" for s in range(N_SLOT)])                         # (n, 3)
        self.subj = 0.90 + 0.3 * t([f"subj_pref{j}" for j in range(N_SUBJ)])                         # (n, 2)
        self.dim, self.dev = self.X.shape[1], dev
        self.base = float(d[D.PRIMARY[d.property_cohort.iloc[0]]].mean())

    def prob(self, idx: torch.Tensor) -> torch.Tensor:
        """(len(idx), 36) expected reward of every arm."""
        p = self.p_act[idx][:, :, None, None] * self.slot[idx][:, None, :, None] * self.subj[idx][:, None, None, :]
        return p.reshape(len(idx), N_ARMS).clamp(0, 1)


# ---------------------------------------------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------------------------------------------
class Fixed:
    def __init__(self, arm: int | None, dev: torch.device, seed: int) -> None:
        self.arm, self.dev = arm, dev
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def select(self, X: torch.Tensor) -> torch.Tensor:
        if self.arm is None:
            return torch.randint(0, N_ARMS, (len(X),), generator=self.g, device=self.dev)
        return torch.full((len(X),), self.arm, device=self.dev, dtype=torch.long)

    def update(self, X, a, r) -> None: ...

    def greedy(self, X: torch.Tensor) -> torch.Tensor:
        return self.select(X)


class LinearBandit:
    """Disjoint-arm ridge bandit.  mode='ucb' -> LinUCB, mode='ts' -> linear Thompson sampling."""

    def __init__(self, dim: int, mode: str, alpha: float, dev: torch.device, seed: int, scale: float) -> None:
        self.mode, self.alpha, self.scale, self.dev = mode, alpha, scale, dev
        self.A = torch.eye(dim, device=dev).repeat(N_ARMS, 1, 1)
        self.b = torch.zeros(N_ARMS, dim, device=dev)
        self.Ainv = torch.eye(dim, device=dev).repeat(N_ARMS, 1, 1)
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def _theta(self) -> torch.Tensor:
        return torch.einsum("aij,aj->ai", self.Ainv, self.b)

    def select(self, X: torch.Tensor) -> torch.Tensor:
        mean = X @ self._theta().T
        if self.mode == "ucb":
            var = torch.einsum("bi,aij,bj->ba", X, self.Ainv, X).clamp_min(0)
            return (mean + self.alpha * var.sqrt()).argmax(1)
        L = torch.linalg.cholesky(self.Ainv + 1e-6 * torch.eye(X.shape[1], device=self.dev))             # (A, d, d)
        eps = torch.randn(len(X), N_ARMS, X.shape[1], generator=self.g, device=self.dev)
        theta = self._theta()[None] + self.alpha * torch.einsum("aij,baj->bai", L, eps)
        return torch.einsum("bi,bai->ba", X, theta).argmax(1)

    def update(self, X: torch.Tensor, a: torch.Tensor, r: torch.Tensor) -> None:
        oh = F.one_hot(a, N_ARMS).float()
        self.A += torch.einsum("ba,bi,bj->aij", oh, X, X)
        self.b += torch.einsum("ba,b,bi->ai", oh, r / self.scale, X)
        self.Ainv = torch.linalg.inv(self.A)

    def greedy(self, X: torch.Tensor) -> torch.Tensor:
        return (X @ self._theta().T).argmax(1)


class NeuralBandit:
    """Shared MLP with 36 reward-logit heads; MC-dropout Thompson sampling for exploration, replay-buffer training."""

    def __init__(self, dim: int, dev: torch.device, seed: int, base: float, eps0: float = 0.10) -> None:
        torch.manual_seed(seed)
        self.dev, self.eps0, self.t = dev, eps0, 0
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, 96), torch.nn.ReLU(), torch.nn.Dropout(0.15),
                                       torch.nn.Linear(96, 96), torch.nn.ReLU(), torch.nn.Dropout(0.15),
                                       torch.nn.Linear(96, N_ARMS)).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=2e-3, weight_decay=1e-5)
        self.pos_w = float(np.clip(0.1 / max(base, 1e-4), 1.0, 25.0))
        self.bx, self.ba, self.br = [], [], []
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def select(self, X: torch.Tensor) -> torch.Tensor:
        self.net.train()
        with torch.no_grad():
            a = self.net(X).argmax(1)
        eps = self.eps0 / (1 + self.t / 8000)
        rnd = torch.rand(len(X), generator=self.g, device=self.dev) < eps
        return torch.where(rnd, torch.randint(0, N_ARMS, (len(X),), generator=self.g, device=self.dev), a)

    def update(self, X: torch.Tensor, a: torch.Tensor, r: torch.Tensor) -> None:
        self.t += len(X)
        self.bx.append(X), self.ba.append(a), self.br.append(r)
        BX, BA, BR = torch.cat(self.bx), torch.cat(self.ba), torch.cat(self.br)
        self.net.train()
        for _ in range(6):
            ix = torch.randint(0, len(BX), (min(4096, len(BX)),), generator=self.g, device=self.dev)
            logit = self.net(BX[ix]).gather(1, BA[ix, None]).squeeze(1)
            w = torch.where(BR[ix] > 0, self.pos_w, 1.0)
            loss = (F.binary_cross_entropy_with_logits(logit, BR[ix], reduction="none") * w).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def greedy(self, X: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with torch.no_grad():
            return self.net(X).argmax(1)


# ---------------------------------------------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------------------------------------------
def simulate(d: pd.DataFrame, cfg: dict, seed: int) -> dict:
    dev = get_device()
    env = Env(d, dev)
    n = len(d)
    g = torch.Generator(device=dev).manual_seed(seed)
    perm = torch.randperm(n, generator=g, device=dev)
    n_hold = n // 5
    hold, pool = perm[:n_hold], perm[n_hold:]
    T, B = cfg["bandits"]["n_rounds"], cfg["bandits"]["batch"]
    rounds = pool[torch.randint(0, len(pool), (T,), generator=g, device=dev)]
    U = torch.rand(T, N_ARMS, generator=g, device=dev)                                      # common random numbers
    blast_arm = 0                                                                            # generic offer | morning | name subject
    alpha = cfg["bandits"]["linucb_alpha"]
    scale = max(env.base, 1e-4)
    pols = {"random": Fixed(None, dev, seed), "blast_generic": Fixed(blast_arm, dev, seed),
            "linucb": LinearBandit(env.dim, "ucb", alpha, dev, seed, scale),
            "linear_ts": LinearBandit(env.dim, "ts", alpha, dev, seed + 1, scale),
            "neural": NeuralBandit(env.dim, dev, seed, env.base)}
    reg = {k: np.zeros(T) for k in list(pols) + ["oracle"]}
    exp_r = {k: np.zeros(T) for k in reg}
    on_oracle = {k: np.zeros(T) for k in pols}
    on_oracle_offer = {k: np.zeros(T) for k in pols}
    t0 = {k: 0.0 for k in pols}
    for s in range(0, T, B):
        idx = rounds[s:s + B]
        X, P = env.X[idx], env.prob(idx)
        best_p, best_a = P.max(1)
        ar = torch.arange(len(idx), device=dev)
        for name, pol in pols.items():
            tic = time.time()
            a = pol.select(X)
            p = P[ar, a]
            r = (U[s:s + B][ar, a] < p).float()
            pol.update(X, a, r)
            t0[name] += time.time() - tic
            exp_r[name][s:s + B] = p.cpu().numpy()
            reg[name][s:s + B] = (best_p - p).cpu().numpy()
            on_oracle[name][s:s + B] = (a == best_a).float().cpu().numpy()
            on_oracle_offer[name][s:s + B] = ((a // (N_SLOT * N_SUBJ)) == (best_a // (N_SLOT * N_SUBJ))).float().cpu().numpy()
        exp_r["oracle"][s:s + B] = best_p.cpu().numpy()
    # greedy value on the disjoint holdout
    Xh, Ph = env.X[hold], env.prob(hold)
    ar = torch.arange(len(hold), device=dev)
    oracle_v, blast_v, rand_v = float(Ph.max(1).values.mean()), float(Ph[:, blast_arm].mean()), float(Ph.mean())
    out: dict = {"n_rounds": T, "n_arms": N_ARMS, "batch": B, "holdout_n": int(n_hold), "base_rate": env.base,
                 "holdout_value": {"oracle": oracle_v, "blast_generic": blast_v, "random": rand_v}, "policies": {}}
    keep = np.unique(np.linspace(0, T - 1, 80).astype(int))
    for name, pol in pols.items():
        a = pol.greedy(Xh)
        v = float(Ph[ar, a].mean())
        cum = np.cumsum(reg[name])
        tail = slice(int(0.8 * T), T)
        offer_share = np.bincount((a // (N_SLOT * N_SUBJ)).cpu().numpy(), minlength=N_OFF) / len(a)
        out["policies"][name] = {
            "cumulative_regret": float(cum[-1]), "mean_regret_last20pct": float(reg[name][tail].mean()),
            "mean_expected_reward": float(exp_r[name].mean()), "mean_expected_reward_last20pct": float(exp_r[name][tail].mean()),
            "pct_oracle_arm_last20pct": float(100 * on_oracle[name][tail].mean()),
            "pct_oracle_offer_last20pct": float(100 * on_oracle_offer[name][tail].mean()),
            "holdout_greedy_value": v, "holdout_value_vs_blast": v / blast_v if blast_v else float("nan"),
            "holdout_value_capture": (v - blast_v) / max(oracle_v - blast_v, 1e-12),
            "greedy_offer_share": {D.OFFERS[k]: float(offer_share[k]) for k in range(N_OFF)},
            "regret_curve": {"round": (keep + 1).tolist(), "cumulative_regret": cum[keep].tolist()},
            "train_time_s": t0[name]}
    out["oracle_offer_share_holdout"] = {D.OFFERS[k]: float(v) for k, v in
                                         enumerate(np.bincount((Ph.max(1).indices // (N_SLOT * N_SUBJ)).cpu().numpy(), minlength=N_OFF) / n_hold)}
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res: dict = {"tiers": {}, "arms": [arm_name(a) for a in range(N_ARMS)]}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier].reset_index(drop=True)
        if len(d):
            res["tiers"][tier] = simulate(d, cfg, cfg["experiment"]["seed"])
    return res
