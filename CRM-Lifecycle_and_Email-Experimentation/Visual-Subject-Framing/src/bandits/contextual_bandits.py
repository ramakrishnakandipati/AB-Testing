"""Stage 4 - creative routing as a 4-armed (contextual) bandit; arms = the four 2x2 cells.

What is SIMULATED: the offline replay.  Each round draws a guest from the logged population (without replacement per replicate) and the
chosen arm's reward is read from the generator's ground-truth potential outcomes y_click_c0..3 / y_book_c0..3 / y_rev_c0..3 - these are
single realised draws, not probabilities, so rewards are very noisy (~3% click rate).  The truth columns are used ONLY as the environment,
never as model features.  Context = standardised `domain.design_matrix` (pre-campaign covariates only) plus a bias.
Reward optimised = clicked (primary); booked and revenue are reported for the same pulls (the policy is not trained on them).
Feedback is batched (`bandits.batch` rounds); the first batch is a uniform cold start for every learner.

Policies: Thompson Sampling (Beta, non-contextual), disjoint-arm ridge LinUCB, Neural Contextual Bandit (bootstrap ensemble of MLPs with
dropout; Thompson = each round follows one random ensemble member).  Benchmarks on the SAME guests: uniform random (expectation), best fixed
cell (hindsight), oracle per guest (clairvoyant on the realised draws - an unreachable upper bound) and a smoothed segment x device x
property oracle (best cell per group by group mean over the full population - a realistic ceiling).

Honest caveats: the best fixed cell (Room Hero + Descriptive) is the global winner and the heterogeneity is modest, so a contextual bandit
has little room to beat it; `beats_baseline` is decided by a seed-replicate t-interval of (bandit - best fixed) total clicks and is False
unless the whole interval is above 0.  Online learning pays an exploration cost that a pre-made fixed choice does not.
`select_creative` uses a ridge router fitted on the randomised logged sends (numpy only, CPU, never initialises CUDA).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger

log = get_logger("bandits")
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "outputs" / "models" / "creative_router.json"
N_ARMS = 4
POLICIES = ["thompson_beta", "linucb", "neural_ts"]


def _bcfg(cfg: dict) -> dict:
    b = dict(n_rounds=60000, batch=500, replicates=4, linucb_alpha=0.25, linucb_lambda=10.0, neural_hidden=32, neural_members=8,
             neural_retrain_every=4, neural_steps=60, neural_lr=0.004, dropout=0.1, router_lambda=30.0)
    b.update((cfg or {}).get("bandits", {}) or {})
    return b


def _prep(df: pd.DataFrame):
    X, cols = D.design_matrix(df)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    Xs = ((X - mu) / sd).astype(np.float32)
    Xs = np.concatenate([Xs, np.ones((len(Xs), 1), np.float32)], 1)
    Yc = df[D.POTENTIAL["y_click"]].to_numpy(np.float32)
    Yb = df[D.POTENTIAL["y_book"]].to_numpy(np.float32)
    Yr = df[D.POTENTIAL["y_rev"]].to_numpy(np.float32)
    return Xs, Yc, Yb, Yr


# ------------------------------------------------------------------ learners (all torch, batched)
class _TS:
    def __init__(self, dev, gen):
        import torch
        self.t, self.dev, self.g = torch, dev, gen
        self.a = torch.ones(N_ARMS, device=dev)
        self.b = torch.ones(N_ARMS, device=dev)

    def select(self, X, rand):
        t = self.t
        th = t.distributions.Beta(self.a, self.b).sample((len(X),))
        return th.argmax(1)

    def update(self, X, arm, r):
        t = self.t
        oh = t.nn.functional.one_hot(arm, N_ARMS).float()
        self.a += (oh * r[:, None]).sum(0)
        self.b += (oh * (1 - r)[:, None]).sum(0)


class _LinUCB:
    def __init__(self, dev, gen, d, alpha, lam):
        import torch
        self.t, self.alpha = torch, alpha
        self.A = torch.stack([torch.eye(d, device=dev) * lam for _ in range(N_ARMS)])
        self.bv = torch.zeros(N_ARMS, d, device=dev)
        self.Ainv = torch.stack([torch.eye(d, device=dev) / lam for _ in range(N_ARMS)])
        self.theta = torch.zeros(N_ARMS, d, device=dev)
        self.p0 = 0.03
        self.dev = dev

    def scores(self, X):
        t = self.t
        mean = X @ self.theta.T                                        # B x 4
        q = t.einsum("bd,kde,be->bk", X, self.Ainv, X).clamp_min(0)
        sdv = math.sqrt(self.p0 * (1 - self.p0))
        return mean, mean + self.alpha * sdv * q.sqrt()

    def select(self, X, rand):
        return self.scores(X)[1].argmax(1)

    def update(self, X, arm, r):
        t = self.t
        for k in range(N_ARMS):
            m = arm == k
            if m.any():
                Xk = X[m]
                self.A[k] += Xk.T @ Xk
                self.bv[k] += Xk.T @ r[m]
        self.Ainv = t.linalg.inv(self.A)
        self.theta = t.einsum("kde,ke->kd", self.Ainv, self.bv)
        self.p0 = float(min(max(self.theta.new_tensor(0.03).item(), 0.01), 0.2))


class _NeuralTS:
    """Bootstrap ensemble of 2-layer MLPs (K members as batched matmuls) with dropout; per-round Thompson = random member."""

    def __init__(self, dev, gen, d, hidden, members, dropout, lr, steps, retrain_every, seed):
        import torch
        self.t, self.dev, self.K, self.p, self.lr, self.steps, self.every = torch, dev, members, dropout, lr, steps, retrain_every
        g = torch.Generator(device="cpu").manual_seed(seed)
        H = hidden

        def init(*s, fan):
            return (torch.randn(*s, generator=g) / math.sqrt(fan)).to(dev).requires_grad_()

        self.W1, self.b1 = init(members, d, H, fan=d), torch.zeros(members, 1, H, device=dev, requires_grad=True)
        self.W2, self.b2 = init(members, H, N_ARMS, fan=H), torch.full((members, 1, N_ARMS), math.log(0.03 / 0.97), device=dev, requires_grad=True)
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.opt = torch.optim.Adam(self.params, lr=lr, weight_decay=1e-4)
        self.Xh, self.ah, self.rh = [], [], []
        self.nb = 0
        self.gen = gen

    def logits(self, X, train=False):                                    # X: B x d -> K x B x 4
        t = self.t
        h = t.relu(t.matmul(X.unsqueeze(0).expand(self.K, -1, -1), self.W1) + self.b1)
        h = t.nn.functional.dropout(h, self.p, training=train)
        return t.matmul(h, self.W2) + self.b2

    def select(self, X, rand):
        t = self.t
        with t.no_grad():
            lg = self.logits(X, train=True)                              # MC dropout + member sampling
            k = t.randint(0, self.K, (len(X),), device=X.device)
            return lg[k, t.arange(len(X), device=X.device)].argmax(1)

    def predict_members(self, X):
        with self.t.no_grad():
            return self.t.sigmoid(self.logits(X, train=False))

    def update(self, X, arm, r):
        t = self.t
        self.Xh.append(X); self.ah.append(arm); self.rh.append(r)
        self.nb += 1
        if self.nb % self.every:
            return
        Xa, aa, ra = t.cat(self.Xh), t.cat(self.ah), t.cat(self.rh)
        w = t.poisson(t.ones(self.K, len(Xa), device=X.device), generator=None)           # bootstrap weights
        w = w / w.sum(1, keepdim=True) * len(Xa)
        ar = t.arange(len(Xa), device=X.device)
        for _ in range(self.steps):
            lg = self.logits(Xa, train=True)[:, ar, aa]                  # K x n
            loss = (t.nn.functional.binary_cross_entropy_with_logits(lg, ra.expand(self.K, -1), reduction="none") * w).sum() / (self.K * len(Xa))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()


# ------------------------------------------------------------------ replay
def _replay(name, Xs, Yc, Yb, Yr, rounds, batch, seed, dev, b):
    import torch
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    d = Xs.shape[1]
    if name == "thompson_beta":
        L = _TS(dev, g)
    elif name == "linucb":
        L = _LinUCB(dev, g, d, b["linucb_alpha"], b["linucb_lambda"])
    else:
        L = _NeuralTS(dev, g, d, b["neural_hidden"], b["neural_members"], b["dropout"], b["neural_lr"], b["neural_steps"], b["neural_retrain_every"], seed)
    arms = torch.empty(rounds, dtype=torch.long, device=dev)
    for s in range(0, rounds, batch):
        e = min(s + batch, rounds)
        X = Xs[s:e]
        arm = torch.randint(0, N_ARMS, (e - s,), device=dev) if s == 0 else L.select(X, None)
        arms[s:e] = arm
        r = Yc[s:e].gather(1, arm[:, None])[:, 0]
        L.update(X, arm, r)
    return arms, L


def _curve(x: np.ndarray, n=60) -> list[float]:
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return [round(float(x[i]), 3) for i in idx]


def _fixed_group_oracle(df: pd.DataFrame, rounds_idx: np.ndarray, keys) -> np.ndarray:
    """Per-guest best cell by group mean of true click outcomes (smoothed oracle). Returns arm per guest of the full df."""
    Y = df[D.POTENTIAL["y_click"]].to_numpy(np.float32)
    g = df.groupby(keys, observed=True).ngroup().to_numpy()
    sums = np.zeros((g.max() + 1, N_ARMS)); np.add.at(sums, g, Y)
    return sums.argmax(1)[g]


def run(df: pd.DataFrame, cfg: dict) -> dict:
    import torch
    t0 = time.time()
    b = _bcfg(cfg)
    dev = get_device()
    seed = int(cfg.get("seed", 0))
    Xs_all, Yc_all, Yb_all, Yr_all = _prep(df)
    N = len(df)
    rounds = min(int(b["n_rounds"]), N)
    batch = int(b["batch"])
    R = int(b["replicates"])
    orc_arm = _fixed_group_oracle(df, None, ["guest_segment", "device_type", "property_name"])
    Xg, Ycg, Ybg, Yrg = (torch.tensor(a, device=dev) for a in (Xs_all, Yc_all, Yb_all, Yr_all))
    orc_t = torch.tensor(orc_arm, device=dev)

    per_seed = {p: [] for p in POLICIES}
    primary = {}
    for rep in range(R):
        rs = np.random.default_rng(seed + rep)
        idx = torch.tensor(rs.permutation(N)[:rounds], device=dev)
        Xs, Yc, Yb, Yr = Xg[idx], Ycg[idx], Ybg[idx], Yrg[idx]
        fixed = Yc.sum(0)
        best_fixed = int(fixed.argmax())
        bench = dict(random_clicks=float(Yc.mean(1).sum()), best_fixed=best_fixed, best_fixed_clicks=float(fixed[best_fixed]),
                     oracle_clicks=float(Yc.max(1).values.sum()),
                     group_oracle_clicks=float(Yc.gather(1, orc_t[idx][:, None]).sum()),
                     fixed_clicks=[float(v) for v in fixed])
        for p in POLICIES:
            arms, L = _replay(p, Xs, Yc, Yb, Yr, rounds, batch, seed + 101 * rep + 7, dev, b)
            rew = Yc.gather(1, arms[:, None])[:, 0]
            res = dict(clicks=float(rew.sum()), bookings=float(Yb.gather(1, arms[:, None]).sum()),
                       revenue=float(Yr.gather(1, arms[:, None]).sum()), bench=bench,
                       fixed_bookings=float(Yb[:, best_fixed].sum()), fixed_revenue=float(Yr[:, best_fixed].sum()))
            per_seed[p].append(res)
            if rep == 0:
                reg_fixed = (Yc[:, best_fixed] - rew).cumsum(0).cpu().numpy()
                reg_orc = (Yc.max(1).values - rew).cumsum(0).cpu().numpy()
                reg_grp = (Yc.gather(1, orc_t[idx][:, None])[:, 0] - rew).cumsum(0).cpu().numpy()
                primary[p] = dict(arms=arms.cpu().numpy(), idx=idx.cpu().numpy(), reg_fixed=reg_fixed, reg_orc=reg_orc, reg_grp=reg_grp,
                                  cum=rew.cumsum(0).cpu().numpy(), L=L if p == "neural_ts" else None, best_fixed=best_fixed,
                                  fixed_cum=Yc[:, best_fixed].cumsum(0).cpu().numpy(), rand_cum=Yc.mean(1).cumsum(0).cpu().numpy())
        log.info("replicate %d/%d done (%.0fs)", rep + 1, R, time.time() - t0)

    tq = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31}.get(R - 1, 2.0)
    out: dict = dict(n_rounds=rounds, batch=batch, replicates=R, device=str(dev), reward="clicked (primary); booked / revenue reported for the same pulls")
    # benchmark summary (primary replicate and replicate mean)
    bm = per_seed[POLICIES[0]]
    out["benchmarks"] = dict(
        random_clicks=float(np.mean([r["bench"]["random_clicks"] for r in bm])),
        best_fixed_cell=int(primary[POLICIES[0]]["best_fixed"]),
        best_fixed_cell_name=D.CELL_NAMES[int(primary[POLICIES[0]]["best_fixed"])],
        best_fixed_clicks=float(np.mean([r["bench"]["best_fixed_clicks"] for r in bm])),
        group_oracle_clicks=float(np.mean([r["bench"]["group_oracle_clicks"] for r in bm])),
        oracle_per_guest_clicks=float(np.mean([r["bench"]["oracle_clicks"] for r in bm])),
        best_fixed_ctr=float(np.mean([r["bench"]["best_fixed_clicks"] for r in bm]) / rounds),
        random_ctr=float(np.mean([r["bench"]["random_clicks"] for r in bm]) / rounds),
        fixed_clicks_by_cell={str(c): float(np.mean([r["bench"]["fixed_clicks"][c] for r in bm])) for c in range(N_ARMS)},
        note="oracle_per_guest is clairvoyant on realised single draws (unreachable); group_oracle = best cell per segment x device x property by population mean.")
    seg = df["guest_segment"].astype(str).to_numpy()
    dev_ = df["device_type"].astype(str).to_numpy()
    out["policies"] = {}
    for p in POLICIES:
        S = per_seed[p]
        diff = np.array([s["clicks"] - s["bench"]["best_fixed_clicks"] for s in S])
        vs_rand = np.array([s["clicks"] - s["bench"]["random_clicks"] for s in S])
        gap_orc = np.array([s["bench"]["group_oracle_clicks"] - s["clicks"] for s in S])
        m, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(R)) if R > 1 else 0.0
        lo, hi = m - tq * se, m + tq * se
        pr = primary[p]
        arms = pr["arms"]
        gi = pr["idx"]
        tail = slice(rounds // 2, rounds)
        share_all = np.bincount(arms, minlength=N_ARMS) / rounds
        share_tail = np.bincount(arms[tail], minlength=N_ARMS) / len(arms[tail])

        def by(vals, levels):
            o = {}
            for lv in levels:
                mk = (vals[gi][tail] == lv)
                a = arms[tail][mk]
                sh = np.bincount(a, minlength=N_ARMS) / max(len(a), 1)
                o[lv] = dict(n=int(mk.sum()), cell_share=[round(float(x), 4) for x in sh], room_hero_share=round(float(sh[2] + sh[3]), 4),
                             descriptive_share=round(float(sh[1] + sh[3]), 4))
            return o

        out["policies"][p] = dict(
            clicks=float(np.mean([s["clicks"] for s in S])), ctr=float(np.mean([s["clicks"] for s in S]) / rounds),
            bookings=float(np.mean([s["bookings"] for s in S])), revenue_usd=float(np.mean([s["revenue"] for s in S])),
            revenue_per_send=float(np.mean([s["revenue"] for s in S]) / rounds),
            best_fixed_bookings=float(np.mean([s["fixed_bookings"] for s in S])), best_fixed_revenue_usd=float(np.mean([s["fixed_revenue"] for s in S])),
            reward_vs_random=float(vs_rand.mean()), reward_vs_best_fixed=m, reward_vs_best_fixed_ci95=[float(lo), float(hi)],
            gap_to_group_oracle=float(gap_orc.mean()),
            final_regret_vs_best_fixed=float(-m), final_regret_vs_group_oracle=float(gap_orc.mean()),
            final_regret_vs_oracle_per_guest=float(np.mean([s["bench"]["oracle_clicks"] - s["clicks"] for s in S])),
            beats_baseline=bool(lo > 0), seed_diffs_vs_best_fixed=[float(x) for x in diff],
            regret_curve_vs_best_fixed=_curve(pr["reg_fixed"]), regret_curve_vs_group_oracle=_curve(pr["reg_grp"]),
            regret_curve_vs_oracle_per_guest=_curve(pr["reg_orc"]),
            cum_clicks_curve=_curve(pr["cum"]), best_fixed_cum_clicks_curve=_curve(pr["fixed_cum"]), random_cum_clicks_curve=_curve(pr["rand_cum"]),
            arm_share_overall=[round(float(x), 4) for x in share_all], arm_share_second_half=[round(float(x), 4) for x in share_tail],
            share_by_segment=by(seg, D.SEGMENTS), share_by_device=by(dev_, D.DEVICES))

    # neural-bandit collapse diagnostics (primary replicate, full round count)
    L = primary["neural_ts"]["L"]
    with torch.no_grad():
        Xe = Xg[torch.tensor(primary["neural_ts"]["idx"][-5000:], device=dev)]
        pm = L.predict_members(Xe)                                     # K x B x 4
        mean_pred = pm.mean(0)
        guest_spread = float(mean_pred.std(0).mean())                  # spread across guests per arm
        member_sd = float(pm.std(0).mean())
        pred_cells = [round(float(v), 4) for v in mean_pred.mean(0)]
    sh = np.array(out["policies"]["neural_ts"]["arm_share_second_half"])
    out["neural_collapse_check"] = dict(
        arm_share_second_half=[float(x) for x in sh], max_arm_share=float(sh.max()), mean_pred_ctr_by_cell=pred_cells,
        pred_std_across_guests=guest_spread, ensemble_member_sd=member_sd,
        collapsed=bool(guest_spread < 1e-4 or sh.max() > 0.995),
        note="Collapse = near-constant predictions across guests or a >99.5% single-arm share; mitigations: logit bias init at base CTR, "
             "bootstrap ensemble weights, MC dropout, warm-start retraining on all seen data, uniform cold-start batch.")
    best_rooms = {p: out["policies"][p]["share_by_segment"] for p in POLICIES}
    out["room_hero_share_by_segment_linucb"] = {k: v["room_hero_share"] for k, v in best_rooms["linucb"].items()}
    out["room_hero_share_by_segment_neural"] = {k: v["room_hero_share"] for k, v in best_rooms["neural_ts"].items()}
    out["room_hero_share_by_device_linucb"] = {k: v["room_hero_share"] for k, v in out["policies"]["linucb"]["share_by_device"].items()}
    out["beats_baseline"] = {p: out["policies"][p]["beats_baseline"] for p in POLICIES}
    out["any_beats_baseline"] = bool(any(out["beats_baseline"].values()))
    out["router"] = fit_router(df, cfg)
    out["caveats"] = [
        "Offline replay on simulated data; rewards are single realised Bernoulli draws from the generator's potential outcomes (not probabilities).",
        "Cells 2 and 3 are derived assumptions; the contextual signal comes only from the simulated heterogeneity.",
        "Best fixed cell is chosen in hindsight on the same guests (an optimistic baseline); beats_baseline needs the whole seed-replicate interval above 0.",
        "oracle_per_guest exploits realised noise and is unreachable; group_oracle is the realistic ceiling.",
        "Bandits optimise clicks; booking and revenue are reported for the same pulls but are very sparse (<1.5% of sends).",
        "select_creative routes with a ridge fitted on the randomised logged data, not the replay-trained neural model.",
    ]
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------ serving helper (numpy only: never touches CUDA)
def fit_router(df: pd.DataFrame, cfg: dict | None = None, save: bool = True) -> dict:
    """Per-cell ridge-logistic click model fitted on the randomised logged sends (unbiased per cell). Saved as JSON under outputs/models/."""
    b = _bcfg(cfg or {})
    X, cols = D.design_matrix(df)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1), np.float32)], 1).astype(np.float64)
    y = df[D.Y_CLICK].to_numpy(np.float64)
    c = df["cell"].to_numpy()
    lam = float(b["router_lambda"]) * 20
    P = np.eye(Z.shape[1]) * lam
    P[-1, -1] = 1e-6
    theta = []
    for k in range(N_ARMS):
        m = c == k
        th = np.zeros(Z.shape[1]); th[-1] = math.log(y[m].mean() / (1 - y[m].mean()))
        for _ in range(12):                                          # ridge-logistic Newton / IRLS
            pr = 1 / (1 + np.exp(-(Z[m] @ th)))
            Hs = (Z[m] * (pr * (1 - pr))[:, None]).T @ Z[m] + P
            th = th - np.linalg.solve(Hs, Z[m].T @ (pr - y[m]) + P @ th)
        theta.append(th)
    model = dict(columns=cols, mu=mu.tolist(), sd=sd.tolist(), theta=[t.tolist() for t in theta], medians={k: float(df[k].median()) for k in D.NUM_PRE},
                 modes={k: str(df[k].mode().iloc[0]) for k in D.CAT_PRE})
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_text(json.dumps(model))
    pred = np.stack([1 / (1 + np.exp(-(Z @ t))) for t in theta], 1)
    return dict(path=str(MODEL_PATH.relative_to(ROOT)), mean_pred_ctr_by_cell=[round(float(v), 4) for v in pred.mean(0)],
                share_room_hero=round(float(np.isin(pred.argmax(1), [2, 3]).mean()), 4),
                share_by_cell=[round(float((pred.argmax(1) == k).mean()), 4) for k in range(N_ARMS)])


_CACHE: dict = {}


def _load_router() -> dict:
    if "m" not in _CACHE:
        if MODEL_PATH.exists():
            _CACHE["m"] = json.loads(MODEL_PATH.read_text())
        else:
            df = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
            fit_router(df)
            _CACHE["m"] = json.loads(MODEL_PATH.read_text())
    return _CACHE["m"]


def select_creative(features: dict) -> dict:
    """Pick the creative cell for one guest. Returns {'cell': int, 'cell_name': str, 'scores': {cell: predicted_ctr}, 'visual': str, 'copy': str}.
    Missing features fall back to training medians / modes. CPU-only, numpy-only."""
    m = _load_router()
    row = {**m["medians"], **m["modes"], **{k: v for k, v in features.items() if v is not None}}
    X, _ = D.design_matrix(pd.DataFrame([row]))
    z = np.concatenate([(X[0] - np.array(m["mu"])) / np.array(m["sd"]), [1.0]])
    sc = [float(1 / (1 + math.exp(-(z @ np.array(t))))) for t in m["theta"]]
    cell = int(np.argmax(sc))
    return dict(cell=cell, cell_name=D.CELL_NAMES[cell], visual="Room_Hero" if cell >= 2 else "Lifestyle",
                copy="Descriptive" if cell % 2 else "Vague", scores={str(k): round(v, 5) for k, v in enumerate(sc)})
