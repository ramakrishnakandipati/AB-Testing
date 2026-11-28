"""GPU contextual bandits choosing the 3-item add-on bundle for a live weather forecast + cart context.

Action space = all 56 three-item slates of the 8-item catalog. Linear policies use an additive feature map
Phi(x, b) = multihot(b) (x) x  (8 x 24 = 192 dims), so the reward model is shared across bundles:
  * GPU LinUCB            - batched ``torch.linalg.solve`` of A^-1 Phi for every (context, bundle)
  * GPU Thompson Sampling - theta ~ N(theta_hat, v^2 A^-1) per context (Cholesky on CUDA)
  * GPU Neural Bandit     - MLP reward model with MC-dropout Thompson exploration + epsilon floor
Reward = calibrated net revenue (attach x spend x (1 - refund) - lambda x refund), replayed on logged contexts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.simulator import CTX_DIM, MULTIHOT, STATIC_BUNDLE_IDX, CheckoutEnv  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("bandits.contextual")
MODEL_PATH = ROOT / "outputs" / "models" / "bandit_policy.pt"
PHI_DIM = D.N_ITEMS * CTX_DIM
R_SCALE = 100.0                                              # reward normalisation


def phi(x: torch.Tensor, mh: torch.Tensor) -> torch.Tensor:
    """[n, d] x [B, 8] -> [n, B, 192]."""
    return (mh[None, :, :, None] * x[:, None, None, :]).reshape(x.shape[0], mh.shape[0], PHI_DIM)


class LinearPolicy:
    """Shared ridge posterior; ``mode`` is 'ucb' or 'ts'."""

    def __init__(self, mode: str, dev, alpha: float = 0.5, v: float = 0.3, lam: float = 5.0):
        self.mode, self.dev, self.alpha, self.v = mode, dev, alpha, v
        self.A = lam * torch.eye(PHI_DIM, device=dev)
        self.b = torch.zeros(PHI_DIM, device=dev)
        self.mh = torch.as_tensor(MULTIHOT, device=dev)

    def theta(self) -> torch.Tensor:
        return torch.linalg.solve(self.A, self.b)

    def select(self, x: torch.Tensor) -> torch.Tensor:
        P = phi(x, self.mh)                                             # [n,B,d]
        th = self.theta()
        mean = P @ th
        if self.mode == "ucb":
            n, B, d = P.shape
            Ainv_P = torch.linalg.solve(self.A, P.reshape(-1, d).T)     # batched solve on CUDA: [d, n*B]
            var = (P.reshape(-1, d).T * Ainv_P).sum(0).reshape(n, B).clamp_min(0)
            return (mean + self.alpha * torch.sqrt(var)).argmax(1)
        L = torch.linalg.cholesky((self.A + self.A.T) / 2)               # A = L L^T  ->  theta + v L^-T z ~ N(theta, v^2 A^-1)
        z = torch.randn(PHI_DIM, x.shape[0], device=self.dev)
        ths = th[None, :] + self.v * torch.linalg.solve_triangular(L.T, z, upper=True).T   # per-context posterior sample
        return torch.einsum("nbd,nd->nb", P, ths).argmax(1)

    def update(self, x: torch.Tensor, a: torch.Tensor, r: torch.Tensor) -> None:
        f = (self.mh[a][:, :, None] * x[:, None, :]).reshape(len(a), PHI_DIM)
        self.A += f.T @ f
        self.b += f.T @ (r / R_SCALE)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        return phi(x, self.mh) @ self.theta() * R_SCALE


class NeuralPolicy:
    """MLP reward model f(x, bundle); MC-dropout draws act as Thompson samples."""

    def __init__(self, dev, eps: float = 0.02, drop: float = 0.15, lr: float = 2e-3):
        self.dev, self.eps = dev, eps
        self.mh = torch.as_tensor(MULTIHOT, device=dev)
        self.net = nn.Sequential(nn.Linear(CTX_DIM + D.N_ITEMS + 5 * D.N_ITEMS, 128), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1)).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buf_x, self.buf_a, self.buf_r = [], [], []

    def _inp(self, x: torch.Tensor, mh: torch.Tensor) -> torch.Tensor:
        """x:[n,d], mh:[n,B,8] -> [n,B,d+8+40] with weather x multihot interactions."""
        n, B, _ = mh.shape
        inter = (x[:, None, :5, None] * mh[:, :, None, :]).reshape(n, B, -1)
        return torch.cat([x[:, None, :].expand(-1, B, -1), mh, inter], 2)

    def scores(self, x: torch.Tensor, sample: bool = False) -> torch.Tensor:
        self.net.train(sample)
        with torch.no_grad():
            return self.net(self._inp(x, self.mh[None].expand(len(x), -1, -1))).squeeze(-1) * R_SCALE

    def select(self, x: torch.Tensor) -> torch.Tensor:
        a = self.scores(x, sample=True).argmax(1)
        rnd = torch.rand(len(x), device=self.dev) < self.eps
        return torch.where(rnd, torch.randint(0, len(MULTIHOT), (len(x),), device=self.dev), a)

    def update(self, x, a, r, steps: int = 30, bs: int = 1024) -> None:
        self.buf_x.append(x); self.buf_a.append(a); self.buf_r.append(r)
        X, A, R = torch.cat(self.buf_x), torch.cat(self.buf_a), torch.cat(self.buf_r) / R_SCALE
        self.net.train()
        for _ in range(steps):
            i = torch.randint(0, len(X), (min(bs, len(X)),), device=self.dev)
            pred = self.net(self._inp(X[i], self.mh[A[i]][:, None, :])).squeeze(-1).squeeze(-1)
            loss = ((pred - R[i]) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()


def run_policy(env: CheckoutEnv, name: str, n_rounds: int, batch: int, seed: int, cfg: dict) -> dict:
    dev = env.dev
    g = torch.Generator(device=dev).manual_seed(seed)
    b = cfg["bandits"]
    pol = {"linucb": lambda: LinearPolicy("ucb", dev, alpha=b["linucb_alpha"]),
           "thompson": lambda: LinearPolicy("ts", dev),
           "neural": lambda: NeuralPolicy(dev, eps=b["epsilon_floor"]), "random": None, "static": None,
           "oracle": None}[name]
    pol = pol() if pol else None
    exp_r, regret, real_r = [], [], []
    for _ in range(n_rounds // batch):
        idx = torch.randint(0, len(env.X), (batch,), device=dev, generator=g)
        x = env.X[idx]
        table = env.expected_all(idx)                                   # [batch, 56]
        best = table.max(1).values
        if name == "random":
            a = torch.randint(0, table.shape[1], (batch,), device=dev, generator=g)
        elif name == "static":
            a = torch.full((batch,), STATIC_BUNDLE_IDX, device=dev)
        elif name == "oracle":
            a = table.argmax(1)
        else:
            a = pol.select(x)
        r = env.sample(idx, a)
        if pol is not None:
            pol.update(x, a, r)
        e = table.gather(1, a[:, None]).squeeze(1)
        exp_r.append(float(e.mean())); regret.append(float((best - e).sum())); real_r.append(float(r.mean()))
    cum = np.cumsum(regret)
    k = max(1, len(exp_r) // 5)
    return {"name": name, "policy": pol, "mean_expected_reward_last20pct": float(np.mean(exp_r[-k:])),
            "mean_expected_reward_all": float(np.mean(exp_r)), "cumulative_regret": cum[::max(1, len(cum) // 100)].tolist(),
            "final_cumulative_regret": float(cum[-1]), "rounds": n_rounds}


def run(df: pd.DataFrame, cfg: dict | None = None, save: bool = True) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bandits.contextual")
    env = CheckoutEnv(df.sample(min(len(df), 40000), random_state=1))
    n_rounds = int(cfg["bandits"]["n_rounds"])
    res, pols = {}, {}
    for i, name in enumerate(["random", "static", "linucb", "thompson", "neural", "oracle"]):
        r = run_policy(env, name, n_rounds, batch=250, seed=100 + i, cfg=cfg)
        pols[name] = r.pop("policy")
        res[name] = r
        log.info("%-9s last-20%% expected reward $%.3f | final regret %.0f", name,
                 r["mean_expected_reward_last20pct"], r["final_cumulative_regret"])
    base = res["static"]["mean_expected_reward_all"]
    for n, r in res.items():
        r["lift_vs_static_pct"] = float(100 * (r["mean_expected_reward_last20pct"] / res["static"]["mean_expected_reward_last20pct"] - 1))
    # weather-level behaviour of the learned LinUCB policy (greedy)
    greedy = pols["linucb"].scores(env.X[:20000]).argmax(1).cpu().numpy()
    wx = env.df.forecast_condition.iloc[:20000].to_numpy()
    top_items = {}
    for c in D.CONDITIONS:
        sel = greedy[wx == c]
        if len(sel):
            freq = MULTIHOT[sel].mean(0)
            top_items[c] = [D.ITEM_NAMES[i] for i in np.argsort(-freq)[:3]]
    res["learned_slate_by_weather"] = top_items
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        lp = pols["linucb"]
        torch.save({"A": lp.A.cpu(), "b": lp.b.cpu(), "neural": pols["neural"].net.state_dict(), "r_scale": R_SCALE},
                   MODEL_PATH)
    return res


if __name__ == "__main__":
    import json
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps({k: (v if k == "learned_slate_by_weather" else {a: b for a, b in v.items() if a != "cumulative_regret"})
                      for k, v in r.items()}, indent=1))
