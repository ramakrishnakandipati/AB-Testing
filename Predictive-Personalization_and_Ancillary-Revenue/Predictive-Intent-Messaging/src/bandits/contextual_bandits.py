"""Contextual bandits for real-time Perk vs Price-Match arbitration (offline simulation, GPU-batched).

Actions (K=4): 0 Holdout / no message | 1 OTA Rate Comparison + Best Price Match | 2 Complimentary Direct Perk |
3 Urgency + Flexible Free Cancellation.

Simulator reward model (ground truth is used ONLY here, never by the learners; learners see design_matrix contexts):
  * booking probability under each action comes from the generator's per-action potential outcomes (p_act0..3), so
    an action that does not match the visitor (a perk for a price-comparer) is genuinely weaker;
  * message actions raise ADR through the room-category upsell and cost money when redeemed (perk / flex cost);
  * Reward = booked * (ADR * nights * margin_rate - redeemed * message_cost)   (net margin $).
    Regret is pseudo-regret on expected margin against the per-visitor oracle action.

Learners (rewards scaled by 100): Thompson Sampling (per-action Bayesian ridge, batched sampling on GPU), LinUCB
(batched torch.linalg.inv on CUDA), epsilon-greedy ridge, and a neural bandit (MLP with K heads, MC-dropout Thompson
+ decaying epsilon).  Feedback is delayed by a mini-batch (default 1000 rounds), mirroring batched logging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bandits.contextual_bandits")
ACTIONS = D.ACTION_NAMES
K = len(ACTIONS)
REDEEM, R_SCALE = 0.90, 100.0


# --------------------------------------------------------------------------------------------------- simulator
def reward_model(df: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    """Per-visitor, per-action booking probability, booking margin and expected margin."""
    prof = cfg["brand_profile"]
    brand = df.brand.to_numpy()
    nights = np.array([prof[b]["nights_mean"] for b in brand])
    mr = np.array([prof[b]["margin_rate"] for b in brand])
    cost = np.array([[0.0, 0.0, prof[b]["perk_cost_usd"], prof[b]["flex_cost_usd"]] for b in brand])      # (n, K)
    P = df[["p_act0", "p_act1", "p_act2", "p_act3"]].to_numpy().astype(np.float64)
    adr0, u = df.adr0.to_numpy(), df.upsell_u.to_numpy()
    adr_a = adr0[:, None] * (1 + u[:, None] * (np.arange(K) > 0))                                       # upsell on messages
    R = np.tile((np.arange(K) > 0) * REDEEM, (len(df), 1))                                             # redemption prob
    M_book = adr_a * (nights * mr)[:, None] - R * cost                                                 # margin if booked
    return {"P": P, "R": R, "M_room": adr_a * (nights * mr)[:, None], "cost": cost, "EV": P * M_book,
            "brand": df.brand.map({b: i for i, b in enumerate(D.BRANDS)}).to_numpy()}


def sample_reward(rm: dict, idx: np.ndarray, act: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    P, R = rm["P"][idx, act], rm["R"][idx, act]
    booked = rng.random(len(idx)) < P
    red = rng.random(len(idx)) < R
    return booked * (rm["M_room"][idx, act] - red * rm["cost"][idx, act])


# --------------------------------------------------------------------------------------------------- learners
class LinearBandit:
    """Per-action Bayesian ridge on GPU.  mode in {'ts','ucb','egreedy'}."""

    def __init__(self, d: int, dev, mode: str, alpha: float = 0.5, sigma: float = 0.3, eps: float = 0.05,
                 lam: float = 5.0, seed: int = 0):
        self.A = torch.eye(d, dtype=torch.float64, device=dev).repeat(K, 1, 1) * lam
        self.b = torch.zeros(K, d, dtype=torch.float64, device=dev)
        self.mode, self.alpha, self.sigma, self.eps = mode, alpha, sigma, eps
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.dev = dev

    def scores(self, X: torch.Tensor) -> torch.Tensor:
        Ainv = torch.linalg.inv(self.A)
        theta = torch.einsum("aij,aj->ai", Ainv, self.b)                    # (5,d)
        mean = X @ theta.T
        if self.mode == "ucb":
            var = torch.einsum("nd,ade,ne->na", X, Ainv, X).clamp_min(0)
            return mean + self.alpha * var.sqrt()
        if self.mode == "ts":
            L = torch.linalg.cholesky(Ainv * self.sigma ** 2 + 1e-9 * torch.eye(X.shape[1], device=self.dev,
                                                                              dtype=torch.float64))
            z = torch.randn(K, X.shape[1], generator=self.g, device=self.dev, dtype=torch.float64)
            th = theta + torch.einsum("aij,aj->ai", L, z)                   # one posterior draw per action per batch
            return X @ th.T
        return mean

    def act(self, X: torch.Tensor) -> torch.Tensor:
        s = self.scores(X)
        a = s.argmax(1)
        if self.mode == "egreedy":
            rnd = torch.rand(len(a), generator=self.g, device=self.dev) < self.eps
            a = torch.where(rnd, torch.randint(0, K, (len(a),), generator=self.g, device=self.dev), a)
        return a

    def update(self, X: torch.Tensor, a: torch.Tensor, r: torch.Tensor) -> None:
        for k in range(K):
            m = a == k
            if m.any():
                self.A[k] += X[m].T @ X[m]
                self.b[k] += X[m].T @ r[m]

    def greedy(self, X: torch.Tensor) -> torch.Tensor:
        Ainv = torch.linalg.inv(self.A)
        return (X @ torch.einsum("aij,aj->ai", Ainv, self.b).T).argmax(1)


class NeuralBandit:
    """Shared-trunk MLP with one head per action, trained on a replay buffer; MC-dropout Thompson + decaying epsilon."""

    def __init__(self, d: int, dev, seed: int = 0, eps0: float = 0.3, eps_min: float = 0.02, decay: float = 0.9):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(32, K)).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        self.buf_x, self.buf_a, self.buf_r = [], [], []
        self.eps, self.eps_min, self.decay, self.dev = eps0, eps_min, decay, dev
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def act(self, X: torch.Tensor) -> torch.Tensor:
        self.net.train()                                                    # dropout on => posterior-ish sample
        with torch.no_grad():
            a = self.net(X.float()).argmax(1)
        rnd = torch.rand(len(a), generator=self.g, device=self.dev) < self.eps
        return torch.where(rnd, torch.randint(0, K, (len(a),), generator=self.g, device=self.dev), a)

    def update(self, X, a, r, steps: int = 30, bs: int = 2048) -> None:
        self.buf_x.append(X), self.buf_a.append(a), self.buf_r.append(r)
        BX, BA, BR = torch.cat(self.buf_x).float(), torch.cat(self.buf_a), torch.cat(self.buf_r).float()
        self.net.train()
        for _ in range(steps):
            i = torch.randint(0, len(BX), (min(bs, len(BX)),), device=self.dev, generator=self.g)
            loss = ((self.net(BX[i]).gather(1, BA[i][:, None]).squeeze(1) - BR[i]) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.eps = max(self.eps_min, self.eps * self.decay)

    def greedy(self, X: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with torch.no_grad():
            return self.net(X.float()).argmax(1)


# --------------------------------------------------------------------------------------------------- simulation
def _downsample(a: np.ndarray, k: int = 200) -> list[float]:
    idx = np.unique(np.linspace(0, len(a) - 1, k).astype(int))
    return a[idx].astype(float).tolist()


def simulate(df: pd.DataFrame, cfg: dict | None = None, n_rounds: int | None = None, batch: int = 1000,
             seed: int = 0) -> dict:
    cfg = cfg or load_config()
    dev = get_device()
    n_rounds = n_rounds or cfg["bandits"]["n_rounds"]
    rm = reward_model(df, cfg)
    Xnp = D.design_matrix(df).astype(np.float64)
    Xnp = (Xnp - Xnp.mean(0)) / np.where(Xnp.std(0) > 0, Xnp.std(0), 1.0)
    Xnp = np.column_stack([Xnp, np.ones(len(df))])
    Xall = torch.tensor(Xnp, device=dev, dtype=torch.float64)
    d = Xall.shape[1]
    rng = np.random.default_rng(seed)
    order = rng.integers(0, len(df), n_rounds)                              # visitor stream (with replacement)
    EV = rm["EV"]
    oracle_ev = EV.max(1)
    shipped = (df.shown1_potential.to_numpy() * df.msg_potential.to_numpy()).astype(int)   # deployed trigger rule
    algos = {"thompson": LinearBandit(d, dev, "ts", sigma=0.3, seed=seed),
             "linucb": LinearBandit(d, dev, "ucb", alpha=cfg["bandits"]["linucb_alpha"], seed=seed),
             "epsilon_greedy": LinearBandit(d, dev, "egreedy", eps=0.05, seed=seed),
             "neural": NeuralBandit(d, dev, seed=seed)}
    cum = {k: np.zeros(n_rounds) for k in algos}
    pol_rng = np.random.default_rng(seed + 1)
    for s0 in range(0, n_rounds, batch):
        idx = order[s0:s0 + batch]
        X = Xall[idx]
        for name, algo in algos.items():
            a = algo.act(X)
            a_np = a.cpu().numpy()
            r = sample_reward(rm, idx, a_np, pol_rng)
            cum[name][s0:s0 + len(idx)] = oracle_ev[idx] - EV[idx, a_np]    # per-round pseudo-regret
            rt = torch.tensor(r / R_SCALE, device=dev, dtype=torch.float64)
            algo.update(X, a, rt)
    out = {"n_rounds": n_rounds, "batch": batch, "actions": ACTIONS, "device": str(dev), "algorithms": {}}
    # baselines (expected value over the same stream)
    base = {"oracle": oracle_ev[order].mean(), "deployed_trigger_rule": EV[order, shipped[order]].mean(),
            "price_match_to_all": EV[order, 1].mean(), "holdout_all": EV[order, 0].mean(),
            "uniform_random": EV[order].mean(1).mean()}
    out["baselines_ev_per_visitor"] = {k: float(v) for k, v in base.items()}
    for name, algo in algos.items():
        pol = algo.greedy(Xall).cpu().numpy()                                # final greedy policy over ALL visitors
        reg = np.cumsum(cum[name])
        mix = {s: {a: float((pol[rm["brand"] == i] == k).mean()) for k, a in enumerate(ACTIONS)}
               for i, s in enumerate(D.BRANDS)}
        out["algorithms"][name] = {"cumulative_regret": _downsample(reg), "final_cumulative_regret": float(reg[-1]),
                                   "mean_regret_last_20pct": float(cum[name][int(0.8 * n_rounds):].mean()),
                                   "policy_value_ev_per_visitor": float(EV[np.arange(len(df)), pol].mean()),
                                   "action_mix_by_brand": mix}
    out["rounds_axis"] = _downsample(np.arange(1, n_rounds + 1))
    out["static_regret_curves"] = {
        "deployed_trigger_rule": _downsample(np.cumsum(oracle_ev[order] - EV[order, shipped[order]])),
        "price_match_to_all": _downsample(np.cumsum(oracle_ev[order] - EV[order, 1]))}
    out["oracle_ev_per_visitor_all"] = float(oracle_ev.mean())
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bandits.contextual_bandits")
    out = simulate(df, cfg)
    b = out["baselines_ev_per_visitor"]
    log.info("EV/visitor: oracle %.2f | deployed rule %.2f | price-match-all %.2f | holdout-all %.2f", b["oracle"],
             b["deployed_trigger_rule"], b["price_match_to_all"], b["holdout_all"])
    for k, v in out["algorithms"].items():
        log.info("%-15s regret=%.0f  last-20%% regret/round=%.3f  final policy EV=%.2f", k,
                 v["final_cumulative_regret"], v["mean_regret_last_20pct"], v["policy_value_ev_per_visitor"])
    return out
