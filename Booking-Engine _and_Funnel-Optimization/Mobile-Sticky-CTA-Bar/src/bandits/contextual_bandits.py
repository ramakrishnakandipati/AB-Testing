"""GPU contextual bandits (Thompson, LinUCB, neural ensemble) for sticky-bar trigger policy.

Arms: 0 = static CTA, 1 = immediate sticky bar, 2 = smart scroll-triggered sticky bar.
Replay uses the generator's counterfactual outcomes: reward = reg_arm{a} - 0.5*misclick_p_arm{a}.
Only pre-session context is used as features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.utils.gpu_backend import ROOT, get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bandits.contextual")
SEGMENTS = ["Individual Vacation Rental Host", "Multi-Property Manager", "Boutique Hotelier",
            "B&B / Guesthouse Owner", "First-Time Host"]
SOURCES = ["Paid Search Partner Ads", "Organic SEO", "Retargeting", "Email Referral"]
VIEWPORTS = [667, 844, 932]
N_ARMS = 3
MISCLICK_PEN = 0.5
MODEL_PATH = ROOT / "outputs" / "models" / "bandit_policy.pt"


def featurize(df: pd.DataFrame, stats: dict | None = None) -> tuple[np.ndarray, dict]:
    if stats is None:
        stats = {k: (float(df[k].mean()), float(df[k].std() + 1e-9))
                 for k in ["page_length_px", "pre_exp_engagement_score", "historical_partner_leads"]}
    cols = [(df.partner_segment == s).astype(float).values for s in SEGMENTS]
    cols.append((df.mobile_os == "Android").astype(float).values)
    cols += [(df.viewport_height_px == v).astype(float).values for v in VIEWPORTS]
    cols += [(df.traffic_source == s).astype(float).values for s in SOURCES[1:]]
    cols.append(df.intent_score.values.astype(float))
    for k, (m, s) in stats.items():
        cols.append((df[k].values - m) / s)
    X = np.column_stack(cols).astype(np.float32)
    return X, stats


def _rewards(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    real = np.column_stack([df[f"reg_arm{a}"].values - MISCLICK_PEN * df[f"misclick_p_arm{a}"].values
                            for a in range(N_ARMS)]).astype(np.float32)
    mu = np.column_stack([df[f"p_reg_arm{a}"].values - MISCLICK_PEN * df[f"misclick_p_arm{a}"].values
                          for a in range(N_ARMS)]).astype(np.float32)
    return real, mu


class LinearArms:
    """Per-arm ridge statistics A=(X'X+lam I), b=X'y; batched solves on GPU."""

    def __init__(self, d: int, dev, lam: float = 1.0):
        self.A = lam * torch.eye(d, device=dev).repeat(N_ARMS, 1, 1)
        self.b = torch.zeros(N_ARMS, d, device=dev)
        self.dev = dev

    def theta(self) -> torch.Tensor:
        return torch.linalg.solve(self.A, self.b.unsqueeze(-1)).squeeze(-1)

    def update(self, x: torch.Tensor, arm: torch.Tensor, r: torch.Tensor) -> None:
        for a in range(N_ARMS):
            m = arm == a
            if m.any():
                xa = x[m]
                self.A[a] += xa.T @ xa
                self.b[a] += xa.T @ r[m]


def _linucb_scores(ar: LinearArms, x: torch.Tensor, alpha: float) -> torch.Tensor:
    th = ar.theta()
    mean = x @ th.T
    Ainv = torch.linalg.inv(ar.A)
    var = torch.einsum("nd,ade,ne->na", x, Ainv, x)
    return mean + alpha * var.clamp(min=0).sqrt()


def _thompson_scores(ar: LinearArms, x: torch.Tensor, sigma: float = 0.2) -> torch.Tensor:
    th = ar.theta()
    Ainv = torch.linalg.inv(ar.A)
    L = torch.linalg.cholesky((Ainv + Ainv.transpose(1, 2)) / 2 + 1e-8 * torch.eye(Ainv.shape[-1], device=x.device))
    z = torch.randn(N_ARMS, x.shape[1], device=x.device)
    samp = th + sigma * torch.einsum("ade,ae->ad", L, z)  # one posterior sample per batch per arm
    return x @ samp.T


class NeuralEnsemble:
    def __init__(self, d: int, dev, k: int = 5, hidden: int = 32, p_drop: float = 0.1):
        self.dev, self.k = dev, k
        self.nets = [nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p_drop),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_ARMS)).to(dev)
                     for _ in range(k)]
        self.opts = [torch.optim.Adam(n.parameters(), lr=3e-3, weight_decay=1e-4) for n in self.nets]
        self.X = torch.empty(0, d, device=dev); self.A = torch.empty(0, dtype=torch.long, device=dev)
        self.R = torch.empty(0, device=dev)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        j = int(torch.randint(self.k, (1,)))
        self.nets[j].eval()
        with torch.no_grad():
            return self.nets[j](x)

    def mean_scores(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.stack([n.eval()(x) for n in self.nets]).mean(0)

    def update(self, x, arm, r, steps: int = 20) -> None:
        self.X, self.A, self.R = torch.cat([self.X, x]), torch.cat([self.A, arm]), torch.cat([self.R, r])
        n = len(self.R)
        for net, opt in zip(self.nets, self.opts):
            net.train()
            for _ in range(steps):
                bi = torch.randint(n, (min(n, 512),), device=self.dev)  # bootstrap minibatch
                pred = net(self.X[bi]).gather(1, self.A[bi, None]).squeeze(1)
                loss = ((pred - self.R[bi]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()


def simulate(df: pd.DataFrame, cfg: dict, batch: int = 250, seed: int = 0) -> dict:
    dev = get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_rounds = min(int(cfg["bandits"]["n_rounds"]), len(df))
    d_ = df.iloc[rng.permutation(len(df))[:n_rounds]].reset_index(drop=True)
    X, _ = featurize(d_)
    real, mu = _rewards(d_)
    Xt = torch.tensor(X, device=dev); Rt = torch.tensor(real, device=dev); Mu = torch.tensor(mu, device=dev)
    compact = torch.tensor(d_.is_compact_viewport.values == 1, device=dev)
    oracle = Mu.max(1).values
    d = X.shape[1]
    alpha, eps = cfg["bandits"]["linucb_alpha"], cfg["bandits"]["epsilon_floor"]
    algos = {"thompson": LinearArms(d, dev), "linucb": LinearArms(d, dev), "neural": NeuralEnsemble(d, dev)}
    chosen = {k: torch.zeros(n_rounds, dtype=torch.long, device=dev) for k in list(algos) + ["uniform", "always_sticky"]}
    chosen["uniform"] = torch.randint(N_ARMS, (n_rounds,), device=dev)
    chosen["always_sticky"] = torch.ones(n_rounds, dtype=torch.long, device=dev)
    for s in range(0, n_rounds, batch):
        sl = slice(s, min(s + batch, n_rounds))
        x = Xt[sl]
        for name, algo in algos.items():
            if name == "thompson":
                sc = _thompson_scores(algo, x)
            elif name == "linucb":
                sc = _linucb_scores(algo, x, alpha)
            else:
                sc = algo.scores(x) if s > 0 else torch.rand(len(x), N_ARMS, device=dev)
            arm = sc.argmax(1)
            explore = torch.rand(len(x), device=dev) < eps
            arm = torch.where(explore, torch.randint(N_ARMS, arm.shape, device=dev), arm)
            chosen[name][sl] = arm
            r = Rt[sl].gather(1, arm[:, None]).squeeze(1)
            algo.update(x, arm, r)
    out: dict[str, Any] = {"policies": {}, "plot_data": {"cumulative_regret": {}}}
    step = max(n_rounds // 200, 1)
    for name, arm in chosen.items():
        inst_regret = oracle - Mu.gather(1, arm[:, None]).squeeze(1)
        cum = inst_regret.cumsum(0)
        reward = Rt.gather(1, arm[:, None]).squeeze(1)
        shares = {}
        for lab, m in (("compact", compact), ("non_compact", ~compact)):
            a = arm[m]
            shares[lab] = [float((a == k).float().mean()) for k in range(N_ARMS)]
        half = n_rounds // 2
        out["policies"][name] = {
            "total_regret": float(cum[-1]), "mean_reward": float(reward.mean()),
            "mean_expected_reward": float(Mu.gather(1, arm[:, None]).squeeze(1).mean()),
            "arm_share_compact": shares["compact"], "arm_share_non_compact": shares["non_compact"],
            "last_half_mean_regret_per_round": float(inst_regret[half:].mean())}
        out["plot_data"]["cumulative_regret"][name] = cum[::step].cpu().tolist()
    out["oracle_mean_expected_reward"] = float(oracle.mean())
    out["policies"]["oracle_arm_share_compact"] = [float((Mu[compact].argmax(1) == k).float().mean()) for k in range(N_ARMS)]
    out["policies"]["oracle_arm_share_non_compact"] = [float((Mu[~compact].argmax(1) == k).float().mean()) for k in range(N_ARMS)]
    out["n_rounds"] = n_rounds
    out["plot_data"]["rounds"] = list(range(0, n_rounds, step))
    return out


def fit_policy(df: pd.DataFrame, cfg: dict | None = None, save: bool = True) -> dict:
    """Fit LinUCB (offline, full replay of logged randomized data) + neural scorer."""
    cfg = cfg or load_config()
    dev = get_device()
    X, stats = featurize(df)
    real, _ = _rewards(df)
    Xt = torch.tensor(X, device=dev)
    ar = LinearArms(X.shape[1], dev)
    # observed arm: logged randomisation between arms 0/1 only; arm 2 learned from counterfactual replay
    # (uniform exploration over 3 arms across the full log)
    g = torch.Generator(device=dev).manual_seed(1)
    arm = torch.randint(N_ARMS, (len(df),), device=dev, generator=g)
    r = torch.tensor(real, device=dev).gather(1, arm[:, None]).squeeze(1)
    ar.update(Xt, arm, r)
    ne = NeuralEnsemble(X.shape[1], dev)
    ne.update(Xt, arm, r, steps=150)
    state = {"A": ar.A.cpu(), "b": ar.b.cpu(), "stats": stats, "alpha": cfg["bandits"]["linucb_alpha"],
             "neural": [n.state_dict() for n in ne.nets], "d": X.shape[1]}
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, MODEL_PATH)
    return state


def load_policy() -> dict:
    return torch.load(MODEL_PATH, map_location="cpu", weights_only=False)


def choose_arm(state: dict, context: dict) -> dict:
    df = pd.DataFrame([context])
    X, _ = featurize(df, state["stats"])
    x = torch.tensor(X)
    A, b = state["A"].float(), state["b"].float()
    th = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
    Ainv = torch.linalg.inv(A)
    mean = (x @ th.T)[0]
    bonus = torch.einsum("nd,ade,ne->na", x, Ainv, x)[0].clamp(min=0).sqrt()
    # exploit with mean estimate; report UCB scores for transparency
    arm = int(mean.argmax())
    return {"arm": arm, "scores": [float(v) for v in mean], "ucb_scores": [float(v) for v in (mean + state["alpha"] * bonus)]}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bandits.contextual")
    out = simulate(df, cfg)
    state = fit_policy(df, cfg)
    comp = df[df.is_compact_viewport == 1].head(500)
    X, _ = featurize(df, state["stats"])
    th = torch.linalg.solve(state["A"].float(), state["b"].float().unsqueeze(-1)).squeeze(-1)
    best = (torch.tensor(X) @ th.T).argmax(1).numpy()
    m = df.is_compact_viewport.values == 1
    out["fitted_linucb_arm_share_compact"] = [float((best[m] == k).mean()) for k in range(N_ARMS)]
    out["fitted_linucb_arm_share_non_compact"] = [float((best[~m] == k).mean()) for k in range(N_ARMS)]
    out["policy_path"] = str(MODEL_PATH)
    for k, v in out["policies"].items():
        if isinstance(v, dict):
            log.info("%-14s regret %.1f reward %.4f compact-share %s", k, v["total_regret"], v["mean_reward"],
                     np.round(v["arm_share_compact"], 2))
    return out
