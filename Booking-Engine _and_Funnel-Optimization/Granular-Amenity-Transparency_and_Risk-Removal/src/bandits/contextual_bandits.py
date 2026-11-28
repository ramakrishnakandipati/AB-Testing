"""GPU contextual bandits routing each user to one of 4 arms = hero {city, beach} x copy {luxury, risk-removal}.

Policies: Beta-Bernoulli Thompson Sampling, batched LinUCB (torch.linalg.solve), and a Neural Contextual
Bandit that explores with Monte-Carlo Dropout. Evaluated by simulation against the generator's ground-truth
booking probabilities (pseudo-regret vs. the per-user oracle arm).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.utils.gpu_backend import get_device, log_acceleration

ARMS = ["City hero + Luxury copy", "City hero + Risk-removal copy", "Beach hero + Luxury copy",
        "Beach hero + Risk-removal copy"]
ARM_COLS = ["p_arm_h0r0", "p_arm_h0r1", "p_arm_h1r0", "p_arm_h1r1"]
SEGMENTS = ["Leisure Family", "Business Traveler", "Solo Backpacker", "Last-Minute Mobile Booker", "Luxury Seeker"]
DEVICES = ["iOS App", "Android App", "Mobile Web", "Desktop"]
DESTS = ["Beach/Resort", "Urban/Cityscape", "Mountain/Nature"]


def context_matrix(df: pd.DataFrame) -> np.ndarray:
    """Standardised context features: one-hots, booking window, CUPED-style history, bias."""
    cols = [(df["user_segment"].astype(str).values[:, None] == np.array(SEGMENTS)).astype(np.float32),
            (df["device_type"].astype(str).values[:, None] == np.array(DEVICES)).astype(np.float32),
            (df["destination_type"].astype(str).values[:, None] == np.array(DESTS)).astype(np.float32)]
    num = np.column_stack([df["booking_window_days"] / 180.0, np.log(df["historical_ctr"]), np.log(df["historical_cvr"]),
                           np.log1p(df["pre_experiment_searches"])]).astype(np.float32)
    num = (num - np.array([0.2, -2.2, -4.0, 1.5], dtype=np.float32)) / np.array([0.2, 0.8, 0.8, 0.6], dtype=np.float32)
    return np.hstack(cols + [num, np.ones((len(df), 1), np.float32)])


class RandomPolicy:
    name = "Uniform random"

    def __init__(self, k: int, d: int, dev):
        self.k, self.dev = k, dev

    def select(self, x):
        return torch.randint(0, self.k, (len(x),), device=self.dev)

    def update(self, x, a, r):
        pass


class ThompsonBeta:
    """Context-free Beta-Bernoulli Thompson Sampling (baseline)."""
    name = "Thompson (Beta-Bernoulli)"

    def __init__(self, k: int, d: int, dev):
        self.a = torch.ones(k, device=dev)
        self.b = torch.ones(k, device=dev)
        self.dev = dev

    def select(self, x):
        theta = torch.distributions.Beta(self.a, self.b).sample((len(x),))
        return theta.argmax(1)

    def update(self, x, a, r):
        k = len(self.a)
        oh = torch.nn.functional.one_hot(a, k).float()
        self.a += (oh * r[:, None]).sum(0)
        self.b += (oh * (1 - r[:, None])).sum(0)


class LinUCB:
    """Disjoint LinUCB; the K ridge systems are solved together on GPU with torch.linalg.solve."""
    name = "LinUCB"

    def __init__(self, k: int, d: int, dev, alpha: float = 0.05, lam: float = 1.0):
        self.alpha, self.k, self.d, self.dev = alpha, k, d, dev
        self.A = lam * torch.eye(d, device=dev).repeat(k, 1, 1)
        self.b = torch.zeros(k, d, device=dev)
        self.eye = torch.eye(d, device=dev).repeat(k, 1, 1)

    def scores(self, x):
        A_inv = torch.linalg.solve(self.A, self.eye)                       # (K,d,d)
        theta = torch.linalg.solve(self.A, self.b.unsqueeze(-1)).squeeze(-1)  # (K,d)
        mean = x @ theta.T                                                  # (B,K)
        var = torch.einsum("bd,kde,be->bk", x, A_inv, x).clamp_min(0)
        return mean, self.alpha * var.sqrt()

    def select(self, x):
        m, bonus = self.scores(x)
        return (m + bonus).argmax(1)

    def update(self, x, a, r):
        for k in range(self.k):
            m = a == k
            if m.any():
                xk = x[m]
                self.A[k] += xk.T @ xk
                self.b[k] += xk.T @ r[m]


class _MLP(nn.Module):
    def __init__(self, d, k, hidden=64, p=0.15):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, k))

    def forward(self, x):
        return self.net(x)


class NeuralBandit:
    """MLP reward model; exploration by Monte-Carlo Dropout (one stochastic pass per decision = approximate TS)."""
    name = "Neural bandit (MC-Dropout)"

    def __init__(self, k: int, d: int, dev, lr: float = 3e-3, buffer: int = 60000, epochs: int = 2):
        self.k, self.dev, self.epochs, self.cap = k, dev, epochs, buffer
        self.model = _MLP(d, k).to(dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.X = torch.empty(0, d, device=dev)
        self.A = torch.empty(0, dtype=torch.long, device=dev)
        self.R = torch.empty(0, device=dev)

    @torch.no_grad()
    def select(self, x):
        self.model.train()  # keep dropout active -> posterior-like sampling
        return self.model(x).argmax(1)

    @torch.no_grad()
    def predict(self, x, n_mc: int = 30):
        self.model.train()
        return torch.stack([torch.sigmoid(self.model(x)) for _ in range(n_mc)])  # (mc,B,K)

    def update(self, x, a, r):
        self.X = torch.cat([self.X, x])[-self.cap:]
        self.A = torch.cat([self.A, a])[-self.cap:]
        self.R = torch.cat([self.R, r])[-self.cap:]
        n = len(self.X)
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, 4096):
                idx = perm[i:i + 4096]
                logit = self.model(self.X[idx]).gather(1, self.A[idx, None]).squeeze(1)
                loss = nn.functional.binary_cross_entropy_with_logits(logit, self.R[idx])
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()


POLICIES = [RandomPolicy, ThompsonBeta, LinUCB, NeuralBandit]


def run_simulation(df: pd.DataFrame, n_rounds: int = 60000, batch: int = 1000, seed: int = 0,
                   policies=None) -> dict:
    """Sequential batched simulation; reward ~ Bernoulli(true booking prob of the chosen arm)."""
    log_acceleration("contextual_bandits")
    dev = get_device()
    torch.manual_seed(seed)
    d0 = df.sample(n=n_rounds, replace=n_rounds > len(df), random_state=seed).reset_index(drop=True)
    X = torch.as_tensor(context_matrix(d0), device=dev)
    P = torch.as_tensor(d0[ARM_COLS].values, dtype=torch.float32, device=dev)
    best = P.max(1).values
    out, fitted = {"rounds": list(range(batch, n_rounds + 1, batch)), "policies": {}}, {}
    for cls in (policies or POLICIES):
        pol = cls(P.shape[1], X.shape[1], dev)
        reg, picks = [], []
        for s in range(0, n_rounds, batch):
            x, p = X[s:s + batch], P[s:s + batch]
            a = pol.select(x)
            chosen = p.gather(1, a[:, None]).squeeze(1)
            r = torch.bernoulli(chosen)
            pol.update(x, a, r)
            reg.append(float((best[s:s + batch] - chosen).sum()))
            picks.append(a)
        picks = torch.cat(picks).cpu().numpy()
        out["policies"][pol.name] = {"cumulative_regret": np.cumsum(reg).tolist(),
                                     "final_regret": float(np.sum(reg)),
                                     "arm_share_last_20pct": np.bincount(picks[-n_rounds // 5:], minlength=4).tolist(),
                                     "expected_conversion": float(P.gather(1, torch.as_tensor(picks, device=dev)[:, None]).mean())}
        fitted[pol.name] = pol
    out["oracle_conversion"] = float(best.mean())
    out["uniform_conversion"] = float(P.mean())
    out["arms"] = ARMS
    out["_fitted"] = fitted
    return out


def allocate(policy: LinUCB | NeuralBandit, df: pd.DataFrame) -> dict:
    """Arm recommendation + per-arm scores for contexts in df (used by the API)."""
    dev = get_device()
    x = torch.as_tensor(context_matrix(df), device=dev)
    if isinstance(policy, LinUCB):
        m, b = policy.scores(x)
        score = (m + b).cpu().numpy()
    else:
        score = policy.predict(x).mean(0).cpu().numpy()
    return {"recommended_arm": [ARMS[i] for i in score.argmax(1)], "scores": score.tolist()}
