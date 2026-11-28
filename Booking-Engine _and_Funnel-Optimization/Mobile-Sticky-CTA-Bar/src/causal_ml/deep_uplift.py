"""PyTorch (GPU) TARNet and DragonNet for individualised CATE, cross-fitted."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_ml.meta_learners import build_features, evaluate_all  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class _Net(nn.Module):
    """Shared representation -> outcome heads (y0,y1) [+ propensity head for DragonNet]."""

    def __init__(self, d_in: int, hidden: int = 96, dragon: bool = False):
        super().__init__()
        self.dragon = dragon
        self.trunk = nn.Sequential(nn.Linear(d_in, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.h0 = nn.Sequential(nn.Linear(hidden, 48), nn.ELU(), nn.Linear(48, 1))
        self.h1 = nn.Sequential(nn.Linear(hidden, 48), nn.ELU(), nn.Linear(48, 1))
        if dragon:
            self.prop = nn.Linear(hidden, 1)
            self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = self.trunk(x)
        e = torch.sigmoid(self.prop(z)).squeeze(-1).clamp(0.05, 0.95) if self.dragon else None
        return self.h0(z).squeeze(-1), self.h1(z).squeeze(-1), e


def _train(Xtr, ttr, ytr, dragon: bool, dev, epochs: int, seed: int, alpha: float = 1.0, beta: float = 1.0):
    torch.manual_seed(seed)
    net = _Net(Xtr.shape[1], dragon=dragon).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    X, t, y = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (Xtr, ttr, ytr))
    n, bs = len(X), 2048
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            l0, l1, e = net(X[b])
            logit = torch.where(t[b] == 1, l1, l0)
            loss = F.binary_cross_entropy_with_logits(logit, y[b])
            if dragon:
                loss = loss + alpha * F.binary_cross_entropy(e, t[b])
                # targeted regularisation: perturb the factual prediction with a learned epsilon
                q = torch.sigmoid(logit)
                h = t[b] / e - (1 - t[b]) / (1 - e)
                q_tilde = q + net.eps * h
                loss = loss + beta * ((y[b] - q_tilde) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def _cate(net, Xte, dev):
    net.eval()
    l0, l1, _ = net(torch.as_tensor(Xte, dtype=torch.float32, device=dev))
    return (torch.sigmoid(l1) - torch.sigmoid(l0)).cpu().numpy()


def fit_predict(df: pd.DataFrame, cfg: dict | None = None, outcome: str = "registration_started",
                epochs: int = 25, seed: int = 0) -> dict[str, np.ndarray]:
    """Out-of-fold CATE (prob. scale) for TARNet and DragonNet."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.deep_uplift")
    dev = get_device()
    X, _ = build_features(df)
    t, y = df["variant"].to_numpy(), df[outcome].to_numpy()
    out = {"tarnet": np.zeros(len(df)), "dragonnet": np.zeros(len(df))}
    for i, (tr, te) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=seed).split(X)):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        for name, dragon in (("tarnet", False), ("dragonnet", True)):
            net = _train(Xtr, t[tr], y[tr], dragon, dev, epochs, seed + i)
            out[name][te] = _cate(net, Xte, dev)
        log.info("Deep uplift fold %d done on %s", i + 1, dev)
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return {"registration_started": evaluate_all(df, fit_predict(df, cfg), "registration_started")}


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r["registration_started"]["metrics"], indent=1), f"{time.time() - t0:.0f}s")
