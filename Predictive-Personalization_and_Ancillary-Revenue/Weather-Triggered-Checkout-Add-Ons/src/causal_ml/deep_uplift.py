"""PyTorch (GPU) TARNet and DragonNet predicting the individualised AOV uplift tau(x), cross-fitted."""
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
from src.utils.metrics import PRIMARY, completed_orders  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class _Net(nn.Module):
    """Shared representation -> outcome heads (y0, y1) [+ propensity head for DragonNet]."""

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
            y0, y1, e = net(X[b])
            pred = torch.where(t[b] == 1, y1, y0)
            loss = F.mse_loss(pred, y[b])
            if dragon:
                loss = loss + alpha * F.binary_cross_entropy(e, t[b])
                h = t[b] / e - (1 - t[b]) / (1 - e)               # targeted regularisation (DragonNet)
                loss = loss + beta * ((y[b] - (pred + net.eps * h)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def _cate(net, Xte, dev, y_sd: float):
    net.eval()
    y0, y1, _ = net(torch.as_tensor(Xte, dtype=torch.float32, device=dev))
    return ((y1 - y0) * y_sd).cpu().numpy()                        # back to dollars


def fit_predict(d: pd.DataFrame, cfg: dict | None = None, epochs: int = 25, seed: int = 0) -> dict[str, np.ndarray]:
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.deep_uplift")
    dev = get_device()
    X, _ = build_features(d)
    t, y = d["variant"].to_numpy(), d[PRIMARY].to_numpy().astype(np.float32)
    out = {"tarnet": np.zeros(len(d)), "dragonnet": np.zeros(len(d))}
    for i, (tr, te) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=seed).split(X)):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        ym, ys = float(y[tr].mean()), float(y[tr].std())
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        for name, dragon in (("tarnet", False), ("dragonnet", True)):
            net = _train(Xtr, t[tr], (y[tr] - ym) / ys, dragon, dev, epochs, seed + i)
            out[name][te] = _cate(net, Xte, dev, ys)
        log.info("Deep uplift fold %d done on %s", i + 1, dev)
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    d = completed_orders(df).reset_index(drop=True)
    return {"aov": evaluate_all(d, fit_predict(d, cfg))}


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r["aov"]["metrics"], indent=1), f"{time.time() - t0:.0f}s")
