"""PyTorch (CUDA) TARNet and DragonNet predicting the individual booking-probability uplift tau(x), cross-fitted.

Outcome heads output logits (BCE loss); tau = sigmoid(h1) - sigmoid(h0).  DragonNet adds a propensity head and the
targeted-regularisation epsilon term.  Early stopping on a per-fold holdout; predictions are out-of-fold.
Only context features (src.domain.design_matrix) are used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml.dml_and_forests import OUTCOME, evaluate_cate  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class _Net(nn.Module):
    """Shared representation -> outcome heads (logit0, logit1) [+ propensity head and epsilon for DragonNet]."""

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


def _loss(net, X, t, y, alpha: float = 1.0, beta: float = 1.0):
    l0, l1, e = net(X)
    logit = torch.where(t == 1, l1, l0)
    loss = F.binary_cross_entropy_with_logits(logit, y)
    if net.dragon:
        loss = loss + alpha * F.binary_cross_entropy(e, t)
        p = torch.sigmoid(logit)
        h = t / e - (1 - t) / (1 - e)                               # clever covariate (targeted regularisation)
        loss = loss + beta * ((y - (p + net.eps * h)) ** 2).mean()
    return loss


def _train(Xtr, ttr, ytr, Xva, tva, yva, dragon: bool, dev, max_epochs: int, seed: int, patience: int = 6):
    torch.manual_seed(seed)
    net = _Net(Xtr.shape[1], dragon=dragon).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)   # noqa: E731
    X, t, y, Xv, tv, yv = map(as_t, (Xtr, ttr, ytr, Xva, tva, yva))
    n, bs = len(X), 2048
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = _loss(net, X[b], t[b], y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(_loss(net, Xv, tv, yv))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net.eval()


@torch.no_grad()
def _cate(net, Xte, dev) -> np.ndarray:
    l0, l1, _ = net(torch.as_tensor(Xte, dtype=torch.float32, device=dev))
    return (torch.sigmoid(l1) - torch.sigmoid(l0)).cpu().numpy()


def fit_cate(d: pd.DataFrame, cfg: dict | None = None, max_epochs: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    """Out-of-fold booking-probability CATE from TARNet and DragonNet."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.deep_uplift")
    dev = get_device()
    X = D.design_matrix(d)
    t, y = d["variant"].to_numpy(), d[OUTCOME].to_numpy().astype(np.float32)
    out = {"tarnet": np.zeros(len(d)), "dragonnet": np.zeros(len(d))}
    for i, (tr, te) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=seed).split(X)):
        tr_a, va = train_test_split(tr, test_size=0.15, random_state=seed + i, stratify=t[tr] * 2 + y[tr].astype(int))
        mu, sd = X[tr_a].mean(0), X[tr_a].std(0) + 1e-6
        Z = lambda idx: (X[idx] - mu) / sd                              # noqa: E731
        for name, dragon in (("tarnet", False), ("dragonnet", True)):
            net = _train(Z(tr_a), t[tr_a], y[tr_a], Z(va), t[va], y[va], dragon, dev, max_epochs, seed + i)
            out[name][te] = _cate(net, Z(te), dev)
        log.info("Deep uplift fold %d done on %s", i + 1, dev)
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.deep_uplift")
    d = df.reset_index(drop=True)
    metrics = evaluate_cate(d, fit_cate(d, cfg))
    for name in ("tarnet", "dragonnet"):
        m = metrics[name]
        log.info("%s: corr(true)=%.3f PEHE=%.4f AUUC=%.3f", name, m.get("corr_true_cate", float("nan")),
                 m.get("pehe", float("nan")), m["auuc_norm"])
    return {"metrics": metrics}


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r, indent=1), f"{time.time() - t0:.0f}s")
