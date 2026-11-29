"""Stage 6c - deep uplift networks on the GPU: TARNet and DragonNet (with targeted regularisation).

TARNet    : shared representation Phi(x) -> two outcome heads h0, h1 (logits).  tau(x) = sigmoid(h1) - sigmoid(h0).
DragonNet : TARNet + a propensity head e(Phi) and Shi et al.'s targeted regularisation
            L_tar = mean( (y - (p_obs + eps * h(t, e)))^2 ),  h = t/e - (1-t)/(1-e),  eps learned.
Binary outcomes: BCE on the observed arm's logit; the targeted term acts on the probability scale.  CATEs are cross-fitted, with
a 10% validation split inside each training fold for early stopping.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class UpliftNet(torch.nn.Module):
    def __init__(self, d: int, dragon: bool, hidden: int = 128, rep: int = 64) -> None:
        super().__init__()
        nn = torch.nn
        self.dragon = dragon
        self.phi = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, rep), nn.ELU())
        head = lambda: nn.Sequential(nn.Linear(rep, 64), nn.ELU(), nn.Linear(64, 1))                # noqa: E731
        self.h0, self.h1 = head(), head()
        if dragon:
            self.prop = nn.Linear(rep, 1)
            self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        z = self.phi(x)
        e = torch.sigmoid(self.prop(z)).squeeze(1).clamp(0.05, 0.95) if self.dragon else None
        return self.h0(z).squeeze(1), self.h1(z).squeeze(1), e


def loss_fn(net: UpliftNet, x, y, w) -> torch.Tensor:
    l0, l1, e = net(x)
    logit = torch.where(w > 0, l1, l0)
    loss = F.binary_cross_entropy_with_logits(logit, y)
    if net.dragon:
        loss = loss + F.binary_cross_entropy(e, w)
        p = torch.sigmoid(logit)
        h = w / e - (1 - w) / (1 - e)
        loss = loss + ((y - (p + net.eps * h)) ** 2).mean()
    return loss


def fit_predict(Xtr, ytr, wtr, Xte, dragon: bool, epochs: int, seed: int, dev) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    n = len(Xtr)
    perm = np.random.default_rng(seed).permutation(n)
    nv = max(int(0.1 * n), 1)
    va, tr = perm[:nv], perm[nv:]
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)                              # noqa: E731
    X, y, w = t(Xtr), t(ytr), t(wtr)
    net = UpliftNet(X.shape[1], dragon).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, bad, bs = float("inf"), None, 0, 2048
    tr_t = torch.as_tensor(tr, device=dev)
    for _ in range(epochs):
        net.train()
        p = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(p), bs):
            ix = p[i:i + bs]
            loss = loss_fn(net, X[ix], y[ix], w[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net, X[va], y[va], w[va]))
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        l0, l1, _ = net(t(Xte))
        p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
    return (p1 - p0).cpu().numpy(), p0.cpu().numpy()


def cross_fit(X, y, w, dragon: bool, folds: int, epochs: int, seed: int, dev) -> tuple[np.ndarray, np.ndarray]:
    tau, p0 = np.zeros(len(X)), np.zeros(len(X))
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        tau[te], p0[te] = fit_predict(X[tr], y[tr], w[tr], X[te], dragon, epochs, seed + k, dev)
    return tau, p0


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    store = store or {t: ML.prepare(df, t) for t in D.TIERS if (df.property_cohort == t).any()}
    dev, seed = get_device(), cfg["experiment"]["seed"]
    folds, epochs = cfg["causal_ml"]["deep_folds"], cfg["causal_ml"]["deep_epochs"]
    res: dict = {"tiers": {}}
    for tier, s in store.items():
        blk = {}
        for name, dragon in (("tarnet", False), ("dragonnet", True)):
            t0 = time.time()
            s["tau"][name], s["mu0"][name] = cross_fit(s["X"], s["y"], s["w"], dragon, folds, epochs, seed, dev)
            blk[name] = {**ML.evaluate(s["tau"][name], s["y"], s["w"], s["true_cate"]), "time_s": time.time() - t0}
            log.info("%s %s %.1fs", tier, name, time.time() - t0)
        res["tiers"][tier] = blk
    return res
