"""Stage 6c - PyTorch (GPU) TARNet and DragonNet for the Room-Hero vs Lifestyle effect on click and revenue per email.

SIMULATED data.  Shared representation phi(x) -> two outcome heads (Lifestyle / Room Hero); DragonNet adds a propensity head and the
targeted-regularisation term (epsilon * clever covariate).  Features = design matrix + copy_descriptive (standardised); the reported CATE is
marginalised over copy.  Click uses a Bernoulli (BCE) outcome loss, revenue (scaled by its SD) MSE.  3-fold cross-fitted CATEs; early
stopping on factual loss of 10% of each training fold (best-checkpoint restore).
Honest caveats: the propensity is the known constant 0.5, so DragonNet's extras are unlikely to help; a 3% event rate leaves little signal for
a neural net, and the nets are compared with the simple ridge S-learner of `meta_learners` -- `beats_ridge` reports whether they do better.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class UpliftNet(torch.nn.Module):
    def __init__(self, d: int, dragon: bool, hidden: int = 64, rep: int = 32) -> None:
        super().__init__()
        nn = torch.nn
        self.dragon = dragon
        self.phi = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Dropout(0.2), nn.Linear(hidden, rep), nn.ELU())
        head = lambda: nn.Sequential(nn.Linear(rep, 32), nn.ELU(), nn.Linear(32, 1))             # noqa: E731
        self.h0, self.h1 = head(), head()
        if dragon:
            self.prop = nn.Linear(rep, 1)
            self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = self.phi(x)
        e = torch.sigmoid(self.prop(z)).squeeze(1).clamp(0.05, 0.95) if self.dragon else None
        return self.h0(z).squeeze(1), self.h1(z).squeeze(1), e


def _loss(net: UpliftNet, x, y, w, binary: bool):
    o0, o1, e = net(x)
    o = torch.where(w > 0, o1, o0)
    mu = torch.sigmoid(o) if binary else o
    loss = F.binary_cross_entropy_with_logits(o, y) if binary else F.mse_loss(o, y)
    if net.dragon:
        loss = loss + 0.1 * F.binary_cross_entropy(e, w)
        h = w / e - (1 - w) / (1 - e)
        loss = loss + 0.5 * ((y - (mu + net.eps * h)) ** 2).mean()
    return loss


class FittedNet:
    """A trained network; `cate(X)` returns the CATE in outcome units (CPU numpy).  Picklable-free helper for the orchestrator."""

    def __init__(self, net: UpliftNet, binary: bool, dev, mu: np.ndarray, sd: np.ndarray, scale: float) -> None:
        self.net, self.binary, self.dev, self.mu, self.sd, self.scale = net, binary, dev, mu, sd, scale

    def cate(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            o0, o1, _ = self.net(torch.as_tensor((X - self.mu) / self.sd, device=self.dev, dtype=torch.float32))
            d = (torch.sigmoid(o1) - torch.sigmoid(o0)) if self.binary else (o1 - o0)
        return d.cpu().numpy().astype(np.float64) * self.scale


def fit_net(X, y, w, dragon: bool, binary: bool, scale: float, epochs: int, seed: int, dev) -> tuple[FittedNet, int]:
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    va, tr = perm[: n // 10], perm[n // 10:]
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)                           # noqa: E731
    Xt, yt, wt = t((X - mu) / sd), t(y / scale), t(w)
    net = UpliftNet(X.shape[1], dragon).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    tr_t, va_t = torch.as_tensor(tr, device=dev), torch.as_tensor(va, device=dev)
    best, state, bad, ran = float("inf"), None, 0, 0
    for _ in range(epochs):
        net.train()
        p = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(p), 2048):
            ix = p[i:i + 2048]
            loss = _loss(net, Xt[ix], yt[ix], wt[ix], binary)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        ran += 1
        net.eval()
        with torch.no_grad():
            v = float(_loss(net, Xt[va_t], yt[va_t], wt[va_t], binary))
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state)
    return FittedNet(net, binary, dev, mu, sd, scale), ran


def cross_fit(s: dict, outcome: str, dragon: bool, epochs: int, dev) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[int]]:
    binary = outcome == "click"
    scale = 1.0 if binary else s["y_scale"][outcome]
    y = s["y"][outcome].astype(np.float32)
    out, ran = [np.zeros(len(y)) for _ in range(3)], []
    for k, (tr, te) in enumerate(StratifiedKFold(s["folds"], shuffle=True, random_state=s["seed"]).split(s["X"], s["cell"])):
        fn, r = fit_net(s["X"][tr], y[tr], s["w"][tr], dragon, binary, scale, epochs, s["seed"] + k, dev)
        ran.append(r)
        t0, t1 = fn.cate(ML._with_copy(s["X"][te], 0.0)), fn.cate(ML._with_copy(s["X"][te], 1.0))
        out[0][te], out[1][te], out[2][te] = 0.5 * (t0 + t1), t0, t1
    return tuple(out), ran


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None, epochs: int = 40) -> dict:
    s = store or ML.get_store(df, cfg["seed"])
    dev = get_device()
    res: dict = {"models": {}, "device": str(dev)}
    t_all = time.time()
    for o in ML.OUTCOMES:
        for name, dragon in (("tarnet", False), ("dragonnet", True)):
            t0 = time.time()
            (tau, t0c, t1c), ran = cross_fit(s, o, dragon, epochs, dev)
            s["tau"].setdefault(o, {})[name] = tau
            s["tau_c"].setdefault(o, {})[name] = (t0c, t1c)
            res["models"][f"{o}/{name}"] = {**ML.evaluate(tau, s, o, (t0c, t1c)), "time_s": time.time() - t0, "epochs_run": ran}
            log.info("%s/%s %.1fs epochs %s", o, name, time.time() - t0, ran)
    # baseline comparison: simple ridge S-learner
    res["vs_ridge_baseline"] = {}
    for o in ML.OUTCOMES:
        tau, t0c, t1c = ML.cross_fit_cate(s, o, "ridge_S")
        base = ML.evaluate(tau, s, o, (t0c, t1c))
        row = {"ridge_S": {k: base.get(k) for k in ("group_spearman", "spearman", "qini_coef", "pehe_rmse")}}
        for nm in ("tarnet", "dragonnet"):
            m = res["models"][f"{o}/{nm}"]
            row[nm] = {k: m.get(k) for k in ("group_spearman", "spearman", "qini_coef", "pehe_rmse")}
        row["beats_ridge"] = {nm: bool((row[nm]["group_spearman"] or -9) > (row["ridge_S"]["group_spearman"] or -9)) for nm in ("tarnet", "dragonnet")}
        res["vs_ridge_baseline"][o] = row
    res["time_s"] = time.time() - t_all
    if dev.type == "cuda":
        res["peak_gpu_mb"] = float(torch.cuda.max_memory_allocated() / 1e6)
    res["caveats"] = ["SIMULATED data; networks target the effect of Room Hero vs Lifestyle marginalised over copy.",
                      "Propensity is known and constant (0.5): DragonNet's propensity head and targeted regularisation add little.",
                      "Rare click outcome and heavy-tailed revenue limit what a neural CATE can learn; compare with vs_ridge_baseline.",
                      "3 folds x 1 seed: expect seed noise."]
    return res


if __name__ == "__main__":
    import json
    from src.utils.gpu_backend import load_config
    d = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    r = run(d, load_config())
    print(json.dumps({"vs": r["vs_ridge_baseline"], "t": r["time_s"]}, indent=1))
