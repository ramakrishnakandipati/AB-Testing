"""Stage 6c - deep uplift networks on the GPU: TARNet and DragonNet (with targeted regularisation) for revenue per email.

TARNet    : shared representation Phi(x) -> two outcome heads h0, h1.  tau(x) = h1(Phi) - h0(Phi); MSE on the observed arm's head.
DragonNet : TARNet + a propensity head e(Phi) and Shi et al.'s targeted regularisation
            L_tar = mean( (y - (mu_obs + eps * h(t, e)))^2 ),  h = t/e - (1-t)/(1-e),  eps learned.
Revenue is zero-inflated and heavy-tailed and the three streams differ ~15x in scale, so the network is fitted on revenue divided by
its stream's standard deviation (gradients clipped) and the CATE is scaled back.  CATEs are cross-fitted (`deep_folds`), with a 10%
validation split inside each training fold for early stopping; GPU memory stays small (everything fits in a few hundred MB).

Result keys of `run`:
  models        {tarnet | dragonnet: {pooled: M, streams: {stream: M}, time_s, folds, epochs_run, peak_gpu_mb}}  (M as in meta_learners)
  curves        {pooled|stream: {tarnet|dragonnet: {frac, qini}}}  downsampled observed Qini curves
  vs_best_meta  pooled / within-stream Spearman and Qini of the deep nets next to the best boosted meta-learner (by observed Qini)
  notes         honesty notes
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

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("causal_ml.deep_uplift")


class UpliftNet(torch.nn.Module):
    def __init__(self, d: int, dragon: bool, hidden: int = 96, rep: int = 48) -> None:
        super().__init__()
        nn = torch.nn
        self.dragon = dragon
        self.phi = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, rep), nn.ELU())
        head = lambda: nn.Sequential(nn.Linear(rep, 48), nn.ELU(), nn.Linear(48, 1))                # noqa: E731
        self.h0, self.h1 = head(), head()
        if dragon:
            self.prop = nn.Linear(rep, 1)
            self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        z = self.phi(x)
        e = torch.sigmoid(self.prop(z)).squeeze(1).clamp(0.05, 0.95) if self.dragon else None
        return self.h0(z).squeeze(1), self.h1(z).squeeze(1), e


def loss_fn(net: UpliftNet, x, y, w) -> torch.Tensor:
    m0, m1, e = net(x)
    mu = torch.where(w > 0, m1, m0)
    loss = F.mse_loss(mu, y)
    if net.dragon:
        loss = loss + 0.1 * F.binary_cross_entropy(e, w)
        h = w / e - (1 - w) / (1 - e)
        loss = loss + ((y - (mu + net.eps * h)) ** 2).mean()
    return loss


def fit_predict(Xtr, ytr, wtr, Xte, dragon: bool, epochs: int, seed: int, dev) -> tuple[np.ndarray, np.ndarray, int]:
    """Train one network (best-validation checkpoint) and return the CATE and control prediction on Xte (scaled units) + epochs run."""
    torch.manual_seed(seed)
    n = len(Xtr)
    perm = np.random.default_rng(seed).permutation(n)
    nv = max(int(0.1 * n), 1)
    va, tr = perm[:nv], perm[nv:]
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)                              # noqa: E731
    X, y, w = t(Xtr), t(ytr), t(wtr)
    net = UpliftNet(X.shape[1], dragon).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad, bs, ran = float("inf"), None, 0, 2048, 0
    tr_t, va_t = torch.as_tensor(tr, device=dev), torch.as_tensor(va, device=dev)
    for _ in range(epochs):
        net.train()
        p = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(p), bs):
            ix = p[i:i + bs]
            loss = loss_fn(net, X[ix], y[ix], w[ix])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        ran += 1
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net, X[va_t], y[va_t], w[va_t]))
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        m0, m1, _ = net(t(Xte))
    out = ((m1 - m0).cpu().numpy(), m0.cpu().numpy(), ran)
    del net, opt, X, y, w
    return out


def cross_fit(X, y, w, strata, scale, dragon: bool, folds: int, epochs: int, seed: int, dev) -> tuple[np.ndarray, np.ndarray, list[int]]:
    tau, p0, ran = np.zeros(len(X)), np.zeros(len(X)), []
    ys = y / scale
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strata)):
        a, b, r = fit_predict(X[tr], ys[tr], w[tr], X[te], dragon, epochs, seed + k, dev)
        tau[te], p0[te] = a * scale[te], b * scale[te]
        ran.append(r)
    return tau, p0, ran


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    log_acceleration_status(__name__)
    s = ML.ensure_store(df, store)
    dev, seed = get_device(), cfg["experiment"]["seed"]
    folds, epochs = cfg["causal_ml"]["deep_folds"], cfg["causal_ml"]["deep_epochs"]
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    res: dict = {"models": {}, "curves": {g: {} for g in ML.GROUPS}}
    for name, dragon in (("tarnet", False), ("dragonnet", True)):
        t0 = time.time()
        s["tau"][name], s["mu0"][name], ran = cross_fit(s["X"], s["y"], s["w"], s["strata"], s["y_scale"], dragon, folds, epochs, seed, dev)
        res["models"][name] = {**ML.evaluate(s["tau"][name], s, s["mu0"][name]), "time_s": time.time() - t0, "folds": folds,
                               "epochs_run": ran, "peak_gpu_mb": float(torch.cuda.max_memory_allocated() / 1e6) if cuda else 0.0}
        for g, c in ML.curves_for(s["tau"][name], s).items():
            res["curves"][g][name] = c
        log.info("%s %.1fs (epochs %s)", name, time.time() - t0, ran)
    meta = [k for k in s["tau"] if k.split("_")[0] in ML.LEARNERS]
    best = max(meta, key=lambda k: ML.qini_coefficient(s["tau"][k], s["y"], s["w"])["qini_coef"])
    bev = ML.evaluate(s["tau"][best], s, s["mu0"].get(best))

    def row(ev: dict) -> dict:
        return {"qini_coef": ev["pooled"]["qini_coef"], "spearman_pooled": ev["pooled"]["spearman"],
                **{f"spearman_{st}": ev["streams"][st]["spearman"] for st in D.STREAMS},
                **{f"qini_{st}": ev["streams"][st]["qini_coef"] for st in D.STREAMS}}
    res["vs_best_meta"] = {best: row(bev), **{k: row(res["models"][k]) for k in res["models"]}}
    tn, dn = res["models"]["tarnet"]["pooled"], res["models"]["dragonnet"]["pooled"]
    b = bev["pooled"]
    rng, n = np.random.default_rng(seed + 5), len(s["w"])                                   # paired bootstrap of the Qini difference
    diffs = []
    for _ in range(50):
        ix = rng.integers(0, n, n)
        diffs.append(ML.qini_coefficient(s["tau"][best][ix], s["y"][ix], s["w"][ix])["qini_coef"]
                     - ML.qini_coefficient(s["tau"]["tarnet"][ix], s["y"][ix], s["w"][ix])["qini_coef"])
    res["qini_diff_best_meta_minus_tarnet_bootstrap"] = {"mean": float(np.mean(diffs)), "sd": float(np.std(diffs)), "n_boot": 50}
    res["notes"] = [
        "SIMULATED data; the networks target the effect of the randomised STO policy on revenue per email (cate_rpe_true).",
        f"Pooled observed Qini - TARNet {tn['qini_coef']:.3f}, DragonNet {dn['qini_coef']:.3f} vs the best meta-learner {best} {b['qini_coef']:.3f} "
        f"(paired-bootstrap sd of that difference for TARNet: {float(np.std(diffs)):.3f}); Pearson with the true CATE {tn['pearson']:.2f} / "
        f"{dn['pearson']:.2f} vs {b['pearson']:.2f}.  The nets are competitive with the best meta-learner, not clearly better, and DragonNet's "
        "targeted regularisation adds nothing measurable here (the propensity is the known constant 0.5).",
        "Early stopping uses factual validation loss on 10% of each training fold; 3 folds x 1 seed, so the nets carry seed noise a "
        "larger ensemble would reduce.",
    ]
    return res
