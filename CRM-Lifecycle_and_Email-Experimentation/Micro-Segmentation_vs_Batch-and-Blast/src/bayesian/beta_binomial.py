"""Stage 3a - Beta-Binomial posteriors per tier, sampled on the GPU.

Open, CTR, conversion / repeat-stay and unsubscribe rates get independent Beta(1,1) priors per arm.  From 2M posterior
draws we report P(treatment > control), the posterior of the lift and of the RATIO (the "10x" claim), 95% HDIs and the
posterior probability that the ratio / reduction clears each business threshold - a graded answer where a frequentist
pass/fail would hide how close the 10x claim is to its boundary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("bayesian.beta_binomial")
ARM = M.ARM
RATIO_THRESHOLDS = [1.5, 2.0, 5.0, 8.0, 10.0]
REDUCTION_THRESHOLDS = [0.50, 0.65, 0.75]


def hdi(x: torch.Tensor, mass: float = 0.95) -> tuple[float, float]:
    """Narrowest interval holding `mass` of the samples."""
    s = torch.sort(x).values
    n = len(s)
    k = int(np.floor(mass * n))
    w = s[k:] - s[: n - k]
    i = int(torch.argmin(w))
    return float(s[i]), float(s[i + k])


def posterior_draws(k: int, n: int, n_draws: int, dev: torch.device, a0: float = 1.0, b0: float = 1.0) -> torch.Tensor:
    return torch.distributions.Beta(torch.tensor(a0 + k, device=dev, dtype=torch.float64),
                                    torch.tensor(b0 + n - k, device=dev, dtype=torch.float64)).sample((n_draws,))


def compare(k1: int, n1: int, k0: int, n0: int, n_draws: int, dev: torch.device) -> dict:
    """Posterior comparison of treatment (k1/n1) vs control (k0/n0)."""
    p1, p0 = posterior_draws(k1, n1, n_draws, dev), posterior_draws(k0, n0, n_draws, dev)
    ratio, diff = p1 / p0, p1 - p0
    red = 1 - ratio
    out = {"mean_control": float(p0.mean()), "mean_treatment": float(p1.mean()),
           "hdi_control": list(hdi(p0)), "hdi_treatment": list(hdi(p1)),
           "p_treatment_gt_control": float((p1 > p0).double().mean()),
           "diff_mean": float(diff.mean()), "diff_hdi": list(hdi(diff)),
           "ratio_mean": float(ratio.mean()), "ratio_median": float(ratio.median()), "ratio_hdi": list(hdi(ratio)),
           "rel_lift_mean": float(ratio.mean() - 1),
           "p_ratio_ge": {str(t): float((ratio >= t).double().mean()) for t in RATIO_THRESHOLDS},
           "reduction_mean": float(red.mean()), "reduction_hdi": list(hdi(red)),
           "p_reduction_ge": {str(t): float((red >= t).double().mean()) for t in REDUCTION_THRESHOLDS}}
    lo, hi = float(min(p0.quantile(0.0005), p1.quantile(0.0005))), float(max(p0.quantile(0.9995), p1.quantile(0.9995)))
    xs = np.linspace(lo, hi, 240)
    out["curve"] = {"x": xs.tolist(), "control": stats.beta.pdf(xs, 1 + k0, 1 + n0 - k0).tolist(),
                    "treatment": stats.beta.pdf(xs, 1 + k1, 1 + n1 - k1).tolist()}
    return out


def adr_posterior(a: np.ndarray, b: np.ndarray, margin: float, n_draws: int, dev: torch.device) -> dict:
    """Posterior of mean(ADR_treatment) - mean(ADR_control) under a flat prior (Student-t marginal of each mean)."""
    g = torch.Generator(device=dev).manual_seed(11)

    def mean_draws(x: np.ndarray) -> torch.Tensor:
        n, m, s = len(x), float(x.mean()), float(x.std(ddof=1))
        t = torch.distributions.StudentT(df=n - 1).sample((n_draws,)).to(dev, torch.float64)
        return m + s / np.sqrt(n) * t
    d = mean_draws(a) - mean_draws(b)
    return {"diff_mean": float(d.mean()), "diff_hdi": list(hdi(d)), "p_noninferior": float((d > -margin).double().mean()),
            "p_positive": float((d > 0).double().mean())}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    dev = get_device()
    torch.manual_seed(cfg["experiment"]["seed"])
    n_draws = cfg["bayesian"]["n_draws"]
    res: dict = {"tiers": {}, "n_draws": n_draws, "prior": "Beta(1,1)"}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if d.empty:
            continue
        t, c = d[d[ARM] == 1], d[d[ARM] == 0]
        cols = {"open_rate": "opened", "ctr": "clicked", "primary_rate": D.PRIMARY[tier], "unsub_rate": "unsubscribed"}
        blk = {name: compare(int(t[col].sum()), len(t), int(c[col].sum()), len(c), n_draws, dev) for name, col in cols.items()}
        margin = cfg["adr"]["tost_margin_usd_wailea" if tier == D.WAILEA else "tost_margin_usd_revinate"]
        res["tiers"][tier] = {"metrics": blk, "primary_metric": D.PRIMARY[tier],
                              "adr": adr_posterior(t[t.y_primary == 1].adr_usd.to_numpy(), c[c.y_primary == 1].adr_usd.to_numpy(),
                                                   margin, 400_000, dev)}
    return res
