"""Hierarchical Bayesian logistic regression (Pyro SVI on GPU): partial pooling of the
risk-transparency effect across the five traveler segments, adjusting for scarcity & hero."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam

from src.utils.gpu_backend import get_device, log_acceleration

SEGMENTS = ["Leisure Family", "Business Traveler", "Solo Backpacker", "Last-Minute Mobile Booker", "Luxury Seeker"]


def _aggregate(df: pd.DataFrame, treatment: str, outcome: str) -> pd.DataFrame:
    g = df.groupby(["user_segment", treatment, "exp_scarcity_cue", "exp_hero_visual"], observed=True)[outcome]
    agg = g.agg(["sum", "count"]).reset_index()
    agg["seg"] = agg["user_segment"].map({s: i for i, s in enumerate(SEGMENTS)})
    return agg


def _model(seg, trt, scar, hero, n, k=None):
    S = len(SEGMENTS)
    mu = pyro.sample("mu", dist.Normal(0.0, 1.0))
    tau = pyro.sample("tau", dist.HalfNormal(0.5))
    with pyro.plate("segments", S):
        alpha = pyro.sample("alpha", dist.Normal(-3.7, 1.5))
        z = pyro.sample("z", dist.Normal(0.0, 1.0))
    beta = pyro.deterministic("beta_seg", mu + tau * z)  # non-centred partial pooling
    g_s = pyro.sample("g_scar", dist.Normal(0.0, 1.0))
    g_h = pyro.sample("g_hero", dist.Normal(0.0, 1.0))
    logits = alpha[seg] + beta[seg] * trt + g_s * scar + g_h * hero
    with pyro.plate("cells", len(seg)):
        pyro.sample("obs", dist.Binomial(total_count=n, logits=logits), obs=k)


def fit_hierarchical(df: pd.DataFrame, treatment: str = "exp_risk_transparency", outcome: str = "booked",
                     steps: int = 1000, lr: float = 0.05, seed: int = 0, n_post: int = 2000) -> dict:
    log_acceleration("hierarchical_ab")
    dev = get_device()
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    agg = _aggregate(df, treatment, outcome)
    t = lambda c, dt=torch.long: torch.as_tensor(agg[c].values, dtype=dt, device=dev)  # noqa: E731
    seg, trt = t("seg"), t(treatment, torch.float32)
    scar, hero = t("exp_scarcity_cue", torch.float32), t("exp_hero_visual", torch.float32)
    n, k = t("count", torch.float32), t("sum", torch.float32)

    with torch.device(dev):  # Pyro creates priors/params on the default device
        guide = AutoNormal(_model)
        svi = SVI(_model, guide, ClippedAdam({"lr": lr}), loss=Trace_ELBO())
        losses = [svi.step(seg, trt, scar, hero, n, k) for _ in range(steps)]
        post = Predictive(_model, guide=guide, num_samples=n_post, return_sites=("mu", "tau", "beta_seg"))(
            seg, trt, scar, hero, n, None)
    beta = post["beta_seg"].reshape(n_post, -1).cpu().numpy()
    mu, tau = post["mu"].reshape(-1).cpu().numpy(), post["tau"].reshape(-1).cpu().numpy()

    # unpooled (per-segment) log-odds ratio with 0.5 continuity correction, for the shrinkage comparison
    unpooled = []
    for s in SEGMENTS:
        d = df[df.user_segment == s]
        c, tr = d[d[treatment] == 0][outcome], d[d[treatment] == 1][outcome]
        a1, b1, a0, b0 = tr.sum() + .5, len(tr) - tr.sum() + .5, c.sum() + .5, len(c) - c.sum() + .5
        unpooled.append({"estimate": float(np.log(a1 * b0 / (a0 * b1))), "se": float(np.sqrt(1/a1 + 1/b1 + 1/a0 + 1/b0))})
    rows = []
    for i, s in enumerate(SEGMENTS):
        rows.append({"segment": s, "pooled_mean": float(beta[:, i].mean()),
                     "pooled_ci_low": float(np.percentile(beta[:, i], 2.5)),
                     "pooled_ci_high": float(np.percentile(beta[:, i], 97.5)),
                     "prob_effect_positive": float((beta[:, i] > 0).mean()),
                     "unpooled_estimate": unpooled[i]["estimate"], "unpooled_se": unpooled[i]["se"]})
    return {"global_effect_mean": float(mu.mean()), "global_effect_ci": [float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))],
            "between_segment_tau_mean": float(tau.mean()), "segments": rows,
            "elbo_final": float(np.mean(losses[-50:])), "elbo_curve": losses[::25], "device": str(dev)}
