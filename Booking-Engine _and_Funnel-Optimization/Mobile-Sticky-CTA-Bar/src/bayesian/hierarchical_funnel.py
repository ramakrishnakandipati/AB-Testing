"""Hierarchical Bayesian logistic regression (Pyro SVI on GPU) with partial pooling over
partner_segment x mobile_os x viewport buckets. Fallback: empirical-Bayes shrinkage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bayesian.hierarchical_funnel")


def _buckets(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    key = df.partner_segment + " | " + df.mobile_os + " | " + df.viewport_height_px.astype(str)
    codes, names = pd.factorize(key)
    return codes, list(names)


def _fit_pyro(idx, y, trt, n_b, steps, dev):
    import pyro
    import pyro.distributions as dist
    from pyro.infer import SVI, Trace_ELBO
    from pyro.infer.autoguide import AutoNormal
    from pyro.optim import ClippedAdam

    pyro.clear_param_store()
    pyro.set_rng_seed(0)

    def model(idx, trt, y=None):
        mu_a = pyro.sample("mu_a", dist.Normal(-3.0, 2.0))
        sd_a = pyro.sample("sd_a", dist.HalfNormal(1.0))
        mu_b = pyro.sample("mu_b", dist.Normal(0.0, 1.0))
        sd_b = pyro.sample("sd_b", dist.HalfNormal(0.5))
        with pyro.plate("buckets", n_b):
            a = pyro.sample("a", dist.Normal(mu_a, sd_a))
            b = pyro.sample("b", dist.Normal(mu_b, sd_b))
        logits = a[idx] + b[idx] * trt
        with pyro.plate("obs", len(idx)):
            pyro.sample("y", dist.Bernoulli(logits=logits), obs=y)

    guide = AutoNormal(model)
    svi = SVI(model, guide, ClippedAdam({"lr": 0.03}), Trace_ELBO())
    loss = 0.0
    for s in range(steps):
        loss = svi.step(idx, trt, y)
    with torch.no_grad():
        post = guide.quantiles([0.5], idx, trt)
        samp = [guide(idx, trt) for _ in range(200)]
    b_s = torch.stack([s["b"] for s in samp])  # (200, n_b)
    a_s = torch.stack([s["a"] for s in samp])
    return a_s, b_s, float(loss)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.hierarchical_funnel")
    dev = get_device()
    steps = min(int(cfg["bayesian"]["svi_steps"]), 700)  # cap for runtime
    codes, names = _buckets(df)
    n_b = len(names)
    idx = torch.tensor(codes, dtype=torch.long, device=dev)
    trt = torch.tensor(df.variant.values, dtype=torch.float32, device=dev)
    out: dict = {"n_buckets": n_b, "plot_data": {}}
    for col in ["registration_started", "lower_funnel_completed"]:
        y = torch.tensor(df[col].values, dtype=torch.float32, device=dev)
        method = "pyro_svi"
        try:
            torch.set_default_device(dev)
            try:
                a_s, b_s, loss = _fit_pyro(idx, y, trt, n_b, steps, dev)
            finally:
                torch.set_default_device("cpu")
            a_s, b_s = a_s.to(dev), b_s.to(dev)
            # bucket-level absolute lift = sigmoid(a+b) - sigmoid(a)
            lift = torch.sigmoid(a_s + b_s) - torch.sigmoid(a_s)
            p_pos = (b_s > 0).float().mean(0)
            lift_mean = lift.mean(0)
            lift_sd = lift.std(0)
        except Exception as e:  # graceful fallback
            log.warning("Pyro failed (%s); using empirical-Bayes shrinkage", e)
            method, loss = "empirical_bayes", float("nan")
            g = df.assign(b=codes).groupby(["b", "variant"])[col].agg(["sum", "count"]).unstack()
            pt = (g["sum"][1] + 1) / (g["count"][1] + 2)
            pc = (g["sum"][0] + 1) / (g["count"][0] + 2)
            raw = (pt - pc).values
            se = np.sqrt(pt * (1 - pt) / g["count"][1] + pc * (1 - pc) / g["count"][0]).values
            tau2 = max(raw.var() - (se ** 2).mean(), 1e-8)
            w = tau2 / (tau2 + se ** 2)
            sh = raw.mean() * (1 - w) + raw * w
            lift_mean, lift_sd = torch.tensor(sh), torch.tensor(np.sqrt(w * se ** 2))
            from scipy.stats import norm
            p_pos = torch.tensor(norm.cdf(sh / np.sqrt(w * se ** 2 + 1e-12)))
        n_per = np.bincount(codes, minlength=n_b)
        rows = [{"bucket": names[i], "n": int(n_per[i]), "lift_mean": float(lift_mean[i]),
                 "lift_sd": float(lift_sd[i]), "prob_lift_positive": float(p_pos[i])} for i in range(n_b)]
        rows.sort(key=lambda r: r["lift_mean"], reverse=True)
        raw = df.assign(b=codes).groupby(["b", "variant"])[col].mean().unstack()
        raw_lift = (raw[1] - raw[0]).values
        out[col] = {"method": method, "final_loss": loss, "buckets": rows,
                    "n_buckets_prob_positive_gt_95": int(sum(r["prob_lift_positive"] > 0.95 for r in rows)),
                    "compact_mean_lift": float(np.mean([r["lift_mean"] for r in rows if r["bucket"].endswith("667")])),
                    "noncompact_mean_lift": float(np.mean([r["lift_mean"] for r in rows if not r["bucket"].endswith("667")]))}
        out["plot_data"][col] = {"buckets": [r["bucket"] for r in rows],
                                 "shrunk_lift": [r["lift_mean"] for r in rows],
                                 "raw_lift": [float(raw_lift[codes_i]) for codes_i in [names.index(r["bucket"]) for r in rows]]}
        log.info("%s hierarchical (%s) done", col, method)
    return out
