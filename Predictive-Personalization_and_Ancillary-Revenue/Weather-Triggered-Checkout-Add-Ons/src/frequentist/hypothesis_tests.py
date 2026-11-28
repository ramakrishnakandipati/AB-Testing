"""Frequentist tests for AOV: Welch t, Mann-Whitney U, GPU percentile bootstrap, two-proportion z."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status
from src.utils.metrics import PRIMARY, completed_orders, srm_from_df

log = get_logger("frequentist.hypothesis_tests")


def two_proportion_z(x1: int, n1: int, x0: int, n0: int) -> dict:
    p1, p0 = x1 / n1, x0 / n0
    pp = (x1 + x0) / (n1 + n0)
    z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    d = p1 - p0
    return {"p_control": p0, "p_treatment": p1, "abs_lift": d, "rel_lift": d / p0 if p0 else float("nan"),
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z))),
            "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se)}


def welch_t(treat: np.ndarray, ctrl: np.ndarray) -> dict:
    t, p = stats.ttest_ind(treat, ctrl, equal_var=False)
    d = treat.mean() - ctrl.mean()
    se = np.sqrt(treat.var(ddof=1) / len(treat) + ctrl.var(ddof=1) / len(ctrl))
    return {"mean_control": float(ctrl.mean()), "mean_treatment": float(treat.mean()), "diff": float(d),
            "rel_lift": float(d / ctrl.mean()), "t": float(t), "p_value": float(p),
            "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se), "se": float(se)}


def mann_whitney(treat: np.ndarray, ctrl: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
    return {"U": float(u), "p_value": float(p), "median_control": float(np.median(ctrl)),
            "median_treatment": float(np.median(treat)), "prob_superiority": float(u / (len(treat) * len(ctrl)))}


def gpu_bootstrap(treat: np.ndarray, ctrl: np.ndarray, n_resamples: int = 10000, chunk: int = 250,
                  seed: int = 0) -> dict:
    """Vectorised percentile bootstrap of the AOV difference and relative lift (resample indices on CUDA)."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    yt = torch.as_tensor(treat, device=dev, dtype=torch.float32)
    yc = torch.as_tensor(ctrl, device=dev, dtype=torch.float32)
    diffs, rels = [], []
    for s in range(0, n_resamples, chunk):
        b = min(chunk, n_resamples - s)
        mt = yt[torch.randint(0, len(yt), (b, len(yt)), device=dev, generator=g)].mean(1)
        mc = yc[torch.randint(0, len(yc), (b, len(yc)), device=dev, generator=g)].mean(1)
        diffs.append(mt - mc)
        rels.append((mt - mc) / mc)
    d, r = torch.cat(diffs).double().cpu().numpy(), torch.cat(rels).double().cpu().numpy()
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]   # noqa: E731
    return {"n_resamples": n_resamples, "device": str(dev), "diff_mean": float(d.mean()), "diff_ci": q(d),
            "rel_lift_mean": float(r.mean()), "rel_lift_ci": q(r), "prob_gt_zero": float((d > 0).mean())}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.hypothesis_tests")
    out: dict = {"srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"])}
    t, c = df[df.variant == 1], df[df.variant == 0]
    for name, col in [("ancillary_attach", "ancillary_attached"), ("checkout_completion", "checkout_completed")]:
        out[name] = two_proportion_z(int(t[col].sum()), len(t), int(c[col].sum()), len(c))
    ta = t[(t.ancillary_attached == 1) & (t.checkout_completed == 1)]
    ca = c[(c.ancillary_attached == 1) & (c.checkout_completed == 1)]
    out["refund_rate"] = two_proportion_z(int(ta.ancillary_refunded_onsite.sum()), len(ta),
                                          int(ca.ancillary_refunded_onsite.sum()), len(ca))
    d = completed_orders(df)
    yt, yc = d.loc[d.variant == 1, PRIMARY].to_numpy(), d.loc[d.variant == 0, PRIMARY].to_numpy()
    out["aov"] = {"welch": welch_t(yt, yc), "mann_whitney": mann_whitney(yt, yc),
                  "bootstrap": gpu_bootstrap(yt, yc, cfg["bootstrap"]["n_resamples"]),
                  "skew_control": float(stats.skew(yc)), "skew_treatment": float(stats.skew(yt))}
    at = d.loc[d.variant == 1, "ancillary_revenue_usd"].to_numpy()
    ac = d.loc[d.variant == 0, "ancillary_revenue_usd"].to_numpy()
    out["ancillary_revenue"] = {"welch": welch_t(at, ac), "mann_whitney": mann_whitney(at, ac)}
    w = out["aov"]["welch"]
    log.info("AOV $%.2f -> $%.2f (%+.2f%%) p=%.2e | boot CI rel [%.2f%%, %.2f%%]", w["mean_control"],
             w["mean_treatment"], 100 * w["rel_lift"], w["p_value"],
             100 * out["aov"]["bootstrap"]["rel_lift_ci"][0], 100 * out["aov"]["bootstrap"]["rel_lift_ci"][1])
    return out
