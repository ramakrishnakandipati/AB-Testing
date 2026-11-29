"""Stage 2a - fixed-horizon frequentist tests per tier.

Open / CTR / conversion / unsubscribe / repeat-stay rates: two-proportion Z, Fisher's exact, delta-method and Fieller
confidence intervals for the RATIO (the "10x conversion" claim), GPU bootstrap of the ratio, Welch's t on revenue per
contact, TOST non-inferiority for ADR and an audience-size trend model (does a smaller audience engage better?).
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

log = get_logger("frequentist.hypothesis_tests")
ARM = M.ARM


# ---------------------------------------------------------------------------------------------------------------
# building blocks (re-used by the API)
# ---------------------------------------------------------------------------------------------------------------
def fieller_ratio_ci(k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05) -> tuple[float, float]:
    """Fieller confidence interval for p1/p0 (independent binomials).  Returns (nan, nan) if the interval is unbounded."""
    p1, p0 = k1 / n1, k0 / n0
    v1, v0 = p1 * (1 - p1) / n1, p0 * (1 - p0) / n0
    z2 = stats.norm.ppf(1 - alpha / 2) ** 2
    a, b, c = p0 ** 2 - z2 * v0, -2 * p1 * p0, p1 ** 2 - z2 * v1
    disc = b * b - 4 * a * c
    if a <= 0 or disc < 0:
        return float("nan"), float("nan")
    r = np.sqrt(disc)
    return float((-b - r) / (2 * a)), float((-b + r) / (2 * a))


def prop_test(k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05) -> dict:
    """Treatment (k1/n1) vs control (k0/n0): difference, ratio, p-values and intervals."""
    p1, p0 = k1 / n1, k0 / n0
    zc = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    pp = (k1 + k0) / (n1 + n0)
    se_pool = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se_pool if se_pool > 0 else float("nan")
    out = {"n_control": int(n0), "n_treatment": int(n1), "k_control": int(k0), "k_treatment": int(k1),
           "rate_control": p0, "rate_treatment": p1, "diff": p1 - p0, "diff_ci": [p1 - p0 - zc * se, p1 - p0 + zc * se],
           "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")}
    try:
        out["fisher_p"] = float(stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1])
    except Exception:
        out["fisher_p"] = float("nan")
    if k1 > 0 and k0 > 0:
        ratio = p1 / p0
        se_log = np.sqrt((1 - p1) / k1 + (1 - p0) / k0)
        out.update({"ratio": ratio, "rel_lift": ratio - 1,
                    "ratio_ci_delta": [ratio * np.exp(-zc * se_log), ratio * np.exp(zc * se_log)],
                    "ratio_ci_fieller": list(fieller_ratio_ci(k1, n1, k0, n0, alpha)), "se_log_ratio": float(se_log)})
    return out


def one_sided_ratio_p(k1: int, n1: int, k0: int, n0: int, ratio0: float) -> float:
    """p-value for H0: p1/p0 <= ratio0 (log-ratio normal approximation)."""
    if min(k1, k0) == 0:
        return float("nan")
    p1, p0 = k1 / n1, k0 / n0
    se_log = np.sqrt((1 - p1) / k1 + (1 - p0) / k0)
    return float(stats.norm.sf((np.log(p1 / p0) - np.log(ratio0)) / se_log))


def gpu_bootstrap_ratio(k1: int, n1: int, k0: int, n0: int, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Parametric bootstrap of p1/p0 on the GPU (resampled binomial counts)."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    f = lambda k, n: torch.binomial(torch.full((n_boot,), float(n), device=dev, dtype=torch.float64),   # noqa: E731
                                    torch.full((n_boot,), k / n, device=dev, dtype=torch.float64), generator=g) / n
    r = f(k1, n1) / f(k0, n0)
    r = r[torch.isfinite(r)]
    q = torch.quantile(r, torch.tensor([alpha / 2, 0.5, 1 - alpha / 2], device=dev, dtype=torch.float64)).cpu().numpy()
    return {"ratio_ci_bootstrap": [float(q[0]), float(q[2])], "ratio_median": float(q[1]), "n_boot": n_boot}


def welch(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    """Treatment `a` minus control `b`."""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"mean_treatment": float(a.mean()), "mean_control": float(b.mean()), "diff": float(d),
            "diff_ci": [float(d - zc * se), float(d + zc * se)], "t": float(t), "p_value": float(p)}


def tost_noninferiority(a: np.ndarray, b: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """H0: mean(a) - mean(b) <= -margin.  Rejecting H0 shows the treatment mean is no worse than control by > margin."""
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    p = float(stats.norm.sf((d + margin) / se))
    return {"diff": float(d), "se": float(se), "margin": margin, "p_value": p, "noninferior": bool(p < alpha),
            "lower_90_bound": float(d - stats.norm.ppf(1 - alpha) * se)}


# ---------------------------------------------------------------------------------------------------------------
# per tier
# ---------------------------------------------------------------------------------------------------------------
def _counts(d: pd.DataFrame, col: str) -> tuple[int, int, int, int]:
    t, c = d[d[ARM] == 1], d[d[ARM] == 0]
    return int(t[col].sum()), len(t), int(c[col].sum()), len(c)


def tier_block(d: pd.DataFrame, tier: str, cfg: dict) -> dict:
    alpha = cfg["experiment"]["alpha"]
    prim = D.PRIMARY[tier]
    metric_cols = {"open_rate": "opened", "ctr": "clicked", ("conversion_rate" if prim == "converted" else "repeat_rate"): prim,
                   "unsub_rate": "unsubscribed"}
    metrics = {}
    for name, col in metric_cols.items():
        k1, n1, k0, n0 = _counts(d, col)
        r = prop_test(k1, n1, k0, n0, alpha)
        if name in ("conversion_rate", "repeat_rate", "ctr"):
            r.update(gpu_bootstrap_ratio(k1, n1, k0, n0, cfg["bootstrap"]["n_resamples"], cfg["experiment"]["seed"], alpha))
        metrics[name] = r
    # headline claims -------------------------------------------------------------------------------------------
    claims = cfg["benchmark_claims"]
    un = metrics["unsub_rate"]
    un_ratio_ci = un.get("ratio_ci_fieller", [np.nan, np.nan])
    out = {"metrics": metrics}
    if tier == D.REVINATE:
        cv = metrics["conversion_rate"]
        k1, n1, k0, n0 = _counts(d, "converted")
        out["claims"] = {
            "open_rate_treatment": metrics["open_rate"]["rate_treatment"], "open_rate_control": metrics["open_rate"]["rate_control"],
            "ctr_treatment": metrics["ctr"]["rate_treatment"], "ctr_control": metrics["ctr"]["rate_control"],
            "conversion_multiplier": cv["ratio"], "conversion_multiplier_ci_fieller": cv["ratio_ci_fieller"],
            "ci_contains_10x": bool(cv["ratio_ci_fieller"][0] <= claims["revinate_conversion_multiplier"] <= cv["ratio_ci_fieller"][1]),
            "p_ratio_le_8x": one_sided_ratio_p(k1, n1, k0, n0, 8.0), "p_ratio_le_10x": one_sided_ratio_p(k1, n1, k0, n0, 10.0),
            "unsub_reduction": 1 - un["ratio"], "unsub_reduction_ci": [1 - un_ratio_ci[1], 1 - un_ratio_ci[0]],
            "unsub_reduction_gt_65pct": bool((1 - un_ratio_ci[1]) > claims["revinate_unsub_reduction_min"])}
    else:
        rp = metrics["repeat_rate"]
        out["claims"] = {"repeat_rate_control": rp["rate_control"], "repeat_rate_treatment": rp["rate_treatment"],
                         "repeat_lift": rp["rel_lift"], "repeat_lift_ci_delta": [rp["ratio_ci_delta"][0] - 1, rp["ratio_ci_delta"][1] - 1],
                         "repeat_lift_ci_fieller": [rp["ratio_ci_fieller"][0] - 1, rp["ratio_ci_fieller"][1] - 1],
                         "doubled": bool(rp["ratio_ci_fieller"][0] <= 2.0 <= rp["ratio_ci_fieller"][1]),
                         "unsub_reduction": 1 - un["ratio"], "unsub_reduction_ci": [1 - un_ratio_ci[1], 1 - un_ratio_ci[0]]}
    # money -----------------------------------------------------------------------------------------------------
    t, c = d[d[ARM] == 1], d[d[ARM] == 0]
    out["revenue_per_contact"] = {"net": welch(t.net_revenue_usd.to_numpy(), c.net_revenue_usd.to_numpy(), alpha),
                                  "room": welch(t.room_revenue_usd.to_numpy(), c.room_revenue_usd.to_numpy(), alpha)}
    tb, cb = t[t.y_primary == 1].adr_usd.to_numpy(), c[c.y_primary == 1].adr_usd.to_numpy()
    margin = cfg["adr"]["tost_margin_usd_wailea" if tier == D.WAILEA else "tost_margin_usd_revinate"]
    out["adr_tost"] = tost_noninferiority(tb, cb, margin, cfg["adr"]["noninferiority_alpha"])
    # audience-size trend: regress each cohort's WITHIN-cohort relative CTR lift on log2(audience size).  Comparing the arms
    # inside a cohort removes cohort composition, which confounds any raw "CTR vs audience size" comparison.
    ct = M.cohort_table(d)
    ct = ct[(ct.ctr_control > 0) & (ct.audience_size > 0)]
    if len(ct) >= 4:
        fit = stats.linregress(np.log2(ct.audience_size.astype(float)), np.log(ct.ctr_treatment / ct.ctr_control))
        rho = stats.spearmanr(ct.audience_size, ct.ctr_rel_lift)
        out["size_trend_ctr"] = {"n_cohorts": int(len(ct)), "slope_log_lift_per_doubling": float(fit.slope),
                                 "p_value": float(fit.pvalue), "spearman_rho": float(rho.statistic),
                                 "spearman_p": float(rho.pvalue)}
    else:
        out["size_trend_ctr"] = {"n_cohorts": int(len(ct))}
    out["size_bands"] = M.size_band_table(d).to_dict("records")
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res = {"tiers": {}, "cap": M.cap_report(df, cfg), "guardrails": M.guardrail_summary(df, cfg)}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if len(d):
            res["tiers"][tier] = tier_block(d, tier, cfg)
    return res
