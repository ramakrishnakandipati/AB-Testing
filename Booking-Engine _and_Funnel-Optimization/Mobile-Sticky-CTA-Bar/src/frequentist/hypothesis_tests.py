"""Classical frequentist tests: two-proportion Z, Welch t, Mann-Whitney U, delta-method ratio test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status
from src.utils.metrics import srm_from_df

log = get_logger("frequentist.hypothesis_tests")


def two_proportion_z(x1: int, n1: int, x0: int, n0: int) -> dict:
    """Treatment (1) vs control (0); pooled-variance z for the test, unpooled for the CI."""
    p1, p0 = x1 / n1, x0 / n0
    pp = (x1 + x0) / (n1 + n0)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    z = (p1 - p0) / se0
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
            "t": float(t), "p_value": float(p), "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se)}


def mann_whitney(treat: np.ndarray, ctrl: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
    return {"U": float(u), "p_value": float(p), "median_control": float(np.median(ctrl)),
            "median_treatment": float(np.median(treat)),
            "prob_superiority": float(u / (len(treat) * len(ctrl)))}


def delta_method_ratio(df: pd.DataFrame, num: str, den: str) -> dict:
    """Test difference in step-to-step ratio R = sum(num)/sum(den) between arms via the delta method.

    Var(R_hat) ~ (1/n) * Var(N - R*D) / E[D]^2  (session-level randomisation).
    """
    res = {}
    for v, g in df.groupby("variant"):
        n = len(g)
        N_, D_ = g[num].to_numpy(float), g[den].to_numpy(float)
        r = N_.sum() / D_.sum()
        var = np.var(N_ - r * D_, ddof=1) / (n * D_.mean() ** 2)
        res[int(v)] = (r, var)
    (r0, v0), (r1, v1) = res[0], res[1]
    se = np.sqrt(v0 + v1)
    z = (r1 - r0) / se
    return {"ratio_control": float(r0), "ratio_treatment": float(r1), "diff": float(r1 - r0),
            "rel_lift": float((r1 - r0) / r0), "se": float(se), "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z))),
            "ci_low": float(r1 - r0 - 1.96 * se), "ci_high": float(r1 - r0 + 1.96 * se)}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.hypothesis_tests")
    out: dict = {"srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"]), "proportions": {}}
    t, c = df[df.variant == 1], df[df.variant == 0]
    for col in ["cta_clicked", "registration_started", "property_details_step", "lower_funnel_completed"]:
        out["proportions"][col] = two_proportion_z(int(t[col].sum()), len(t), int(c[col].sum()), len(c))
    # continuous outcomes
    out["gmv_per_session"] = {"welch": welch_t(t.projected_annual_partner_gmv_usd.to_numpy(),
                                               c.projected_annual_partner_gmv_usd.to_numpy())}
    for col in ["max_scroll_depth_pct"]:
        out[col] = {"welch": welch_t(t[col].to_numpy(), c[col].to_numpy()),
                    "mann_whitney": mann_whitney(t[col].to_numpy(), c[col].to_numpy())}
    # time-to-click among sessions that clicked
    tc, cc = t[t.cta_clicked == 1].time_to_cta_click_sec.to_numpy(), c[c.cta_clicked == 1].time_to_cta_click_sec.to_numpy()
    out["time_to_cta_click_sec"] = {"mann_whitney": mann_whitney(tc, cc), "welch": welch_t(tc, cc)}
    # delta-method step-to-step ratios
    out["delta_method"] = {
        "reg_to_complete": delta_method_ratio(df, "lower_funnel_completed", "registration_started"),
        "click_to_reg": delta_method_ratio(df, "registration_started", "cta_clicked"),
        "click_to_complete": delta_method_ratio(df, "lower_funnel_completed", "cta_clicked"),
    }
    for k, v in out["proportions"].items():
        log.info("%-24s lift %+.1f%%  p=%.2e", k, 100 * v["rel_lift"], v["p_value"])
    return out
