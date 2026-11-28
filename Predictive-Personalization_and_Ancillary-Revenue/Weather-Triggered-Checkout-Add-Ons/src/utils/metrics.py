"""AOV, ancillary attach, checkout CVR, net margin, refund metrics and Sample-Ratio-Mismatch diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY = "total_order_value_usd"


def completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    """AOV is defined over completed checkouts."""
    return df[df.checkout_completed == 1]


def srm_chi_square(n_control: int, n_treatment: int, expected_ratio: float = 0.5, alert_p: float = 0.001) -> dict:
    total = n_control + n_treatment
    exp = np.array([total * (1 - expected_ratio), total * expected_ratio])
    obs = np.array([n_control, n_treatment])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "p_value": p, "n_control": int(n_control), "n_treatment": int(n_treatment),
            "srm_alert": bool(p < alert_p)}


def srm_from_df(df: pd.DataFrame, alert_p: float = 0.001) -> dict:
    n1 = int((df["variant"] == 1).sum())
    return srm_chi_square(len(df) - n1, n1, 0.5, alert_p)


def arm_summary(df: pd.DataFrame) -> dict:
    """Headline metrics per arm: AOV, attach, ancillary rev, completion, refund, margin."""
    out: dict = {}
    for v, name in [(0, "control"), (1, "treatment")]:
        a = df[df.variant == v]
        d = completed_orders(a)
        att = d[d.ancillary_attached == 1]
        out[name] = {"n_sessions": int(len(a)), "n_orders": int(len(d)),
                     "aov": float(d[PRIMARY].mean()), "attach_rate": float(a.ancillary_attached.mean()),
                     "ancillary_revenue_per_order": float(d.ancillary_revenue_usd.mean()),
                     "checkout_completion_rate": float(a.checkout_completed.mean()),
                     "refund_rate_of_attached": float(att.ancillary_refunded_onsite.mean()),
                     "net_margin_per_order": float(d.net_margin_usd.mean()),
                     "revenue_per_session": float(a[PRIMARY].mean())}
    out["lift"] = {}
    for k in out["control"]:
        if k.startswith("n_"):
            continue
        c, t = out["control"][k], out["treatment"][k]
        out["lift"][k] = {"abs": t - c, "rel": (t - c) / c if c else float("nan")}
    return out


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    g, s = cfg["guardrails"], arm_summary(df)
    d_cvr = s["lift"]["checkout_completion_rate"]["abs"]
    d_ref = s["lift"]["refund_rate_of_attached"]["abs"]
    return {
        "checkout_completion_rate": {"control": s["control"]["checkout_completion_rate"],
                                     "treatment": s["treatment"]["checkout_completion_rate"], "delta": d_cvr,
                                     "threshold": g["min_checkout_cvr_delta_abs"],
                                     "breached": bool(d_cvr < g["min_checkout_cvr_delta_abs"])},
        "refund_rate_of_attached": {"control": s["control"]["refund_rate_of_attached"],
                                    "treatment": s["treatment"]["refund_rate_of_attached"], "delta": d_ref,
                                    "threshold": g["max_refund_rate_increase_abs"],
                                    "breached": bool(d_ref > g["max_refund_rate_increase_abs"])},
    }


def aov_by_segment(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = completed_orders(df)
    g = d.groupby([col, "variant"])[PRIMARY].agg(["mean", "size"]).unstack("variant")
    out = pd.DataFrame({"aov_control": g[("mean", 0)], "aov_treatment": g[("mean", 1)],
                        "n_control": g[("size", 0)], "n_treatment": g[("size", 1)]})
    out["abs_lift"] = out.aov_treatment - out.aov_control
    out["rel_lift"] = out.abs_lift / out.aov_control
    return out.reset_index()
