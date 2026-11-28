"""Booking CVR, modal engagement, dismissal/bounce guardrails, net margin per visitor and SRM diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY = "booked"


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


def _arm(a: pd.DataFrame) -> dict:
    shown = a[a.modal_shown == 1]
    return {"n_sessions": int(len(a)), "n_bookings": int(a.booked.sum()), "booking_cvr": float(a.booked.mean()),
            "modal_shown_rate": float(a.modal_shown.mean()),
            "dismissed_given_shown": float(shown.modal_dismissed_immediately.mean()) if len(shown) else float("nan"),
            "dismissed_per_visitor": float(a.modal_dismissed_immediately.mean()),
            "immediate_bounce_rate": float(a.immediate_bounce.mean()),
            "revenue_per_visitor": float(a.revenue_usd.mean()),
            "net_margin_per_visitor": float(a.net_margin_usd.mean()),
            "redemption_rate": float(a.redeemed.mean())}


def arm_summary(df: pd.DataFrame) -> dict:
    out = {"control": _arm(df[df.variant == 0]), "treatment": _arm(df[df.variant == 1]), "lift": {}}
    for k, c in out["control"].items():
        if k.startswith("n_"):
            continue
        t = out["treatment"][k]
        out["lift"][k] = {"abs": t - c, "rel": (t - c) / c if c else float("nan")}
    out["multiplier"] = out["treatment"]["booking_cvr"] / out["control"]["booking_cvr"]
    return out


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    g, s = cfg["guardrails"], arm_summary(df)
    chk = {"immediate_bounce_rate": ("max_bounce_delta_abs", "gt"),
           "dismissed_given_shown": ("max_dismissal_delta_abs", "gt"),
           "net_margin_per_visitor": ("min_margin_per_visitor_delta", "lt")}
    out = {}
    for metric, (key, op) in chk.items():
        d = s["lift"][metric]["abs"]
        out[metric] = {"control": s["control"][metric], "treatment": s["treatment"][metric], "delta": d,
                       "threshold": g[key], "breached": bool(d > g[key] if op == "gt" else d < g[key])}
    return out


def segment_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per-slice booking CVR (control / treatment), lift and margin per visitor."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        c, t = g[g.variant == 0], g[g.variant == 1]
        rows.append({**(dict(zip(by, key)) if isinstance(by, list) else {by: key}), "n_control": len(c),
                     "n_treatment": len(t), "cvr_control": c.booked.mean(), "cvr_treatment": t.booked.mean(),
                     "abs_lift": t.booked.mean() - c.booked.mean(),
                     "rel_lift": t.booked.mean() / c.booked.mean() - 1 if c.booked.mean() else np.nan,
                     "margin_control": c.net_margin_usd.mean(), "margin_treatment": t.net_margin_usd.mean(),
                     "shown_control": c.modal_shown.mean(), "shown_treatment": t.modal_shown.mean()})
    return pd.DataFrame(rows)


def incremental_margin(df: pd.DataFrame) -> dict:
    """Net incremental margin per visitor and discount cost burned on organic (would-have-booked) bookers."""
    c, t = df[df.variant == 0], df[df.variant == 1]
    out = {"margin_per_visitor_control": float(c.net_margin_usd.mean()),
           "margin_per_visitor_treatment": float(t.net_margin_usd.mean()),
           "incremental_margin_per_visitor": float(t.net_margin_usd.mean() - c.net_margin_usd.mean())}
    if "y0" in df:
        for name, a in (("control", c), ("treatment", t)):
            burned = a[(a.redeemed == 1) & (a.y0 == 1)]            # organic bookers who still got the discount
            disc = burned.list_revenue_usd * 0.15
            out[f"discount_on_organic_bookers_per_visitor_{name}"] = float(disc.sum() / len(a))
    return out
