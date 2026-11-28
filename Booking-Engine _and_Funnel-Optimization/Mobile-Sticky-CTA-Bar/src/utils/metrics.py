"""Funnel metrics, lift helpers and Sample-Ratio-Mismatch diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

FUNNEL_BINARY = ["cta_clicked", "registration_started", "lower_funnel_completed"]


def srm_chi_square(n_control: int, n_treatment: int, expected_ratio: float = 0.5,
                   alert_p: float = 0.001) -> dict:
    """Chi-square goodness-of-fit for the assignment ratio."""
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


def rate_by_variant(df: pd.DataFrame, col: str) -> dict:
    c = df.loc[df.variant == 0, col].mean()
    t = df.loc[df.variant == 1, col].mean()
    return {"control": float(c), "treatment": float(t), "abs_lift": float(t - c),
            "rel_lift": float((t - c) / c) if c > 0 else float("nan")}


def funnel_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-variant funnel counts, rate of sessions and step-to-step conversion."""
    rows = []
    for v, g in df.groupby("variant"):
        n, d = len(g), g["max_scroll_depth_pct"]
        counts = [("landing_page_view", n), ("scroll_25", int((d >= 25).sum())),
                  ("scroll_50", int((d >= 50).sum())), ("scroll_75", int((d >= 75).sum())),
                  ("scroll_100", int((d >= 99.5).sum())), ("cta_clicked", int(g.cta_clicked.sum())),
                  ("registration_started", int(g.registration_started.sum())),
                  ("property_details_step", int(g.property_details_step.sum())),
                  ("lower_funnel_completed", int(g.lower_funnel_completed.sum()))]
        parent = {"scroll_25": 0, "scroll_50": 1, "scroll_75": 2, "scroll_100": 3, "cta_clicked": 0,
                  "registration_started": 5, "property_details_step": 6, "lower_funnel_completed": 7}
        for i, (name, cnt) in enumerate(counts):
            denom = counts[parent[name]][1] if name in parent else n
            rows.append({"variant": int(v), "stage": name, "count": cnt, "rate_of_sessions": cnt / n,
                         "step_conversion": cnt / denom if denom else np.nan})
    return pd.DataFrame(rows)


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    g = cfg["guardrails"]
    out = {}
    for col, key in [("accidental_misclick", "max_misclick_rate_increase_abs"),
                     ("bounce", "max_bounce_rate_increase_abs"),
                     ("cls", "max_cls_increase"), ("page_latency_ms", "max_latency_increase_ms")]:
        c, t = df.loc[df.variant == 0, col].mean(), df.loc[df.variant == 1, col].mean()
        out[col] = {"control": float(c), "treatment": float(t), "delta": float(t - c),
                    "threshold": g[key], "breached": bool((t - c) > g[key])}
    return out
