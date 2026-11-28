"""2x2x2 factorial analysis: main effects and 2-/3-way interactions on conversion, cancellation and revenue."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

FACTORS = {"R": "exp_risk_transparency", "S": "exp_scarcity_cue", "H": "exp_hero_visual"}


def _logit(df: pd.DataFrame, outcome: str, label: str) -> dict:
    d = df.rename(columns={v: k for k, v in FACTORS.items()})
    m = smf.logit(f"{outcome} ~ R * S * H", data=d).fit(disp=0)
    ci = m.conf_int()
    terms = []
    for name in m.params.index:
        terms.append({"term": name, "coef_log_odds": float(m.params[name]), "odds_ratio": float(np.exp(m.params[name])),
                      "ci_low": float(ci.loc[name, 0]), "ci_high": float(ci.loc[name, 1]),
                      "p_value": float(m.pvalues[name])})
    return {"outcome": label, "n": int(m.nobs), "terms": terms}


def cell_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(list(FACTORS.values()))
    out = g.agg(n=("booked", "size"), cvr=("booked", "mean"), ctr=("hero_clicked", "mean"),
                net_rev_per_session=("net_revenue_usd", "mean")).reset_index()
    out["cancel_rate"] = g.apply(lambda x: x.cancelled_later.sum() / max(x.booked.sum(), 1), include_groups=False).values
    return out


def additivity_test(df: pd.DataFrame) -> dict:
    """Compare the combined Risk+Scarcity effect with what independent (multiplicative / additive) effects predict."""
    d = df.groupby(["exp_risk_transparency", "exp_scarcity_cue"]).booked.agg(["sum", "count"])
    p = (d["sum"] / d["count"]).to_dict()
    p00, p10, p01, p11 = p[(0, 0)], p[(1, 0)], p[(0, 1)], p[(1, 1)]
    mult_pred = p00 * (p10 / p00) * (p01 / p00)
    add_pred = p00 + (p10 - p00) + (p01 - p00)
    # delta-method SE for the multiplicative interaction ratio (p11*p00)/(p10*p01) on the log scale
    se = np.sqrt(sum((1 - p[k]) / d.loc[k, "sum"] for k in p))
    log_ratio = np.log(p11 * p00 / (p10 * p01))
    return {"cvr": {"neither": p00, "risk_only": p10, "scarcity_only": p01, "both": p11},
            "predicted_both_additive": add_pred, "predicted_both_multiplicative": mult_pred,
            "interaction_ratio": float(np.exp(log_ratio)), "interaction_ratio_ci": [float(np.exp(log_ratio - 1.96 * se)), float(np.exp(log_ratio + 1.96 * se))],
            "super_additive": bool(p11 > add_pred), "super_multiplicative": bool(np.exp(log_ratio - 1.96 * se) > 1),
            "z": float(log_ratio / se)}


def guardrail_check(df: pd.DataFrame, max_cancel_increase: float = 0.06) -> dict:
    """Does Risk+Scarcity raise cancellations beyond the guardrail while keeping net revenue positive?"""
    both = df[(df.exp_risk_transparency == 1) & (df.exp_scarcity_cue == 1)]
    none = df[(df.exp_risk_transparency == 0) & (df.exp_scarcity_cue == 0)]
    cr = lambda x: x.cancelled_later.sum() / x.booked.sum()  # noqa: E731
    d_cancel = cr(both) - cr(none)
    d_rev = both.net_revenue_usd.mean() - none.net_revenue_usd.mean()
    return {"cancel_rate_both": float(cr(both)), "cancel_rate_none": float(cr(none)), "cancel_delta": float(d_cancel),
            "cancel_guardrail_ok": bool(d_cancel <= max_cancel_increase),
            "net_rev_per_session_both": float(both.net_revenue_usd.mean()),
            "net_rev_per_session_none": float(none.net_revenue_usd.mean()), "net_revenue_delta": float(d_rev),
            "net_revenue_positive": bool(d_rev > 0)}


def analyze_factorial(df: pd.DataFrame, max_cancel_increase: float = 0.06) -> dict:
    booked = df[df.booked == 1]
    return {"booking_model": _logit(df, "booked", "booked"),
            "click_model": _logit(df, "hero_clicked", "hero_clicked"),
            "cancellation_model": _logit(booked, "cancelled_later", "cancelled_later | booked"),
            "cells": cell_table(df).to_dict("records"), "additivity": additivity_test(df),
            "guardrail": guardrail_check(df, max_cancel_increase)}
