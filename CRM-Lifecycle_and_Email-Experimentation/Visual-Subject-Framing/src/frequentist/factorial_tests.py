"""Stage 2a - frequentist analysis of the 2x2 factorial (visual framing x subject-line copy).

SIMULATED data. Factors: visual_room (Room Hero vs Lifestyle) and copy_descriptive (Descriptive vs Vague); cells 2/3 are derived assumptions.
Contents: logit main effects + interaction (open / click / book), type-II ANOVA on revenue, two-proportion z-tests (cell vs control and
main effects, pooled over the other factor), a delta-method CTOR (clicks/opens) ratio test, relative lifts with CIs, per-property and
per-campaign breakdowns and an interaction contrast (additive and multiplicative).
Caveats: per-slice tests are exploratory (see multiple_testing); the revenue test relies on a heavy-tailed hurdle variable (Welch/OLS,
large n); CTOR conditions on opening, which copy changes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from src.utils.gpu_backend import get_logger

log = get_logger("factorial_tests")
METRICS = ("open", "ctr", "ctor", "cvr", "rpe")
METRIC_COL = {"open": "opened", "ctr": "clicked", "cvr": "booked", "rpe": "revenue_usd"}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _moments(a: pd.DataFrame, metric: str) -> dict:
    """Estimate and (delta-method) variance of the estimate for one group/metric."""
    n = len(a)
    if metric == "ctor":
        c, o = a.clicked.to_numpy(float), a.opened.to_numpy(float)
        no, nc = o.sum(), c.sum()
        r = nc / no if no else np.nan
        resid = c - r * o
        var_r = (resid @ resid) / max(n - 1, 1) * n / (no ** 2) if no else np.nan
        return {"n": n, "est": r, "var": var_r, "k": float(nc), "den": float(no)}
    y = a[METRIC_COL[metric]].to_numpy(float)
    return {"n": n, "est": y.mean(), "var": y.var(ddof=1) / n, "k": float(y.sum()), "den": n}


def compare(a1: pd.DataFrame, a0: pd.DataFrame, metric: str) -> dict:
    """Group a1 vs a0 on one metric: abs diff (CI, p) and relative lift (log-ratio delta CI).
    open/ctr/cvr: two-proportion z (pooled SE for p, unpooled for CI); ctor: delta-method ratio test; rpe: Welch z."""
    m1, m0 = _moments(a1, metric), _moments(a0, metric)
    d = m1["est"] - m0["est"]
    se = np.sqrt(m1["var"] + m0["var"])
    if metric in ("open", "ctr", "cvr"):
        p = (m1["k"] + m0["k"]) / (m1["n"] + m0["n"])
        se0 = np.sqrt(p * (1 - p) * (1 / m1["n"] + 1 / m0["n"]))
        z = d / se0 if se0 > 0 else np.nan
    else:
        z = d / se if se > 0 else np.nan
    pval = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    if m0["est"] > 0 and m1["est"] > 0:
        lse = np.sqrt(m1["var"] / m1["est"] ** 2 + m0["var"] / m0["est"] ** 2)
        lr = np.log(m1["est"] / m0["est"])
        rel, rel_ci = np.exp(lr) - 1, (np.exp(lr - 1.96 * lse) - 1, np.exp(lr + 1.96 * lse) - 1)
    else:
        rel, rel_ci = np.nan, (np.nan, np.nan)
    return {"metric": metric, "n1": m1["n"], "n0": m0["n"], "est1": m1["est"], "est0": m0["est"], "diff": d, "se": se,
            "ci": (d - 1.96 * se, d + 1.96 * se), "z": z, "p_value": pval, "rel_lift": rel, "rel_lift_ci": rel_ci}


def _fit_table(fit, logit: bool) -> dict:
    ci = fit.conf_int()
    out = {}
    for k in fit.params.index:
        out[k] = {"coef": fit.params[k], "se": fit.bse[k], "p_value": fit.pvalues[k], "ci": (ci.loc[k, 0], ci.loc[k, 1])}
        if logit:
            out[k]["odds_ratio"] = float(np.exp(fit.params[k]))
    return out


def logit_models(df: pd.DataFrame) -> dict:
    out = {}
    for name, col in (("open", "opened"), ("click", "clicked"), ("book", "booked")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[name] = _fit_table(smf.logit(f"{col} ~ visual_room * copy_descriptive", df).fit(disp=0), True)
    out["click_given_open"] = _fit_table(smf.logit("clicked ~ visual_room * copy_descriptive", df[df.opened == 1]).fit(disp=0), True)
    return out


def anova_revenue(df: pd.DataFrame) -> dict:
    fit = smf.ols("revenue_usd ~ visual_room * copy_descriptive", df).fit(cov_type="HC1")
    aov = sm.stats.anova_lm(smf.ols("revenue_usd ~ C(visual_room) * C(copy_descriptive)", df).fit(), typ=2)
    return {"ols": _fit_table(fit, False),
            "anova_type2": {k: {"sum_sq": r["sum_sq"], "df": r["df"], "F": r["F"], "p_value": r["PR(>F)"]} for k, r in aov.iterrows() if k != "Residual"}}


def cells_vs_control(df: pd.DataFrame) -> dict:
    ctrl = df[df.cell == 0]
    return {int(k): {m: compare(df[df.cell == k], ctrl, m) for m in METRICS} for k in (1, 2, 3)}


def main_effect_tests(df: pd.DataFrame) -> dict:
    """Room vs Lifestyle (pooled over copy) and Descriptive vs Vague (pooled over visual) on every metric."""
    return {"visual_room": {m: compare(df[df.visual_room == 1], df[df.visual_room == 0], m) for m in METRICS},
            "copy_descriptive": {m: compare(df[df.copy_descriptive == 1], df[df.copy_descriptive == 0], m) for m in METRICS}}


def interaction_contrast(df: pd.DataFrame) -> dict:
    """Additive contrast c3-c2-c1+c0 and multiplicative ratio-of-ratios (c3*c0)/(c1*c2) with delta-method CIs, per metric."""
    out = {}
    for m in METRICS:
        mm = [_moments(df[df.cell == k], m) for k in range(4)]
        e, v = np.array([x["est"] for x in mm]), np.array([x["var"] for x in mm])
        add, se = e[3] - e[2] - e[1] + e[0], np.sqrt(v.sum())
        lr, lse = np.log(e[3] * e[0] / (e[1] * e[2])), np.sqrt((v / e ** 2).sum())
        out[m] = {"additive": add, "additive_se": se, "additive_ci": (add - 1.96 * se, add + 1.96 * se),
                  "additive_p": 2 * stats.norm.sf(abs(add / se)), "ratio_of_ratios": float(np.exp(lr)),
                  "ratio_ci": (float(np.exp(lr - 1.96 * lse)), float(np.exp(lr + 1.96 * lse))),
                  "multiplicative_p": 2 * stats.norm.sf(abs(lr / lse)), "synergy": "super-additive" if add > 0 else "sub-additive"}
    return out


def slice_effects(df: pd.DataFrame, by: str | list[str]) -> dict:
    """Factor effects within each level of `by` (room on CTR/CTOR/CVR/RPE, descriptive on open/CTR, full vs control)."""
    out = {}
    for key, g in df.groupby(by, observed=True):
        key = "|".join(map(str, key)) if isinstance(key, tuple) else str(key)
        out[key] = {"n": len(g),
                    "room_vs_lifestyle": {m: compare(g[g.visual_room == 1], g[g.visual_room == 0], m) for m in ("ctr", "ctor", "cvr", "rpe")},
                    "descriptive_vs_vague": {m: compare(g[g.copy_descriptive == 1], g[g.copy_descriptive == 0], m) for m in ("open", "ctr")},
                    "full_vs_control": {m: compare(g[g.cell == 3], g[g.cell == 0], m) for m in METRICS}}
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    me, cc = main_effect_tests(df), cells_vs_control(df)
    prop, camp, pc = slice_effects(df, "property_name"), slice_effects(df, "campaign_type"), slice_effects(df, ["property_name", "campaign_type"])
    slices = list(prop.values()) + list(camp.values()) + list(pc.values())
    room_ok = all(s["room_vs_lifestyle"][m]["diff"] > 0 for s in slices for m in ("ctr", "ctor"))
    copy_ok = all(s["descriptive_vs_vague"]["open"]["diff"] > 0 for s in slices)
    lg = logit_models(df)
    c = [df[df.cell == k].clicked.mean() for k in range(4)]
    res = {
        "alpha": cfg["experiment"]["alpha"],
        "logit": lg, "revenue": anova_revenue(df), "cells_vs_control": cc, "main_effects": me,
        "interaction": interaction_contrast(df), "by_property": prop, "by_campaign": camp, "by_property_campaign": pc,
        "headline": {
            "open_lift_descriptive_rel": me["copy_descriptive"]["open"]["rel_lift"], "open_lift_ci": me["copy_descriptive"]["open"]["rel_lift_ci"],
            "open_lift_descriptive_p": me["copy_descriptive"]["open"]["p_value"],
            "room_ctr_rel_lift": me["visual_room"]["ctr"]["rel_lift"], "room_ctr_ci": me["visual_room"]["ctr"]["rel_lift_ci"],
            "room_ctor_rel_lift": me["visual_room"]["ctor"]["rel_lift"], "room_ctor_ci": me["visual_room"]["ctor"]["rel_lift_ci"],
            "room_ctor_p": me["visual_room"]["ctor"]["p_value"],
            "full_vs_control_ctr_rel": cc[3]["ctr"]["rel_lift"], "full_vs_control_ctr_ci": cc[3]["ctr"]["rel_lift_ci"],
            "full_vs_control_rpe_rel": cc[3]["rpe"]["rel_lift"], "full_vs_control_rpe_ci": cc[3]["rpe"]["rel_lift_ci"],
            "full_vs_control_cvr_rel": cc[3]["cvr"]["rel_lift"],
            "ctr_interaction_additive_pp": (c[3] - c[2] - c[1] + c[0]) * 100,
            "room_beats_lifestyle_everywhere": bool(room_ok), "descriptive_beats_vague_open_everywhere": bool(copy_ok),
            "logit_open_copy_p": lg["open"]["copy_descriptive"]["p_value"],
            "logit_open_interaction_p": lg["open"]["visual_room:copy_descriptive"]["p_value"],
            "logit_ctor_interaction_p": lg["click_given_open"]["visual_room:copy_descriptive"]["p_value"],
        },
        "caveats": ["SIMULATED data; cells 2 and 3 are derived assumptions, not user data.",
                    "Per-property/campaign tests are exploratory and not multiplicity-adjusted here (see multiple_testing).",
                    "Revenue is a heavy-tailed hurdle variable; Welch/HC1 z-tests rely on the large sample.",
                    "CTOR conditions on opening, a post-treatment variable that copy changes."],
    }
    return _clean(res)
