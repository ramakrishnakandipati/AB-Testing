"""Frequentist tests for the booking KPI: two-proportion z, Fisher's exact, Welch t (margin), delta-method and
Fieller relative-lift CIs (suited to very large lifts like +213%), and a GPU bootstrap of the CVR ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status
from src.utils.metrics import srm_from_df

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


def fisher_exact(x1: int, n1: int, x0: int, n0: int) -> dict:
    odds, p = stats.fisher_exact([[x1, n1 - x1], [x0, n0 - x0]])
    return {"odds_ratio": float(odds), "p_value": float(p)}


def welch_t(treat: np.ndarray, ctrl: np.ndarray) -> dict:
    t, p = stats.ttest_ind(treat, ctrl, equal_var=False)
    d = treat.mean() - ctrl.mean()
    se = np.sqrt(treat.var(ddof=1) / len(treat) + ctrl.var(ddof=1) / len(ctrl))
    return {"mean_control": float(ctrl.mean()), "mean_treatment": float(treat.mean()), "diff": float(d),
            "rel_lift": float(d / ctrl.mean()), "t": float(t), "p_value": float(p),
            "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se), "se": float(se)}


def relative_lift_delta_ci(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict:
    """Delta method on log(p1/p0): CI for the ratio R = p1/p0, reported as relative lift R-1."""
    p1, p0 = x1 / n1, x0 / n0
    se_log = np.sqrt((1 - p1) / (n1 * p1) + (1 - p0) / (n0 * p0))
    z = stats.norm.ppf(1 - alpha / 2)
    r = p1 / p0
    lo, hi = r * np.exp(-z * se_log), r * np.exp(z * se_log)
    # naive normal approximation on the relative lift itself (Wald on R) for contrast
    se_r = r * se_log
    return {"ratio": float(r), "rel_lift": float(r - 1), "delta_log_low": float(lo - 1), "delta_log_high": float(hi - 1),
            "naive_low": float(r - z * se_r - 1), "naive_high": float(r + z * se_r - 1)}


def fieller_ci(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict:
    """Fieller's theorem CI for R = p1/p0: solve (p1 - R p0)^2 = z^2 (v1 + R^2 v0) for R."""
    p1, p0 = x1 / n1, x0 / n0
    v1, v0 = p1 * (1 - p1) / n1, p0 * (1 - p0) / n0
    z2 = stats.norm.ppf(1 - alpha / 2) ** 2
    a = p0 ** 2 - z2 * v0
    b = -2 * p1 * p0
    c = p1 ** 2 - z2 * v1
    disc = b ** 2 - 4 * a * c
    if a <= 0 or disc < 0:
        return {"low": float("nan"), "high": float("nan"), "bounded": False}
    r1, r2 = (-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)
    return {"ratio": float(p1 / p0), "low": float(min(r1, r2) - 1), "high": float(max(r1, r2) - 1), "bounded": True}


def gpu_bootstrap_ratio(x1: int, n1: int, x0: int, n0: int, n_resamples: int = 10000, seed: int = 0) -> dict:
    """Parametric-free bootstrap of the CVR ratio: resample binomial counts on CUDA (exact for Bernoulli data)."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    p1 = torch.full((n_resamples,), x1 / n1, device=dev)
    p0 = torch.full((n_resamples,), x0 / n0, device=dev)
    b1 = torch.binomial(torch.full_like(p1, n1), p1, generator=g) / n1
    b0 = torch.binomial(torch.full_like(p0, n0), p0, generator=g) / n0
    r = (b1 / b0.clamp_min(1e-12) - 1).double().cpu().numpy()
    return {"n_resamples": n_resamples, "device": str(dev), "rel_lift_mean": float(r.mean()),
            "rel_lift_ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def counts(df: pd.DataFrame, col: str = "booked") -> tuple[int, int, int, int]:
    t, c = df[df.variant == 1], df[df.variant == 0]
    return int(t[col].sum()), len(t), int(c[col].sum()), len(c)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.hypothesis_tests")
    out: dict = {"srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"])}
    c1 = counts(df)
    out["booking"] = {"z_test": two_proportion_z(*c1), "fisher": fisher_exact(*c1),
                      "delta_ci": relative_lift_delta_ci(*c1), "fieller_ci": fieller_ci(*c1),
                      "bootstrap": gpu_bootstrap_ratio(*c1, n_resamples=cfg["bootstrap"]["n_resamples"])}
    t, c = df[df.variant == 1], df[df.variant == 0]
    s1, s0 = t[t.modal_shown == 1], c[c.modal_shown == 1]
    out["dismissal"] = two_proportion_z(int(s1.modal_dismissed_immediately.sum()), len(s1),
                                        int(s0.modal_dismissed_immediately.sum()), len(s0))
    out["bounce"] = two_proportion_z(*counts(df, "immediate_bounce"))
    out["modal_shown"] = two_proportion_z(*counts(df, "modal_shown"))
    out["net_margin"] = welch_t(t.net_margin_usd.to_numpy(), c.net_margin_usd.to_numpy())
    out["by_segment"] = {}
    for seg, g in df.groupby("audience_segment"):
        cs = counts(g)
        out["by_segment"][seg] = {"z_test": two_proportion_z(*cs), "fieller_ci": fieller_ci(*cs),
                                  "delta_ci": relative_lift_delta_ci(*cs)}
    b = out["booking"]
    log.info("CVR %.3f%% -> %.3f%% (%+.1f%%, x%.2f) z p=%.1e | Fieller [%.1f%%, %.1f%%] vs naive [%.1f%%, %.1f%%]",
             100 * b["z_test"]["p_control"], 100 * b["z_test"]["p_treatment"], 100 * b["z_test"]["rel_lift"],
             1 + b["z_test"]["rel_lift"], b["z_test"]["p_value"], 100 * b["fieller_ci"]["low"],
             100 * b["fieller_ci"]["high"], 100 * b["delta_ci"]["naive_low"], 100 * b["delta_ci"]["naive_high"])
    return out
