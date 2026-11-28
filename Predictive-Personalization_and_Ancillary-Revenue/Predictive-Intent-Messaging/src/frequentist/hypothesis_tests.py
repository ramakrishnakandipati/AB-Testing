"""Frequentist tests per brand: two-proportion z, Fisher, Welch t, TOST ADR non-inferiority, delta-method and
Fieller relative-lift CIs (suited to very large lifts), and a GPU bootstrap of the CVR ratio."""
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


def tost_noninferiority(treat: np.ndarray, ctrl: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """One-sided non-inferiority on ADR (H0: mu_T - mu_C <= -margin) plus its TOST equivalence companion
    (H0: |diff| >= margin).  Non-inferiority is the claim THN needs: ADR must not erode by more than `margin`."""
    d = float(treat.mean() - ctrl.mean())
    se = float(np.sqrt(treat.var(ddof=1) / len(treat) + ctrl.var(ddof=1) / len(ctrl)))
    dfree = len(treat) + len(ctrl) - 2
    p_low = float(stats.t.sf((d + margin) / se, dfree))          # H0: d <= -margin
    p_high = float(stats.t.cdf((d - margin) / se, dfree))        # H0: d >= +margin
    crit = stats.t.ppf(1 - alpha, dfree)
    return {"diff": d, "se": se, "margin": margin, "p_noninferiority": p_low, "p_upper": p_high,
            "p_tost": float(max(p_low, p_high)), "ci90_low": float(d - crit * se), "ci90_high": float(d + crit * se),
            "noninferior": bool(p_low < alpha), "equivalent": bool(max(p_low, p_high) < alpha)}


def brand_block(g: pd.DataFrame, cfg: dict) -> dict:
    c1 = counts(g)
    b = {"srm": srm_from_df(g, cfg["experiment"]["srm_alert_p"]),
         "booking": {"z_test": two_proportion_z(*c1), "fisher": fisher_exact(*c1),
                     "delta_ci": relative_lift_delta_ci(*c1), "fieller_ci": fieller_ci(*c1),
                     "bootstrap": gpu_bootstrap_ratio(*c1, n_resamples=cfg["bootstrap"]["n_resamples"])}}
    t, c = g[(g.variant == 1) & (g.booked == 1)], g[(g.variant == 0) & (g.booked == 1)]
    b["adr"] = {"welch": welch_t(t.adr_usd.to_numpy(), c.adr_usd.to_numpy()),
                "tost": tost_noninferiority(t.adr_usd.to_numpy(), c.adr_usd.to_numpy(), cfg["adr"]["tost_margin_usd"],
                                            cfg["adr"]["noninferiority_alpha"])}
    b["bounce"] = two_proportion_z(*counts(g, "bounced"))
    tt, cc = g[g.variant == 1], g[g.variant == 0]
    b["net_revenue"] = welch_t(tt.net_revenue_usd.to_numpy(), cc.net_revenue_usd.to_numpy())
    b["ota_booking"] = two_proportion_z(*counts(g, "ota_booked"))
    b["by_channel"] = {}
    for ch, gg in g.groupby("referrer_channel"):
        cs = counts(gg)
        b["by_channel"][ch] = {"z_test": two_proportion_z(*cs), "fieller_ci": fieller_ci(*cs)}
    return b


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.hypothesis_tests")
    out: dict = {"srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"]), "brands": {}}
    for b, g in df.groupby("brand"):
        out["brands"][b] = bb = brand_block(g, cfg)
        z, f, t = bb["booking"]["z_test"], bb["booking"]["fieller_ci"], bb["adr"]["tost"]
        log.info("%s CVR %.3f%% -> %.3f%% (%+.1f%%) p=%.1e | Fieller [%.1f%%, %.1f%%] | dADR %+.2f noninferior=%s",
                 b, 100 * z["p_control"], 100 * z["p_treatment"], 100 * z["rel_lift"], z["p_value"],
                 100 * f["low"], 100 * f["high"], t["diff"], t["noninferior"])
    return out
