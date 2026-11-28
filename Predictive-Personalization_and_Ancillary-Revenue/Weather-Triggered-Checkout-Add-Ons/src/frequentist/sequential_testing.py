"""Continuous monitoring (Optimizely Stats Engine style): mSPRT always-valid p-values/confidence sequences
and O'Brien-Fleming alpha spending, applied to AOV on completed orders."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status
from src.utils.metrics import PRIMARY, completed_orders

log = get_logger("frequentist.sequential_testing")


def msprt_lambda(diff: float, var_diff: float, tau2: float) -> float:
    """Gaussian-mixture likelihood ratio for H0: delta=0 with mixing prior N(0, tau2)."""
    return float(np.sqrt(var_diff / (var_diff + tau2)) * np.exp(min(tau2 * diff ** 2 / (2 * var_diff * (var_diff + tau2)), 700.0)))


def msprt_conf_seq(diff: float, var_diff: float, tau2: float, alpha: float = 0.05) -> tuple[float, float]:
    """Always-valid (1-alpha) confidence sequence for the mean difference under the Gaussian mixture."""
    r = np.sqrt(var_diff * (var_diff + tau2) / tau2 * (2 * np.log(1 / alpha) + np.log((var_diff + tau2) / var_diff)))
    return float(diff - r), float(diff + r)


def obf_spending(t: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming-type cumulative alpha spent at information fraction t."""
    return float(2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)))


def obf_boundary(t: float, alpha: float = 0.05) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t))


def monitor(df: pd.DataFrame, col: str, n_looks: int, tau2: float, alpha: float = 0.05) -> dict:
    """Daily looks on cumulative data: z, mSPRT always-valid p, confidence sequence and OBF boundary."""
    looks, p_av = [], 1.0
    for k in range(1, n_looks + 1):
        g = df[df.day <= k]
        a, b = g[g.variant == 1][col].to_numpy(float), g[g.variant == 0][col].to_numpy(float)
        d = a.mean() - b.mean()
        var = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
        lam = msprt_lambda(d, var, tau2)
        p_av = min(p_av, 1.0 / lam)                       # always-valid p-value = running minimum
        lo, hi = msprt_conf_seq(d, var, tau2, alpha)
        z, t = d / np.sqrt(var), k / n_looks
        looks.append({"day": k, "n": int(len(g)), "diff": float(d), "z": float(z), "lambda": float(lam),
                      "p_always_valid": float(p_av), "cs_low": lo, "cs_high": hi,
                      "obf_boundary": obf_boundary(t, alpha), "alpha_spent": obf_spending(t, alpha),
                      "naive_p": float(2 * stats.norm.sf(abs(z)))})
    stop_m = next((l["day"] for l in looks if l["p_always_valid"] < alpha), None)
    stop_o = next((l["day"] for l in looks if abs(l["z"]) > l["obf_boundary"]), None)
    return {"looks": looks, "msprt_stop_day": stop_m, "obf_stop_day": stop_o}


def aa_type1_rate(n: int = 8000, n_looks: int = 14, sd_frac: float = 0.1, sims: int = 200, alpha: float = 0.05,
                  seed: int = 0) -> dict:
    """Empirical false-positive rate under A/A for naive peeking vs mSPRT vs OBF (skewed lognormal AOV)."""
    rng = np.random.default_rng(seed)
    naive = msp = obf = 0
    for _ in range(sims):
        y = np.exp(rng.normal(5.5, 0.6, n))
        df = pd.DataFrame({"y": y, "variant": (rng.random(n) < 0.5).astype(int), "day": rng.integers(1, n_looks + 1, n)})
        r = monitor(df, "y", n_looks, (sd_frac * y.std()) ** 2, alpha)
        naive += any(l["naive_p"] < alpha for l in r["looks"])
        msp += r["msprt_stop_day"] is not None
        obf += r["obf_stop_day"] is not None
    return {"naive_peeking": naive / sims, "msprt": msp / sims, "obf": obf / sims, "sims": sims}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.sequential_testing")
    s, alpha = cfg["sequential"], cfg["experiment"]["alpha"]
    d = completed_orders(df)
    tau2 = (s["mixing_sd_frac"] * d[PRIMARY].std()) ** 2
    out = {"aov": monitor(d, PRIMARY, s["n_looks"], tau2, alpha), "tau2": float(tau2)}
    out["aa_type1"] = aa_type1_rate(n_looks=s["n_looks"], sd_frac=s["mixing_sd_frac"], alpha=alpha)
    log.info("AOV: mSPRT stop day %s | OBF stop day %s | A/A false-positive: %s", out["aov"]["msprt_stop_day"],
             out["aov"]["obf_stop_day"], out["aa_type1"])
    return out
