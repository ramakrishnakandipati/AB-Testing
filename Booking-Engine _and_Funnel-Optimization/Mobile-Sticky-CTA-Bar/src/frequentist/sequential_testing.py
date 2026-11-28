"""Continuous monitoring (AB Tasty style): mSPRT always-valid p-values and O'Brien-Fleming alpha spending."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("frequentist.sequential_testing")


def msprt_lambda(diff: float, var_diff: float, tau2: float) -> float:
    """Gaussian-mixture likelihood ratio for H0: delta=0 with mixing prior N(0, tau2)."""
    return float(np.sqrt(var_diff / (var_diff + tau2)) * np.exp(tau2 * diff ** 2 / (2 * var_diff * (var_diff + tau2))))


def obf_spending(t: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming-type cumulative alpha spent at information fraction t."""
    return float(2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)))


def obf_boundary(t: float, alpha: float = 0.05) -> float:
    """Classical OBF z boundary z_{alpha/2}/sqrt(t)."""
    return float(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t))


def monitor(df: pd.DataFrame, col: str, n_looks: int, tau2: float, alpha: float = 0.05) -> dict:
    """Run daily looks on cumulative data. Returns per-look z, mSPRT always-valid p, and OBF boundary."""
    looks = []
    p_av = 1.0
    for k in range(1, n_looks + 1):
        g = df[df.day <= k]
        a, b = g[g.variant == 1][col].to_numpy(float), g[g.variant == 0][col].to_numpy(float)
        d = a.mean() - b.mean()
        var = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
        lam = msprt_lambda(d, var, tau2)
        p_av = min(p_av, 1.0 / lam)                       # always-valid p-value is a running minimum
        z = d / np.sqrt(var)
        t = k / n_looks
        looks.append({"day": k, "n": int(len(g)), "diff": float(d), "z": float(z), "lambda": float(lam),
                      "p_always_valid": float(p_av), "obf_boundary": obf_boundary(t, alpha),
                      "alpha_spent": obf_spending(t, alpha), "naive_p": float(2 * stats.norm.sf(abs(z)))})
    stop_m = next((l["day"] for l in looks if l["p_always_valid"] < alpha), None)
    stop_o = next((l["day"] for l in looks if abs(l["z"]) > l["obf_boundary"]), None)
    return {"looks": looks, "msprt_stop_day": stop_m, "obf_stop_day": stop_o}


def aa_type1_rate(n: int = 20000, n_looks: int = 14, tau2: float = 0.0004, p: float = 0.05,
                  sims: int = 300, alpha: float = 0.05, seed: int = 0) -> dict:
    """Empirical false-positive rate under A/A for peeking-with-naive-z vs mSPRT vs OBF."""
    rng = np.random.default_rng(seed)
    naive = msp = obf = 0
    for _ in range(sims):
        y = rng.random(n) < p
        w = rng.random(n) < 0.5
        day = rng.integers(1, n_looks + 1, n)
        df = pd.DataFrame({"y": y.astype(float), "variant": w.astype(int), "day": day})
        r = monitor(df, "y", n_looks, tau2, alpha)
        naive += any(l["naive_p"] < alpha for l in r["looks"])
        msp += r["msprt_stop_day"] is not None
        obf += r["obf_stop_day"] is not None
    return {"naive_peeking": naive / sims, "msprt": msp / sims, "obf": obf / sims, "sims": sims}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.sequential_testing")
    s, alpha = cfg["sequential"], cfg["experiment"]["alpha"]
    out = {col: monitor(df, col, s["n_looks"], s["mixing_variance"], alpha)
           for col in ["cta_clicked", "registration_started", "lower_funnel_completed"]}
    out["aa_type1"] = aa_type1_rate(sims=150, tau2=s["mixing_variance"], alpha=alpha)
    for col in ["cta_clicked", "registration_started", "lower_funnel_completed"]:
        log.info("%s: mSPRT stop day %s | OBF stop day %s", col, out[col]["msprt_stop_day"], out[col]["obf_stop_day"])
    return out
