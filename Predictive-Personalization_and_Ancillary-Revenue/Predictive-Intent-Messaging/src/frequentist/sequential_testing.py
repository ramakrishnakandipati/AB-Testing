"""Continuous monitoring (Stats-Engine style): mSPRT always-valid p-values / confidence sequences and
O'Brien-Fleming alpha spending, applied to the booking-rate difference with daily looks."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("frequentist.sequential_testing")


def msprt_lambda(diff: float, var_diff: float, tau2: float) -> float:
    """Gaussian-mixture likelihood ratio for H0: delta=0 with mixing prior N(0, tau2)."""
    expo = min(tau2 * diff ** 2 / (2 * var_diff * (var_diff + tau2)), 700.0)
    return float(np.sqrt(var_diff / (var_diff + tau2)) * np.exp(expo))


def msprt_conf_seq(diff: float, var_diff: float, tau2: float, alpha: float = 0.05) -> tuple[float, float]:
    r = np.sqrt(var_diff * (var_diff + tau2) / tau2 * (2 * np.log(1 / alpha) + np.log((var_diff + tau2) / var_diff)))
    return float(diff - r), float(diff + r)


def obf_spending(t: float, alpha: float = 0.05) -> float:
    return float(2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)))


@lru_cache(maxsize=16)
def obf_constant(n_looks: int, alpha: float = 0.05, sims: int = 400000) -> float:
    """c such that |Z_k| > c / sqrt(k/K) at any of K equally spaced looks has probability alpha (Monte Carlo)."""
    rng = np.random.default_rng(12345)
    s = np.cumsum(rng.standard_normal((sims, n_looks)), axis=1)
    return float(np.quantile(np.abs(s).max(axis=1) / np.sqrt(n_looks), 1 - alpha))


def obf_boundary(t: float, alpha: float = 0.05, n_looks: int = 21) -> float:
    """O'Brien-Fleming boundary c/sqrt(t) with c calibrated for discrete looks (c -> 1.96 as K -> 1)."""
    return float(obf_constant(n_looks, alpha) / np.sqrt(t))


def monitor(df: pd.DataFrame, col: str, n_looks: int, tau2: float, alpha: float = 0.05) -> dict:
    looks, p_av = [], 1.0
    for k in range(1, n_looks + 1):
        g = df[df.day <= k]
        a, b = g[g.variant == 1][col].to_numpy(float), g[g.variant == 0][col].to_numpy(float)
        d = a.mean() - b.mean()
        var = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
        lam = msprt_lambda(d, var, tau2)
        p_av = min(p_av, 1.0 / lam)
        lo, hi = msprt_conf_seq(d, var, tau2, alpha)
        z, t = d / np.sqrt(var), k / n_looks
        looks.append({"day": k, "n": int(len(g)), "diff": float(d), "z": float(z), "lambda": float(lam),
                      "p_always_valid": float(p_av), "cs_low": lo, "cs_high": hi,
                      "obf_boundary": obf_boundary(t, alpha, n_looks), "alpha_spent": obf_spending(t, alpha),
                      "naive_p": float(2 * stats.norm.sf(abs(z)))})
    stop_m = next((lk["day"] for lk in looks if lk["p_always_valid"] < alpha), None)
    stop_o = next((lk["day"] for lk in looks if abs(lk["z"]) > lk["obf_boundary"]), None)
    return {"looks": looks, "msprt_stop_day": stop_m, "obf_stop_day": stop_o}


def aa_type1_rate(n: int = 20000, n_looks: int = 21, base_rate: float = 0.03, sd_frac: float = 0.1, sims: int = 300,
                  alpha: float = 0.05, seed: int = 0) -> dict:
    """Empirical false-positive rate under A/A: naive daily peeking vs mSPRT vs O'Brien-Fleming."""
    rng = np.random.default_rng(seed)
    tau2 = (sd_frac * np.sqrt(base_rate * (1 - base_rate))) ** 2
    naive = msp = obf = 0
    for _ in range(sims):
        df = pd.DataFrame({"y": (rng.random(n) < base_rate).astype(float), "variant": (rng.random(n) < 0.5).astype(int),
                           "day": rng.integers(1, n_looks + 1, n)})
        r = monitor(df, "y", n_looks, tau2, alpha)
        naive += any(lk["naive_p"] < alpha for lk in r["looks"])
        msp += r["msprt_stop_day"] is not None
        obf += r["obf_stop_day"] is not None
    return {"naive_peeking": naive / sims, "msprt": msp / sims, "obf": obf / sims, "sims": sims}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.sequential_testing")
    s, alpha = cfg["sequential"], cfg["experiment"]["alpha"]
    out: dict = {}
    for b, g in df.groupby("brand"):
        tau2 = (s["mixing_sd_frac"] * g.booked.std()) ** 2
        out[b] = {"booked": monitor(g, "booked", s["n_looks"], tau2, alpha), "tau2": float(tau2)}
        log.info("%s booking: mSPRT stop day %s | OBF stop day %s", b, out[b]["booked"]["msprt_stop_day"],
                 out[b]["booked"]["obf_stop_day"])
    out["aa_type1"] = aa_type1_rate(n_looks=s["n_looks"], sd_frac=s["mixing_sd_frac"], alpha=alpha)
    log.info("A/A false-positive rates: %s", out["aa_type1"])
    return out
