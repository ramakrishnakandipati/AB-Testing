"""Stage 2c - sequential monitoring over the 21 send-day looks.

  * mSPRT (mixture SPRT, Gaussian mixing N(0, tau^2) on the effect): always-valid p-value, e-value and confidence sequence.
  * O'Brien-Fleming group-sequential boundary c / sqrt(t_k), c solved by GPU Monte Carlo of Brownian motion at the looks,
    plus the Lan-DeMets alpha-spending function for reference.
  * A/A study: false-positive rate of naive peeking (|z| > 1.96 at any look) vs mSPRT vs OBF.

Effects are on the difference-of-proportions scale; the estimator variance is V = pbar(1-pbar)(1/n1 + 1/n0).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("frequentist.sequential_testing")
ARM = M.ARM


# ---------------------------------------------------------------------------------------------------------------
# core formulas (vectorised over any leading dims)
# ---------------------------------------------------------------------------------------------------------------
def msprt_log_lambda(theta: torch.Tensor, V: torch.Tensor, tau2: torch.Tensor | float) -> torch.Tensor:
    """log of the Gaussian-mixture likelihood ratio for H0: theta = 0 given estimate theta ~ N(., V)."""
    tau2 = torch.as_tensor(tau2, dtype=theta.dtype, device=theta.device)
    return 0.5 * torch.log(V / (V + tau2)) + theta ** 2 * tau2 / (2 * V * (V + tau2))


def msprt_cs_halfwidth(V: torch.Tensor, tau2: torch.Tensor | float, alpha: float) -> torch.Tensor:
    tau2 = torch.as_tensor(tau2, dtype=V.dtype, device=V.device)
    return torch.sqrt(V * (V + tau2) / tau2 * (2 * np.log(1 / alpha) + torch.log((V + tau2) / V)))


@lru_cache(maxsize=32)
def obf_constant(t_frac: tuple[float, ...], alpha: float, n_sim: int = 400_000, seed: int = 7) -> float:
    """c such that P(max_k |B(t_k)| >= c) = alpha under H0 (|Z_k| >= c / sqrt(t_k) is then the OBF rejection rule)."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    t = torch.tensor(t_frac, device=dev, dtype=torch.float64)
    dt = torch.diff(t, prepend=torch.zeros(1, device=dev, dtype=torch.float64))
    inc = torch.randn(n_sim, len(t), generator=g, device=dev, dtype=torch.float64) * dt.sqrt()
    mx = inc.cumsum(1).abs().max(1).values
    return float(torch.quantile(mx, 1 - alpha))


def obf_spending(t: np.ndarray, alpha: float) -> np.ndarray:
    """Lan-DeMets O'Brien-Fleming-type cumulative alpha spent at information fraction t."""
    return 2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(np.clip(t, 1e-9, 1)))


def _looks(k1, n1, k0, n0):
    """z (pooled), estimate theta and variance V of the difference from cumulative counts."""
    p1, p0 = k1 / n1.clamp_min(1), k0 / n0.clamp_min(1)
    pbar = (k1 + k0) / (n1 + n0).clamp_min(1)
    V = (pbar * (1 - pbar) * (1 / n1.clamp_min(1) + 1 / n0.clamp_min(1))).clamp_min(1e-18)
    theta = p1 - p0
    return theta / V.sqrt(), theta, V, pbar


def _tau2(pbar_final: torch.Tensor, frac: float) -> torch.Tensor:
    """Mixing variance: (frac * sd of one Bernoulli at the final pooled rate)^2."""
    return (frac * (pbar_final * (1 - pbar_final)).sqrt()) ** 2


def _cum_counts(d: pd.DataFrame, col: str, n_days: int, dev: torch.device) -> tuple[torch.Tensor, ...]:
    day = torch.as_tensor(d.send_day.to_numpy(), device=dev) - 1
    y = torch.as_tensor(d[col].to_numpy(dtype=np.float64), device=dev)
    a = torch.as_tensor(d[ARM].to_numpy(), device=dev) == 1
    def cum(mask, weights):
        return torch.bincount(day[mask], weights=weights[mask], minlength=n_days).double().cumsum(0)
    ones = torch.ones_like(y)
    return cum(a, y), cum(a, ones), cum(~a, y), cum(~a, ones)


# ---------------------------------------------------------------------------------------------------------------
# per metric
# ---------------------------------------------------------------------------------------------------------------
def monitor(d: pd.DataFrame, col: str, cfg: dict) -> dict:
    dev = get_device()
    alpha, frac, n_days = cfg["experiment"]["alpha"], cfg["sequential"]["mixing_sd_frac"], cfg["sequential"]["n_looks"]
    k1, n1, k0, n0 = _cum_counts(d, col, n_days, dev)
    z, theta, V, pbar = _looks(k1, n1, k0, n0)
    tau2 = _tau2(pbar[-1], frac)
    loglam = msprt_log_lambda(theta, V, tau2)
    p_av = torch.cummin(torch.exp(-loglam).clamp(max=1.0), 0).values                 # always-valid p-value
    hw = msprt_cs_halfwidth(V, tau2, alpha)
    t_frac = ((n1 + n0) / (n1[-1] + n0[-1])).cpu().numpy()
    c = obf_constant(tuple(np.round(t_frac, 6)), alpha)
    bound = c / np.sqrt(t_frac)
    zc, p_av_n = z.cpu().numpy(), p_av.cpu().numpy()
    first = lambda m: int(np.argmax(m) + 1) if m.any() else None                    # noqa: E731
    return {"days": list(range(1, n_days + 1)), "z": zc.tolist(), "theta": theta.cpu().numpy().tolist(),
            "p_always_valid": p_av_n.tolist(), "e_value_final": float(torch.exp(loglam[-1]).item()),
            "cs_lower": (theta - hw).cpu().numpy().tolist(), "cs_upper": (theta + hw).cpu().numpy().tolist(),
            "info_fraction": t_frac.tolist(), "obf_bound": bound.tolist(), "obf_c": c,
            "obf_alpha_spent": obf_spending(t_frac, alpha).tolist(),
            "stop_day_msprt": first(p_av_n < alpha), "stop_day_obf": first(np.abs(zc) >= bound),
            "stop_day_naive_peek": first(np.abs(zc) >= stats.norm.ppf(1 - alpha / 2)),
            "final_z": float(zc[-1]), "final_p_always_valid": float(p_av_n[-1])}


def aa_study(d: pd.DataFrame, col: str, cfg: dict, n_rep: int = 600) -> dict:
    """Type-I error under the null: random A/A splits of the CONTROL arm monitored at every look."""
    dev = get_device()
    alpha, frac, n_days = cfg["experiment"]["alpha"], cfg["sequential"]["mixing_sd_frac"], cfg["sequential"]["n_looks"]
    c_rows = d[d[ARM] == 0]
    y = torch.as_tensor(c_rows[col].to_numpy(dtype=np.float32), device=dev)
    day = torch.as_tensor(c_rows.send_day.to_numpy(), device=dev) - 1
    onehot = torch.nn.functional.one_hot(day, n_days).float()                           # (n, days)
    g = torch.Generator(device=dev).manual_seed(cfg["experiment"]["seed"] + 5)
    A = (torch.rand(n_rep, len(y), generator=g, device=dev) < 0.5).float()
    k1, n1 = (A * y) @ onehot, A @ onehot
    k0, n0 = ((1 - A) * y) @ onehot, (1 - A) @ onehot
    k1, n1, k0, n0 = (x.double().cumsum(1) for x in (k1, n1, k0, n0))
    z, theta, V, pbar = _looks(k1, n1, k0, n0)
    tau2 = _tau2(pbar[:, -1:], frac)
    p_av = torch.cummin(torch.exp(-msprt_log_lambda(theta, V, tau2)).clamp(max=1.0), 1).values
    t_frac = ((n1 + n0) / (n1[:, -1:] + n0[:, -1:])).mean(0).cpu().numpy()
    c = obf_constant(tuple(np.round(t_frac, 6)), alpha)
    zc = z.abs().cpu().numpy()
    naive = (zc >= stats.norm.ppf(1 - alpha / 2)).any(1).mean()
    obf = (zc >= (c / np.sqrt(t_frac))[None]).any(1).mean()
    ms = (p_av < alpha).any(1).float().mean().item()
    fixed = (zc[:, -1] >= stats.norm.ppf(1 - alpha / 2)).mean()
    return {"n_replicates": n_rep, "alpha": alpha, "fixed_horizon_fpr": float(fixed), "naive_peeking_fpr": float(naive),
            "obf_fpr": float(obf), "msprt_fpr": float(ms)}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res: dict = {"tiers": {}}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if d.empty:
            continue
        cols = {"open": "opened", "ctr": "clicked", "primary": D.PRIMARY[tier], "unsub": "unsubscribed"}
        res["tiers"][tier] = {"monitor": {k: monitor(d, c, cfg) for k, c in cols.items()},
                              "aa": {k: aa_study(d, c, cfg) for k, c in (("open", "opened"), ("ctr", "clicked"))}}
    return res
