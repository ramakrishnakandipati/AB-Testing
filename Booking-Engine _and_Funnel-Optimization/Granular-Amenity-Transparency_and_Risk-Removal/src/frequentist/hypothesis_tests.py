"""Two-proportion z, Welch t, Mann-Whitney U and GPU CUPED variance reduction."""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, log_acceleration


def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se0 if se0 > 0 else 0.0
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    d = p_t - p_c
    return {"p_control": float(p_c), "p_treatment": float(p_t), "diff": float(d),
            "relative_lift": float(d / p_c) if p_c else float("nan"),
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z))),
            "ci_low": float(d - zc * se), "ci_high": float(d + zc * se)}


def welch_ttest(y_c: np.ndarray, y_t: np.ndarray, alpha: float = 0.05) -> dict:
    y_c, y_t = np.asarray(y_c, float), np.asarray(y_t, float)
    d = y_t.mean() - y_c.mean()
    vc, vt = y_c.var(ddof=1) / len(y_c), y_t.var(ddof=1) / len(y_t)
    se = np.sqrt(vc + vt)
    dof = (vc + vt) ** 2 / (vc ** 2 / (len(y_c) - 1) + vt ** 2 / (len(y_t) - 1))
    t = d / se
    tc = stats.t.ppf(1 - alpha / 2, dof)
    return {"diff": float(d), "t": float(t), "dof": float(dof), "se": float(se),
            "p_value": float(2 * stats.t.sf(abs(t), dof)), "ci_low": float(d - tc * se), "ci_high": float(d + tc * se)}


def mann_whitney(y_c: np.ndarray, y_t: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(y_t, y_c, alternative="two-sided")
    return {"U": float(u), "p_value": float(p), "rank_biserial": float(2 * u / (len(y_c) * len(y_t)) - 1)}


def cuped_adjust(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (y_adj, theta, variance_reduction). theta = Cov(Y,X)/Var(X), computed on GPU tensors.

    X must be pre-experiment (independent of treatment); centring keeps the mean unchanged.
    """
    dev = get_device()
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float64, device=dev)
    xt = torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)
    xc = xt - xt.mean()
    theta = (((yt - yt.mean()) * xc).mean() / xc.var(unbiased=False)).item()
    y_adj = yt - theta * xc
    vr = 1.0 - (y_adj.var() / yt.var()).item()
    return y_adj.cpu().numpy(), float(theta), float(vr)


def cuped_ab_test(y_c, x_c, y_t, x_t, alpha: float = 0.05) -> dict:
    """Welch test before and after CUPED. theta is estimated on pooled data (valid under randomisation)."""
    log_acceleration("cuped")
    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    y_adj, theta, vr = cuped_adjust(y, x)
    n_c = len(y_c)
    raw = welch_ttest(y_c, y_t, alpha)
    adj = welch_ttest(y_adj[:n_c], y_adj[n_c:], alpha)
    return {"theta": theta, "variance_reduction": vr, "raw": raw, "cuped": adj,
            "ci_width_ratio": (adj["ci_high"] - adj["ci_low"]) / (raw["ci_high"] - raw["ci_low"])}
