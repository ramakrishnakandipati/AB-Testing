"""Conjugate Beta-Binomial A/B analysis with GPU Monte Carlo."""
from __future__ import annotations

import numpy as np
import torch

from src.utils.gpu_backend import get_device, load_config, log_acceleration


def hdi(samples: torch.Tensor, mass: float = 0.95) -> tuple[float, float]:
    """Shortest interval containing `mass` of the samples (highest density interval)."""
    s, _ = torch.sort(samples)
    k = int(np.floor(mass * len(s)))
    widths = s[k:] - s[: len(s) - k]
    i = int(torch.argmin(widths))
    return float(s[i]), float(s[i + k])


def beta_binomial_ab(x_c: int, n_c: int, x_t: int, n_t: int, prior_alpha: float | None = None,
                     prior_beta: float | None = None, n_samples: int | None = None, seed: int = 0) -> dict:
    cfg = load_config()["bayesian"]
    a0 = cfg["prior_alpha"] if prior_alpha is None else prior_alpha
    b0 = cfg["prior_beta"] if prior_beta is None else prior_beta
    n_samples = n_samples or cfg["mc_samples"]
    log_acceleration("beta_binomial")
    dev = get_device()
    torch.manual_seed(seed)
    dc = torch.distributions.Beta(torch.tensor(a0 + x_c, device=dev, dtype=torch.float32),
                                  torch.tensor(b0 + n_c - x_c, device=dev, dtype=torch.float32))
    dt = torch.distributions.Beta(torch.tensor(a0 + x_t, device=dev, dtype=torch.float32),
                                  torch.tensor(b0 + n_t - x_t, device=dev, dtype=torch.float32))
    pc, pt = dc.sample((n_samples,)), dt.sample((n_samples,))
    diff, lift = pt - pc, (pt - pc) / pc
    zero = torch.zeros((), device=dev)
    return {
        "posterior_control": {"alpha": a0 + x_c, "beta": b0 + n_c - x_c, "mean": float(pc.mean()), "hdi95": hdi(pc)},
        "posterior_treatment": {"alpha": a0 + x_t, "beta": b0 + n_t - x_t, "mean": float(pt.mean()), "hdi95": hdi(pt)},
        "prob_treatment_beats_control": float((pt > pc).float().mean()),
        "expected_loss_choose_treatment": float(torch.maximum(pc - pt, zero).mean()),
        "expected_loss_choose_control": float(torch.maximum(pt - pc, zero).mean()),
        "diff_mean": float(diff.mean()), "diff_hdi95": hdi(diff),
        "relative_lift_mean": float(lift.mean()), "relative_lift_hdi95": hdi(lift),
        "n_samples": n_samples, "device": str(dev),
    }


def posterior_density_grid(x: int, n: int, a0: float = 1.0, b0: float = 1.0, points: int = 400):
    from scipy import stats
    a, b = a0 + x, b0 + n - x
    lo, hi = stats.beta.ppf([0.0005, 0.9995], a, b)
    grid = np.linspace(lo, hi, points)
    return grid, stats.beta.pdf(grid, a, b)
