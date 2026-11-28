"""GPU Monte Carlo conjugate Beta-Binomial analysis of the booking rate: P(segmented > blanket), expected loss,
relative-lift credible interval, overall and per audience segment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bayesian.beta_binomial")


def posterior_compare(x1: int, n1: int, x0: int, n0: int, n_draws: int = 2_000_000, prior: tuple = (1.0, 1.0),
                      seed: int = 0, chunk: int = 1_000_000) -> dict:
    """Beta(a+x, b+n-x) posteriors; Monte Carlo on CUDA (torch Beta sampler)."""
    dev = get_device()
    torch.manual_seed(seed)
    a, b = prior
    d1 = torch.distributions.Beta(torch.tensor(a + x1, device=dev, dtype=torch.float64),
                                  torch.tensor(b + n1 - x1, device=dev, dtype=torch.float64))
    d0 = torch.distributions.Beta(torch.tensor(a + x0, device=dev, dtype=torch.float64),
                                  torch.tensor(b + n0 - x0, device=dev, dtype=torch.float64))
    gt, loss_t, loss_c, rels = 0.0, 0.0, 0.0, []
    done = 0
    while done < n_draws:
        m = min(chunk, n_draws - done)
        s1, s0 = d1.sample((m,)), d0.sample((m,))
        gt += float((s1 > s0).sum())
        loss_t += float(torch.clamp(s0 - s1, min=0).sum())      # expected loss of choosing treatment
        loss_c += float(torch.clamp(s1 - s0, min=0).sum())      # expected loss of choosing control
        rels.append((s1 / s0 - 1).float().cpu())
        done += m
    rel = torch.cat(rels).numpy()
    return {"p_control": x0 / n0, "p_treatment": x1 / n1, "prob_treatment_better": gt / n_draws,
            "expected_loss_choose_treatment": loss_t / n_draws, "expected_loss_choose_control": loss_c / n_draws,
            "rel_lift_mean": float(rel.mean()), "rel_lift_median": float(np.median(rel)),
            "rel_lift_ci95": [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))],
            "n_draws": n_draws, "device": str(dev)}


def posterior_curves(x1: int, n1: int, x0: int, n0: int, points: int = 120) -> dict:
    """Small grid pdf of both posteriors for plotting."""
    lo = min(stats.beta.ppf(0.0005, 1 + x0, 1 + n0 - x0), stats.beta.ppf(0.0005, 1 + x1, 1 + n1 - x1))
    hi = max(stats.beta.ppf(0.9995, 1 + x0, 1 + n0 - x0), stats.beta.ppf(0.9995, 1 + x1, 1 + n1 - x1))
    grid = np.linspace(lo, hi, points)
    return {"grid": grid.round(6).tolist(),
            "pdf_control": stats.beta.pdf(grid, 1 + x0, 1 + n0 - x0).round(3).tolist(),
            "pdf_treatment": stats.beta.pdf(grid, 1 + x1, 1 + n1 - x1).round(3).tolist()}


def _counts(g: pd.DataFrame) -> tuple[int, int, int, int]:
    t, c = g[g.variant == 1], g[g.variant == 0]
    return int(t.booked.sum()), len(t), int(c.booked.sum()), len(c)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.beta_binomial")
    n = cfg["bayesian"]["n_draws"]
    c = _counts(df)
    out = {"overall": posterior_compare(*c, n_draws=n), "curves": posterior_curves(*c), "by_segment": {}}
    for i, (seg, g) in enumerate(df.groupby("audience_segment")):
        out["by_segment"][seg] = posterior_compare(*_counts(g), n_draws=max(n // 2, 100_000), seed=i + 1)
    o = out["overall"]
    log.info("P(segmented > blanket)=%.4f | expected loss (ship treatment)=%.2e | rel lift %.1f%% CI [%.1f%%, %.1f%%]",
             o["prob_treatment_better"], o["expected_loss_choose_treatment"], 100 * o["rel_lift_mean"],
             100 * o["rel_lift_ci95"][0], 100 * o["rel_lift_ci95"][1])
    return out
