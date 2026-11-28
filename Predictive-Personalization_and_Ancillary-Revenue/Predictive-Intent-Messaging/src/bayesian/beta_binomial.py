"""GPU Monte Carlo Bayesian readout per brand: conjugate Beta-Binomial for the booking rate (P(T>C), expected loss,
lift posterior + 95% HDI) and a Normal-Normal posterior for ADR (P(ADR preserved within the -$2 margin))."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bayesian.beta_binomial")


def hdi(x: np.ndarray, mass: float = 0.95) -> list[float]:
    """Narrowest interval containing `mass` of the samples."""
    x = np.sort(x)
    k = int(np.floor(mass * len(x)))
    w = x[k:] - x[: len(x) - k]
    i = int(np.argmin(w))
    return [float(x[i]), float(x[i + k])]


def adr_posterior(treat: np.ndarray, ctrl: np.ndarray, margin: float = 2.0, n_draws: int = 1_000_000,
                  seed: int = 0) -> dict:
    """Normal-Normal (flat prior) posterior on mean ADR per arm: dADR ~ N(mean diff, se^2) on the GPU.
    P(ADR preserved) = P(dADR > -margin); also P(dADR >= 0)."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    m1, m0 = float(treat.mean()), float(ctrl.mean())
    s1, s0 = float(treat.std(ddof=1) / np.sqrt(len(treat))), float(ctrl.std(ddof=1) / np.sqrt(len(ctrl)))
    d = (torch.randn(n_draws, generator=g, device=dev, dtype=torch.float64) * s1 + m1
         - torch.randn(n_draws, generator=g, device=dev, dtype=torch.float64) * s0 - m0)
    dn = d.cpu().numpy()
    return {"adr_control": m0, "adr_treatment": m1, "delta_mean": float(dn.mean()), "delta_hdi95": hdi(dn),
            "prob_adr_preserved": float((d > -margin).double().mean()), "prob_adr_not_lower": float((d >= 0).double().mean()),
            "margin": margin}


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
            "rel_lift_hdi95": hdi(rel),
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
    n, margin = cfg["bayesian"]["n_draws"], cfg["adr"]["tost_margin_usd"]
    out: dict = {"brands": {}}
    for bi, (b, g) in enumerate(df.groupby("brand")):
        c = _counts(g)
        bk = g[g.booked == 1]
        o = {"booking": posterior_compare(*c, n_draws=n, seed=bi), "curves": posterior_curves(*c),
             "adr": adr_posterior(bk[bk.variant == 1].adr_usd.to_numpy(), bk[bk.variant == 0].adr_usd.to_numpy(), margin),
             "by_channel": {}}
        for j, (ch, gg) in enumerate(g.groupby("referrer_channel")):
            o["by_channel"][ch] = posterior_compare(*_counts(gg), n_draws=max(n // 4, 100_000), seed=10 * bi + j + 1)
        out["brands"][b] = o
        k = o["booking"]
        log.info("%s P(T>C)=%.4f | exp.loss(ship)=%.2e | lift %.1f%% HDI [%.1f%%, %.1f%%] | P(ADR preserved)=%.4f", b,
                 k["prob_treatment_better"], k["expected_loss_choose_treatment"], 100 * k["rel_lift_mean"],
                 100 * k["rel_lift_hdi95"][0], 100 * k["rel_lift_hdi95"][1], o["adr"]["prob_adr_preserved"])
    return out
