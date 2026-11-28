"""GPU Monte Carlo conjugate Beta-Binomial analysis for funnel KPIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bayesian.beta_binomial")
KPIS = ["registration_started", "lower_funnel_completed"]


def hdi(samples: torch.Tensor, mass: float = 0.95) -> tuple[float, float]:
    s, _ = torch.sort(samples)
    k = int(mass * len(s))
    widths = s[k:] - s[: len(s) - k]
    i = int(torch.argmin(widths))
    return float(s[i]), float(s[i + k])


def analyze_kpi(df: pd.DataFrame, col: str, n_draws: int, a0: float, b0: float,
                seed: int = 0) -> tuple[dict, dict]:
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    c, t = df[df.variant == 0][col], df[df.variant == 1][col]
    dist = {}
    for name, x in (("control", c), ("treatment", t)):
        a, b = a0 + float(x.sum()), b0 + float(len(x) - x.sum())
        dist[name] = torch.distributions.Beta(torch.tensor(a, device=dev), torch.tensor(b, device=dev))
    # sample via gamma ratio using generator for reproducibility
    def draw(d):
        ga = torch._standard_gamma(d.concentration1.expand(n_draws).contiguous())
        gb = torch._standard_gamma(d.concentration0.expand(n_draws).contiguous())
        return ga / (ga + gb)
    torch.manual_seed(seed)
    pc, pt = draw(dist["control"]), draw(dist["treatment"])
    diff, rel = pt - pc, (pt - pc) / pc
    res = {
        "prob_treatment_beats_control": float((pt > pc).float().mean()),
        "expected_loss_choose_treatment": float(torch.clamp(pc - pt, min=0).mean()),
        "expected_loss_choose_control": float(torch.clamp(pt - pc, min=0).mean()),
        "mean_abs_lift": float(diff.mean()), "mean_rel_lift": float(rel.mean()),
        "hdi95_abs_lift": list(hdi(diff[:500_000])), "hdi95_rel_lift": list(hdi(rel[:500_000])),
        "control_rate_mean": float(pc.mean()), "treatment_rate_mean": float(pt.mean()),
        "hdi95_control": list(hdi(pc[:500_000])), "hdi95_treatment": list(hdi(pt[:500_000])),
        "n_draws": int(n_draws),
    }
    lo, hi = float(min(pc.min(), pt.min())), float(max(pc.max(), pt.max()))
    lo, hi = float(torch.quantile(pc[:100000], 0.0005)) * 0.9, float(torch.quantile(pt[:100000], 0.9995)) * 1.1
    edges = torch.linspace(lo, hi, 61, device=dev)
    plot = {"edges": edges.cpu().tolist(),
            "control_counts": torch.histc(pc, 60, lo, hi).cpu().tolist(),
            "treatment_counts": torch.histc(pt, 60, lo, hi).cpu().tolist(),
            "diff_hist": [torch.histc(rel, 60, float(rel.quantile(0.001 if len(rel) < 16e6 else 0.001)),
                                      float(rel.quantile(0.999))).cpu().tolist(),
                          [float(rel.quantile(0.001)), float(rel.quantile(0.999))]]}
    return res, plot


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.beta_binomial")
    b = cfg["bayesian"]
    out: dict = {"plot_data": {}}
    for i, col in enumerate(KPIS):
        res, plot = analyze_kpi(df, col, int(b["n_draws"]), b["prior_alpha"], b["prior_beta"], seed=i)
        out[col] = res
        out["plot_data"][col] = plot
        log.info("%s: P(beat)=%.4f loss=%.6f", col, res["prob_treatment_beats_control"],
                 res["expected_loss_choose_treatment"])
    return out
