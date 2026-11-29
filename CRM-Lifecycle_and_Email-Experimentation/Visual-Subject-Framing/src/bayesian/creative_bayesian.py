"""Stage 3a - Bayesian read-out of the four creative cells (GPU Monte Carlo, torch).

SIMULATED data. Per cell: Beta-Binomial posteriors (Beta(1,1) prior) for open rate, CTR (clicks/sends), CTOR (clicks/opens) and booking
CVR (bookings/sends); a hurdle-lognormal RPE posterior = P(book) x E[booking value], with P(book) ~ Beta and log booking value ~ Normal
(posterior for mu and sigma^2 from the conjugate normal-inverse-chi-squared model with weak prior). 200,000 joint draws per cell on the
GPU give: posterior mean, 95% credible interval, P(best), P(beats control), expected loss of choosing each cell (E[max_j theta_j - theta_k])
and relative lift vs control with CrI.
Caveats: posteriors are conditional on the model's independence assumptions (cells independent, Beta-Binomial, lognormal booking value);
cells 2 and 3 are derived assumptions in the simulator; "P(best)" saturates near 1 with 25k sends per cell on the larger effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger

log = get_logger("creative_bayesian")
N_DRAWS = 200_000
BETA_METRICS = {"open_rate": ("opened", None), "ctr": ("clicked", None), "ctor": ("clicked", "opened"), "booking_cvr": ("booked", None)}


def _gen(seed: int, dev) -> torch.Generator:
    return torch.Generator(device=dev).manual_seed(seed)


def _beta(a: float, b: float, n: int, g: torch.Generator, dev) -> torch.Tensor:
    """Beta(a,b) draws via two Gammas (torch.distributions.Beta does not accept a generator)."""
    x = torch._standard_gamma(torch.full((n,), a, device=dev, dtype=torch.float32), generator=g)
    y = torch._standard_gamma(torch.full((n,), b, device=dev, dtype=torch.float32), generator=g)
    return (x / (x + y)).double()


def posterior_draws(df: pd.DataFrame, seed: int, n_draws: int = N_DRAWS) -> dict[str, torch.Tensor]:
    """Return {metric: tensor[4, n_draws]} of posterior draws (float64, on device)."""
    dev = get_device()
    g = _gen(seed, dev)
    out: dict[str, list[torch.Tensor]] = {m: [] for m in list(BETA_METRICS) + ["rpe_usd", "booking_value_usd"]}
    for k in range(4):
        a = df[df.cell == k]
        n = len(a)
        for m, (num, den) in BETA_METRICS.items():
            kk = int(a[num].sum())
            nn = int(a[den].sum()) if den else n
            out[m].append(_beta(1 + kk, 1 + nn - kk, n_draws, g, dev))
        # hurdle lognormal RPE
        v = np.log(a.revenue_usd[a.revenue_usd > 0].to_numpy(np.float64))
        m_v, s2, nv = v.mean(), v.var(ddof=1), len(v)
        chi = 2 * torch._standard_gamma(torch.full((n_draws,), (nv - 1) / 2, device=dev, dtype=torch.float32), generator=g).double()
        sigma2 = (nv - 1) * s2 / chi
        mu = m_v + torch.randn(n_draws, device=dev, dtype=torch.float32, generator=g).double() * torch.sqrt(sigma2 / nv)
        value = torch.exp(mu + sigma2 / 2)
        out["booking_value_usd"].append(value)
        out["rpe_usd"].append(out["booking_cvr"][k] * value)
    return {m: torch.stack(v) for m, v in out.items()}


def summarize(draws: torch.Tensor, higher_is_better: bool = True) -> dict:
    """Per-cell mean, 95% CrI, P(best), P(beats control), expected loss and relative lift vs control for a [4, S] draw tensor."""
    d = draws if higher_is_better else -draws
    best = d.max(0).values
    is_best = (d == best).double().mean(1)
    exp_loss = (best - d).mean(1)
    q = torch.quantile(draws[:, ::10], torch.tensor([0.025, 0.5, 0.975], device=draws.device, dtype=draws.dtype), dim=1)
    lift = draws / draws[0] - 1
    lq = torch.quantile(lift[:, ::10], torch.tensor([0.025, 0.5, 0.975], device=draws.device, dtype=draws.dtype), dim=1)
    res = {}
    for k in range(4):
        res[k] = {"cell_name": D.CELL_NAMES[k], "mean": float(draws[k].mean()), "ci95": [float(q[0, k]), float(q[2, k])],
                  "p_best": float(is_best[k]), "expected_loss": float(exp_loss[k]),
                  "p_beats_control": None if k == 0 else float((d[k] > d[0]).double().mean()),
                  "rel_lift_vs_control": None if k == 0 else {"median": float(lq[1, k]), "ci95": [float(lq[0, k]), float(lq[2, k])]}}
    return res


def p_best_from_counts(k: list[int], n: list[int], seed: int = 0, n_draws: int = 100_000) -> list[float]:
    """Helper for the API: P(best) of the four cells for a Beta-Binomial rate given successes k and trials n per cell."""
    dev = get_device()
    g = _gen(seed, dev)
    d = torch.stack([_beta(1 + ki, 1 + ni - ki, n_draws, g, dev) for ki, ni in zip(k, n)])
    return [float(x) for x in (d == d.max(0).values).double().mean(1)]


def run(df: pd.DataFrame, cfg: dict) -> dict:
    seed = int(cfg["seed"])
    dr = posterior_draws(df, seed)
    metrics = {m: summarize(dr[m]) for m in dr}
    full_vs_best_other = {}
    for m in ("open_rate", "ctr", "ctor", "booking_cvr", "rpe_usd"):
        other = dr[m][:3].max(0).values
        diff = dr[m][3] - other
        full_vs_best_other[m] = {"p_full_beats_best_other": float((diff > 0).double().mean()),
                                 "mean_gap": float(diff.mean()), "ci95": [float(torch.quantile(diff[::10], 0.025)), float(torch.quantile(diff[::10], 0.975))]}
    # interaction posterior on CTR: additive contrast
    c = dr["ctr"]
    inter = c[3] - c[2] - c[1] + c[0]
    interaction = {"ctr_additive_mean": float(inter.mean()), "ctr_additive_ci95": [float(torch.quantile(inter[::10], 0.025)), float(torch.quantile(inter[::10], 0.975))],
                   "p_super_additive": float((inter > 0).double().mean())}
    return {"device": str(get_device()), "n_draws": N_DRAWS, "cells": {int(k): D.CELL_NAMES[k] for k in range(4)}, "metrics": metrics,
            "full_vs_best_other": full_vs_best_other, "interaction": interaction,
            "headline": {"best_cell_by_rpe": int(max(range(4), key=lambda k: metrics["rpe_usd"][k]["p_best"])),
                         "p_best_rpe_cell3": metrics["rpe_usd"][3]["p_best"], "p_best_ctr_cell3": metrics["ctr"][3]["p_best"],
                         "p_best_open_cells_1_or_3": metrics["open_rate"][1]["p_best"] + metrics["open_rate"][3]["p_best"],
                         "expected_loss_rpe_cell3": metrics["rpe_usd"][3]["expected_loss"], "rpe_cell3_ci95": metrics["rpe_usd"][3]["ci95"],
                         "rpe_cell3_rel_lift": metrics["rpe_usd"][3]["rel_lift_vs_control"]},
            "caveats": ["SIMULATED data; cells 2 and 3 are derived assumptions.",
                        "Cells are modelled independently with weak priors; P(best) near 1 reflects the large simulated effects and 25k sends per cell.",
                        "RPE is a hurdle-lognormal approximation (Beta x lognormal-mean); heavy tails in real booking values would widen the intervals.",
                        "Open rate is the same for cells 0/2 and 1/3 by construction, so P(best) for open splits ~50/50 between the tied cells."]}
