"""Hierarchical Bayesian logit over Brand x Referrer Channel x Bounce-Risk Decile with a partially pooled treatment effect.

Model on aggregated cell counts (binomial likelihood), fit by mean-field SVI in PyTorch on CUDA:

    logit p(cell, arm) = mu + a_brand + b_channel + c_decile + arm * (delta + d_brand + e_channel + f_decile + g_cell)

Every random effect has a half-normal-scale hierarchical prior (non-centred), so thin cells shrink toward the
global treatment effect delta.  Reported: raw vs shrunken lift per cell, shrinkage factor, delta posterior."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("bayesian.hierarchical_brands")


def _cells(df: pd.DataFrame) -> pd.DataFrame:
    if "bounce_risk_decile" not in df:                      # fallback: deciles of the deployed trigger score
        df = df.assign(bounce_risk_decile=pd.qcut(df.gate_score, 10, labels=False, duplicates="drop"))
    keys = ["brand", "referrer_channel", "bounce_risk_decile"]
    parts = []
    for v in (0, 1):
        a = df[df.variant == v].groupby(keys).booked.agg(**{f"x{v}": "sum", f"n{v}": "size"})
        parts.append(a)
    wide = pd.concat(parts, axis=1).fillna(0).reset_index()
    wide = wide.rename(columns={"referrer_channel": "channel", "bounce_risk_decile": "decile"})
    return wide[(wide.n0 > 0) & (wide.n1 > 0)].reset_index(drop=True)


def fit(df: pd.DataFrame, steps: int = 1500, seed: int = 0) -> dict:
    dev = get_device()
    torch.manual_seed(seed)
    cells = _cells(df)
    ti = torch.tensor(cells.brand.map(D.BRANDS.index).to_numpy(), device=dev)
    di = torch.tensor(cells.channel.map(D.CHANNELS.index).to_numpy(), device=dev)
    si = torch.tensor(cells.decile.astype(int).to_numpy(), device=dev)
    f = lambda c: torch.tensor(cells[c].to_numpy(), device=dev, dtype=torch.float32)  # noqa: E731
    x0, x1, n0, n1 = f("x0"), f("x1"), f("n0"), f("n1")
    C, nT, nD, nS = len(cells), len(D.BRANDS), len(D.CHANNELS), 10
    # variational params: (loc, raw_scale) for each latent; layout of latents
    sizes = {"mu": 1, "delta": 1, "a": nT, "b": nD, "c": nS, "d": nT, "e": nD, "f": nS, "g": C,
             "ls_base": 1, "ls_eff": 1, "ls_cell": 1}
    total = sum(sizes.values())
    loc = torch.zeros(total, device=dev, requires_grad=True)
    raw = torch.full((total,), -2.0, device=dev, requires_grad=True)
    with torch.no_grad():
        p_ctrl = (x0.sum() / n0.sum()).item()
        loc[0] = float(np.log(p_ctrl / (1 - p_ctrl)))
    opt = torch.optim.Adam([loc, raw], lr=0.03)
    off, o = {}, 0
    for k, s in sizes.items():
        off[k] = (o, o + s)
        o += s
    take = lambda v, k: v[..., off[k][0]:off[k][1]]  # noqa: E731   (works on (total,) or (S, total))
    LSF = torch.nn.functional.logsigmoid

    def unpack(z):
        mu, delta = take(z, "mu")[..., 0], take(z, "delta")[..., 0]
        sb, se_, sc = (torch.exp(take(z, k)[..., 0]) for k in ("ls_base", "ls_eff", "ls_cell"))
        a, b, c = take(z, "a") * sb[..., None], take(z, "b") * sb[..., None], take(z, "c") * sb[..., None]
        d, e, ff = take(z, "d") * se_[..., None], take(z, "e") * se_[..., None], take(z, "f") * se_[..., None]
        gg = take(z, "g") * sc[..., None]
        return mu, delta, a, b, c, d, e, ff, gg, sb, se_, sc

    def predictors(z):
        mu, delta, a, b, c, d, e, ff, gg, sb, se_, sc = unpack(z)
        base = mu[..., None] + a[..., ti] + b[..., di] + c[..., si]
        eff = delta[..., None] + d[..., ti] + e[..., di] + ff[..., si] + gg
        return base, eff, delta, sb, se_, sc

    def logp(z):                                   # z: (S, total) -> (S,)
        base, eff, delta, sb, se_, sc = predictors(z)
        lp0, lp1 = base, base + eff
        ll = (x0 * LSF(lp0) + (n0 - x0) * LSF(-lp0) + x1 * LSF(lp1) + (n1 - x1) * LSF(-lp1)).sum(-1)
        sq = lambda k: (take(z, k) ** 2).sum(-1)   # noqa: E731
        prior = (-0.5 * (take(z, "mu")[..., 0] / 5) ** 2 - 0.5 * (delta / 3) ** 2
                 - 0.5 * (sq("a") + sq("b") + sq("c") + sq("d") + sq("e") + sq("f") + sq("g"))
                 - 0.5 * (sb / 1.0) ** 2 + take(z, "ls_base")[..., 0]            # HalfNormal(1) on baseline sd
                 - 0.5 * (se_ / 0.5) ** 2 + take(z, "ls_eff")[..., 0]            # HalfNormal(.5) on effect sd
                 - 0.5 * (sc / 0.5) ** 2 + take(z, "ls_cell")[..., 0])           # HalfNormal(.5) on cell sd
        return ll + prior

    losses = []
    for step in range(steps):
        opt.zero_grad()
        scale = torch.nn.functional.softplus(raw)
        z = loc + scale * torch.randn(16, total, device=dev)
        elbo = logp(z).mean() + torch.log(scale).sum()
        (-elbo).backward()
        opt.step()
        if step % 50 == 0:
            losses.append(float(-elbo.detach()))

    with torch.no_grad():      # posterior predictive of cell-level lifts
        scale = torch.nn.functional.softplus(raw)
        zs = loc + scale * torch.randn(1000, total, device=dev)
        base, eff, delta, sb, se_, sc = predictors(zs)
        lifts = torch.sigmoid(base + eff) / torch.sigmoid(base) - 1
        deltas = delta.cpu().numpy()
        hp = torch.stack([sb, se_, sc], dim=1).cpu().numpy()
        shrunk = lifts.mean(0).cpu().numpy()
        shrunk_ci = np.percentile(lifts.cpu().numpy(), [2.5, 97.5], axis=0)
    raw_lift = np.where((cells.n0 > 0) & (cells.x0 > 0), (cells.x1 / cells.n1.clip(lower=1)) / (cells.x0 / cells.n0.clip(lower=1)) - 1, np.nan)
    pooled_b = {b: float(g[g.variant == 1].booked.mean() / g[g.variant == 0].booked.mean() - 1) for b, g in df.groupby("brand")}
    pooled = float((df[df.variant == 1].booked.mean() / df[df.variant == 0].booked.mean()) - 1)
    cells = cells.assign(n=cells.n0 + cells.n1, raw_rel_lift=raw_lift, shrunk_rel_lift=shrunk,
                         shrunk_ci_low=shrunk_ci[0], shrunk_ci_high=shrunk_ci[1])
    # shrinkage factor: share of the raw distance to the pooled lift that is removed
    ref = cells.brand.map(pooled_b)                   # shrink toward the brand's pooled lift
    dist_raw = np.abs(cells.raw_rel_lift - ref)
    cells["shrinkage_factor"] = np.where(dist_raw > 1e-9, 1 - np.abs(cells.shrunk_rel_lift - ref) / dist_raw, np.nan)
    return {"cells": cells, "delta": deltas, "hyper": hp, "elbo_trace": losses, "pooled_rel_lift": pooled, "pooled_rel_lift_by_brand": pooled_b,
            "device": str(dev)}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.hierarchical_brands")
    steps = cfg["bayesian"]["svi_steps"]
    r = fit(df, steps)
    cells = r["cells"]
    thin = cells[cells.n < cells.n.quantile(0.25)]
    out = {"n_cells": int(len(cells)), "svi_steps": steps, "device": r["device"],
           "global_logit_effect": {"mean": float(r["delta"].mean()), "sd": float(r["delta"].std()),
                                   "ci95": [float(np.percentile(r["delta"], 2.5)), float(np.percentile(r["delta"], 97.5))],
                                   "implied_odds_ratio": float(np.exp(r["delta"].mean()))},
           "hyper_sd": {"baseline": float(r["hyper"][:, 0].mean()), "effect": float(r["hyper"][:, 1].mean()),
                        "cell": float(r["hyper"][:, 2].mean())},
           "pooled_rel_lift": r["pooled_rel_lift"], "pooled_rel_lift_by_brand": r["pooled_rel_lift_by_brand"],
           "mean_shrinkage_thin_cells": float(thin.shrinkage_factor.mean()),
           "mean_shrinkage_all_cells": float(cells.shrinkage_factor.mean()),
           "elbo_trace": [round(x, 2) for x in r["elbo_trace"]],
           "cells": cells.round(5).replace({np.nan: None}).to_dict("records")}
    log.info("%d cells | global logit effect %.3f (sd %.3f) | mean shrinkage thin cells %.2f | all %.2f", out["n_cells"],
             out["global_logit_effect"]["mean"], out["global_logit_effect"]["sd"], out["mean_shrinkage_thin_cells"],
             out["mean_shrinkage_all_cells"])
    return out
