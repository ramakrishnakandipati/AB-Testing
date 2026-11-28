"""Pyro (PyTorch, GPU) hierarchical Bayesian model of the AOV lift across weather x property x guest segment.

Cell-level observations: d_c = AOV_treatment - AOV_control in each of the 125 cells, with standard error se_c.
    d_c ~ N(theta_c, se_c^2)
    theta_c = mu + a[weather] + b[property] + g[segment] + e_c        (partial pooling, non-centred)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status
from src.utils.metrics import PRIMARY, completed_orders

log = get_logger("bayesian.hierarchical_weather")


def cell_table(df: pd.DataFrame) -> pd.DataFrame:
    d = completed_orders(df)
    g = d.groupby(["forecast_condition", "property_type", "guest_segment", "variant"])[PRIMARY].agg(["mean", "var", "size"])
    g = g.unstack("variant").dropna()
    g = g[(g[("size", 0)] >= 5) & (g[("size", 1)] >= 5)]
    out = pd.DataFrame({"diff": g[("mean", 1)] - g[("mean", 0)],
                        "se": np.sqrt(g[("var", 1)] / g[("size", 1)] + g[("var", 0)] / g[("size", 0)]),
                        "n": g[("size", 0)] + g[("size", 1)]}).reset_index()
    out["w"] = out.forecast_condition.map({k: i for i, k in enumerate(D.CONDITIONS)})
    out["p"] = out.property_type.map({k: i for i, k in enumerate(D.PROPERTIES)})
    out["s"] = out.guest_segment.map({k: i for i, k in enumerate(D.SEGMENTS)})
    return out


def model(w, p, s, se, y=None):
    mu = pyro.sample("mu", dist.Normal(30.0, 30.0))
    tau = {k: pyro.sample(f"tau_{k}", dist.HalfNormal(20.0)) for k in "wps"}
    a = pyro.sample("a", dist.Normal(torch.zeros(len(D.CONDITIONS), device=se.device), 1.0).to_event(1)) * tau["w"]
    b = pyro.sample("b", dist.Normal(torch.zeros(len(D.PROPERTIES), device=se.device), 1.0).to_event(1)) * tau["p"]
    gg = pyro.sample("g", dist.Normal(torch.zeros(len(D.SEGMENTS), device=se.device), 1.0).to_event(1)) * tau["s"]
    tau_e = pyro.sample("tau_e", dist.HalfNormal(15.0))
    with pyro.plate("cells", len(se)):
        e = pyro.sample("e", dist.Normal(0.0, 1.0)) * tau_e
        theta = mu + a[w] + b[p] + gg[s] + e
        pyro.sample("obs", dist.Normal(theta, se), obs=y)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.hierarchical_weather")
    dev = get_device()
    tab = cell_table(df)
    t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)       # noqa: E731
    w, p, s = (t(tab[c], torch.long) for c in "wps")
    y, se = t(tab["diff"]), t(tab["se"])
    pyro.clear_param_store()
    pyro.set_rng_seed(0)
    guide = AutoNormal(model)
    svi = SVI(model, guide, ClippedAdam({"lr": 0.02}), Trace_ELBO())
    n_s = 1000
    with torch.device(dev):                      # python-scalar priors are created on the GPU too
        for i in range(int(cfg["bayesian"]["svi_steps"])):
            loss = svi.step(w, p, s, se, y)
        with torch.no_grad():
            sites = ("mu", "a", "b", "g", "e", "tau_w", "tau_p", "tau_s", "tau_e")
            draws = [pyro.poutine.trace(guide).get_trace(w, p, s, se, y) for _ in range(n_s)]
            samples = {k: torch.stack([tr.nodes[k]["value"] for tr in draws]) for k in sites}
    mu, a, b, gg, e = (samples[k].squeeze() for k in ("mu", "a", "b", "g", "e"))
    tau_w, tau_p, tau_s, tau_e = (samples[k].reshape(n_s, -1)[:, 0] for k in ("tau_w", "tau_p", "tau_s", "tau_e"))
    a, b, gg = a * tau_w[:, None], b * tau_p[:, None], gg * tau_s[:, None]

    def summ(x: torch.Tensor) -> dict:
        q = torch.quantile(x, torch.tensor([0.025, 0.5, 0.975], device=x.device))
        return {"mean": float(x.mean()), "low": float(q[0]), "high": float(q[2]), "p_gt_0": float((x > 0).float().mean())}

    am, bm, gm = a.mean(1), b.mean(1), gg.mean(1)       # marginalise the other factors (equal weights)
    marg = lambda eff, rest, names: {n: summ(mu + rest + eff[:, i]) for i, n in enumerate(names)}  # noqa: E731
    grid = {}
    for i, wn in enumerate(D.CONDITIONS):
        for j, pn in enumerate(D.PROPERTIES):
            grid[f"{wn}|{pn}"] = summ(mu + a[:, i] + b[:, j] + gm)["mean"]
    out = {"n_cells": int(len(tab)), "final_elbo_loss": float(loss), "device": str(dev), "grand_mean_lift_usd": summ(mu),
           "by_weather": marg(a, bm + gm, D.CONDITIONS), "by_property": marg(b, am + gm, D.PROPERTIES), "by_segment": marg(gg, am + bm, D.SEGMENTS),
           "weather_x_property_grid": grid,
           "pooling": {"tau_weather": float(tau_w.mean()), "tau_property": float(tau_p.mean()),
                       "tau_segment": float(tau_s.mean()), "tau_cell": float(tau_e.mean())}}
    log.info("hierarchical weather lift ($): %s", {k: round(v["mean"], 1) for k, v in out["by_weather"].items()})
    return out
