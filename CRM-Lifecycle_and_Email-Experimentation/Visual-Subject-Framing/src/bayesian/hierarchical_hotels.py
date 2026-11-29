"""Stage 3b - hierarchical partial pooling of creative effects across The Papandayan and Hotel Woodstock (Pyro SVI, tiny aggregated model).

SIMULATED data. Per property p and cell c the model sees aggregate counts (sends n, opens, clicks):
  open  logit[p,c] = a_p + gamma_p * copy_c + rho * room_c           opens  ~ Binomial(n, .)
  ctor  logit[p,c] = b_p + beta_p  * room_c + kappa * copy_c + omega * room_c * copy_c        clicks ~ Binomial(opens, .)
  beta_p  = mu_beta  + tau_beta  * z_p   (room effect on the CTOR logit, partially pooled)
  gamma_p = mu_gamma + tau_gamma * z_p   (copy effect on the open logit, partially pooled)
tau ~ HalfNormal(0.25). Comparators: NO POOLING (independent weak N(0,1) priors on beta_p, gamma_p = raw per-property estimates) and
COMPLETE POOLING (tau = 0). Honest evaluation:
  * held-out log-likelihood per send, 50/50 split at full data and a small-data regime (2% train) over repeated random splits, paired
    difference hierarchical - no pooling with a 95% CI;
  * estimation error against the simulator's ground truth effects (from potential outcomes), per property;
  * shrinkage diagnostics (posterior tau, shrinkage factor).
`beats_baseline` is True only if the hierarchical model's held-out log-likelihood is better than no pooling with the paired CI above 0 in
the PRIMARY (full-data) setting. With two groups and 25k+ sends per cell raw estimates are already precise, so expect pooling to be
roughly neutral at full data and mildly helpful only in the small-data regime. Campaign heterogeneity is ignored (aggregated over campaign).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoNormal
from pyro.optim import Adam

from src import domain as D
from src.utils.gpu_backend import get_logger

log = get_logger("hierarchical_hotels")
MODES = ("hierarchical", "no_pooling", "complete_pooling")
ROOM = torch.tensor([0., 0., 1., 1.])
COPY = torch.tensor([0., 1., 0., 1.])


def aggregate(df: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Counts shaped [P=2, C=4]."""
    g = df.groupby(["property_name", "cell"], observed=True).agg(n=("opened", "size"), o=("opened", "sum"), c=("clicked", "sum"))
    t = {k: torch.tensor([[float(g.loc[(p, c), k]) for c in range(4)] for p in D.PROPERTIES]) for k in ("n", "o", "c")}
    return t


def model(cnt: dict, mode: str):
    P = 2
    a = pyro.sample("a", dist.Normal(-1.5, 2.0).expand([P]).to_event(1))
    b = pyro.sample("b", dist.Normal(-2.0, 2.0).expand([P]).to_event(1))
    kappa, rho, omega = (pyro.sample(n, dist.Normal(0.0, 0.5)) for n in ("kappa", "rho", "omega"))
    mu_b, mu_g = pyro.sample("mu_beta", dist.Normal(0.0, 1.0)), pyro.sample("mu_gamma", dist.Normal(0.0, 1.0))
    if mode == "hierarchical":
        tau_b, tau_g = pyro.sample("tau_beta", dist.HalfNormal(0.25)), pyro.sample("tau_gamma", dist.HalfNormal(0.25))
        zb, zg = pyro.sample("zb", dist.Normal(0, 1).expand([P]).to_event(1)), pyro.sample("zg", dist.Normal(0, 1).expand([P]).to_event(1))
        beta, gamma = mu_b + tau_b * zb, mu_g + tau_g * zg
    elif mode == "no_pooling":
        beta, gamma = pyro.sample("beta_free", dist.Normal(0, 1.0).expand([P]).to_event(1)), pyro.sample("gamma_free", dist.Normal(0, 1.0).expand([P]).to_event(1))
    else:
        beta, gamma = mu_b.expand(P), mu_g.expand(P)
    pyro.deterministic("beta", beta)
    pyro.deterministic("gamma", gamma)
    lo = a[:, None] + gamma[:, None] * COPY + rho * ROOM
    lc = b[:, None] + beta[:, None] * ROOM + kappa * COPY + omega * ROOM * COPY
    pyro.sample("open", dist.Binomial(cnt["n"], logits=lo).to_event(2), obs=cnt["o"])
    pyro.sample("click", dist.Binomial(cnt["o"], logits=lc).to_event(2), obs=cnt["c"])


def fit(cnt: dict, mode: str, seed: int, steps: int = 400, lr: float = 0.08) -> dict:
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    guide = AutoNormal(lambda: model(cnt, mode))
    svi = SVI(lambda: model(cnt, mode), guide, Adam({"lr": lr}), Trace_ELBO(num_particles=1))
    for _ in range(steps):
        svi.step()
    pred = Predictive(lambda: model(cnt, mode), guide=guide, num_samples=500, return_sites=["a", "b", "kappa", "rho", "omega", "beta", "gamma"]
                      + (["tau_beta", "tau_gamma"] if mode == "hierarchical" else []))
    with torch.no_grad():
        s = pred()
    return {k: v.detach() for k, v in s.items()}


def heldout_ll(post: dict, cnt: dict) -> float:
    """Per-send Bernoulli log-likelihood (open and click|open) at the posterior-mean parameters, on held-out counts."""
    m = {k: v.mean(0) for k, v in post.items()}
    lo = m["a"][:, None] + m["gamma"][:, None] * COPY + m["rho"] * ROOM
    lc = m["b"][:, None] + m["beta"][:, None] * ROOM + m["kappa"] * COPY + m["omega"] * ROOM * COPY
    po, pc = torch.sigmoid(lo).clamp(1e-9, 1 - 1e-9), torch.sigmoid(lc).clamp(1e-9, 1 - 1e-9)
    ll = cnt["o"] * po.log() + (cnt["n"] - cnt["o"]) * (1 - po).log() + cnt["c"] * pc.log() + (cnt["o"] - cnt["c"]) * (1 - pc).log()
    return float(ll.sum() / cnt["n"].sum())


def truth_effects(df: pd.DataFrame) -> dict:
    """Ground-truth (simulator) logit effects per property from potential outcomes: room on CTOR at vague copy, copy on open at lifestyle."""
    lg = lambda p: float(np.log(p / (1 - p)))
    out = {}
    for p in D.PROPERTIES:
        g = df[df.property_name == p]
        ctor = lambda c: g[f"y_click_c{c}"].sum() / g[f"y_open_c{c}"].sum()
        out[p] = {"beta": lg(ctor(2)) - lg(ctor(0)), "gamma": lg(g.y_open_c1.mean()) - lg(g.y_open_c0.mean())}
    return out


def _split(df: pd.DataFrame, frac: float, rng: np.random.Generator):
    m = rng.random(len(df)) < frac
    return df[m], df[~m]


def cv_compare(df: pd.DataFrame, seed: int, train_frac: float, reps: int, steps: int, modes: tuple = ("hierarchical", "no_pooling")) -> dict:
    rng = np.random.default_rng(seed)
    diffs, rows = [], []
    for r in range(reps):
        tr, te = _split(df, train_frac, rng)
        ct, ce = aggregate(tr), aggregate(te)
        ll = {m: heldout_ll(fit(ct, m, seed + r, steps, 0.15), ce) for m in modes}
        rows.append(ll)
        diffs.append(ll["hierarchical"] - ll["no_pooling"])
    d = np.array(diffs)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"train_frac": train_frac, "reps": reps, "mean_ll": {m: float(np.mean([x[m] for x in rows])) for m in modes},
            "diff_hier_minus_nopool": float(d.mean()), "diff_ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
            "hier_better_in_reps": int((d > 0).sum())}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    seed = int(cfg["seed"])
    torch.set_num_threads(4)
    cnt = aggregate(df)
    truth = truth_effects(df)
    fits = {m: fit(cnt, m, seed, steps=400, lr=0.08) for m in MODES}
    est = {}
    for m, s in fits.items():
        est[m] = {}
        for i, p in enumerate(D.PROPERTIES):
            b, g = s["beta"][:, i], s["gamma"][:, i]
            est[m][p] = {"beta_room_ctor_logit": float(b.mean()), "beta_ci95": [float(b.quantile(0.025)), float(b.quantile(0.975))],
                         "gamma_copy_open_logit": float(g.mean()), "gamma_ci95": [float(g.quantile(0.025)), float(g.quantile(0.975))],
                         "truth_beta": truth[p]["beta"], "truth_gamma": truth[p]["gamma"]}
    rmse = {m: float(np.sqrt(np.mean([(est[m][p][k] - est[m][p][t]) ** 2 for p in D.PROPERTIES
                                      for k, t in (("beta_room_ctor_logit", "truth_beta"), ("gamma_copy_open_logit", "truth_gamma"))])))
            for m in MODES}
    h = fits["hierarchical"]
    se_raw = {p: float(fits["no_pooling"]["beta"][:, i].std()) for i, p in enumerate(D.PROPERTIES)}
    tau_b = float(h["tau_beta"].mean())
    shrink = {p: float(tau_b ** 2 / (tau_b ** 2 + se_raw[p] ** 2)) for p in D.PROPERTIES}      # 1 = no shrinkage, 0 = complete pooling
    cv_full = cv_compare(df, seed, 0.5, reps=4, steps=150)
    cv_small = cv_compare(df, seed + 100, 0.02, reps=6, steps=150)
    beats = bool(cv_full["diff_ci95"][0] > 0)
    gap = {"raw": est["no_pooling"][D.WOODSTOCK]["beta_room_ctor_logit"] - est["no_pooling"][D.PAPANDAYAN]["beta_room_ctor_logit"],
           "pooled": est["hierarchical"][D.WOODSTOCK]["beta_room_ctor_logit"] - est["hierarchical"][D.PAPANDAYAN]["beta_room_ctor_logit"],
           "truth": truth[D.WOODSTOCK]["beta"] - truth[D.PAPANDAYAN]["beta"]}
    return {
        "model": "pyro_svi_autonormal_aggregated", "estimates": est, "ground_truth": truth, "rmse_vs_truth": rmse,
        "hyper": {"mu_beta": float(h["beta"].mean()), "tau_beta_mean": tau_b, "tau_beta_ci95": [float(h["tau_beta"].quantile(0.025)), float(h["tau_beta"].quantile(0.975))],
                  "mu_gamma": float(h["gamma"].mean()), "tau_gamma_mean": float(h["tau_gamma"].mean())},
        "shrinkage_factor_beta": shrink, "woodstock_minus_papandayan_room_effect": gap,
        "heldout": {"full_data_50_50": cv_full, "small_data_2pct": cv_small},
        "baseline": "no_pooling (raw per-property estimates)", "beats_baseline": beats,
        "headline": {"beats_baseline": beats, "heldout_diff_full": cv_full["diff_hier_minus_nopool"], "heldout_diff_small": cv_small["diff_hier_minus_nopool"],
                     "rmse_hier": rmse["hierarchical"], "rmse_no_pooling": rmse["no_pooling"], "rmse_complete_pooling": rmse["complete_pooling"]},
        "caveats": ["SIMULATED data; two properties only, so the between-property variance tau is weakly identified and prior-driven.",
                    "At full data (25k+ sends per cell) raw per-property estimates are already precise; pooling is expected to be neutral there.",
                    "Pooling can pull the true Woodstock > Papandayan room-effect gap toward zero (see woodstock_minus_papandayan_room_effect).",
                    "Model aggregates over campaign and ignores segment/device heterogeneity; truth comparisons use population potential outcomes.",
                    "SVI is run for a short budget (400 steps main, 150 in CV) with a mean-field guide, so pooled estimates carry extra optimisation/variational noise that no-pooling does not.",
                    "Held-out log-likelihood uses posterior-mean parameters and only a handful of random splits."],
    }
