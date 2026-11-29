"""Stage 3b - hierarchical Bayesian partial pooling over stream x day-of-week x segment cells (treated emails only).

A cell c = (stream s, send day d, segment g) has n_c treated emails and k_c successes (opens in the first fit, attributed bookings in the
second).  Non-centred logistic-normal model, fitted with Pyro `AutoNormal` SVI on the GPU (`bayesian.svi_steps` Adam steps, 8 vectorised
particles):

    k_c ~ Binomial(n_c, sigmoid(eta_c)),
    eta_c = mu + a_s + sigma_day[s] * z_day[s, d] + sigma_seg * z_seg[s, g] + sigma_int * z_int[c]
    mu ~ N(logit(pooled rate), 1.5^2), a_s ~ N(0, 1.5^2), z_* ~ N(0, 1), sigma_day[s], sigma_seg ~ HalfNormal(1), sigma_int ~ HalfNormal(0.5)

so every stream has its own day-of-week curve, partially pooled toward the stream mean, plus a segment offset and a cell-level residual
(sigma_int) that pulls each cell toward the additive structure.  Estimates of the true cell rate (the mean of the generator's `p_open1` /
`p_conv1` over the cell's guests - used ONLY to score the estimates) are compared by RMSE for: no pooling (raw k / n), complete pooling
(one global rate and one rate per stream) and the hierarchical posterior mean, overall, for the smallest third of cells and per stream.
The posterior probability that each day is the best day of its stream is computed on the stream-mix-standardised day rate
(sum_g pi_{s,g} p_{s,d,g}, pi = the segment mix of the stream's treated emails).

Result dict
  n_cells, cell_sizes{}, svi_steps, particles, notes
  fits[open | conv]
      rmse_vs_truth   {all, smallest_third, by_stream}: {no_pooling, complete_pooling_global, complete_pooling_stream, hierarchical} (probability scale),
                      plus rel_rmse (RMSE / mean true rate) and hierarchical_vs_no_pooling_pct
      hyper           posterior mean / sd of mu, a_s, sigma_day[s], sigma_seg, sigma_int
      shrinkage       by_stream_day[{stream, day, raw, hierarchical, stream_mean, factor}], by_stream{slope shrink of the day curve}, cell-level mean |shift|
      best_day        per stream: days, p_best[], posterior_mean_day_rate[], raw_day_rate[], truth_day_rate[], map_day, raw_best_day, true_best_day
      elbo            losses (every 10 steps), tail_rel_change
      crosscheck_full_rank   (open fit) AutoMultivariateNormal guide: RMSE and P(best day) for comparison with the mean-field AutoNormal
  plot[open | conv]   per-cell arrays for the shrinkage figure: stream[], day[], segment[], n[], k[], raw[], pooled[], pooled_lo[], pooled_hi[], truth[], stream_pool[]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("bayesian.hierarchical_schedule")
ARM = M.ARM
N_PARTICLES = 8
TRUTH_COL = {"open": "p_open1", "conv": "p_conv1"}
OUTCOME_COL = {"open": "opened", "conv": "converted"}


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


# ---------------------------------------------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------------------------------------------
def build_cells(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (stream, day, segment) of the TREATED emails: counts, successes and the true cell rates (evaluation only)."""
    t = df[df[ARM] == 1]
    g = t.groupby(["campaign_stream", "send_day_of_week", "guest_segment"], observed=True)
    cells = g.agg(n=("opened", "size"), k_open=("opened", "sum"), k_conv=("converted", "sum"),
                  truth_open=("p_open1", "mean"), truth_conv=("p_conv1", "mean")).reset_index()
    cells["s"] = cells.campaign_stream.map({s: i for i, s in enumerate(D.STREAMS)})
    cells["d"] = cells.send_day_of_week.map({d: i for i, d in enumerate(D.DAYS)})
    seg_order = {s: [g for g in D.SEGMENTS if D.NATIVE_STREAM[g] == s] for s in D.STREAMS}
    cells["g_local"] = [seg_order[s].index(g) for s, g in zip(cells.campaign_stream, cells.guest_segment)]
    offs = np.cumsum([0] + [len(seg_order[s]) for s in D.STREAMS])
    cells["g"] = [offs[D.STREAMS.index(s)] + gl for s, gl in zip(cells.campaign_stream, cells.g_local)]
    cells = cells.sort_values(["s", "g", "d"]).reset_index(drop=True)
    cells["n_seg"] = cells.groupby("campaign_stream").g.transform("nunique")
    return cells


# ---------------------------------------------------------------------------------------------------------------
# Pyro model + SVI
# ---------------------------------------------------------------------------------------------------------------
def fit_pyro(cells: pd.DataFrame, k_col: str, steps: int, seed: int, guide_kind: str = "normal", particles: int = N_PARTICLES,
             device: torch.device | None = None) -> dict:
    """Fit the hierarchical model with Pyro SVI (GPU unless `device` says otherwise) and return 4000 posterior draws of the cell logits `eta`
    (S, C), the hyper-parameter draws, the ELBO trace and its relative change over the last steps (a convergence check)."""
    import pyro
    import pyro.distributions as dist
    from pyro.infer import SVI, Predictive, Trace_ELBO
    from pyro.infer.autoguide import AutoMultivariateNormal, AutoNormal, init_to_value
    from pyro.optim import ClippedAdam

    dev = device or get_device()
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    C = len(cells)
    n_seg = int(cells.g.max()) + 1
    f32 = dict(dtype=torch.float32, device=dev)
    si, di, gi = (torch.as_tensor(cells[c].to_numpy(), device=dev) for c in ("s", "d", "g"))
    n, k = torch.as_tensor(cells.n.to_numpy(), **f32), torch.as_tensor(cells[k_col].to_numpy(), **f32)
    center = _logit(float(cells[k_col].sum() / cells.n.sum()))
    t_c, t15, t1, t05 = (torch.tensor(v, **f32) for v in (center, 1.5, 1.0, 0.5))
    z3, o3 = torch.zeros(3, **f32), torch.ones(3, **f32)
    z37, zs, zc = torch.zeros(3, D.N_DAYS, **f32), torch.zeros(n_seg, **f32), torch.zeros(C, **f32)

    def model(obs=None):
        mu = pyro.sample("mu", dist.Normal(t_c, t15))
        a = pyro.sample("a", dist.Normal(z3, t15).to_event(1))
        s_day = pyro.sample("s_day", dist.HalfNormal(o3).to_event(1))
        s_seg = pyro.sample("s_seg", dist.HalfNormal(t1))
        s_int = pyro.sample("s_int", dist.HalfNormal(t05))
        z_day = pyro.sample("z_day", dist.Normal(z37, t1).to_event(2))
        z_seg = pyro.sample("z_seg", dist.Normal(zs, t1).to_event(1))
        z_int = pyro.sample("z_int", dist.Normal(zc, t1).to_event(1))
        day_eff = s_day[..., :, None] * z_day                                        # (..., 3, 7)
        eta = mu[..., None] + a[..., si] + day_eff[..., si, di] + s_seg[..., None] * z_seg[..., gi] + s_int[..., None] * z_int
        pyro.deterministic("eta", eta)
        pyro.sample("k", dist.Binomial(n, logits=eta).to_event(1), obs=obs)

    init = {"mu": torch.tensor(center, **f32), "a": z3.clone(), "s_day": torch.full((3,), 0.3, **f32), "s_seg": torch.tensor(0.3, **f32),
            "s_int": torch.tensor(0.2, **f32), "z_day": z37.clone(), "z_seg": zs.clone(), "z_int": zc.clone()}
    init_fn = init_to_value(values=init)
    guide = (AutoNormal(model, init_loc_fn=init_fn, init_scale=0.05) if guide_kind == "normal"
             else AutoMultivariateNormal(model, init_loc_fn=init_fn, init_scale=0.05))
    svi = SVI(model, guide, ClippedAdam({"lr": 0.03, "lrd": 0.02 ** (1.0 / steps)}),
              Trace_ELBO(num_particles=particles, vectorize_particles=True, max_plate_nesting=0))
    losses: list[float] = []
    # Pyro's argument validation forces a GPU sync per distribution call (it dominates a step of this tiny model), so it is switched off
    # while fitting; the model is simple and has been checked with validation on.
    with pyro.validation_enabled(False):
        for i in range(steps):
            loss = svi.step(k)
            if i % 10 == 0 or i == steps - 1:
                losses.append(float(loss))
        with torch.no_grad():
            pred = Predictive(model, guide=guide, num_samples=4000, return_sites=("eta", "mu", "a", "s_day", "s_seg", "s_int"), parallel=True)()
    hyper = {kk: v.detach() for kk, v in pred.items() if kk != "eta"}
    tail = (np.mean(losses[-10:]), np.mean(losses[-20:-10])) if len(losses) >= 20 else (np.nan, np.nan)
    return {"eta": pred["eta"].reshape(4000, C).detach(), "hyper": hyper, "losses": losses,
            "tail_rel_change": float(abs(tail[0] - tail[1]) / abs(tail[1]))}


# ---------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------
def _rmse(est: np.ndarray, truth: np.ndarray, m: np.ndarray | None = None) -> float:
    m = np.ones(len(est), dtype=bool) if m is None else m
    return float(np.sqrt(np.mean((est[m] - truth[m]) ** 2)))


def analyze(cells: pd.DataFrame, name: str, fit: dict) -> dict:
    n, k = cells.n.to_numpy(dtype=np.float64), cells[f"k_{name}"].to_numpy(dtype=np.float64)
    truth = cells[f"truth_{name}"].to_numpy(dtype=np.float64)
    s_idx, d_idx = cells.s.to_numpy(), cells.d.to_numpy()
    P = torch.sigmoid(fit["eta"].double()).cpu().numpy()                                    # (S, C) posterior draws of the cell rate
    hier = P.mean(0)
    raw = k / n
    glob = np.full(len(n), k.sum() / n.sum())
    stream = np.array([k[s_idx == s].sum() / n[s_idx == s].sum() for s in s_idx])
    small = n <= np.quantile(n, 1 / 3)
    ests = {"no_pooling": raw, "complete_pooling_global": glob, "complete_pooling_stream": stream, "hierarchical": hier}
    rm = lambda m=None: {kk: _rmse(v, truth, m) for kk, v in ests.items()}                   # noqa: E731
    r_all, r_small = rm(), rm(small)
    out: dict = {"rmse_vs_truth": {"all": r_all, "smallest_third": {**r_small, "n_cells": int(small.sum()), "max_n": int(n[small].max())},
                                   "by_stream": {D.STREAMS[s]: rm(s_idx == s) for s in range(3)},
                                   "rel_rmse_all": {kk: v / float(truth.mean()) for kk, v in r_all.items()},
                                   "hierarchical_vs_no_pooling_pct": {"all": 100 * (1 - r_all["hierarchical"] / r_all["no_pooling"]),
                                                                       "smallest_third": 100 * (1 - r_small["hierarchical"] / r_small["no_pooling"])}}}
    hy = fit["hyper"]
    out["hyper"] = {"mu": [float(hy["mu"].mean()), float(hy["mu"].std())], "a": [[float(x.mean()), float(x.std())] for x in hy["a"].T],
                    "sigma_day": {D.STREAMS[i]: [float(hy["s_day"][:, i].mean()), float(hy["s_day"][:, i].std())] for i in range(3)},
                    "sigma_seg": [float(hy["s_seg"].mean()), float(hy["s_seg"].std())], "sigma_int": [float(hy["s_int"].mean()), float(hy["s_int"].std())]}

    # segment mix per stream (standardises the day rate so that day-to-day segment-mix noise does not decide the best day)
    pi = {}
    for s in range(3):
        m = s_idx == s
        tot = n[m].sum()
        pi[s] = {g: n[m & (cells.g.to_numpy() == g)].sum() / tot for g in np.unique(cells.g.to_numpy()[m])}
    wmat = np.zeros((3, D.N_DAYS, len(n)))
    for c in range(len(n)):
        wmat[s_idx[c], d_idx[c], c] = pi[s_idx[c]][int(cells.g.iloc[c])]
    day_post = np.einsum("sdc,xc->xsd", wmat, P)                                           # (S, 3, 7) posterior draws of the standardised day rate
    day_raw = np.einsum("sdc,c->sd", wmat, raw)
    day_hier = day_post.mean(0)
    day_truth = np.einsum("sdc,c->sd", wmat, truth)
    best, shrink_rows, slope = {}, [], {}
    for s in range(3):
        pb = np.bincount(day_post[:, s, :].argmax(1), minlength=D.N_DAYS) / day_post.shape[0]
        mean_raw = float(day_raw[s].mean())
        for d in range(D.N_DAYS):
            den = day_raw[s, d] - mean_raw
            shrink_rows.append({"stream": D.STREAMS[s], "day": D.DAYS[d], "raw": float(day_raw[s, d]), "hierarchical": float(day_hier[s, d]), "truth": float(day_truth[s, d]),
                                "stream_mean": mean_raw, "factor": float(1 - (day_hier[s, d] - mean_raw) / den) if abs(den) > 0.002 else float("nan"),
                                "sd_post": float(day_post[:, s, d].std())})
        best[D.STREAMS[s]] = {"days": D.DAYS, "p_best": pb.tolist(), "posterior_mean_day_rate": day_hier[s].tolist(), "raw_day_rate": day_raw[s].tolist(),
                              "truth_day_rate": day_truth[s].tolist(), "map_day": D.DAYS[int(pb.argmax())], "raw_best_day": D.DAYS[int(day_raw[s].argmax())],
                              "true_best_day": D.DAYS[int(day_truth[s].argmax())], "p_best_true_day": float(pb[int(day_truth[s].argmax())]),
                              "top2_days": [D.DAYS[i] for i in np.argsort(-pb)[:2]]}
        dr, dh = day_raw[s] - mean_raw, day_hier[s] - mean_raw
        slope[D.STREAMS[s]] = float(1 - (dr @ dh) / (dr @ dr)) if dr @ dr > 0 else float("nan")
    out["shrinkage"] = {"by_stream_day": shrink_rows, "by_stream_day_curve": slope, "mean_abs_shift_cell": float(np.abs(hier - raw).mean()),
                        "mean_abs_shift_cell_smallest_third": float(np.abs(hier - raw)[small].mean()),
                        "definition": "factor = 1 - (hierarchical - stream mean) / (raw - stream mean) on the segment-mix-standardised day rate; 0 = no shrinkage, 1 = fully pooled "
                                      "(NaN when the raw day rate is within 0.2 pp of the stream mean); by_stream_day_curve = 1 - regression slope of the 7 hierarchical day effects on the raw ones"}
    out["best_day"] = best
    out["elbo"] = {"loss_every_10_steps": fit["losses"], "tail_rel_change": fit["tail_rel_change"]}
    lo, hi = np.quantile(P, 0.025, axis=0), np.quantile(P, 0.975, axis=0)
    plot = {"stream": [D.STREAMS[s] for s in s_idx], "day": [D.DAYS[d] for d in d_idx], "segment": cells.guest_segment.tolist(), "n": n.astype(int).tolist(),
            "k": k.astype(int).tolist(), "raw": raw.tolist(), "pooled": hier.tolist(), "pooled_lo": lo.tolist(), "pooled_hi": hi.tolist(), "truth": truth.tolist(),
            "stream_pool": stream.tolist(), "raw_se": np.sqrt(raw * (1 - raw) / n).tolist()}
    return {"summary": out, "plot": plot, "hier": hier, "day_post": day_post}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Hierarchical partial pooling of open rate and conversion over stream x day x segment, scored against the truth (see the module docstring)."""
    log_acceleration_status(__name__)
    steps = int(cfg["bayesian"]["svi_steps"])
    seed = cfg["experiment"]["seed"]
    cells = build_cells(df)
    res: dict = {"n_cells": int(len(cells)), "cell_sizes": {"min": int(cells.n.min()), "median": float(cells.n.median()), "max": int(cells.n.max())},
                 "svi_steps": steps, "particles": N_PARTICLES, "guide": "pyro AutoNormal (mean-field)", "fits": {}, "plot": {}, "notes": []}
    results = {}
    for name in ("open", "conv"):
        fit = fit_pyro(cells, f"k_{name}", steps, seed + (0 if name == "open" else 1))
        results[name] = analyze(cells, name, fit)
        res["fits"][name] = results[name]["summary"]
        res["plot"][name] = results[name]["plot"]
    if cfg.get("bayesian", {}).get("hier_crosscheck", True):
        try:
            fr = fit_pyro(cells, "k_open", steps, seed + 5, guide_kind="mvn", device=torch.device("cpu"))
            a = analyze(cells, "open", fr)
            base = results["open"]
            res["fits"]["open"]["crosscheck_full_rank"] = {
                "guide": "pyro AutoMultivariateNormal (full-rank, fitted on CPU: the model is tiny)", "rmse_hierarchical": a["summary"]["rmse_vs_truth"]["all"]["hierarchical"],
                "rmse_hierarchical_mean_field": base["summary"]["rmse_vs_truth"]["all"]["hierarchical"],
                "max_abs_diff_cell_rate_vs_mean_field": float(np.abs(a["hier"] - base["hier"]).max()),
                "p_best": {s: b["p_best"] for s, b in a["summary"]["best_day"].items()}, "map_day": {s: b["map_day"] for s, b in a["summary"]["best_day"].items()},
                "elbo_tail_rel_change": a["summary"]["elbo"]["tail_rel_change"]}
        except Exception as e:                                                                  # pragma: no cover
            res["fits"]["open"]["crosscheck_full_rank"] = {"error": str(e)}
    # notes -------------------------------------------------------------------------------------------------------------------
    for name, lab in (("open", "Open rate"), ("conv", "Conversion")):
        f = res["fits"][name]
        r, sm = f["rmse_vs_truth"]["all"], f["rmse_vs_truth"]["smallest_third"]
        ch = f["rmse_vs_truth"]["hierarchical_vs_no_pooling_pct"]
        win = [D.STREAM_SHORT[s] for s, v in f["rmse_vs_truth"]["by_stream"].items() if v["hierarchical"] < v["no_pooling"]]
        res["notes"].append(f"{lab}: RMSE vs truth (pp) hierarchical {100 * r['hierarchical']:.3f}, no pooling {100 * r['no_pooling']:.3f}, stream-level pooling {100 * r['complete_pooling_stream']:.3f}, "
                            f"global pooling {100 * r['complete_pooling_global']:.3f}. Smallest third of cells (n <= {sm['max_n']}): hierarchical {100 * sm['hierarchical']:.3f} vs no pooling "
                            f"{100 * sm['no_pooling']:.3f}. Hierarchical is {abs(ch['all']):.0f}% {'better' if ch['all'] > 0 else 'WORSE'} than no pooling overall and "
                            f"{abs(ch['smallest_third']):.0f}% {'better' if ch['smallest_third'] > 0 else 'WORSE'} on the smallest cells; it beats no pooling in: {', '.join(win) if win else 'no stream'}.")
    res["notes"].append("With 860-2,700 treated emails per cell the raw cell rates are already precise (SE about 1 pp), so there is little noise to remove; the scoring target is the "
                        "REALISED cell mean of p_open1 / p_conv1 (it includes each cell's random daypart mix and guest composition), which the raw rate tracks and a shared-structure "
                        "model smooths away. Partial pooling therefore pays only where the day curve is flat (the trigger stream) and does not improve on no pooling elsewhere. "
                        "Complete pooling is far worse everywhere. Reported as measured.")
    for name in ("open", "conv"):
        bd = res["fits"][name]["best_day"]
        res["notes"].append(f"Best day ({name}): " + "; ".join(f"{D.STREAM_SHORT[s]} {b['map_day']} (P={max(b['p_best']):.2f}; true {b['true_best_day']}, raw {b['raw_best_day']})" for s, b in bd.items()) + ".")
    res["notes"].append("Mean-field AutoNormal ignores posterior correlation between the group sds and the effects, so cell intervals can be slightly too narrow; the full-rank cross-check "
                        "(AutoMultivariateNormal) is reported for the open-rate fit. RMSE is scored on one realised data set against the generator's cell means, so differences of a few percent are within noise.")
    res["notes"].append("Segment mix differs across streams (Leisure 75/25, F&B 55/45, trigger single segment); 'day' for the trigger stream is the send day of its event-driven emails, "
                        "which carries no real day-of-week effect (the generator gives the trigger no day shape), so its P(best day) should be near uniform.")
    return _jsonable(res)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o
