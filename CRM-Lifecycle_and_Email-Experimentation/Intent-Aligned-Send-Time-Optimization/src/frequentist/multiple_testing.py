"""Stage 2d - multiplicity across the 7 x 4 x 3 = 84 (stream, day, daypart) send-slot hypotheses.

Each hypothesis compares the treated emails sent in ONE slot (`slot_id` = day * 4 + daypart; for the trigger stream the send slot of
the treated rows, lags pooled) with that stream's whole Thursday-10:00 control group, on OPEN rate (pooled two-proportion z; RPE Welch
p is reported as a secondary).  Procedures over the 84-hypothesis family: none (raw alpha), Bonferroni, Holm (FWER, step-down) and
Benjamini-Hochberg (FDR, step-up).  The generator's truth scores them: a cell is a TRUE-effect cell when the mean over its guests of the
true open probability of the slot actually sent (`truth_surface.npz` `open`; arm = stream offset + slot_id, trigger: arm 56 + lag index
of the lag actually sent) minus the mean `p_open0` of the control rows exceeds `truth_threshold_pp` (0.5 pp).  Realised false-discovery
proportion (FDP) and power are reported per procedure.  Primary tests are TWO-sided (a rejection in either direction is a discovery);
the one-sided "slot beats control" family is reported alongside because the truth label is one-directional.  A permutation-null study
(arm / slot labels reshuffled over the pooled rows of each stream) shows how many false rejections each procedure lets through when
there is no effect at all.

Result dict
  alpha, n_hypotheses, truth_threshold_pp, days[], dayparts[], notes
  families[two_sided | one_sided]
      procedures[none | bonferroni | holm | bh]   n_discoveries, true_discoveries, false_discoveries, fdp, power, fwer_event, by_stream{}
      n_true_effect_cells
  cells[]            one row per hypothesis: stream, day, daypart, slot_id, n_treated, n_control, open rates, lift, z, p, p_adj_*, reject_*, true_lift, true_effect
  matrices[stream]   7 x 4 lists: p_raw, p_bh, p_holm, open_lift_pp, open_lift_rel, true_lift_pp, n_treated, rpe_p, rpe_diff, reject_{none,bonferroni,holm,bh}
  null_study         permutation-null false rejections per procedure (mean, P(any))
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_logger, log_acceleration_status  # noqa: E402

log = get_logger("frequentist.multiple_testing")
ARM = M.ARM
PROCS = ("none", "bonferroni", "holm", "bh")
STREAM_OFFSET = {D.LEISURE: D.ARM_LEISURE0, D.FNB: D.ARM_FNB0}
TRUTH_PATH = ROOT / "data" / "truth_surface.npz"            # the benchmark runner repoints this (and the other stages') at a sample surface for `--n` runs


def two_prop_z(k1, n1, k0, n0) -> np.ndarray:
    """Vectorised pooled two-proportion z statistics (treated minus control)."""
    k1, n1, k0, n0 = (np.asarray(x, dtype=np.float64) for x in (k1, n1, k0, n0))
    pp = (k1 + k0) / (n1 + n0)
    se = np.sqrt(np.clip(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-18, None))
    return (k1 / n1 - k0 / n0) / se


def adjusted_p(P: np.ndarray) -> dict[str, np.ndarray]:
    """Adjusted p-values along the last axis (any leading replicate axes): Bonferroni, Holm (step-down) and Benjamini-Hochberg (step-up).
    A hypothesis is rejected at level alpha iff its adjusted p < alpha.  (Written out because statsmodels' multipletests calls gc.collect()
    on every call, which dominates the permutation study.)"""
    P = np.asarray(P, dtype=np.float64)
    m = P.shape[-1]
    order = np.argsort(P, axis=-1)
    ps = np.take_along_axis(P, order, -1)
    ranks = np.arange(1, m + 1)
    holm = np.minimum(np.maximum.accumulate(ps * (m - ranks + 1), axis=-1), 1.0)
    bh = np.minimum(np.minimum.accumulate((ps * m / ranks)[..., ::-1], axis=-1)[..., ::-1], 1.0)
    out = {"none": P, "bonferroni": np.minimum(P * m, 1.0)}
    for name, a in (("holm", holm), ("bh", bh)):
        buf = np.empty_like(a)
        np.put_along_axis(buf, order, a, -1)
        out[name] = buf
    return out


def adjust(p: np.ndarray, alpha: float) -> dict:
    """Multiplicity procedures on a vector of p-values: {name: (rejection mask, adjusted p)}."""
    return {k: (v < alpha, v) for k, v in adjusted_p(p).items()}


def score(reject: np.ndarray, truth: np.ndarray) -> dict:
    """Discoveries, false discoveries, FDP and power of a rejection mask against the true-effect labels."""
    nd = int(reject.sum())
    td = int((reject & truth).sum())
    nt = int(truth.sum())
    return {"n_discoveries": nd, "true_discoveries": td, "false_discoveries": nd - td, "fdp": (nd - td) / nd if nd else 0.0,
            "power": td / nt if nt else float("nan"), "fwer_event": bool(nd - td > 0)}


def _load_truth_open(df: pd.DataFrame) -> np.ndarray | None:
    path = TRUTH_PATH
    if not path.exists():
        return None
    with np.load(path) as z:
        op = z["open"]
    return op if op.shape[0] == len(df) else None


def _cell_table(df: pd.DataFrame, cfg: dict, truth_open: np.ndarray | None) -> pd.DataFrame:
    rows = []
    pos = np.arange(len(df))
    lag_idx = {int(l): i for i, l in enumerate(D.LAGS)}
    for s in D.STREAMS:
        in_s = (df.campaign_stream == s).to_numpy()
        ctrl = in_s & (df[ARM] == 0).to_numpy()
        n0, k0 = int(ctrl.sum()), int(df.opened.to_numpy()[ctrl].sum())
        rev0 = df.revenue_usd.to_numpy()[ctrl]
        p0_true = float(df.p_open0.to_numpy()[ctrl].mean())
        for day in range(D.N_DAYS):
            for part in range(D.N_PARTS):
                sl = day * D.N_PARTS + part
                m = in_s & (df[ARM] == 1).to_numpy() & (df.slot_id.to_numpy() == sl)
                n1, k1 = int(m.sum()), int(df.opened.to_numpy()[m].sum())
                rev1 = df.revenue_usd.to_numpy()[m]
                row = {"stream": s, "day": D.DAYS[day], "daypart": D.DAYPARTS[part], "day_idx": day, "part_idx": part, "slot_id": sl,
                       "n_treated": n1, "n_control": n0, "k_treated": k1, "k_control": k0}
                if truth_open is not None and n1:
                    if s == D.TRIGGER:
                        arms = np.array([D.ARM_TRIG0 + lag_idx[int(l)] for l in df.trigger_lag_minutes.to_numpy()[m]])
                    else:
                        arms = np.full(n1, STREAM_OFFSET[s] + sl)
                    row["true_open_treated"] = float(truth_open[pos[m], arms].mean())
                    row["true_open_control"] = p0_true
                    row["true_lift"] = row["true_open_treated"] - p0_true
                if n1 > 1:
                    row["rpe_diff"] = float(rev1.mean() - rev0.mean())
                    va, vb = rev1.var(ddof=1) / n1, rev0.var(ddof=1) / n0
                    dfw = (va + vb) ** 2 / (va ** 2 / (n1 - 1) + vb ** 2 / (n0 - 1))
                    row["rpe_p"] = float(2 * stats.t.sf(abs(row["rpe_diff"]) / np.sqrt(va + vb), dfw))
                rows.append(row)
    t = pd.DataFrame(rows)
    t["open_treated"], t["open_control"] = t.k_treated / t.n_treated, t.k_control / t.n_control
    t["open_lift"] = t.open_treated - t.open_control
    t["open_lift_rel"] = t.open_treated / t.open_control - 1
    t["z"] = two_prop_z(t.k_treated, t.n_treated, t.k_control, t.n_control)
    t["p_two_sided"] = 2 * stats.norm.sf(np.abs(t.z))
    t["p_one_sided"] = stats.norm.sf(t.z)
    return t


def _family(t: pd.DataFrame, pcol: str, alpha: float, thr: float) -> tuple[dict, dict]:
    has_truth = "true_lift" in t
    truth = (t.true_lift > thr).to_numpy() if has_truth else np.zeros(len(t), dtype=bool)
    adj = adjust(t[pcol].to_numpy(), alpha)
    procs = {}
    for name, (rej, padj) in adj.items():
        blk = score(rej, truth)
        blk["by_stream"] = {s: {"n_discoveries": int((rej & (t.stream == s).to_numpy()).sum()),
                                "false_discoveries": int((rej & ~truth & (t.stream == s).to_numpy()).sum()) if has_truth else None}
                            for s in D.STREAMS}
        procs[name] = blk
    return {"procedures": procs, "n_true_effect_cells": int(truth.sum()) if has_truth else None, "p_column": pcol}, adj


def null_study(t: pd.DataFrame, df: pd.DataFrame, alpha: float, n_rep: int, seed: int) -> dict:
    """No-effect world: for each stream the pooled rows (every treated slot + control) have their arm / slot labels randomly reshuffled
    (multivariate-hypergeometric successes per cell), all 84 two-sided tests are redone and the procedures applied."""
    rng = np.random.default_rng(seed)
    K = len(t)
    P = np.empty((n_rep, K))
    col = 0
    for s in D.STREAMS:
        ts = t[t.stream == s]
        n_cells = ts.n_treated.to_numpy().astype(int)
        n0 = int(ts.n_control.iloc[0])
        k_tot = int(ts.k_treated.sum() + ts.k_control.iloc[0])
        n_left, k_left = int(n_cells.sum() + n0), np.full(n_rep, k_tot)
        n_left_v = np.full(n_rep, n_left)
        kc = np.empty((n_rep, len(ts)))
        for j, nc in enumerate(n_cells):
            kj = rng.hypergeometric(k_left, n_left_v - k_left, int(nc))
            kc[:, j] = kj
            k_left, n_left_v = k_left - kj, n_left_v - int(nc)
        k0 = k_left                                                                        # what is left over is the control group
        z = two_prop_z(kc, n_cells[None], k0[:, None], n0)
        P[:, col:col + len(ts)] = 2 * stats.norm.sf(np.abs(z))
        col += len(ts)
    rej = {name: v < alpha for name, v in adjusted_p(P).items()}
    return {"n_replicates": n_rep, "n_hypotheses": K,
            "procedures": {p: {"mean_false_rejections": float(rej[p].sum(1).mean()), "p_any_false_rejection": float((rej[p].sum(1) > 0).mean())} for p in PROCS},
            "p_value_uniformity_ks": float(stats.kstest(P.ravel(), "uniform").pvalue)}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """The 84-hypothesis send-slot grid with none / Bonferroni / Holm / BH and truth-scored FDP and power (see the module docstring)."""
    log_acceleration_status(__name__)
    alpha = cfg["experiment"]["alpha"]
    thr = float(cfg.get("multiple_testing", {}).get("truth_threshold_pp", 0.5)) / 100.0
    n_rep = int(cfg.get("multiple_testing", {}).get("null_reps", 500))
    df = df.reset_index(drop=True)
    truth_open = _load_truth_open(df)
    t = _cell_table(df, cfg, truth_open)
    res: dict = {"alpha": alpha, "n_hypotheses": int(len(t)), "truth_threshold_pp": thr * 100, "days": D.DAYS, "dayparts": D.DAYPARTS,
                 "streams": D.STREAMS, "families": {}, "notes": []}
    adjs = {}
    for fam, pcol in (("two_sided", "p_two_sided"), ("one_sided", "p_one_sided")):
        res["families"][fam], adjs[fam] = _family(t, pcol, alpha, thr)
    a2 = adjs["two_sided"]
    for name, (rej, padj) in a2.items():
        t[f"reject_{name}"] = rej
        t[f"p_adj_{name}"] = padj
    t["true_effect"] = (t.true_lift > thr) if "true_lift" in t else None
    cols = ["stream", "day", "daypart", "slot_id", "n_treated", "n_control", "open_treated", "open_control", "open_lift", "open_lift_rel", "z", "p_two_sided",
            "p_one_sided", "rpe_diff", "rpe_p", "true_open_treated", "true_open_control", "true_lift", "true_effect"] + [f"{k}_{n}" for n in PROCS for k in ("reject", "p_adj")]
    res["cells"] = t[[c for c in cols if c in t]].to_dict("records")
    mats: dict = {}
    for s in D.STREAMS:
        ts = t[t.stream == s].sort_values("slot_id")
        grid = lambda c: ts[c].to_numpy(dtype=np.float64).reshape(D.N_DAYS, D.N_PARTS).tolist()                  # noqa: E731
        mats[s] = {"p_raw": grid("p_two_sided"), "p_bh": grid("p_adj_bh"), "p_holm": grid("p_adj_holm"), "open_lift_pp": (ts.open_lift * 100).to_numpy().reshape(D.N_DAYS, D.N_PARTS).tolist(),
                   "open_lift_rel": grid("open_lift_rel"), "n_treated": ts.n_treated.to_numpy().reshape(D.N_DAYS, D.N_PARTS).tolist(),
                   "rpe_p": grid("rpe_p"), "rpe_diff": grid("rpe_diff"),
                   **{f"reject_{n}": ts[f"reject_{n}"].to_numpy().reshape(D.N_DAYS, D.N_PARTS).tolist() for n in PROCS}}
        if "true_lift" in ts:
            mats[s]["true_lift_pp"] = (ts.true_lift * 100).to_numpy().reshape(D.N_DAYS, D.N_PARTS).tolist()
    res["matrices"] = mats
    res["null_study"] = null_study(t, df, alpha, n_rep, cfg["experiment"]["seed"] + 31)

    pr = res["families"]["two_sided"]["procedures"]
    nt = res["families"]["two_sided"]["n_true_effect_cells"]
    if nt is not None:
        res["notes"].append(f"{res['n_hypotheses']} hypotheses, {nt} true-effect cells (> {thr * 100:.1f} pp true open lift vs control). Discoveries (two-sided) / FDP / power: "
                            + "; ".join(f"{p} {pr[p]['n_discoveries']} / {pr[p]['fdp']:.2f} / {pr[p]['power']:.2f}" for p in PROCS) + ".")
    nl = res["null_study"]["procedures"]
    res["notes"].append("Permutation null (no effect anywhere): mean false rejections of "
                        + ", ".join(f"{p} {nl[p]['mean_false_rejections']:.2f}" for p in PROCS) + f" out of {res['n_hypotheses']}; P(any) "
                        + ", ".join(f"{p} {nl[p]['p_any_false_rejection']:.2f}" for p in PROCS) + ".")
    if nt is not None:
        tc = [c for c in res["cells"] if c.get("true_effect")]
        det = [c["true_lift"] for c in tc if c["reject_bh"]]
        mis = [c["true_lift"] for c in tc if not c["reject_bh"]]
        if mis:
            res["notes"].append(f"BH misses {len(mis)} of {len(tc)} true-effect cells: their median true open lift is {100 * np.median(mis):.1f} pp vs {100 * np.median(det):.1f} pp for the detected cells "
                                "- a power limit of 300-900 emails per slot, not an error-rate failure.")
    if cfg.get("multiple_testing") is None:
        res["notes"].append("Config keys assumed (not in the yaml): multiple_testing.truth_threshold_pp (default 0.5), multiple_testing.null_reps (default 500).")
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
    if o is None:
        return None
    try:
        if pd.isna(o) and not isinstance(o, (str, bool)):
            return float("nan")
    except (TypeError, ValueError):
        pass
    return o
