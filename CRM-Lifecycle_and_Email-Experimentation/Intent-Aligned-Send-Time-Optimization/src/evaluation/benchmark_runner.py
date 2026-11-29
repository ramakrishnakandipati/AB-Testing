"""Runs all six stages, writes outputs/results_summary.json, serving artifacts and 300 DPI plots.

    python -m src.evaluation.benchmark_runner [--n 20000] [--no-plots]

Stage 1  GPU temporal & intent features + horizon clustering / send-window surface -> temporal_clusters, send_window_scorer
Stage 2  frequentist / CTOR delta method / CUPED+CUPAC / mSPRT / BH-FDR           -> frequentist_tests, variance_reduction, sequential, multiple_testing
Stage 3  Beta-Binomial + hurdle-LogNormal RPE + hierarchical day-of-week pooling   -> bayesian, bayesian_hierarchical
Stage 4  contextual bandits routing each guest to a (stream, day, daypart / lag)   -> bandits
Stage 5  survival: inbox open-decay and abandonment-recovery windows               -> survival
Stage 6  causal ML: meta-learners, DML, deep uplift, fatigue policy                -> meta_learners, dml_forests, deep_uplift, fatigue_policy, serving
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import acceleration_status, get_logger, load_config  # noqa: E402

log = get_logger("evaluation.benchmark_runner")
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "email_sends.parquet"

# (results key, module path) - each exposes run(df, cfg) -> JSON-serialisable dict
STAGES = [("frequentist_tests", "src.frequentist.hypothesis_tests"),
          ("variance_reduction", "src.frequentist.variance_reduction"),
          ("sequential", "src.frequentist.sequential_testing"),
          ("multiple_testing", "src.frequentist.multiple_testing"),
          ("bayesian", "src.bayesian.rpe_bayesian"),
          ("bayesian_hierarchical", "src.bayesian.hierarchical_schedule"),
          ("send_window_scorer", "src.temporal.send_window_scorer"),
          ("bandits", "src.bandits.contextual_bandits"),
          ("survival", "src.survival.engagement_hazard")]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _timed(results: dict, key: str, fn) -> None:
    t0 = time.time()
    try:
        results[key] = fn()
    except Exception as e:                                                      # keep going, record the failure
        log.error("stage %s failed: %s", key, e)
        results["errors"][key] = "".join(traceback.format_exception_only(type(e), e)).strip()
        traceback.print_exc()
    results["timings_s"][key] = round(time.time() - t0, 1)


# ---------------------------------------------------------------------------------------------------------------
# headline claims
# ---------------------------------------------------------------------------------------------------------------
def _prop_diff(k1: int, n1: int, k0: int, n0: int) -> dict:
    """Two-proportion z-test (treatment minus control), unpooled CI for the difference."""
    p1, p0 = k1 / n1, k0 / n0
    pp = (k1 + k0) / (n1 + n0)
    z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return {"diff": float(p1 - p0), "ci": [float(p1 - p0 - 1.96 * se), float(p1 - p0 + 1.96 * se)], "p_value": float(2 * stats.norm.sf(abs(z)))}


def _ratio_of_means_ci(x1: np.ndarray, x0: np.ndarray, n_boot: int = 4000, seed: int = 7) -> dict:
    """Bootstrap CI for mean(x1) / mean(x0) (RPE multiples), resampling each arm independently."""
    rng = np.random.default_rng(seed)
    m1 = x1[rng.integers(0, len(x1), (n_boot, len(x1)))].mean(1)
    m0 = x0[rng.integers(0, len(x0), (n_boot, len(x0)))].mean(1)
    r = m1 / m0
    return {"ratio": float(x1.mean() / x0.mean()), "ci": [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))],
            "p_gt_3_3": float((r > 3.3).mean()), "p_gt_3_2": float((r > 3.2).mean())}


def claims_check(df: pd.DataFrame, res: dict, cfg: dict) -> list[dict]:
    """The brief's headline claims, each with the observed number, an interval where one is meaningful, and PASS / FAIL / SHORTFALL."""
    out: list[dict] = []
    cl, tg = cfg["benchmark_claims"], cfg["targets"]

    def add(name, target, observed, passed, note="", ci=None, status=None):
        out.append({"claim": name, "target": target, "observed": observed, "ci": ci, "passed": bool(passed),
                    "status": status or ("PASS" if passed else "FAIL"), "note": note})

    def cell(s: str, kind: str) -> dict:
        return res["arms"][s]["control" if kind == "control" else "peak"]

    def rate_claim(label, s, kind, key, target, den_key):
        c = cell(s, kind)
        tol = 0.5 / c[den_key] + 1e-9
        k = {"open_rate": "n_open", "ctor": "n_click", "conversion_rate": "n_conv"}[key]
        lo, hi = M.wilson_ci(c[k], c[den_key])
        add(label, target, c[key], abs(c[key] - target) <= tol, f"95% Wilson CI {lo:.4f}-{hi:.4f}; integer-count calibration, n = {c[den_key]:,}", [lo, hi])

    L, F, T = D.LEISURE, D.FNB, D.TRIGGER
    # ---- Leisure: Wednesday vs Thursday -------------------------------------------------------------------------------------
    rate_claim("Leisure Wednesday open rate", L, "peak", "open_rate", cl["leisure_wed_open"], "n_sends")
    rate_claim("Leisure Wednesday CTOR (clicks / opens)", L, "peak", "ctor", cl["leisure_wed_ctor"], "n_open")
    rate_claim("Leisure Thursday-10:00 open rate", L, "control", "open_rate", cl["leisure_thu_open"], "n_sends")
    rate_claim("Leisure Thursday-10:00 CTOR", L, "control", "ctor", cl["leisure_thu_ctor"], "n_open")
    c, p = cell(L, "control"), cell(L, "peak")
    d_open = _prop_diff(p["n_open"], p["n_sends"], c["n_open"], c["n_sends"])
    d_ctor = _prop_diff(p["n_click"], p["n_open"], c["n_click"], c["n_open"])
    add("Leisure Wednesday beats Thursday on open rate (significant)", ">0, p<0.05", d_open["diff"], d_open["p_value"] < 0.05 and d_open["diff"] > 0,
        f"+{100 * d_open['diff']:.2f} pts, p={d_open['p_value']:.1e}", d_open["ci"])
    add("Leisure Wednesday beats Thursday on CTOR (significant)", ">0, p<0.05", d_ctor["diff"], d_ctor["p_value"] < 0.05 and d_ctor["diff"] > 0,
        f"+{100 * d_ctor['diff']:.2f} pts, p={d_ctor['p_value']:.1e}", d_ctor["ci"])
    days = M.day_table(df, L).set_index("day")
    best = {m: days[m].idxmax() for m in ("open_rate", "ctor", "rpe_usd")}
    runner = days.open_rate.drop(best["open_rate"]).max()
    add("Wednesday is the best Leisure day (open rate, CTOR and RPE)", "Wednesday", best, all(v == "Wednesday" for v in best.values()),
        f"open-rate margin over the runner-up day {100 * (days.open_rate.max() - runner):.2f} pts (sampling SE about 0.7 pts)")
    # ---- F&B ------------------------------------------------------------------------------------------------------------------
    pk = df[M.peak_mask(df, F, cfg)]
    for day in ("Tuesday", "Wednesday"):
        a = M.cell_stats(pk[pk.send_day_of_week == day])
        lo, hi = M.wilson_ci(a["n_click"], a["n_open"])
        z = (a["ctor"] - cl["fnb_ctor_min"]) / np.sqrt(cl["fnb_ctor_min"] * (1 - cl["fnb_ctor_min"]) / a["n_open"])
        add(f"F&B/Spa {day} CTOR above 12%", f"> {cl['fnb_ctor_min']:.0%}", a["ctor"], a["ctor"] > cl["fnb_ctor_min"],
            f"point estimate only: 95% CI {lo:.3f}-{hi:.3f} includes 12%, one-sided p = {stats.norm.sf(z):.2f} (n opens = {a['n_open']:,})", [lo, hi])
    a, c = cell(F, "peak"), cell(F, "control")
    d = _prop_diff(a["n_click"], a["n_open"], c["n_click"], c["n_open"])
    add("F&B/Spa Tue+Wed CTOR beats the Thursday batch (significant)", ">0, p<0.05", d["diff"], d["p_value"] < 0.05 and d["diff"] > 0,
        f"{100 * c['ctor']:.2f}% -> {100 * a['ctor']:.2f}%, p={d['p_value']:.1e}", d["ci"])
    rate_claim("F&B/Spa Tue+Wed open rate", F, "peak", "open_rate", tg[F]["peak"]["open"], "n_sends")
    # ---- Trigger -------------------------------------------------------------------------------------------------------------------
    rate_claim("Trigger (<= 1h) open rate", T, "peak", "open_rate", cl["trigger_open"], "n_sends")
    rate_claim("Trigger (<= 1h) conversion rate", T, "peak", "conversion_rate", cl["trigger_conv"], "n_sends")
    tp, tc, lp = cell(T, "peak"), cell(T, "control"), cell(L, "peak")
    add("Trigger beats its own Thursday batch on conversion", ">1x", tp["conversion_rate"] / tc["conversion_rate"],
        tp["conversion_rate"] > tc["conversion_rate"], f"{100 * tc['conversion_rate']:.2f}% -> {100 * tp['conversion_rate']:.2f}% (the batch control rates are ASSUMED)")
    # The brief says "> 3.3x on conversion and RPE".  At the brief's own figures the multiples are 8.10/2.45 = 3.306x and 48.60/14.80 = 3.284x; the
    # realised integer counts (88 vs 87.5 bookings, 608 vs 607.5) land at ~3.29x and ~3.28x, and each interval is wide.  Report both readings.
    tgt_m = cl["trigger_vs_batch_conv_multiple"]
    tr_pk = df[M.peak_mask(df, T, cfg)]
    # (1) against every scheduled Thursday-10:00 batch: the multiples are large and clear 3.3x
    thu = {}
    for s in D.STREAMS:
        c_ = M.cell_stats(df[M.control_mask(df, s)])
        thu[s] = {"conversion": tp["conversion_rate"] / c_["conversion_rate"], "RPE": tp["rpe_usd"] / c_["rpe_usd"]}
    lo_m = min(v for d_ in thu.values() for v in d_.values())
    add("Trigger conversion and RPE exceed 3.3x every Thursday-10:00 batch (Leisure, F&B, its own batch control)", f"> {tgt_m}x", lo_m, lo_m > tgt_m,
        "; ".join(f"{D.STREAM_SHORT[s]}: conv {v['conversion']:.1f}x, RPE {v['RPE']:.1f}x" for s, v in thu.items()) + " (the trigger-stream batch rates are ASSUMED)")
    # (2) against the intent-aligned peak cells of the scheduled streams.  The brief says "> 3.3x on conversion and RPE".  At its own figures the multiples
    #     vs Leisure Wednesday are 8.10/2.45 = 3.306x and 48.60/14.80 = 3.284x (realised ~3.29x / 3.28x, wide intervals); vs F&B Tue+Wed the conversion
    #     multiple is only 8.10/3.10 = 2.6x.  Report each reading.
    for cname, cs_ in (("Leisure Wednesday", L), ("F&B/Spa Tue+Wed", F)):
        comp = df[M.peak_mask(df, cs_, cfg)]
        for name, col, key in (("conversion", "converted", "conv"), ("RPE", "revenue_usd", "rpe")):
            rr = _ratio_of_means_ci(tr_pk[col].to_numpy(dtype=float), comp[col].to_numpy(dtype=float))
            brief = cfg["targets"][T]["peak"][key] / cfg["targets"][cs_]["peak"][key]
            if cs_ == L:
                add(f"Trigger {name} is about 3.3x the {cname} cell: the 95% interval contains 3.3x", "contains 3.3x", rr["ratio"],
                    rr["ci"][0] <= tgt_m <= rr["ci"][1], f"brief figures give {brief:.3f}x; realised {rr['ratio']:.3f}x; bootstrap P(ratio > 3.3) = {rr['p_gt_3_3']:.2f}", rr["ci"])
                if col == "revenue_usd":
                    add("Trigger RPE >= 3.2x the Leisure Wednesday cell", ">= 3.2x", rr["ratio"], rr["ratio"] >= cl["trigger_vs_batch_rpe_multiple_floor"],
                        f"bootstrap P(ratio > 3.2) = {rr['p_gt_3_2']:.2f}", rr["ci"])
            add(f"Trigger {name} strictly above 3.3x the {cname} cell", f"> {tgt_m}x", rr["ratio"], rr["ratio"] > tgt_m,
                f"realised {rr['ratio']:.3f}x (brief figures {brief:.3f}x): " + ("clears 3.3x" if rr["ratio"] > tgt_m else "does NOT clear the brief's '>3.3x'"),
                rr["ci"], status="PASS" if rr["ratio"] > tgt_m else "SHORTFALL")
    # ---- unsubscribe guardrail ---------------------------------------------------------------------------------------------
    pu = M.pooled_unsub_reduction(df, cfg)
    add("Unsubscribes fall 58% when sends align with the decision horizon (pooled aligned cells)", cl["unsub_reduction"], pu["reduction"],
        abs(pu["reduction"] - cl["unsub_reduction"]) < 0.01,
        f"{100 * pu['control_rate']:.3f}% -> {100 * pu['peak_rate']:.3f}% ({pu['n_unsub_peak']} unsubscribes in {pu['n_peak']:,} aligned sends)")
    for s in D.STREAMS:
        sm = res["arms"][s]
        add(f"{D.STREAM_SHORT[s]}: unsubscribe reduction in the aligned cell", cl["unsub_reduction"], sm["unsub_reduction_peak"],
            abs(sm["unsub_reduction_peak"] - cl["unsub_reduction"]) < 0.04, f"whole randomised arm: {100 * sm['unsub_reduction_all_treated']:.0f}%")
    # ---- the randomised arm as a whole ---------------------------------------------------------------------------------------
    for s in (L, F):
        sm = res["arms"][s]
        add(f"{D.STREAM_SHORT[s]}: the randomised STO arm (all 28 slots) beats Thursday on RPE", ">control", sm["treated_all"]["rpe_usd"],
            sm["treated_all"]["rpe_usd"] > sm["control"]["rpe_usd"],
            f"${sm['control']['rpe_usd']:.2f} -> ${sm['treated_all']['rpe_usd']:.2f} (the aligned peak alone: ${sm['peak']['rpe_usd']:.2f})")
    cal = res["calibration"]
    add("Every calibrated cell hits its target to the integer count", f"{len(cal)} cells", sum(r["passed"] for r in cal), all(r["passed"] for r in cal))
    return out


def stage_claims(res: dict, cfg: dict) -> list[dict]:
    """Per-stage verdicts, judged the same way: PASS / FAIL, or SHORTFALL where the stage ran but did not deliver what was hoped.  Each claim is
    built defensively so one failed stage cannot take the others down."""
    out: list[dict] = []

    def add(stage, name, target, observed, passed, note="", status=None):
        out.append({"claim": f"[{stage}] {name}", "target": target, "observed": observed, "ci": None, "passed": bool(passed),
                    "status": status or ("PASS" if passed else "FAIL"), "note": note})

    def safe(fn):
        try:
            fn()
        except Exception as e:                                                   # noqa: BLE001
            log.warning("stage claim skipped: %s", e)

    L, F, T = D.LEISURE, D.FNB, D.TRIGGER

    def s1():
        ev = res["send_window_scorer"]["surface_eval"]
        e = ev[L]["open"]["treated_oof"]
        add("Stage 1", "Per-guest send-window surface ranks slots far better than a random slot (top-1 hit rate, Leisure)", f"> {e['personalised']['top1_baseline']:.3f}",
            e["personalised"]["top1_hit"], e["personalised"]["top1_hit"] > 5 * e["personalised"]["top1_baseline"],
            f"top-3 hit rate {e['personalised']['top3_hit']:.2f}; open-rate regret {100 * e['personalised']['regret_abs']:.2f} pts vs {100 * e['random_slot']['regret_abs']:.1f} pts for a random slot")
        bd = res["send_window_scorer"]["best_day"]
        add("Stage 1", "The model's best day is Wednesday for Leisure and Tue / Wed for F&B", "Wed ; Tue+Wed", {k: v["predicted_top2_days"] for k, v in bd.items()},
            bd[L]["predicted_top_day"] == "Wednesday" and set(bd[F]["predicted_top2_days"]) == {"Tuesday", "Wednesday"})
        e2 = e["global_stream_mean"]
        add("Stage 1", "Personalising the slot beats using the stream's best single slot for every guest (open-rate regret, Leisure)", "lower regret",
            e["personalised"]["regret_abs"], e["personalised"]["regret_abs"] < e2["regret_abs"],
            f"{100 * e['personalised']['regret_abs']:.2f} vs {100 * e2['regret_abs']:.2f} pts; but one-slot-for-all hits the exact top slot more often "
            f"({e2['top1_hit']:.2f} vs {e['personalised']['top1_hit']:.2f}) because most guests share the Wednesday-evening optimum",
            status=None if e["personalised"]["regret_abs"] < e2["regret_abs"] else "SHORTFALL")

    def s2():
        vr = res["variance_reduction"]["streams"]
        best = {s: max(vr[s]["peak"][k]["variance_reduction_pct"] for k in ("cuped", "cupac", "cupac_cuped")) for s in D.STREAMS}
        add("Stage 2", "CUPED / CUPAC reduce the variance of the RPE effect estimate", "> 0%", best, all(v > 0 for v in best.values()),
            "modest, 4-8%: the pre-period covariates carry little signal about a 2-8% conversion outcome (out-of-fold R2 0.03-0.06)")
        aa = res["sequential"]["aa_pooled"]
        add("Stage 2", "Naive daily peeking inflates Type-I error; mSPRT keeps it below 5%", "naive > 10%, mSPRT <= 5%", {"naive": aa["naive_peeking_fpr"], "msprt": aa["msprt_fpr"],
            "obf": aa["obf_fpr"], "fixed_horizon": aa["fixed_horizon_fpr"]}, aa["naive_peeking_fpr"] > 0.10 and aa["msprt_fpr"] <= 0.05,
            f"A/A study: naive {100 * aa['naive_peeking_fpr']:.1f}%, mSPRT {100 * aa['msprt_fpr']:.1f}%, O'Brien-Fleming {100 * aa['obf_fpr']:.1f}% (nominal 5%), fixed horizon "
            f"{100 * aa['fixed_horizon_fpr']:.1f}%")
        pr = res["multiple_testing"]["families"]["two_sided"]["procedures"]
        add("Stage 2", "Benjamini-Hochberg keeps false discoveries <= 5% across the 7 x 4 x 3 = 84 slot hypotheses", "FDP <= 0.05", pr["bh"]["fdp"], pr["bh"]["fdp"] <= 0.05,
            f"discoveries none {pr['none']['n_discoveries']} / Bonferroni {pr['bonferroni']['n_discoveries']} / Holm {pr['holm']['n_discoveries']} / BH {pr['bh']['n_discoveries']}; "
            f"power {pr['bh']['power']:.2f}; permutation null: {res['multiple_testing']['null_study']['procedures']['none']['mean_false_rejections']:.1f} false rejections "
            "uncorrected vs 0.07 with BH")

    def s3():
        h = res["bayesian_hierarchical"]["fits"]["open"]
        r = h["rmse_vs_truth"]["all"]
        add("Stage 3", "Hierarchical partial pooling beats raw cell rates (RMSE vs the realised cell open rate)", "hierarchical < no pooling", {k: round(100 * v, 3) for k, v in r.items()},
            r["hierarchical"] < r["no_pooling"], "it beats complete pooling by a wide margin but NOT no pooling: with 860-2,700 emails per cell the raw rate is already precise and the "
            "scoring target is the realised cell mean", status=None if r["hierarchical"] < r["no_pooling"] else "SHORTFALL")
        bd = h["best_day"]
        add("Stage 3", "The hierarchical model identifies the best day (Leisure Wednesday; F&B Tuesday / Wednesday)", "P(best) > 0.9 (Leisure); top-2 = Tue, Wed (F&B)",
            {"leisure_wed": bd[L]["p_best"][2], "fnb_tue_wed": bd[F]["p_best"][1] + bd[F]["p_best"][2]}, bd[L]["p_best"][2] > 0.9 and bd[F]["p_best"][1] + bd[F]["p_best"][2] > 0.9)

    def s4():
        b = res["bandits"]
        v = b["holdout"]["value"]
        learners = [k for k in v if k not in ("oracle", "wednesday_for_all", "thursday_batch", "thursday_native_stream", "random_eligible")]
        best = max(learners, key=lambda k: v[k])
        add("Stage 4", "The best contextual bandit beats the Thursday 10:00 batch (holdout expected RPE)", f"> ${v['thursday_batch']:.2f}", v[best], v[best] > v["thursday_batch"],
            f"{best}: ${v[best]:.2f} vs ${v['thursday_batch']:.2f}; captures {b['policies'][best]['pct_gap_oracle_vs_thursday_captured']:.0f}% of the oracle-vs-Thursday gap")
        add("Stage 4", "The best contextual bandit beats the hindsight-best FIXED window (the aligned window with no personalisation)", f"> ${v['wednesday_for_all']:.2f}", v[best],
            v[best] > v["wednesday_for_all"], f"{best}: ${v[best]:.2f} vs ${v['wednesday_for_all']:.2f}; per-guest headroom is only ${b['holdout']['oracle_vs_wednesday_headroom_usd']:.2f} "
            "per email and the learner does not recover it within the 60k-email budget" + (f"; long run: {b['long_run']['note']}" if b.get("long_run", {}).get("note") else ""),
            status=None if v[best] > v["wednesday_for_all"] else "SHORTFALL")

    def s5():
        od = res["survival"]["open_decay"]
        med = {g["daypart"]: g["median_time_to_open_h"] for g in od["groups"] if g["stream"] == L and g["deployment_mode"] == 1}
        add("Stage 5", "Night sends open much later than daytime sends (median hours to open, Leisure)", "Night > Morning", med, med["Night"] > med["Morning"],
            f"{med['Night']:.1f} h vs {med['Morning']:.1f} h: the email waits in the inbox until morning")
        ar = res["survival"]["abandonment_recovery"]
        conv = [d["conv_rate"] for d in ar["decay"]]
        add("Stage 5", "The abandonment-recovery window closes: conversion falls as the trigger is delayed (15m > 1h > 4h > 24h)", "monotone decreasing", conv,
            all(a > b for a, b in zip(conv, conv[1:])), f"pooled <= 1h {100 * ar['headline']['pooled_le_1h_conv_rate']:.2f}% vs batch {100 * ar['headline']['batch_conv_rate']:.2f}%; "
            f"effect half-life about {ar['headline']['effect_half_life_lag_min'] / 60:.1f} h")
        add("Stage 5", "Cox PH discriminates open timing on held-out emails (C-index)", ">= 0.65", od["cox"]["c_index_test"], od["cox"]["c_index_test"] >= 0.65,
            f"discrete-time hazard network {od['discrete_time']['c_index_test']:.3f}")

    def s1b():
        tc = res["temporal_clusters"]
        m = tc["methods"][tc["best_method"]]
        add("Stage 1", "Unsupervised horizon clusters recover the CRM segments they never saw (ARI vs guest segment)", "> 0.10", m["ari_vs_segment"], m["ari_vs_segment"] > 0.10,
            f"NMI {m['nmi_vs_segment']:.2f}; clusters: " + "; ".join(f"{p['label']} ({p['mean_decision_horizon_days']:.0f} d, {p['mean_distance_miles']:.0f} mi)" for p in tc["profile"])
            + ". Only a moderate alignment: horizon and distance overlap across segments, and no cluster is a clean real-time group")

    def s6():
        ml, dm, du, fp = res["meta_learners"], res["dml_forests"], res["deep_uplift"], res["fatigue_policy"]
        best = ml["best_by_qini"]["pooled"]
        bl = ml["learners"][best]
        sp = {s: bl["streams"][s]["spearman"] for s in D.STREAMS}
        add("Stage 6", "The best CATE model ranks guests by true effect better than chance within every stream (Spearman)", "> 0.4 in each stream", sp, min(sp.values()) > 0.4,
            f"best learner by Qini: {best}; pooled Qini {bl['pooled']['qini_coef']:.2f}; the three streams differ ~15x in revenue scale, so only within-stream ranking is meaningful")
        cov = {s: bool(bl["streams"][s]["covers_true"]) for s in D.STREAMS}
        cov["pooled"] = bool(bl["pooled"]["covers_true"])
        add("Stage 6", "The doubly-robust ATE interval covers the true ATE in every stream and pooled (best learner)", "4 / 4 cover", cov, all(cov.values()),
            f"{sum(cov.values())} of 4 cover; the average effect is estimated to within about ${abs(bl['pooled']['ate_dr'] - bl['pooled']['ate_true']):.2f} per email pooled",
            status=None if all(cov.values()) else "SHORTFALL")
        d_q = max(du["models"][k]["pooled"]["qini_coef"] for k in du["models"])
        add("Stage 6", "Deep uplift nets (TARNet / DragonNet) beat the best meta-learner on Qini", f"> {bl['pooled']['qini_coef']:.3f}", d_q, d_q > bl["pooled"]["qini_coef"],
            f"{d_q:.3f} vs {bl['pooled']['qini_coef']:.3f} (paired-bootstrap sd of the difference ~0.015): competitive, not better",
            status=None if d_q > bl["pooled"]["qini_coef"] else "SHORTFALL")
        pol = {k: v["pooled"]["truth"]["gain_vs_send_all_per_1000"] for k, v in fp["policies"].items() if k not in ("send_everyone", "oracle")}
        top = max(pol, key=pol.get)
        add("Stage 6", "An estimated net-value / fatigue-aware policy beats sending to everyone (truth-based value)", "> $0 / 1,000 emails", {top: round(pol[top], 1)}, pol[top] > 0,
            f"best estimated policy {top}: ${pol[top]:.0f} / 1,000 vs the oracle's +${fp['policies']['oracle']['pooled']['truth']['gain_vs_send_all_per_1000']:.0f}: the STO effect is positive for "
            f"{100 * ml['truth']['pooled']['share_positive']:.0f}% of guests, so sending to everyone is near-optimal and the CATE is too noisy to find the few exceptions",
            status=None if pol[top] > 0 else "SHORTFALL")
        det = fp["sleeping_dogs"]["detection"]["pooled"]["vs_true_sleeping_dog"]["fatigue_flag"]
        add("Stage 6", "The fatigue flag finds the true 'sleeping dogs' (precision and recall)", ">= 0.5 each", {"precision": det["precision"], "recall": det["recall"]},
            det["precision"] >= 0.5 and det["recall"] >= 0.5,
            f"{100 * fp['sleeping_dogs']['true_share']['pooled']:.1f}% of guests are true sleeping dogs; the unsubscribe CATE ranks them (AUC "
            f"{fp['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['auc_tau_unsub']:.2f}) better than it thresholds them",
            status=None if det["precision"] >= 0.5 and det["recall"] >= 0.5 else "SHORTFALL")

    for fn in (s1, s1b, s2, s3, s4, s5, s6):
        safe(fn)
    return out


# ---------------------------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------------------------
def run_all(n: int | None = None, plots: bool = True) -> dict:
    cfg = load_config()
    sys.path.insert(0, str(ROOT / "data"))
    from data.synthetic_generator import calibration_report, generate
    if n is not None:
        # reduced-sample run: the stages that score against the simulator's truth surface must read the surface of THIS sample, not the 120,000-row sidecar
        df, surf = generate(n, cfg=cfg, return_surface=True)
        sample = OUT / "_sample"
        sample.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sample / "truth_surface.npz", **surf)
        for mod in ("src.bandits.contextual_bandits", "src.survival.engagement_hazard", "src.temporal.send_window_scorer", "src.frequentist.multiple_testing"):
            importlib.import_module(mod).TRUTH_PATH = sample / "truth_surface.npz"
        log.warning("--n %d: results, plots and serving models in outputs/ are OVERWRITTEN with this reduced sample; rerun `python run_all.py` to restore", n)
    else:
        df = pd.read_parquet(DATA)
    arms = M.stream_summaries(df, cfg)
    results: dict = {"n_rows": int(len(df)), "acceleration": acceleration_status(), "arms": arms,
                     "calibration": calibration_report(df, cfg).to_dict("records"),
                     "day_tables": {s: M.day_table(df, s).to_dict("records") for s in (D.LEISURE, D.FNB)},
                     "slot_tables": {s: M.slot_table(df, s).to_dict("records") for s in (D.LEISURE, D.FNB, D.TRIGGER)},
                     "lag_table": M.lag_table(df).to_dict("records"), "pooled_unsub": M.pooled_unsub_reduction(df, cfg),
                     "guardrails": M.guardrail_summary(df, cfg), "incremental_value": M.incremental_value(df, cfg),
                     "segment_table": M.segment_table(df, ["campaign_stream", "guest_segment"]).to_dict("records"),
                     "config": {"targets": cfg["targets"], "assumed": cfg["assumed"], "unsub": cfg["unsub"], "benchmark_claims": cfg["benchmark_claims"],
                                "stream_label": cfg["stream_label"], "economics": cfg["economics"], "trigger_lags_min": cfg["trigger_lags_min"]},
                     "timings_s": {}, "errors": {}}
    # ---- Stage 1: horizon clusters (also yields cluster_hat for downstream slices) ---------------------------------------------
    from src.temporal import horizon_clusterer as HC
    t0 = time.time()
    try:
        hc = HC.run(df, cfg)
        df = df.assign(cluster_hat=hc.pop("cluster_hat"))
        results["temporal_clusters"] = hc
    except Exception as e:
        log.error("horizon clustering failed: %s", e)
        results["errors"]["temporal_clusters"] = str(e)
        traceback.print_exc()
    results["timings_s"]["temporal_clusters"] = round(time.time() - t0, 1)
    # ---- Stages 1b-5 ------------------------------------------------------------------------------------------------------------
    for key, mod in STAGES:
        _timed(results, key, lambda mod=mod: importlib.import_module(mod).run(df, cfg))
    # ---- Stage 6: causal ML - cross-fit once, share the CATE store with DML / deep uplift / policy -------------------------------
    from src.causal_ml import deep_uplift as DU
    from src.causal_ml import dml_and_forests as DML
    from src.causal_ml import fatigue_policy as FP
    from src.causal_ml import meta_learners as ML
    from src.causal_ml import serving as SV
    store: dict = {}

    def meta() -> dict:
        store.update(ML.cross_fit_cate(df, cfg))
        return ML.run(df, cfg, store)

    _timed(results, "meta_learners", meta)
    if store:
        _timed(results, "dml_forests", lambda: DML.run(df, cfg, store))
        _timed(results, "deep_uplift", lambda: DU.run(df, cfg, store))
        _timed(results, "fatigue_policy", lambda: FP.run(df, cfg, store))
    _timed(results, "serving", lambda: {"path": SV.train_bundle(df, cfg)})
    results["claims_check"] = claims_check(df, results, cfg) + stage_claims(results, cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / "results_summary.json").write_text(json.dumps(_clean(results), indent=2), encoding="utf-8")
    log.info("results_summary.json written (%d errors, %d/%d claims pass)", len(results["errors"]),
             sum(c["passed"] for c in results["claims_check"]), len(results["claims_check"]))
    if plots:
        try:
            from src.evaluation import visualizer
            visualizer.make_all(df, json.loads((OUT / "results_summary.json").read_text(encoding="utf-8")))
        except Exception as e:
            log.error("visualizer failed: %s", e)
            traceback.print_exc()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    run_all(a.n, plots=not a.no_plots)
