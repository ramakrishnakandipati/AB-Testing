"""Runs all six stages, writes outputs/results_summary.json, serving artifacts and 300 DPI plots.

    python -m src.evaluation.benchmark_runner [--n 20000] [--no-plots]

Stage 1  GPU micro-segmentation (<5,000 per segment)        -> segmentation
Stage 2  frequentist / CUPED+CUPAC / mSPRT / multiplicity    -> frequentist_tests, variance_reduction, sequential, multiple_testing
Stage 3  Beta-Binomial + hierarchical Bayesian pooling       -> bayesian, bayesian_hierarchical
Stage 4  contextual bandits                                  -> bandits
Stage 5  survival / time-to-repeat-booking                   -> survival
Stage 6  causal ML: meta-learners, DML, deep uplift, fatigue -> meta_learners, dml_forests, deep_uplift, fatigue_policy, serving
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import acceleration_status, get_logger, load_config  # noqa: E402

log = get_logger("evaluation.benchmark_runner")
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "crm_sends.parquet"

# (results key, module path) - each exposes run(df, cfg) -> JSON-serialisable dict
STAGES = [("frequentist_tests", "src.frequentist.hypothesis_tests"),
          ("variance_reduction", "src.frequentist.variance_reduction"),
          ("sequential", "src.frequentist.sequential_testing"),
          ("multiple_testing", "src.frequentist.multiple_testing"),
          ("bayesian", "src.bayesian.beta_binomial"),
          ("bayesian_hierarchical", "src.bayesian.hierarchical_crm"),
          ("bandits", "src.bandits.contextual_bandits"),
          ("survival", "src.survival.repeat_booking_hazard")]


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


def claims_check(res: dict, cfg: dict) -> list[dict]:
    """The headline claims, each with the observed number and a pass / fail (statistical and point-estimate readings)."""
    out: list[dict] = []
    tiers = res["arms"]
    rv, wl = tiers.get(D.REVINATE), tiers.get(D.WAILEA)
    tg, cl = cfg["targets"], cfg["benchmark_claims"]
    fq = res.get("frequentist_tests", {}).get("tiers", {})

    def add(name, target, observed, passed, note=""):
        out.append({"claim": name, "target": target, "observed": observed, "passed": bool(passed), "note": note})

    if rv:
        c, t = rv["control"], rv["treatment"]
        add("Revinate micro-segment open rate", cl["revinate_open"], t["open_rate"], abs(t["open_rate"] - cl["revinate_open"]) < 5e-4)
        add("Revinate micro-segment CTR", cl["revinate_ctr"], t["ctr"], abs(t["ctr"] - cl["revinate_ctr"]) < 5e-4)
        add("Revinate batch-and-blast open rate", tg[D.REVINATE]["open"][0], c["open_rate"], abs(c["open_rate"] - tg[D.REVINATE]["open"][0]) < 5e-4)
        add("Revinate batch-and-blast CTR", tg[D.REVINATE]["ctr"][0], c["ctr"], abs(c["ctr"] - tg[D.REVINATE]["ctr"][0]) < 5e-4)
        add("Revinate conversion multiplier (point estimate)", cl["revinate_conversion_multiplier"], rv["multiplier"],
            9.9 <= rv["multiplier"] <= 10.2, "2.21% / 0.22% = 10.045x")
        cc = fq.get(D.REVINATE, {}).get("claims", {})
        if cc:
            add("Revinate 10x conversion: 95% Fieller CI contains 10x", "contains 10", cc["conversion_multiplier_ci_fieller"], cc["ci_contains_10x"],
                f"one-sided p(ratio<=8x)={cc['p_ratio_le_8x']:.3f}; p(ratio<=10x)={cc['p_ratio_le_10x']:.2f}")
        add("Revinate unsubscribe reduction > 65%", cl["revinate_unsub_reduction_min"], rv["unsub_reduction"], rv["unsub_reduction"] > cl["revinate_unsub_reduction_min"],
            "0.68% -> 0.19% = -72%")
        if cc:
            add("Revinate unsubscribe reduction > 65% (95% CI lower bound)", cl["revinate_unsub_reduction_min"], cc["unsub_reduction_ci"][0],
                cc["unsub_reduction_gt_65pct"])
    if wl:
        rc, rt = wl["control"]["repeat_rate"], wl["treatment"]["repeat_rate"]
        add("Hotel Wailea repeat-guest rate (control)", tg[D.WAILEA]["repeat"][0], rc, abs(rc - tg[D.WAILEA]["repeat"][0]) < 5e-4)
        add("Hotel Wailea repeat-guest rate (micro-segment)", tg[D.WAILEA]["repeat"][1], rt, abs(rt - tg[D.WAILEA]["repeat"][1]) < 5e-4)
        add("Hotel Wailea repeat guests +100% (point estimate)", cl["wailea_repeat_lift"], rt / rc - 1, abs((rt / rc - 1) - 1.0) < 0.01, "6.40% -> 12.82% = +100.3%")
        wc = fq.get(D.WAILEA, {}).get("claims", {})
        if wc:
            add("Hotel Wailea +100%: 95% Fieller CI contains +100%", "contains 1.0", wc["repeat_lift_ci_fieller"], wc["doubled"])
        add("Hotel Wailea ADR preserved (TOST non-inferior)", f">= -${cfg['adr']['tost_margin_usd_wailea']:.0f}",
            fq.get(D.WAILEA, {}).get("adr_tost", {}).get("diff"), fq.get(D.WAILEA, {}).get("adr_tost", {}).get("noninferior", False))
    cap = res["cap"]
    add("Every micro-campaign audience < 5,000", cap["micro_cap"], cap["max_micro_audience"], cap["all_micro_below_cap"],
        f"{cap['n_micro_campaigns']} micro-campaigns")
    add("Every batch-and-blast audience >= 50,000", cap["batch_min"], cap["min_blast_audience"], cap["all_blasts_at_least_batch_min"])
    seg = res.get("segmentation", {}).get("tiers", {})
    if seg:
        worst = max(m["max_size"] for t in seg.values() for m in t["methods"].values())
        add("Stage-1 segments < 5,000 (every method, every tier)", cap["micro_cap"], worst, worst < cap["micro_cap"])
    return out


def run_all(n: int | None = None, plots: bool = True) -> dict:
    cfg = load_config()
    if n is not None:
        sys.path.insert(0, str(ROOT / "data"))
        from data.synthetic_generator import calibration_report, generate
        df = generate(n, cfg=cfg)
    else:
        from data.synthetic_generator import calibration_report
        df = pd.read_parquet(DATA)
    results: dict = {"n_rows": int(len(df)), "acceleration": acceleration_status(), "arms": M.tier_summaries(df),
                     "calibration": calibration_report(df, cfg).to_dict("records"), "cap": M.cap_report(df, cfg),
                     "guardrails": M.guardrail_summary(df, cfg), "incremental_value": M.incremental_value(df),
                     "cohorts": M.cohort_table(df).to_dict("records"), "size_bands": M.size_band_table(df).to_dict("records"),
                     "config": {"targets": cfg["targets"], "economics": cfg["economics"], "assumed": cfg["assumed"],
                                "benchmark_claims": cfg["benchmark_claims"], "micro_cap": cfg["experiment"]["micro_cap"],
                                "batch_min": cfg["experiment"]["batch_min"], "horizon_days": cfg["experiment"]["horizon_days"],
                                "offers": cfg["offers"], "send_slots": cfg["send_slots"], "subject_styles": cfg["subject_styles"],
                                "archetype_label": cfg["archetype_label"], "tier_label": cfg["tier_label"]},
                     "timings_s": {}, "errors": {}}
    # ---- Stage 1: segmentation (also yields segment_hat for downstream slices) -------------------------------------
    from src.segmentation import micro_segmenter as SEG
    t0 = time.time()
    try:
        seg = SEG.run(df, cfg)
        df = df.assign(segment_hat=seg.pop("segment_hat"))
        results["segmentation"] = seg
    except Exception as e:
        log.error("segmentation failed: %s", e)
        results["errors"]["segmentation"] = str(e)
        traceback.print_exc()
    results["timings_s"]["segmentation"] = round(time.time() - t0, 1)
    # ---- Stages 2-5 -----------------------------------------------------------------------------------------------
    for key, mod in STAGES:
        _timed(results, key, lambda mod=mod: importlib.import_module(mod).run(df, cfg))
    # ---- Stage 6: causal ML - cross-fit once, share the CATE store with DML / deep uplift / policy -------------------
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
    results["claims_check"] = claims_check(results, cfg)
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
