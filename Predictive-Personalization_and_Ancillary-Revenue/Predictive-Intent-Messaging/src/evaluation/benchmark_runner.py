"""Runs every stage (propensity -> frequentist -> Bayesian -> bandits -> causal ML), writes
outputs/results_summary.json, serving models and 300 DPI plots.

    python -m src.evaluation.benchmark_runner [--n 20000]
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
from src.utils.gpu_backend import acceleration_status, get_logger, load_config, xgb_params  # noqa: E402

log = get_logger("evaluation.benchmark_runner")
OUT = ROOT / "outputs"
SESSIONS = ROOT / "data" / "sessions.parquet"

# (results key, module path) - each exposes run(df, cfg) -> JSON-serialisable dict
STAGES = [("frequentist_tests", "src.frequentist.hypothesis_tests"),
          ("variance_reduction", "src.frequentist.variance_reduction"),
          ("sequential", "src.frequentist.sequential_testing"),
          ("multiple_testing", "src.frequentist.multiple_testing"),
          ("bayesian", "src.bayesian.beta_binomial"),
          ("bayesian_hierarchical", "src.bayesian.hierarchical_brands"),
          ("bandits", "src.bandits.contextual_bandits"),
          ("dml_forests", "src.causal_ml.dml_and_forests"),
          ("deep_uplift", "src.causal_ml.deep_uplift")]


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
    except Exception as e:                                           # keep going, record the failure
        log.error("stage %s failed: %s", key, e)
        results["errors"][key] = "".join(traceback.format_exception_only(type(e), e)).strip()
        traceback.print_exc()
    results["timings_s"][key] = round(time.time() - t0, 1)


def run_all(n: int | None = None, plots: bool = True) -> dict:
    cfg = load_config()
    if n is not None:
        sys.path.insert(0, str(ROOT / "data"))
        from data.synthetic_generator import generate
        df = generate(n, cfg=cfg)
    else:
        df = pd.read_parquet(SESSIONS)
    results: dict = {"n_sessions": int(len(df)), "acceleration": acceleration_status(),
                     "arms": M.arm_summary(df), "brands": M.brand_summaries(df), "guardrails": M.guardrail_summary(df, cfg),
                     "incremental_value": M.incremental_value(df),
                     "channels": M.segment_table(df, ["brand", "referrer_channel"]).to_dict("records"),
                     "devices": M.segment_table(df, ["brand", "device_type"]).to_dict("records"),
                     "loyalty": M.segment_table(df, ["brand", "user_loyalty_status"]).to_dict("records"),
                     "config": {"targets": cfg["targets"], "brand_profile": cfg["brand_profile"],
                                "perk_catalog": cfg["perk_catalog"], "adr": cfg["adr"]},
                     "timings_s": {}, "errors": {}}
    # ---- Stage 1: bounce propensity + calibration + tau* (also yields cross-fitted p_hat for later stages)
    from src.propensity import calibration_optimizer as CO
    t0 = time.time()
    try:
        prop = CO.run(df, cfg)
        df = df.assign(p_bounce_hat=prop.pop("p_bounce_hat"))
        df["bounce_risk_decile"] = pd.qcut(df.p_bounce_hat.rank(method="first"), 10, labels=False)
        results["propensity"] = prop
    except Exception as e:
        log.error("propensity stage failed: %s", e)
        results["errors"]["propensity"] = str(e)
        traceback.print_exc()
    results["timings_s"]["propensity"] = round(time.time() - t0, 1)
    for key, mod in STAGES:
        _timed(results, key, lambda mod=mod: importlib.import_module(mod).run(df, cfg))
    # ---- Stage 5: meta-learners (cross-fitted once, shared with the ADR-protection policy)
    from src.causal_ml import adr_protection_policy as POL
    from src.causal_ml import meta_learners as ML
    cate: dict = {}

    def meta() -> dict:
        cate.update(ML.cross_fit_cate(df, cfg))
        return ML.run(df, cfg, cate)

    _timed(results, "meta_learners", meta)
    if cate:
        _timed(results, "adr_policy", lambda: POL.run(df, cfg, cate))
    from src.causal_ml import serving
    _timed(results, "serving_uplift", lambda: {"path": (serving.train_bundle(df, cfg), str(serving.BUNDLE_PATH))[1]})
    OUT.mkdir(exist_ok=True)
    (OUT / "results_summary.json").write_text(json.dumps(_clean(results), indent=2), encoding="utf-8")
    log.info("results_summary.json written (%d errors)", len(results["errors"]))
    if plots:
        try:
            from src.evaluation import visualizer
            visualizer.make_all(df, results)
        except Exception as e:
            log.error("visualizer failed: %s", e)
            traceback.print_exc()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    run_all(a.n)
