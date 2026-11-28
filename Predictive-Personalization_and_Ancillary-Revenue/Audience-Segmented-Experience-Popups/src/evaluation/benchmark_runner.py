"""Runs every algorithm family, writes outputs/results_summary.json, serving models and 300 DPI plots.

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

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import acceleration_status, get_logger, load_config, xgb_params  # noqa: E402

log = get_logger("evaluation.benchmark_runner")
OUT = ROOT / "outputs"
SESSIONS = ROOT / "data" / "sessions.parquet"
UPLIFT_MODEL = OUT / "models" / "uplift_serving.joblib"

# (results key, module path) - each exposes run(df, cfg) -> JSON-serialisable dict
STAGES = [("frequentist_tests", "src.frequentist.hypothesis_tests"),
          ("variance_reduction", "src.frequentist.variance_reduction"),
          ("sequential", "src.frequentist.sequential_testing"),
          ("multiple_testing", "src.frequentist.multiple_testing"),
          ("bayesian", "src.bayesian.beta_binomial"),
          ("bayesian_hierarchical", "src.bayesian.hierarchical_audience"),
          ("segmentation", "src.segmentation.behavioral_classifier"),
          ("survival", "src.survival.modal_timing_hazard"),
          ("bandits", "src.bandits.contextual_bandits"),
          ("meta_learners", "src.causal_ml.meta_learners"),
          ("dml_forests", "src.causal_ml.dml_and_forests"),
          ("deep_uplift", "src.causal_ml.deep_uplift"),
          ("quadrants", "src.causal_ml.persuasion_quadrants")]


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


def train_uplift_serving(df: pd.DataFrame, cfg: dict) -> dict:
    """T-learner on context features (booked | arm) for the API: tau = P(book|popup) - P(book|blanket)."""
    X = D.design_matrix(df)
    models = {}
    for arm in (0, 1):
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=30, random_state=0, **xgb_params())
        m.fit(X[df.variant.to_numpy() == arm], df.booked.to_numpy()[df.variant.to_numpy() == arm])
        m.get_booster().set_param({"device": "cpu"})
        models[arm] = m
    margin = df.loc[df.booked == 1, "list_revenue_usd"].mean()
    bundle = {"control": models[0], "treatment": models[1], "mean_list_revenue": float(margin),
              "columns": D.design_columns()}
    UPLIFT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, UPLIFT_MODEL)
    tau = models[1].predict_proba(X)[:, 1] - models[0].predict_proba(X)[:, 1]
    log.info("serving uplift model saved: mean tau %.4f, corr with truth %.3f", tau.mean(),
             np.corrcoef(tau, df.true_cate)[0, 1] if "true_cate" in df else float("nan"))
    return {"mean_tau": float(tau.mean()),
            "corr_true_cate": float(np.corrcoef(tau, df.true_cate)[0, 1]) if "true_cate" in df else None}


def run_all(n: int | None = None, plots: bool = True) -> dict:
    cfg = load_config()
    if n is not None:
        sys.path.insert(0, str(ROOT / "data"))
        from data.synthetic_generator import generate
        df = generate(n, cfg=cfg)
    else:
        df = pd.read_parquet(SESSIONS)
    results: dict = {"n_sessions": int(len(df)), "acceleration": acceleration_status(),
                     "arms": M.arm_summary(df), "guardrails": M.guardrail_summary(df, cfg),
                     "incremental_margin": M.incremental_margin(df),
                     "segments": M.segment_table(df, "audience_segment").to_dict("records"),
                     "devices": M.segment_table(df, "device_type").to_dict("records"),
                     "segment_device": M.segment_table(df, ["audience_segment", "device_type"]).to_dict("records"),
                     "config": {"offer": cfg["offer"], "targets": cfg["targets"]}, "timings_s": {}, "errors": {}}
    for key, mod in STAGES:
        t0 = time.time()
        try:
            results[key] = importlib.import_module(mod).run(df, cfg)
        except Exception as e:                                       # keep going, record the failure
            log.error("stage %s failed: %s", key, e)
            results["errors"][key] = "".join(traceback.format_exception_only(type(e), e)).strip()
            traceback.print_exc()
        results["timings_s"][key] = round(time.time() - t0, 1)
    try:
        results["serving_uplift"] = train_uplift_serving(df, cfg)
    except Exception as e:
        results["errors"]["serving_uplift"] = str(e)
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
