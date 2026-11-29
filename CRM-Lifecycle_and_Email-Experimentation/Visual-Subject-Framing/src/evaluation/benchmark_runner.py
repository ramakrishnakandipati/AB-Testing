"""Runs all six stages on the experiment data, writes outputs/results_summary.json and (optionally) the 300 DPI plots.

    python -m src.evaluation.benchmark_runner [--n 20000] [--no-plots]

`--n` benchmarks a reduced in-memory sample and OVERWRITES results_summary.json / plots / models with the sample's results.
All data is SIMULATED and calibrated to the stated figures.
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from src import domain as D
from src.utils import metrics as M
from src.utils.gpu_backend import acceleration_status, get_logger, load_config

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "email_sends.parquet"
OUT = ROOT / "outputs"
log = get_logger("benchmark")

# (key, module, description)
STAGES = [
    ("stage1_multimodal", "src.multimodal.creative_encoder", "GPU multimodal creative encoder"),
    ("stage2_factorial", "src.frequentist.factorial_tests", "2x2 factorial / logit interaction / delta CTOR"),
    ("stage2_variance_reduction", "src.frequentist.variance_reduction", "GPU CUPED & CUPAC"),
    ("stage2_sequential", "src.frequentist.sequential_testing", "mSPRT & O'Brien-Fleming"),
    ("stage2_multiple_testing", "src.frequentist.multiple_testing", "BH-FDR & Holm"),
    ("stage3_bayesian", "src.bayesian.creative_bayesian", "GPU Beta-Binomial & hurdle-lognormal RPE"),
    ("stage3_hierarchical", "src.bayesian.hierarchical_hotels", "Hierarchical multi-property pooling"),
    ("stage4_bandits", "src.bandits.contextual_bandits", "Thompson / LinUCB / neural contextual bandit"),
    ("stage5_survival", "src.survival.click_velocity_hazard", "Click-velocity hazard"),
    ("stage6_meta_learners", "src.causal_ml.meta_learners", "S/T/X/R learners"),
    ("stage6_dml", "src.causal_ml.dml_and_forests", "LinearDML & CausalForestDML"),
    ("stage6_deep_uplift", "src.causal_ml.deep_uplift", "TARNet & DragonNet"),
    ("stage6_policy", "src.causal_ml.creative_policy", "Personalised creative policy"),
]


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def experiment_overview(df: pd.DataFrame, cfg: dict) -> dict:
    t = M.cell_table(df)
    per_prop = M.cell_table(df, "property_name")
    per_camp = M.cell_table(df, "campaign_type")
    return {"n_sends": len(df), "n_by_property": df.property_name.value_counts().to_dict(),
            "cell_table": t.drop(columns=["cell_name"]).to_dict("records"),
            "by_property": per_prop.drop(columns=["cell_name"]).to_dict("records"),
            "by_campaign": per_camp.drop(columns=["cell_name"]).to_dict("records"),
            "main_effects": M.main_effects(df), "interaction": {m: M.interaction_summary(df, m) for m in ("ctr", "ctor", "booking_cvr", "rpe_usd")},
            "srm": M.srm_from_df(df, cfg["experiment"]["srm_alpha"]), "guardrails": M.guardrail_summary(df, cfg),
            "derived_cells": cfg["derived_cells"]}


def run_benchmark(df: pd.DataFrame, cfg: dict, plots: bool = True) -> dict:
    t0 = time.time()
    res: dict = {"meta": {"simulated": True, "n": len(df), "acceleration": acceleration_status(),
                          "note": "SIMULATED data calibrated to the quoted figures; cells 2 and 3 are derived assumptions"},
                 "overview": experiment_overview(df, cfg), "timing_s": {}, "errors": {}}
    for key, mod, desc in STAGES:
        t1 = time.time()
        try:
            log.info("running %s - %s", key, desc)
            res[key] = importlib.import_module(mod).run(df, cfg)
        except Exception as ex:                                   # one broken stage must not hide the others
            res["errors"][key] = f"{type(ex).__name__}: {ex}"
            log.error("%s failed:\n%s", key, traceback.format_exc())
        res["timing_s"][key] = round(time.time() - t1, 2)
    res["timing_s"]["total"] = round(time.time() - t0, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_summary.json").write_text(json.dumps(jsonable(res), indent=2), encoding="utf-8")
    log.info("wrote %s (%d stage errors) in %.0fs", OUT / "results_summary.json", len(res["errors"]), res["timing_s"]["total"])
    if plots:
        try:
            from src.evaluation import visualizer
            visualizer.make_all(df, res)
        except Exception:
            log.error("plots failed:\n%s", traceback.format_exc())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    df = pd.read_parquet(DATA)
    if a.n:
        df = df.sample(a.n, random_state=cfg["seed"]).reset_index(drop=True)
    run_benchmark(df, cfg, plots=not a.no_plots)


if __name__ == "__main__":
    main()
