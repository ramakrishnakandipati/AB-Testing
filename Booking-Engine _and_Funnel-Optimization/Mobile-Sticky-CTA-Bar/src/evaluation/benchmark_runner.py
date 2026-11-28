"""Runs every algorithm, saves metrics JSON, model artifacts and 300 DPI plots.

Each analysis module exposes ``run(df, cfg) -> dict`` with an optional ``plot_data`` key.
Plot data is split out to ``outputs/plot_data.json``; the rest goes to ``outputs/results_summary.json``.
"""
from __future__ import annotations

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

from src.utils.gpu_backend import acceleration_status, get_logger, load_config  # noqa: E402
from src.utils.metrics import funnel_table, guardrail_summary, rate_by_variant, srm_from_df  # noqa: E402

log = get_logger("evaluation.benchmark")
OUT = ROOT / "outputs"

STAGES = [
    ("frequentist_tests", "src.frequentist.hypothesis_tests"),
    ("variance_reduction", "src.frequentist.variance_reduction"),
    ("sequential", "src.frequentist.sequential_testing"),
    ("multiple_testing", "src.frequentist.multiple_testing"),
    ("bayesian", "src.bayesian.beta_binomial"),
    ("hierarchical_bayes", "src.bayesian.hierarchical_funnel"),
    ("survival", "src.survival.time_to_register"),
    ("bandits", "src.bandits.contextual_bandits"),
    ("meta_learners", "src.causal_ml.meta_learners"),
    ("dml_forests", "src.causal_ml.dml_and_forests"),
    ("deep_uplift", "src.causal_ml.deep_uplift"),
]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def load_sessions(n: int | None = None) -> pd.DataFrame:
    path = ROOT / "data" / "sessions.parquet"
    if not path.exists() or n:
        from data.synthetic_generator import generate
        df = generate(n)
        if not n:
            df.to_parquet(path, index=False)
        return df
    return pd.read_parquet(path)


def run_all(n: int | None = None, only: list[str] | None = None, make_plots: bool = True) -> dict:
    cfg = load_config()
    df = load_sessions(n)
    summary: dict = {
        "experiment": cfg["experiment"]["name"], "n_sessions": int(len(df)),
        "hardware": acceleration_status(),
        "headline": {c: rate_by_variant(df, c) for c in
                     ["cta_clicked", "registration_started", "property_details_step", "lower_funnel_completed"]},
        "srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"]),
        "guardrails": guardrail_summary(df, cfg),
        "funnel": funnel_table(df).to_dict("records"),
        "timings_sec": {}, "errors": {},
    }
    plot_data: dict = {}
    for name, mod_name in STAGES:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            res = importlib.import_module(mod_name).run(df, cfg)
            pdata = res.pop("plot_data", None)
            if pdata is None:  # modules keyed by outcome: {outcome: {..., plot_data}}
                nested = {k: v.pop("plot_data") for k, v in res.items() if isinstance(v, dict) and "plot_data" in v}
                pdata = nested or None
            plot_data[name] = pdata
            summary[name] = res
        except Exception as exc:  # keep the benchmark going; surface the failure in the summary
            log.error("%s failed: %s", name, exc)
            summary["errors"][name] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        summary["timings_sec"][name] = round(time.time() - t0, 1)
        log.info("[%s] done in %.1fs", name, summary["timings_sec"][name])

    OUT.mkdir(exist_ok=True)
    (OUT / "results_summary.json").write_text(json.dumps(_clean(summary), indent=2), encoding="utf-8")
    (OUT / "plot_data.json").write_text(json.dumps(_clean(plot_data)), encoding="utf-8")
    log.info("Saved %s", OUT / "results_summary.json")
    if make_plots:
        from src.evaluation.visualizer import make_all
        make_all(df, summary, _clean(plot_data))
    return summary


if __name__ == "__main__":
    run_all(int(sys.argv[1]) if len(sys.argv) > 1 else None)
