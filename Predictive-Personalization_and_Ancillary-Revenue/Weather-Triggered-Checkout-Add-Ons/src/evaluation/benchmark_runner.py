"""Runs every algorithm, saves metrics JSON, model artifacts and 300 DPI plots.

Each analysis module exposes ``run(df, cfg) -> dict``. Heavy plot payloads (``plot`` / ``plot_data`` keys,
nested or top-level) are split out to ``outputs/plot_data.json``; the rest goes to ``outputs/results_summary.json``.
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
from src.utils.metrics import aov_by_segment, arm_summary, guardrail_summary, srm_from_df  # noqa: E402

log = get_logger("evaluation.benchmark")
OUT = ROOT / "outputs"

STAGES = [
    ("frequentist_tests", "src.frequentist.hypothesis_tests"),
    ("variance_reduction", "src.frequentist.variance_reduction"),
    ("sequential", "src.frequentist.sequential_testing"),
    ("multiple_testing", "src.frequentist.multiple_testing"),
    ("bayesian", "src.bayesian.revenue_bayesian"),
    ("hierarchical_bayes", "src.bayesian.hierarchical_weather"),
    ("bandits", "src.bandits.contextual_bandits"),
    ("ranking", "src.ranking.checkout_ranker"),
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
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def load_sessions(n: int | None = None) -> pd.DataFrame:
    path = ROOT / "data" / "sessions.parquet"
    if not path.exists() or n:
        from data.synthetic_generator import generate, save_dataset
        df = generate(n)
        save_dataset(df, path)              # smoke runs overwrite too: simulators read data/calibration.json
        return df
    return pd.read_parquet(path)


def _split_plot(res: dict):
    """Pop plot payloads from a module result (top-level 'plot'/'plot_data' or nested per outcome)."""
    for key in ("plot_data", "plot"):
        if key in res:
            return res.pop(key)
    nested = {k: v.pop("plot_data") for k, v in res.items() if isinstance(v, dict) and "plot_data" in v}
    return nested or None


def run_all(n: int | None = None, only: list[str] | None = None, make_plots: bool = True) -> dict:
    cfg = load_config()
    df = load_sessions(n)
    summary: dict = {
        "experiment": cfg["experiment"]["name"], "n_sessions": int(len(df)),
        "hardware": acceleration_status(), "targets": cfg["targets"],
        "arms": arm_summary(df), "srm": srm_from_df(df, cfg["experiment"]["srm_alert_p"]),
        "guardrails": guardrail_summary(df, cfg),
        "aov_by_weather": aov_by_segment(df, "forecast_condition").to_dict("records"),
        "aov_by_property": aov_by_segment(df, "property_type").to_dict("records"),
        "aov_by_segment": aov_by_segment(df, "guest_segment").to_dict("records"),
        "attach_by_weather": df.groupby(["forecast_condition", "variant"]).ancillary_attached.mean().unstack().reset_index()
                               .rename(columns={0: "control", 1: "treatment"}).to_dict("records"),
        "timings_sec": {}, "errors": {},
    }
    plot_data: dict = {}
    for name, mod_name in STAGES:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            res = importlib.import_module(mod_name).run(df, cfg)
            plot_data[name] = _split_plot(res)
            summary[name] = res
        except Exception as exc:                # keep the benchmark going; surface the failure in the summary
            log.error("%s failed: %s", name, exc)
            summary["errors"][name] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        summary["timings_sec"][name] = round(time.time() - t0, 1)
        log.info("[%s] done in %.1fs", name, summary["timings_sec"][name])

    # refit the serving CATE model once on all completed orders (used by /predict-uplift)
    try:
        from src.causal_ml.meta_learners import fit_final_model
        fit_final_model(df, cfg)
    except Exception as exc:
        summary["errors"]["final_cate_model"] = f"{type(exc).__name__}: {exc}"

    OUT.mkdir(exist_ok=True)
    (OUT / "results_summary.json").write_text(json.dumps(_clean(summary), indent=2), encoding="utf-8")
    (OUT / "plot_data.json").write_text(json.dumps(_clean(plot_data)), encoding="utf-8")
    log.info("Saved %s", OUT / "results_summary.json")
    if make_plots:
        from src.evaluation.visualizer import make_all
        make_all(df, _clean(summary), _clean(plot_data))
    return summary


if __name__ == "__main__":
    run_all(int(sys.argv[1]) if len(sys.argv) > 1 else None)
