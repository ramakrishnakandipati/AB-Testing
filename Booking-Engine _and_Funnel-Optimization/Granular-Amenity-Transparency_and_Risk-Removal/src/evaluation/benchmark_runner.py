"""Runs every algorithm end-to-end and writes outputs/results_summary.json, model artifacts and plots."""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic_generator import calibration_table, generate_background_tests, generate_sessions, save  # noqa: E402
from src.bandits import contextual_bandits as cb  # noqa: E402
from src.bayesian.beta_binomial import beta_binomial_ab, posterior_density_grid  # noqa: E402
from src.bayesian.hierarchical_ab import fit_hierarchical  # noqa: E402
from src.causal_ml.deep_uplift import DragonNet, TARNet  # noqa: E402
from src.causal_ml.dml_and_forests import CausalForestDMLModel, LinearDMLModel  # noqa: E402
from src.causal_ml.meta_learners import all_meta_learners  # noqa: E402
from src.causal_ml.uplift_metrics import curve_for_plot, evaluate_uplift, make_task  # noqa: E402
from src.frequentist.hypothesis_tests import cuped_ab_test, mann_whitney, two_proportion_ztest, welch_ttest  # noqa: E402
from src.frequentist.multiple_testing import analyze_background_tests  # noqa: E402
from src.frequentist.sequential_testing import msprt_always_valid, naive_peeking_fpr, obrien_fleming_boundaries  # noqa: E402
from src.interaction.factorial_analyzer import analyze_factorial  # noqa: E402
from src.utils.gpu_backend import gpu_report, load_config  # noqa: E402
from src.utils.metrics import srm_check, summarize_arm  # noqa: E402

log = logging.getLogger("benchmark")
OUT = ROOT / "outputs"
EXPERIMENTS = {"hero_visual": ("exp_hero_visual", "hero_clicked", "historical_ctr"),
               "risk_transparency": ("exp_risk_transparency", "booked", "historical_cvr"),
               "scarcity_cue": ("exp_scarcity_cue", "booked", "historical_cvr")}


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not serialisable: {type(o)}")


def _split(df: pd.DataFrame, col: str):
    return df[df[col] == 0], df[df[col] == 1]


def run_frequentist(df: pd.DataFrame, cfg: dict) -> dict:
    out = {}
    for name, (col, metric, cov) in EXPERIMENTS.items():
        c, t = _split(df, col)
        z = two_proportion_ztest(int(c[metric].sum()), len(c), int(t[metric].sum()), len(t))
        srm = srm_check([len(c), len(t)], [1, 1], cfg["guardrails"]["srm_p_threshold"])
        cup = cuped_ab_test(c[metric].values.astype(float), c[cov].values, t[metric].values.astype(float), t[cov].values)
        out[name] = {"metric": metric, "srm": srm, "ztest": z, "cuped": cup,
                     "arms": {"control": summarize_arm(c), "treatment": summarize_arm(t)}}
    c, t = _split(df, "exp_risk_transparency")
    out["risk_transparency"]["net_revenue_welch"] = welch_ttest(c.net_revenue_usd.values, t.net_revenue_usd.values)
    out["risk_transparency"]["net_revenue_mannwhitney"] = mann_whitney(c.net_revenue_usd.values, t.net_revenue_usd.values)
    # CUPED on net revenue, using the pre-experiment conversion propensity
    out["risk_transparency"]["cuped_net_revenue"] = cuped_ab_test(
        c.net_revenue_usd.values, c.historical_cvr.values, t.net_revenue_usd.values, t.historical_cvr.values)
    return out


def run_sequential(df: pd.DataFrame, cfg: dict) -> dict:
    c, t = _split(df, "exp_risk_transparency")
    tau2 = cfg["sequential"]["mixture_variance"]
    m = msprt_always_valid(c.booked.values.astype(float), t.booked.values.astype(float), tau2, n_peeks=60,
                           alpha=cfg["sequential"]["alpha"])
    # A/A: shuffle labels -> mSPRT must not stop
    rng = np.random.RandomState(1)
    perm = rng.permutation(len(df))
    half = len(df) // 2
    aa = msprt_always_valid(df.booked.values[perm[:half]].astype(float), df.booked.values[perm[half:]].astype(float), tau2,
                            n_peeks=60, alpha=cfg["sequential"]["alpha"])
    return {"msprt_ab": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()},
            "msprt_aa": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in aa.items()},
            "peeking_simulation": naive_peeking_fpr(tau2=tau2), "obrien_fleming": obrien_fleming_boundaries(5)}


def run_bayesian(df: pd.DataFrame) -> dict:
    out = {}
    for name, (col, metric, _) in EXPERIMENTS.items():
        c, t = _split(df, col)
        r = beta_binomial_ab(int(c[metric].sum()), len(c), int(t[metric].sum()), len(t))
        gc = posterior_density_grid(int(c[metric].sum()), len(c))
        gt = posterior_density_grid(int(t[metric].sum()), len(t))
        r["density"] = {"control": {"x": gc[0][::8], "y": gc[1][::8]}, "treatment": {"x": gt[0][::8], "y": gt[1][::8]}}
        out[name] = r
    out["hierarchical_risk"] = fit_hierarchical(df)
    return out


def run_bandits(df: pd.DataFrame) -> tuple[dict, dict]:
    res = cb.run_simulation(df, n_rounds=60000)
    fitted = res.pop("_fitted")
    for k, v in res["policies"].items():
        v["cumulative_regret"] = v["cumulative_regret"]
    return res, fitted


def run_causal(df: pd.DataFrame, task: str, seed: int = 0) -> tuple[dict, dict]:
    X, t, y, tau, d = make_task(df, task)
    rng = np.random.RandomState(seed)
    test = rng.rand(len(y)) < 0.5
    models = all_meta_learners() + [LinearDMLModel(), CausalForestDMLModel(), TARNet(), DragonNet()]
    results, fitted = {}, {}
    for m in models:
        t0 = time.time()
        try:
            m.fit(X[~test], t[~test], y[~test])
            score = m.predict(X[test])
        except Exception as e:  # noqa: BLE001 - report and continue
            log.warning("%s failed: %s", m.name, e)
            results[m.name] = {"error": str(e)[:200]}
            continue
        metrics = evaluate_uplift(score, t[test], y[test], tau[test])
        metrics["fit_seconds"] = round(time.time() - t0, 1)
        metrics["curve"] = {k: np.asarray(v)[:: max(1, len(v) // 200)].tolist()
                            for k, v in curve_for_plot(score, t[test], y[test]).items()}
        seg = pd.DataFrame({"segment": d.loc[test, "user_segment"].astype(str).values, "pred": score, "true": tau[test]})
        metrics["by_segment"] = seg.groupby("segment")[["pred", "true"]].mean().reset_index().to_dict("records")
        results[m.name] = metrics
        fitted[m.name] = m
        log.info("%s: corr=%.3f auuc_true=%.2f", m.name, metrics["corr_with_true_tau"], metrics["auuc_true_tau"])
    ref = np.random.RandomState(7).randn(int(test.sum()))
    results["_random_baseline"] = evaluate_uplift(ref, t[test], y[test], tau[test])
    results["_oracle"] = evaluate_uplift(tau[test], t[test], y[test], tau[test])
    return results, fitted


def run_all(n_sessions: int | None = None, quick: bool = False) -> dict:
    cfg = load_config()
    t0 = time.time()
    df = generate_sessions(n_sessions)
    bg = generate_background_tests()
    save(df, bg)
    results: dict = {"gpu": gpu_report(), "n_sessions": len(df),
                     "calibration": calibration_table(df).to_dict("records")}
    log.info("frequentist");  results["frequentist"] = run_frequentist(df, cfg)
    log.info("sequential");   results["sequential"] = run_sequential(df, cfg)
    log.info("multiple testing"); results["multiple_testing"] = analyze_background_tests(bg, cfg["multiple_testing"]["alpha"])
    log.info("bayesian");     results["bayesian"] = run_bayesian(df)
    log.info("bandits");      results["bandits"], fitted_bandits = run_bandits(df)
    log.info("interaction");  results["interaction"] = analyze_factorial(df, cfg["guardrails"]["max_cancellation_increase_abs"])
    results["causal"] = {}
    best_models = {}
    for task in ("risk", "risk_plus_scarcity"):
        log.info("causal ml: %s", task)
        results["causal"][task], fitted = run_causal(df, task)
        scored = {k: v["corr_with_true_tau"] for k, v in results["causal"][task].items() if "corr_with_true_tau" in v and not k.startswith("_")}
        best = max(scored, key=scored.get)
        results["causal"][task]["_best_model"] = best
        best_models[task] = (best, fitted[best])
    results["runtime_seconds"] = round(time.time() - t0, 1)

    # ---- artifacts ----
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for task, (name, model) in best_models.items():
        joblib.dump({"name": name, "task": task, "model": model}, OUT / "models" / f"uplift_{task}.joblib")
    lin = fitted_bandits["LinUCB"]
    torch.save({"A": lin.A.cpu(), "b": lin.b.cpu(), "alpha": lin.alpha}, OUT / "models" / "linucb.pt")
    with open(OUT / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, default=_jsonable, indent=1)
    from src.evaluation.visualizer import make_all_plots
    make_all_plots(results)
    log.info("done in %.0fs -> %s", results["runtime_seconds"], OUT / "results_summary.json")
    return results


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run_all()
