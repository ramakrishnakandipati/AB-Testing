"""Pipeline tests: calibration (+12.4% AOV), SRM, CUPED/CUPAC, CATE, bandit and API.

Run `python run_all.py` (or the generator + benchmark) first so models exist for the API test.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.synthetic_generator import generate, save_dataset  # noqa: E402
from src.utils.metrics import PRIMARY, arm_summary, completed_orders, srm_chi_square  # noqa: E402


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    d = generate(100000)
    save_dataset(d)                                   # simulators read data/calibration.json
    return d


def test_schema_and_ranges(df):
    assert len(df) == 100000
    assert df.length_of_stay_nights.between(1, 10).all() and df.lead_time_days.between(0, 90).all()
    assert df.base_room_cart_usd.between(180, 2400).all() and df.temp_high_f.between(20, 102).all()
    assert df.uv_index.between(1, 11).all() and df.precipitation_prob.between(0, 1).all()
    assert set(df.forecast_condition) == {"Sunny_Clear", "Rain_Thunderstorms", "Snow_Cold", "Overcast_Mild", "Extreme_Heat"}
    assert df.property_type.nunique() == 5 and df.guest_segment.nunique() == 5


def test_srm_clean_and_detects_skew(df):
    n1 = int(df.variant.sum())
    assert not srm_chi_square(len(df) - n1, n1)["srm_alert"]
    assert srm_chi_square(50000, 47000)["srm_alert"]


def test_aov_calibration_12_4_pct(df):
    s = arm_summary(df)
    assert s["control"]["aov"] == pytest.approx(275.80, abs=0.05)
    assert s["treatment"]["aov"] == pytest.approx(310.00, abs=0.05)
    assert s["lift"]["aov"]["rel"] == pytest.approx(0.124, abs=0.001)
    assert s["control"]["attach_rate"] == pytest.approx(0.185, abs=0.002)
    assert s["treatment"]["attach_rate"] == pytest.approx(0.278, abs=0.002)
    assert s["control"]["ancillary_revenue_per_order"] == pytest.approx(21.40, abs=0.05)
    assert s["treatment"]["ancillary_revenue_per_order"] == pytest.approx(55.60, abs=0.05)


def test_guardrails(df):
    s = arm_summary(df)
    for arm in ("control", "treatment"):
        assert s[arm]["checkout_completion_rate"] == pytest.approx(0.842, abs=0.006)
    assert abs(s["lift"]["checkout_completion_rate"]["abs"]) < 0.005         # no checkout friction
    assert s["control"]["refund_rate_of_attached"] == pytest.approx(0.048, abs=0.003)
    assert s["treatment"]["refund_rate_of_attached"] == pytest.approx(0.019, abs=0.003)


def test_cuped_cupac_shrink_ci(df):
    from src.frequentist.variance_reduction import analyze_metric
    r = analyze_metric(completed_orders(df).sample(40000, random_state=0), PRIMARY, folds=3)
    assert r["cuped"]["ci_width_reduction_pct"] > 25
    assert r["cupac_xgboost"]["ci_width_reduction_pct"] > 25
    assert abs(r["cuped"]["ate"] - r["naive"]["ate"]) < 3 * r["naive"]["se"]


def test_hypothesis_tests_and_bootstrap(df):
    from src.frequentist.hypothesis_tests import gpu_bootstrap, welch_t
    d = completed_orders(df)
    t, c = d[d.variant == 1][PRIMARY].to_numpy(), d[d.variant == 0][PRIMARY].to_numpy()
    assert welch_t(t, c)["p_value"] < 1e-6
    b = gpu_bootstrap(t, c, n_resamples=500)
    assert b["diff_ci"][0] > 0 and 0.10 < b["rel_lift_mean"] < 0.15


def test_sequential_and_multiple_testing(df):
    from src.frequentist import multiple_testing as mt, sequential_testing as sq
    L = sq.monitor(completed_orders(df), PRIMARY, 14, (0.1 * completed_orders(df)[PRIMARY].std()) ** 2)
    assert L["msprt_stop_day"] is not None and L["obf_stop_day"] is not None
    tab = mt.slice_table(df)
    assert (tab.p_holm >= tab.p_value - 1e-12).all() and len(tab[tab.family == "weather"]) == 5


def test_bayesian(df):
    from src.bayesian import revenue_bayesian as rb
    out = rb.run(df, {"bayesian": {"n_draws": 200000}})
    assert out["p_treatment_better"] > 0.99 and out["expected_aov_gain_usd"] == pytest.approx(34.2, abs=1.5)


def test_cate_recovers_heterogeneity(df):
    from src.causal_ml.meta_learners import evaluate_all, fit_predict
    from src.utils.gpu_backend import load_config
    d = completed_orders(df).sample(40000, random_state=1).reset_index(drop=True)
    res = evaluate_all(d, fit_predict(d, load_config()))
    assert res["metrics"]["x"]["rank_corr_vs_true_cate"] > 0.5
    assert res["metrics"]["x"]["rmse_vs_true_cate"] < res["baseline_rmse_constant_ate"] * 1.1 + 5


def test_bandit_beats_static_and_random(df):
    from src.bandits.contextual_bandits import run
    cfg = {"bandits": {"n_rounds": 20000, "linucb_alpha": 0.5, "epsilon_floor": 0.02}}
    r = run(df.sample(20000, random_state=0), cfg, save=False)
    assert r["linucb"]["mean_expected_reward_last20pct"] > 1.3 * r["static"]["mean_expected_reward_last20pct"]
    assert r["linucb"]["mean_expected_reward_last20pct"] > r["random"]["mean_expected_reward_last20pct"]
    assert "Thermal Spa & Massage Credit" in r["learned_slate_by_weather"]["Rain_Thunderstorms"]


def test_api():
    from fastapi.testclient import TestClient
    from api.main import app
    if not (ROOT / "outputs" / "models" / "ranker_xgb.joblib").exists():
        pytest.skip("models not trained")
    base = {"property_type": "Beach Resort", "guest_segment": "Family with Kids", "forecast_condition": "Rain_Thunderstorms"}
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        rain = c.post("/recommend-addons", json=base).json()
        sun = c.post("/recommend-addons", json={**base, "forecast_condition": "Sunny_Clear", "precipitation_prob": 0.05}).json()
        assert len(rain["slate"]) == 3 and len(sun["slate"]) == 3
        assert sum(i["kind"] == "indoor" for i in rain["slate"]) >= 2 and sum(i["kind"] == "outdoor" for i in sun["slate"]) >= 2
        lat = []
        for _ in range(20):
            t0 = time.perf_counter(); c.post("/recommend-addons", json=base); lat.append((time.perf_counter() - t0) * 1e3)
        assert np.percentile(lat, 50) < 15
        assert c.post("/predict-uplift", json={"records": [base]}).json()["mean_uplift_usd"] > 0
        a = c.post("/analyze-experiment", json={}).json()
        assert a["decision"].startswith("SHIP") and not a["srm_alert"]
        assert c.post("/analyze-experiment", json={"sessions_control": 50000, "sessions_treatment": 47000}).json()["srm_alert"]


def test_end_to_end_flows(df):
    import json
    import torch
    from src import flow
    from src.bandits.contextual_bandits import MODEL_PATH
    from src.causal_ml.meta_learners import load_model
    from src.ranking import checkout_ranker as rk
    if not (ROOT / "outputs" / "results_summary.json").exists() or not MODEL_PATH.exists():
        pytest.skip("run run_all.py first")
    S = json.loads((ROOT / "outputs" / "results_summary.json").read_text())
    journeys = flow.pick_journeys(df)
    assert len(journeys) >= 2 and all(len(flow.journey_steps(df, r)) == 7 for _, r in journeys)
    tr = flow.trace_scenario("rain", flow.SCENARIOS["Rainy beach weekend, family with kids"], df, S, rk.load(),
                             load_model(), torch.load(MODEL_PATH, map_location="cpu"))
    assert len(tr["stages"]) == 7 and all(s["metrics"] and s["headline"] for s in tr["stages"])
    assert len(flow.stage_metrics(S)) >= 8 and len(flow.global_metrics(S)) == 6
