"""Pytest suite: SRM, CUPED, calibration, multiple testing, sequential testing, CATE, bandits and the FastAPI service."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic_generator import generate_background_tests, generate_sessions  # noqa: E402
from src.bandits.contextual_bandits import LinUCB, RandomPolicy, run_simulation  # noqa: E402
from src.bayesian.beta_binomial import beta_binomial_ab  # noqa: E402
from src.causal_ml.meta_learners import SLearner  # noqa: E402
from src.causal_ml.uplift_metrics import evaluate_uplift, make_task  # noqa: E402
from src.frequentist.hypothesis_tests import cuped_ab_test, two_proportion_ztest  # noqa: E402
from src.frequentist.multiple_testing import analyze_background_tests  # noqa: E402
from src.frequentist.sequential_testing import msprt_always_valid, naive_peeking_fpr  # noqa: E402
from src.utils.metrics import srm_check  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return generate_sessions()


def test_srm_detects_imbalance_and_passes_balanced():
    assert srm_check([5000, 5600], [1, 1])["alert"] is True
    assert srm_check([5010, 4990], [1, 1])["alert"] is False


def test_generator_shape_and_orthogonal_assignment(df):
    assert len(df) == 120_000
    for c in ("exp_hero_visual", "exp_risk_transparency", "exp_scarcity_cue"):
        assert not srm_check(df.groupby(c).size().tolist(), [1, 1])["alert"]
    assert (df.room_selected >= df.booked).all()
    assert (df.net_revenue_usd <= df.gross_booking_value_usd + 1e-6).all()
    assert df.net_revenue_usd.sum() > 0


def test_calibration_within_sampling_noise(df):
    """Targets are met in expectation; one realised draw varies by a few points on a ~3% outcome."""
    lift = lambda col, y: df[df[col] == 1][y].mean() / df[df[col] == 0][y].mean() - 1  # noqa: E731
    assert 0.09 < lift("exp_hero_visual", "hero_clicked") < 0.25            # target 0.17
    assert 0.20 < lift("exp_risk_transparency", "booked") < 0.43            # target 0.3125
    assert abs(df[df.exp_risk_transparency == 0].booked.mean() - 0.024) < 0.002
    assert df.groupby("exp_risk_transparency").true_p_book.mean().diff().iloc[-1] > 0


def test_cuped_reduces_variance_and_narrows_ci(df):
    c, t = df[df.exp_hero_visual == 0], df[df.exp_hero_visual == 1]
    r = cuped_ab_test(c.hero_clicked.values.astype(float), c.historical_ctr.values,
                      t.hero_clicked.values.astype(float), t.historical_ctr.values)
    assert r["variance_reduction"] > 0.02
    assert r["ci_width_ratio"] < 1.0
    assert r["theta"] > 0


def test_ztest_detects_risk_removal_effect(df):
    c, t = df[df.exp_risk_transparency == 0], df[df.exp_risk_transparency == 1]
    r = two_proportion_ztest(int(c.booked.sum()), len(c), int(t.booked.sum()), len(t))
    assert r["p_value"] < 0.001 and r["ci_low"] > 0


def test_bayesian_agrees_with_frequentist(df):
    c, t = df[df.exp_risk_transparency == 0], df[df.exp_risk_transparency == 1]
    b = beta_binomial_ab(int(c.booked.sum()), len(c), int(t.booked.sum()), len(t), n_samples=50_000)
    assert b["prob_treatment_beats_control"] > 0.99
    assert b["expected_loss_choose_treatment"] < 1e-4


def test_multiple_testing_controls_false_discoveries():
    res = analyze_background_tests(generate_background_tests())
    t = {r["method"]: r for r in res["table"]}
    assert t["Uncorrected"]["empirical_fdr"] > 0.2
    assert t["Benjamini-Hochberg"]["empirical_fdr"] <= 0.10
    assert t["Holm-Bonferroni"]["false_positives"] <= 1
    assert t["Benjamini-Hochberg"]["power"] > t["Holm-Bonferroni"]["power"]


def test_msprt_controls_type1_under_peeking(df):
    sim = naive_peeking_fpr(n_sims=1500)
    assert sim["naive_peeking_fpr"] > 0.12
    assert sim["msprt_fpr"] < 0.06
    shuffled = df.booked.values[np.random.RandomState(0).permutation(len(df))].astype(float)
    aa = msprt_always_valid(shuffled[:60_000], shuffled[60_000:], 4e-4)
    assert aa["stopped"] is False


def test_cate_model_recovers_heterogeneity(df):
    X, t, y, tau, _ = make_task(df, "risk")
    test = np.random.RandomState(0).rand(len(y)) < 0.5
    model = SLearner().fit(X[~test], t[~test], y[~test])
    m = evaluate_uplift(model.predict(X[test]), t[test], y[test], tau[test])
    rnd = evaluate_uplift(np.random.RandomState(1).randn(int(test.sum())), t[test], y[test], tau[test])
    assert m["corr_with_true_tau"] > 0.2
    assert m["auuc_true_tau"] > rnd["auuc_true_tau"]


def test_linucb_beats_uniform_random(df):
    res = run_simulation(df, n_rounds=40_000, policies=[RandomPolicy, LinUCB])
    p = res["policies"]
    assert p["LinUCB"]["final_regret"] < p["Uniform random"]["final_regret"]
    assert p["LinUCB"]["expected_conversion"] > res["uniform_conversion"]


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_api_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and "cuda_available" in r and "models_loaded" in r


def test_api_srm_check(client):
    assert client.post("/srm-check", json={"observed_counts": [5000, 5700]}).json()["alert"] is True
    assert client.post("/srm-check", json={"observed_counts": [5000, 5010]}).json()["alert"] is False


def test_api_analyze_experiment_defaults_ship(client):
    r = client.post("/analyze-experiment", json={})
    assert r.status_code == 200
    assert r.json()["decision"].startswith("SHIP")


def test_api_analyze_blocks_on_guardrail_and_srm(client):
    g = client.post("/analyze-experiment", json={"guardrail_cancel_control": 0.1, "guardrail_cancel_treatment": 0.3}).json()
    assert g["decision"].startswith("DO NOT SHIP") and g["guardrail"]["ok"] is False
    s = client.post("/analyze-experiment", json={"control_visitors": 50000, "treatment_visitors": 60000,
                                                  "control_conversions": 1200, "treatment_conversions": 1900}).json()
    assert "mismatch" in s["decision"]


@pytest.mark.skipif(not (ROOT / "outputs" / "models" / "uplift_risk.joblib").exists(), reason="run run_all.py first")
def test_api_predict_uplift_and_bandit(client):
    u = client.post("/predict-uplift", json={}).json()
    assert -5 < u["predicted_uplift_pp"] < 5 and u["model_name"]
    b = client.post("/bandit-allocate", json={}).json()
    assert len(b["recommended_arm"]) == 2 and len(b["scores"][0]) == 4


def test_end_to_end_flow_has_two_examples_per_stage_and_catches_failures():
    import json

    from data.synthetic_generator import load_background_tests, load_sessions
    from src.evaluation import e2e_flow

    R = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    res = e2e_flow.build(R, load_sessions(), load_background_tests(), None)
    for i in range(8):
        assert len(res["stages"][i]["examples"]) >= 2 and res["stages"][i]["metrics"]
    assert res["stages"][1]["examples"][0]["ok"] and not res["stages"][1]["examples"][1]["ok"]      # SRM catches the broken split
    assert not res["stages"][6]["examples"][1]["ok"]                                                # guardrail breach blocks shipping
    assert {r["decision"] for r in res["stages"][8]["rows"]} <= {"SHIP", "HOLD"}
