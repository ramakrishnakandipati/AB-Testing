"""Pytest suite: generator calibration, SRM, CUPED/CUPAC, sequential, CATE, bandit and FastAPI."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.synthetic_generator import generate  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

CFG = load_config()


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return generate(60000, seed=7)


def test_generator_calibration(df):
    for col in ["cta_clicked", "registration_started", "lower_funnel_completed"]:
        t = CFG["targets"][col]
        assert df.loc[df.variant == 0, col].mean() == pytest.approx(t["control"], abs=2e-4)
        assert df.loc[df.variant == 1, col].mean() == pytest.approx(t["treatment"], abs=2e-4)
    assert df.max_scroll_depth_pct.between(0, 100).all()
    assert df.page_length_px.between(7500, 10500).all()
    assert set(df.viewport_height_px) == {667, 844, 932}
    # compact phones: more mis-taps under immediate sticky bar
    c = df[df.is_compact_viewport == 1]
    assert c[c.variant == 1].accidental_misclick.mean() > c[c.variant == 0].accidental_misclick.mean() + 0.02


def test_srm(df):
    assert not srm_chi_square(int((df.variant == 0).sum()), int((df.variant == 1).sum()))["srm_alert"]
    assert srm_chi_square(50000, 47000)["srm_alert"]            # injected imbalance


def test_frequentist_significance(df):
    from src.frequentist.hypothesis_tests import delta_method_ratio, two_proportion_z
    t, c = df[df.variant == 1], df[df.variant == 0]
    r = two_proportion_z(int(t.registration_started.sum()), len(t), int(c.registration_started.sum()), len(c))
    assert r["rel_lift"] > 0.2 and r["p_value"] < 1e-3
    d = delta_method_ratio(df, "lower_funnel_completed", "registration_started")
    assert 0 < d["ratio_control"] < 1 and d["se"] > 0


def test_cuped_cupac_variance_reduction(df):
    from src.frequentist.variance_reduction import analyze_metric
    r = analyze_metric(df, "registration_started", folds=3)
    assert r["cuped"]["variance_reduction_pct"] > 0
    assert r["cupac"]["ci_width_reduction_pct"] >= r["cuped"]["ci_width_reduction_pct"]
    # unbiasedness: adjusted ATE close to naive ATE
    assert abs(r["cupac"]["ate"] - r["naive"]["ate"]) < 3 * r["naive"]["se"]


def test_sequential_type1():
    from src.frequentist.sequential_testing import aa_type1_rate
    r = aa_type1_rate(n=15000, sims=120, seed=3)
    assert r["msprt"] <= 0.08 and r["obf"] <= 0.12
    assert r["naive_peeking"] > r["msprt"]


def test_multiple_testing(df):
    from src.frequentist.multiple_testing import run
    r = run(df, CFG)
    assert r["n_reject_holm"] <= r["n_reject_bh"] <= r["n_reject_raw"]


def test_bayesian_beta_binomial(df):
    from src.bayesian.beta_binomial import run
    r = run(df, CFG)
    k = r["registration_started"]
    assert k["prob_treatment_beats_control"] > 0.99 and k["mean_rel_lift"] > 0.2
    assert k["hdi95_rel_lift"][0] < k["mean_rel_lift"] < k["hdi95_rel_lift"][1]


def test_cate_sign_on_compact(df):
    from src.causal_ml.meta_learners import fit_predict
    preds = fit_predict(df.sample(40000, random_state=0), CFG)
    sub = df.sample(40000, random_state=0).reset_index(drop=True)
    tau = preds["x"]
    compact = sub.is_compact_viewport.to_numpy() == 1
    assert tau[compact].mean() < tau[~compact].mean()
    assert np.corrcoef(tau, sub.true_cate_reg)[0, 1] > 0.3


def test_bandit_beats_random(df):
    from src.bandits.contextual_bandits import simulate
    r = simulate(df.sample(20000, random_state=1).reset_index(drop=True), CFG)
    pol = r["policies"]
    assert pol["linucb"]["total_regret"] < pol["uniform"]["total_regret"]
    assert pol["thompson"]["total_regret"] < pol["always_sticky"]["total_regret"]


def test_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    body = {"control": {"sessions": 47500, "cta_clicks": 3230, "registrations": 1948, "completions": 689},
            "treatment": {"sessions": 47500, "cta_clicks": 4489, "registrations": 2575, "completions": 898}}
    r = client.post("/analyze-funnel", json=body).json()
    assert not r["srm_alert"] and r["stages"][1]["prob_treatment_better"] > 0.99
    ctx = {"partner_segment": "First-Time Host", "mobile_os": "Android", "viewport_height_px": 667,
           "page_length_px": 9000, "traffic_source": "Organic SEO", "intent_score": 0.5}
    if (ROOT / "outputs/models/bandit_policy.pt").exists():
        assert client.post("/bandit-policy", json={"context": ctx}).json()["arm"] in (0, 1, 2)
    if (ROOT / "outputs/models/cate_model.joblib").exists():
        assert len(client.post("/predict-uplift", json={"visitors": [ctx]}).json()["predictions"]) == 1
