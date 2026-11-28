"""End-to-end verification: calibration targets, +78% / +143% lifts, ADR preservation, propensity quality, CATE, policy, API.

Run after `python run_all.py` (needs data/sessions.parquet, outputs/results_summary.json and the model bundles).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.frequentist.hypothesis_tests import counts, fieller_ci, tost_noninferiority  # noqa: E402
from src.presets import PRESETS  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

TARGET = {"Abigails_Hotel": (0.0185, 0.0329, 245.10, 246.40, 0.778), "SENTIDO_Resorts": (0.0140, 0.0340, 210.20, 211.80, 1.429)}


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "sessions.parquet")


@pytest.fixture(scope="session")
def R() -> dict:
    return json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))


def test_sample_sizes(df):
    assert len(df) == 120_000
    assert (df.brand == "Abigails_Hotel").sum() == 50_000 and (df.brand == "SENTIDO_Resorts").sum() == 70_000
    assert df.time_on_booking_engine_sec.between(5, 480).all()


@pytest.mark.parametrize("brand", D.BRANDS)
def test_cvr_and_adr_calibration(df, brand):
    c0, c1, a0, a1, _ = TARGET[brand]
    g = df[df.brand == brand]
    ctrl, trt = g[g.variant == 0], g[g.variant == 1]
    assert ctrl.booked.mean() == pytest.approx(c0, abs=2e-4)
    assert trt.booked.mean() == pytest.approx(c1, abs=2e-4)
    assert ctrl[ctrl.booked == 1].adr_usd.mean() == pytest.approx(a0, abs=0.05)
    assert trt[trt.booked == 1].adr_usd.mean() == pytest.approx(a1, abs=0.05)


@pytest.mark.parametrize("brand", D.BRANDS)
def test_headline_lifts(R, brand):
    lift = R["brands"][brand]["lift"]["booking_cvr"]["rel"]
    assert lift == pytest.approx(TARGET[brand][4], abs=0.01)           # +77.8% / +142.9%
    z = R["frequentist_tests"]["brands"][brand]["booking"]["z_test"]
    assert z["p_value"] < 1e-20


@pytest.mark.parametrize("brand", D.BRANDS)
def test_srm_and_fieller_cover_truth(df, brand):
    g = df[df.brand == brand]
    assert not srm_chi_square(int((g.variant == 0).sum()), int((g.variant == 1).sum())).get("srm_alert")
    true_lift = g[g.variant == 1].p1.mean() / g[g.variant == 0].p0.mean() - 1
    f = fieller_ci(*counts(g))
    assert f["low"] < true_lift < f["high"]
    assert srm_chi_square(50000, 52500)["srm_alert"]                          # a real imbalance does alert


@pytest.mark.parametrize("brand", D.BRANDS)
def test_adr_preserved(df, R, brand):
    g = df[(df.brand == brand) & (df.booked == 1)]
    t = tost_noninferiority(g[g.variant == 1].adr_usd.to_numpy(), g[g.variant == 0].adr_usd.to_numpy(), 2.0)
    assert t["noninferior"] and t["diff"] >= 0
    assert R["bayesian"]["brands"][brand]["adr"]["prob_adr_preserved"] > 0.9
    assert not R["guardrails"][brand]["adr_breached"]


@pytest.mark.parametrize("brand", D.BRANDS)
def test_ota_shift(R, brand):
    a = R["brands"][brand]
    assert a["lift"]["direct_share"]["abs"] > 0.01
    assert R["incremental_value"][brand]["commission_saved_total_usd"] > 0
    assert a["lift"]["net_revenue_per_visitor"]["abs"] > 0


def test_variance_reduction(R):
    for b in D.BRANDS:
        v = R["variance_reduction"][b]["booked"]
        assert v["cupac_xgboost"]["ci_width_reduction_pct"] > 1.0
        assert v["cupac_xgboost"]["ci_width_reduction_pct"] >= v["cuped"]["ci_width_reduction_pct"] - 0.5


def test_propensity_quality(R):
    m = R["propensity"]["models"]
    assert set(m) == {"xgboost_gpu", "catboost_gpu", "lightgbm", "deep_tabular_mlp"}
    assert all(v["raw"]["roc_auc"] > 0.75 for v in m.values())
    assert m["xgboost_gpu"]["isotonic"]["ece"] < 0.03
    th = R["propensity"]["threshold"]
    assert 0.2 < th["tau_star"] < 0.99
    assert th["holdout_at_tau_star"]["inc_bookings_per_1000_visitors"] > 0


def test_cate_recovery(R):
    assert R["dml_forests"]["metrics"]["causal_forest"]["corr_true_cate"] > 0.3
    assert max(v["corr_true_cate"] for k, v in R["meta_learners"].items() if isinstance(v, dict) and "corr_true_cate" in v) > 0.3
    assert R["deep_uplift"]["metrics"]["dragonnet"]["corr_true_cate"] > 0.3
    assert set(R["dml_forests"]["adr_metrics"]) >= {"linear_dml_adr", "causal_forest_adr"}


def test_adr_protection_policy(R):
    pol, p = R["adr_policy"], R["adr_policy"]["policies"]
    j = p["joint_propensity_uplift"]
    assert j["delta_adr_vs_control"] >= 0                                       # dADR >= 0 guardrail
    assert j["margin_per_visitor"] > p["control_no_messages"]["margin_per_visitor"]
    assert j["margin_per_visitor"] > p["show_to_all"]["margin_per_visitor"]
    assert pol["sure_things_suppressed_joint"] > 0.8


def test_bandits_beat_static_rules(R):
    b = R["bandits"]
    best = max(v["policy_value_ev_per_visitor"] for v in b["algorithms"].values())
    assert best > b["baselines_ev_per_visitor"]["deployed_trigger_rule"]
    assert len(b["actions"]) == 4


# ----------------------------------------------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        yield c


def test_api_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and all(h["models_loaded"].values())
    assert "cuda_available" in h and "gpu_device" in h


def test_api_score_intent_presets(client):
    expect = {0: "Trigger Price-Match", 1: "Trigger Direct Perk", 2: "Suppress to Protect ADR", 3: "Suppress to Protect ADR"}
    out = []
    for i, (name, rec) in enumerate(PRESETS.items()):
        r = client.post("/score-intent", json=rec)
        assert r.status_code == 200, r.text
        d = r.json()
        out.append(d)
        assert d["expected_adr_erosion_usd"] == 0
        assert d["action"] == expect[i], (name, d)
    assert out[0]["p_bounce"] > 0.75 and out[1]["p_bounce"] > 0.7 and out[2]["p_bounce"] < 0.3


def test_api_latency_under_12ms(client):
    rec = list(PRESETS.values())[0]
    for _ in range(5):
        client.post("/score-intent", json=rec)
    lat = [client.post("/score-intent", json=rec).json()["latency_ms"] for _ in range(60)]
    assert float(np.percentile(lat, 95)) < 12.0


def test_api_predict_uplift(client):
    r = client.post("/predict-uplift", json={"records": list(PRESETS.values())})
    assert r.status_code == 200
    d = r.json()
    assert {"s_learner", "t_learner", "x_learner", "r_learner", "causal_forest_dml", "dragonnet"} <= set(d["cate_cvr"])
    assert {"s_learner", "t_learner", "x_learner", "causal_forest_dml"} <= set(d["cate_adr"])
    assert all(len(v) == 4 for v in d["cate_cvr"].values())


def test_api_analyze_experiment(client):
    r = client.post("/analyze-experiment", json={})
    assert r.status_code == 200, r.text
    d = r.json()["brands"]
    assert set(d) == set(D.BRANDS)
    for b in D.BRANDS:
        assert d[b]["decision"].startswith("SHIP") and d[b]["adr"]["noninferior"] and not d[b]["srm"]["srm_alert"]
    assert d["Abigails_Hotel"]["rel_lift_pct"] == pytest.approx(77.9, abs=1.0)
    assert d["SENTIDO_Resorts"]["rel_lift_pct"] == pytest.approx(142.9, abs=1.5)
