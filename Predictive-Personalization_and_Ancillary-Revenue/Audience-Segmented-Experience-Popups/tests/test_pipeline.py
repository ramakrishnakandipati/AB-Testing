"""Pipeline validation: calibration (+213% lift), SRM, Fieller CI, CUPED/CUPAC, sequential error control,
uplift recovery, quadrants and the API contract.  Uses a 110k-session sample generated once per session."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.synthetic_generator import generate  # noqa: E402
from src import domain as D  # noqa: E402
from src.frequentist import hypothesis_tests as H  # noqa: E402
from src.frequentist import sequential_testing as S  # noqa: E402
from src.frequentist import variance_reduction as V  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

CFG = load_config()
T = CFG["targets"]


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    return generate(cfg=CFG)


def arm(df, v):
    return df[df.variant == v]


def test_size_and_mix(df):
    assert len(df) == 110_000
    mix = df.audience_segment.value_counts(normalize=True)
    for s, w in zip(D.SEGMENTS, CFG["segment_mix"]):
        assert abs(mix[s] - w) < 0.01


def test_srm_passes(df):
    r = M.srm_from_df(df, 0.001)
    assert not r["srm_alert"] and r["p_value"] > 0.001


def test_srm_detects_mismatch():
    assert M.srm_chi_square(50_000, 60_000)["srm_alert"]


def test_lift_calibration(df):
    c, t = arm(df, 0), arm(df, 1)
    assert abs(c.booked.mean() - T["pooled_cvr"]["control"]) < 0.0005
    assert abs(t.booked.mean() - T["pooled_cvr"]["treatment"]) < 0.0005
    lift = t.booked.mean() / c.booked.mean() - 1
    assert abs(lift - T["rel_lift"]) < 0.02, lift            # +213.1% within 2pp
    assert abs(t.booked.mean() / c.booked.mean() - 3.131) < 0.03


@pytest.mark.parametrize("seg", D.SEGMENTS)
def test_segment_cvr(df, seg):
    g = df[df.audience_segment == seg]
    for v, tgt in zip((0, 1), T["cvr"][seg]):
        assert abs(arm(g, v).booked.mean() - tgt) < 0.0006, (seg, v)


def test_guardrail_rates(df):
    c, t = arm(df, 0), arm(df, 1)
    assert abs(c.modal_shown.mean() - 0.960) < 0.005 and abs(t.modal_shown.mean() - 0.545) < 0.005
    assert abs(c[c.modal_shown == 1].modal_dismissed_immediately.mean() - 0.784) < 0.005
    assert abs(t[t.modal_shown == 1].modal_dismissed_immediately.mean() - 0.241) < 0.005
    assert abs(c.immediate_bounce.mean() - 0.342) < 0.005 and abs(t.immediate_bounce.mean() - 0.148) < 0.005


def test_trigger_rules_respected(df):
    t = arm(df, 1)
    shown = t[t.modal_shown == 1]
    b = shown[shown.audience_segment == "First_Time_Browser"]
    assert ((b.time_on_site_sec >= 35) | (b.scroll_depth_pct >= 50)).all()
    assert (shown[shown.audience_segment == "Loyalty_Member"].member_login_or_search == 1).all()
    a = shown[shown.audience_segment == "Cart_Abandoner"]
    assert ((a.exit_intent_detected == 1) & (a.funnel_stage == "Checkout")).all()
    assert (df[(df.variant == 0) & (df.modal_shown == 1)].popup_type == "Blanket_Modal").all()


def test_booked_never_bounces(df):
    assert df[df.booked == 1].immediate_bounce.sum() == 0


def test_margin_sure_things_burn_discount(df):
    t = arm(df, 1)
    st = t[(t.quadrant_true == "Sure_Thing") & (t.booked == 1) & (t.redeemed == 1)]
    # an organic booker who redeems the offer earns less than at full price
    assert (st.revenue_usd < st.list_revenue_usd).all()
    assert df.net_margin_usd.groupby(df.variant).mean().diff().iloc[-1] > 0     # net margin per visitor improves


def test_fieller_vs_naive(df):
    c1 = H.counts(df)
    f, d = H.fieller_ci(*c1), H.relative_lift_delta_ci(*c1)
    point = d["rel_lift"]
    assert f["low"] < point < f["high"]
    # Fieller is right-skewed for a ratio (upper arm longer than lower arm); naive normal is symmetric
    assert (f["high"] - point) > (point - f["low"])
    assert abs((d["naive_high"] - point) - (point - d["naive_low"])) < 1e-9
    # coverage sanity: true lift (from large truth sample) lies inside the CI
    true = df[df.variant == 1].p1.mean() / df[df.variant == 0].p0.mean() - 1
    assert f["low"] < true < f["high"]


def test_tests_agree(df):
    r = H.run(df, CFG)
    assert r["booking"]["z_test"]["p_value"] < 1e-100
    assert r["booking"]["fisher"]["p_value"] < 1e-100
    lo, hi = r["booking"]["bootstrap"]["rel_lift_ci"]
    assert lo < r["booking"]["z_test"]["rel_lift"] < hi


def test_cuped_cupac_reduce_variance(df):
    r = V.analyze_metric(df, "booked", 5)
    assert r["cuped"]["ci_width"] < r["naive"]["ci_width"]
    assert r["cupac_xgboost"]["ci_width"] < r["cuped"]["ci_width"]
    assert r["cupac_xgboost"]["variance_reduction_pct"] > 3
    # unbiased: adjusted ATE close to naive ATE
    assert abs(r["cupac_xgboost"]["ate"] - r["naive"]["ate"]) < 0.004


def test_msprt_obf_error_control():
    r = S.aa_type1_rate(sims=150, seed=1)
    assert r["msprt"] <= 0.08 and r["obf"] <= 0.10 and r["naive_peeking"] > r["msprt"]


def test_sequential_detects_effect(df):
    out = S.run(df, CFG)
    assert out["booked"]["msprt_stop_day"] is not None


def test_true_quadrants_present(df):
    q = df.quadrant_true.value_counts(normalize=True)
    assert set(q.index) == set(D.QUADRANTS) and q.min() > 0.005
    assert df[df.quadrant_true == "Do_Not_Disturb"].true_cate.mean() < 0


def test_serving_uplift_recovers_cate(df):
    from src.evaluation.benchmark_runner import train_uplift_serving
    out = train_uplift_serving(df, CFG)
    assert out["corr_true_cate"] > 0.5


def test_api_contract(df):
    from fastapi.testclient import TestClient
    from api.main import app
    from api.schemas import ABANDONER_EX, BROWSER_EX, GOLD_EX
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        for ex in (BROWSER_EX, GOLD_EX, ABANDONER_EX):
            r = c.post("/trigger-decision", json=ex)
            assert r.status_code == 200
            j = r.json()
            assert j["popup_type"] == D.POPUP_BY_SEGMENT[ex["audience_segment"]]
            assert j["quadrant"] in D.QUADRANTS
        low = {**BROWSER_EX, "time_on_site_sec": 5, "scroll_depth_pct": 10}
        assert c.post("/trigger-decision", json=low).json()["show_popup"] is False        # trigger not fired
        u = c.post("/predict-uplift", json={"records": [BROWSER_EX, GOLD_EX]}).json()
        assert len(u["uplift_pp"]) == 2 and len(u["quadrant"]) == 2
        ex = app.openapi()["components"]["schemas"]["AnalyzeRequest"]["examples"][0]
        a = c.post("/analyze-experiment", json=ex).json()
        assert not a["srm_alert"] and abs(a["multiplier"] - 3.13) < 0.05
        bad = {"control": {**ex["control"], "sessions": 40000}, "treatment": ex["treatment"]}
        assert c.post("/analyze-experiment", json=bad).json()["srm_alert"]
        assert c.post("/trigger-decision", json={**BROWSER_EX, "device_type": "Fax"}).status_code == 422


def test_end_to_end_flows(df):
    import json
    from src import flow
    S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    journeys = flow.pick_journeys(df)
    assert len(journeys) >= 2
    for _, row in journeys:
        steps = flow.journey_steps(df, row)
        assert len(steps) >= 8 and all({"step", "ok", "detail", "population"} <= set(s) for s in steps)
    assert len(flow.SCENARIOS) >= 2
    for name, ctx in flow.SCENARIOS.items():
        tr = flow.trace_scenario(name, ctx, df, S, CFG)
        assert len(tr["stages"]) == len(flow.PIPELINE) and all(s["metrics"] for s in tr["stages"])
        assert tr["scorecard"]["Decision"] in ("SHIP", "HOLD")
    assert len(flow.global_metrics(S)) >= 6 and len(flow.stage_metrics(S)) >= 8
