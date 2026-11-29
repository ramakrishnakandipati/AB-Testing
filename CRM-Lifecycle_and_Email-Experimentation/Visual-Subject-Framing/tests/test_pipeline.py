"""Pytest suite: calibration, Room > Lifestyle on CTR/CTOR, Descriptive > Vague on open, interaction, stage outputs, honesty flags, API.

Needs data/email_sends.parquet and outputs/results_summary.json (run `python run_all.py` or the generator + benchmark runner first).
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
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

CFG = load_config()
T = CFG["targets"]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "email_sends.parquet")


@pytest.fixture(scope="module")
def res() -> dict:
    return json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data and calibration
def test_sizes_and_balance(df):
    assert len(df) == 100_000
    assert df.property_name.value_counts().to_dict() == {D.PAPANDAYAN: 55_000, D.WOODSTOCK: 45_000}
    assert (df.cell.value_counts() == 25_000).all()
    assert not M.srm_from_df(df)["srm_alert"]


def test_pre_arrival_window(df):
    assert df.loc[df.campaign_type == "Pre_Arrival_Upgrade", "days_to_checkin"].between(1, 7).all()
    assert df.days_to_checkin.between(1, 60).all()


def test_multimodal_attributes(df):
    room, life = df[df.visual_room == 1], df[df.visual_room == 0]
    assert abs(room.visual_room_area_ratio.mean() - 0.85) < 0.01 and abs(life.visual_room_area_ratio.mean() - 0.25) < 0.01
    assert (room.human_face_count == 0).all() and life.human_face_count.between(2, 4).all()
    assert abs(df[df.copy_descriptive == 1].subject_line_specificity_score.mean() - 0.92) < 0.01
    assert abs(df[df.copy_descriptive == 0].value_proposition_clarity.mean() - 0.15) < 0.01


@pytest.mark.parametrize("k", range(4))
def test_cell_calibration_exact(df, k):
    s = M.cell_stats(df[df.cell == k])
    n = s["n_sends"]
    assert s["n_open"] == round(T["open_rate"][k] * n)
    assert s["n_click"] == round(T["ctr"][k] * n)
    assert s["n_book"] == round(T["booking_cvr"][k] * n)
    assert abs(s["rpe_usd"] - T["rpe_usd"][k]) < 0.005
    assert abs(s["ctor"] - T["ctor"][k]) < 5e-4


def test_open_lift_is_copy_driven(df):
    me = M.main_effects(df)
    assert abs(me["copy_descriptive"]["open_rate"]["rel"] - 0.408) < 0.002
    assert abs(me["visual_room"]["open_rate"]["rel"]) < 0.005


def test_booking_integrity(df):
    assert (df.clicked <= df.opened).all() and (df.booked <= df.clicked).all()
    assert ((df.revenue_usd > 0) == (df.booked == 1)).all()
    assert df.loc[df.clicked == 0, "hours_to_click"].isna().all()


# ---------------------------------------------------------------- the headline hypotheses, per property and campaign
@pytest.mark.parametrize("by", ["property_name", "campaign_type"])
def test_room_beats_lifestyle_in_every_slice(df, by):
    for _, g in df.groupby(by, observed=True):
        for cp in (0, 1):
            c = g[g.copy_descriptive == cp]
            assert c[c.visual_room == 1].clicked.mean() > c[c.visual_room == 0].clicked.mean()
        assert M.cell_stats(g[g.visual_room == 1])["ctor"] > M.cell_stats(g[g.visual_room == 0])["ctor"]


@pytest.mark.parametrize("by", ["property_name", "campaign_type"])
def test_descriptive_beats_vague_open(df, by):
    for _, g in df.groupby(by, observed=True):
        assert g[g.copy_descriptive == 1].opened.mean() > g[g.copy_descriptive == 0].opened.mean() * 1.3


def test_positive_interaction(df):
    assert M.interaction_summary(df, "ctr")["additive_interaction"] > 0.008
    assert M.interaction_summary(df, "ctr")["ratio_interaction"] > 1.1


def test_mobile_amplifies_room_effect(df):
    lift = df.groupby(["device_type", "visual_room"], observed=True).clicked.mean().unstack()
    r = lift[1] / lift[0]
    assert r["Mobile_Mail_App"] > r["Desktop_Webmail"]


# ---------------------------------------------------------------- stages
def test_no_stage_errors(res):
    assert res["errors"] == {}


def test_stage2_factorial_significant(res):
    h = res["stage2_factorial"]
    assert h["interaction"]["ctr"]["additive_p"] < 1e-3
    assert res["stage2_multiple_testing"]["bh_rejections"] >= res["stage2_multiple_testing"]["holm_rejections"]


def test_stage2_variance_reduction_never_inflates(res):
    for m in res["stage2_variance_reduction"]["results"].values():
        for c in m.values():
            for v in c.values() if isinstance(c, dict) else []:
                if isinstance(v, dict) and "ci_width_ratio" in v:
                    assert v["ci_width_ratio"] <= 1.02


def test_stage3_bayes_cell3_best(res):
    for m in ("ctr", "ctor", "booking_cvr", "rpe_usd"):
        assert res["stage3_bayesian"]["metrics"][m]["3"]["p_best"] > 0.99


def test_stage5_cell3_fastest(res):
    by = res["stage5_survival"]["by_cell"]
    sh = [by[str(k)]["click_within_2h_share_observed"] for k in range(4)]
    assert sh[3] == max(sh) and sh[0] == min(sh)
    assert res["stage5_survival"]["hazard_ratio_vs_control_cox"]["3"]["hr"] > 2


def test_stage4_bandits_report_honestly(res):
    b = res["stage4_bandits"]
    assert isinstance(b["any_beats_baseline"], bool) and b["neural_collapse_check"]["collapsed"] is False
    assert b["benchmarks"]


def test_stage6_cate_ordering(res):
    rows = {r["guest_segment"]: r for r in res["stage6_dml"]["group_tables"]["click"]["guest_segment"]}
    assert rows["Family_Vacationer"]["true_cate"] < rows["Solo_Design_Traveler"]["true_cate"]
    est = {k: v["models"]["dml_linear"] for k, v in rows.items()}
    assert est["Family_Vacationer"] < est["Solo_Design_Traveler"]
    pol = res["stage6_policy"]
    assert isinstance(pol["beats_baseline"], bool) and 0 < pol["share_room_hero"] <= 1


def test_results_flagged_simulated(res):
    assert res["meta"]["simulated"] is True


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def _guest(**kw):
    g = {"property_name": "Hotel_Woodstock", "campaign_type": "Promotional_Stay_Offer", "guest_segment": "Solo_Design_Traveler",
         "device_type": "Mobile_Mail_App", "booked_room_tier": "Deluxe", "days_to_checkin": 21, "historical_open_rate": 0.27,
         "historical_ctr": 0.03, "pre_campaign_rpe_usd": 5.2, "past_stays_count": 2, "contacts_last_30d": 2}
    return {**g, **kw}


def test_api_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["simulated"] is True


def test_api_factorial(client):
    r = client.post("/analyze-factorial", json={"property_name": "The_Papandayan"})
    assert r.status_code == 200
    j = r.json()
    assert j["scope"]["n"] == 55_000 and len(j["cells"]) == 4 and j["ctr_additive_interaction"] > 0
    assert client.post("/analyze-factorial", json={"property_name": "Nope"}).status_code == 422


def test_api_select_creative(client):
    j = client.post("/select-creative", json={"guest": _guest()}).json()
    assert j["cell"] == 3 and j["visual"] == "Room_Hero" and j["copy_variant"] == "Descriptive"
    assert client.post("/select-creative", json={"guest": _guest(contacts_last_30d=12)}).json()["fatigue_suppressed"] is True
    forced = client.post("/select-creative", json={"guest": _guest(), "exclude_visual": "Room_Hero"}).json()
    assert forced["visual"] == "Lifestyle"


def test_api_predict_uplift(client):
    solo = client.post("/predict-uplift", json={"guest": _guest()}).json()
    fam = client.post("/predict-uplift", json={"guest": _guest(guest_segment="Family_Vacationer", device_type="Desktop_Webmail")}).json()
    assert solo["recommended_visual"] == "Room_Hero" and solo["cate_ctr"] > fam["cate_ctr"]


def test_api_never_inits_cuda(client):
    client.post("/predict-uplift", json={"guest": _guest()})
    import torch
    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------- end-to-end flow
@pytest.fixture(scope="module")
def flow(res):
    from src import flow as FL
    return FL, FL._df(), FL.pick_journeys(FL._df()), FL.all_scenarios()


def test_flow_two_examples_per_combination(flow):
    FL, df, journeys, scenarios = flow
    assert len(journeys) == 8 and len(scenarios) == 8
    combos = [(r.property_name, r.campaign_type) for _, r in journeys]
    assert all(combos.count(c) == 2 for c in set(combos)) and len(set(combos)) == 4
    sc = [(s["ctx"]["prop"], s["ctx"]["camp"]) for s in scenarios]
    assert all(sc.count(c) == 2 for c in set(sc)) and len(set(sc)) == 4


def test_flow_journey_steps_complete(flow, res):
    FL, df, journeys, _ = flow
    for _, row in journeys:
        steps = FL.journey_steps(df, row, res)
        assert len(steps) == 12 and all(s["metrics"] and s["headline"] for s in steps)
        assert all(s["ok"] in (True, False, None) for s in steps)
        assert "|" not in " ".join(s["headline"] for s in steps)


def test_flow_scenarios_have_all_stages_and_decision(flow):
    FL, _, _, scenarios = flow
    for s in scenarios:
        assert [x["stage"] for x in s["stages"]] == [p[0] for p in FL.PIPELINE]
        assert s["stages"][-1]["metrics"]["Decision"] in ("SHIP", "HOLD") and s["n_t"] > 100 and s["n_c"] > 100
    assert any(s["ship"] for s in scenarios) and any(not s["ship"] for s in scenarios)


def test_flow_full_treatment_wins_and_weak_slices_hold(flow):
    _, _, _, scenarios = flow
    by = {s["name"]: s for s in scenarios}
    assert by["Papandayan promotional - full treatment, all guests"]["ship"]
    assert not by["Papandayan pre-arrival - room hero only, Family Vacationers on desktop"]["ship"]


def test_flow_metrics_tables(res):
    from src import flow as FL
    g, s = FL.global_metrics(res), FL.stage_metrics(res)
    assert len(g) >= 10 and len(s) >= 12 and all(r["value"] for r in g + s)


def test_flow_never_inits_cuda(flow):
    import torch
    assert not torch.cuda.is_initialized()
