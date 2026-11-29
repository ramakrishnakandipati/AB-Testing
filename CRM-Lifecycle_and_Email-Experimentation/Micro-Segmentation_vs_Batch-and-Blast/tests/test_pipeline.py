"""Pytest suite: data calibration, the <5,000 audience rule, the 43.3% / 4.2% / 10x / +100% claims, every stage, and the API.

    pytest tests -q

The fixtures reuse data/crm_sends.parquet and outputs/results_summary.json from a previous `python run_all.py`; if either is
missing they are produced first (the full benchmark takes ~4 minutes on a GPU).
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

from src import domain as D  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

CFG = load_config()
DATA = ROOT / "data" / "crm_sends.parquet"
RES = ROOT / "outputs" / "results_summary.json"
RV, WL = D.REVINATE, D.WAILEA


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    if not DATA.exists():
        sys.path.insert(0, str(ROOT / "data"))
        from data.synthetic_generator import generate
        DATA.parent.mkdir(exist_ok=True)
        generate().to_parquet(DATA, index=False)
    return pd.read_parquet(DATA)


@pytest.fixture(scope="session")
def R(df) -> dict:
    import json
    if not RES.exists():
        from src.evaluation.benchmark_runner import run_all
        run_all(plots=False)
    return json.loads(RES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client(R):
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:                                                  # runs the lifespan (loads artifacts)
        yield c


def tier(df, t):
    return df[df.property_cohort == t]


def arm(d, a):
    return d[d.campaign_type == a]


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def test_run_is_error_free(R):
    assert R["errors"] == {}, R["errors"]


def test_dataset_size_and_schema(df):
    assert len(df) == 120_000
    assert (tier(df, WL).shape[0], tier(df, RV).shape[0]) == (20_000, 100_000)
    must = set(D.NUM_PRE) | {"property_cohort", "preferred_season_quarter", "campaign_type", "campaign_audience_size", "opened", "clicked",
                             "converted", "unsubscribed", "repeat_booking", "y_primary", "adr_usd"}
    assert must <= set(df.columns)


def test_feature_ranges_match_spec(df):
    assert df.past_stays_count.between(1, 12).all()
    assert df.days_since_last_stay.between(15, 730).all()
    assert df.historical_room_spend_usd.between(300, 18_000).all()
    assert df.historical_booking_lead_time_days.between(3, 240).all()
    assert df.email_engagement_score.between(0, 1).all() and df.pre_campaign_repeat_rate.between(0, 1).all()
    assert set(df.preferred_season_quarter) == set(D.SEASONS)
    assert (df[["spa_wellness_spend_usd", "fine_dining_wine_spend_usd", "excursion_cabana_spend_usd"]] >= 0).all().all()


@pytest.mark.parametrize("t,n", [(WL, 10_000), (RV, 50_000)])
def test_randomisation_exact_and_no_srm(df, t, n):
    d = tier(df, t)
    assert (arm(d, 0).shape[0], arm(d, 1).shape[0]) == (n, n)
    assert not M.srm_from_df(d)["srm_alert"]


def test_pre_campaign_covariates_balanced_across_arms(df):
    """Randomisation check: standardised mean differences of the CUPED covariates are tiny."""
    for t in D.TIERS:
        d = tier(df, t)
        for c in D.CUPED_COVARIATES + ["historical_room_spend_usd", "contacts_last_30d"]:
            smd = abs(arm(d, 1)[c].mean() - arm(d, 0)[c].mean()) / d[c].std()
            assert smd < 0.03, (t, c, smd)


def test_micro_audiences_below_5000_and_blasts_at_least_50000(df):
    cap = M.cap_report(df, CFG)
    assert cap["all_micro_below_cap"] and cap["max_micro_audience"] < 5000
    assert cap["all_blasts_at_least_batch_min"] and cap["min_blast_audience"] >= 50_000
    assert cap["n_micro_campaigns"] == 6 + 26


def test_wailea_named_cohort_sizes(df):
    sizes = sorted(arm(tier(df, WL), 1).groupby("cohort_id").size().tolist())
    assert sizes == sorted([1420, 2180, 1850, 2640, 1150, 760])


# ---------------------------------------------------------------------------------------------------------------
# the benchmark claims
# ---------------------------------------------------------------------------------------------------------------
def test_revinate_batch_and_micro_rates_exact(df):
    d = tier(df, RV)
    for col, (c, t) in (("opened", (0.182, 0.433)), ("clicked", (0.0085, 0.0420)), ("converted", (0.0022, 0.0221)), ("unsubscribed", (0.0068, 0.0019))):
        assert abs(arm(d, 0)[col].sum() - round(c * 50_000)) <= 1, col
        assert abs(arm(d, 1)[col].sum() - round(t * 50_000)) <= 1, col


def test_conversion_multiplier_is_10x(R):
    mult = R["arms"][RV]["multiplier"]
    assert 9.9 <= mult <= 10.2, mult


def test_unsubscribe_reduction_exceeds_65_percent(R):
    assert R["arms"][RV]["unsub_reduction"] > 0.65
    assert R["frequentist_tests"]["tiers"][RV]["claims"]["unsub_reduction_gt_65pct"]        # even the CI lower bound


def test_wailea_repeat_guests_double(df, R):
    d = tier(df, WL)
    c, t = arm(d, 0).repeat_booking.mean(), arm(d, 1).repeat_booking.mean()
    assert (round(c, 4), round(t, 4)) == (0.0640, 0.1282)
    assert 0.99 < t / c - 1 < 1.01
    assert R["frequentist_tests"]["tiers"][WL]["claims"]["doubled"]


def test_wailea_adr_preserved(df, R):
    d = tier(df, WL)
    a0 = arm(d, 0)[arm(d, 0).y_primary == 1].adr_usd.mean()
    a1 = arm(d, 1)[arm(d, 1).y_primary == 1].adr_usd.mean()
    assert abs(a0 - 850.0) < 0.05 and a1 >= 850.0
    assert R["frequentist_tests"]["tiers"][WL]["adr_tost"]["noninferior"]


def test_ten_x_claim_is_reported_with_its_uncertainty(R):
    cc = R["frequentist_tests"]["tiers"][RV]["claims"]
    lo, hi = cc["conversion_multiplier_ci_fieller"]
    assert lo < 10 < hi and hi - lo > 2                                                      # honest: the interval is wide
    assert R["bayesian"]["tiers"][RV]["metrics"]["primary_rate"]["p_ratio_ge"]["8.0"] > 0.95


def test_every_headline_claim_passes(R):
    failed = [c["claim"] for c in R["claims_check"] if not c["passed"]]
    assert not failed, failed


# ---------------------------------------------------------------------------------------------------------------
# stage 1 - segmentation
# ---------------------------------------------------------------------------------------------------------------
def test_enforce_size_cap_unit():
    import torch
    from src.segmentation.micro_segmenter import enforce_size_cap
    g = torch.Generator().manual_seed(0)
    X = torch.cat([torch.randn(9000, 5, generator=g), torch.randn(300, 5, generator=g) + 8])
    lab = torch.zeros(len(X), dtype=torch.long)                                              # one giant cluster of 9,300
    out, info = enforce_size_cap(X, lab, cap=5000, min_size=100)
    assert int(torch.bincount(out).max()) < 5000 and info["n_splits"] >= 1


def test_stage1_every_method_respects_the_cap(R):
    for t, v in R["segmentation"]["tiers"].items():
        for m, x in v["methods"].items():
            assert x["all_below_cap"] and x["max_size"] < 5000, (t, m)
        assert v["max_segment_size"] < 5000 and v["all_below_cap"]


def test_stage1_segments_are_meaningful(R):
    for t, v in R["segmentation"]["tiers"].items():
        best = v["methods"][v["best_method"]]
        assert best["silhouette"] > 0.1 and best["archetype_purity"] > 0.6, t
        assert v["centroid_assignment_agreement"] > 0.9                                      # serving reproduces training labels


# ---------------------------------------------------------------------------------------------------------------
# stage 2 - frequentist
# ---------------------------------------------------------------------------------------------------------------
def test_fieller_ci_unit():
    from src.frequentist.hypothesis_tests import fieller_ratio_ci
    lo, hi = fieller_ratio_ci(1105, 50_000, 110, 50_000)
    assert lo < 10.045 < hi and 8.0 < lo < 9.0 and 12.0 < hi < 13.0


def test_cuped_and_cupac_reduce_variance(R):
    for t, blk in R["variance_reduction"]["tiers"].items():
        assert blk["opened"]["cuped"]["variance_reduction_pct"] > 5, t
        assert blk["primary"]["cupac_plus_cuped"]["variance_reduction_pct"] > 0, t
        for m in ("opened", "primary"):                                                      # adjustment must not move the estimate
            raw, adj = blk[m]["raw"]["effect"], blk[m]["cupac_plus_cuped"]["effect"]
            assert abs(raw - adj) < 4 * blk[m]["raw"]["se"], (t, m)


def test_sequential_peeking_inflates_but_msprt_and_obf_hold(R):
    for t, blk in R["sequential"]["tiers"].items():
        for k, aa in blk["aa"].items():
            assert aa["naive_peeking_fpr"] > 0.15, (t, k)
            assert aa["obf_fpr"] < 0.075 and aa["msprt_fpr"] < 0.05, (t, k)
    assert R["sequential"]["tiers"][RV]["monitor"]["primary"]["stop_day_obf"] <= 3


def test_multiplicity_controls_false_discoveries(R):
    null = R["multiple_testing"]["tiers"][RV]["null_study"]["primary"]
    assert null["raw"]["mean_false_rejections"] > 0.5                                        # 26 tests at alpha .05 -> ~1.3
    assert null["bh"]["mean_false_rejections"] < 0.15 and null["holm"]["p_any_false_rejection"] < 0.08
    s = R["multiple_testing"]["tiers"][RV]["summary"]["unsub"]
    assert s["holm"] <= s["bh"] <= s["raw"]


def test_multiple_testing_procedures_unit():
    from src.frequentist.multiple_testing import correct
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.001, 0.008, 0.02, 0.2, 0.5])
    rej = correct(p[None], np.array([[500.0, 90.0, 30.0, 1.0, 1.0]]), 0.05)
    for ours, ref in (("holm", "holm"), ("bh", "fdr_bh"), ("bonferroni", "bonferroni")):          # independent reference implementation
        assert (rej[ours][0] == multipletests(p, 0.05, ref)[0]).all(), ours
    assert rej["raw"].sum() == 3 and rej["holm"].sum() == 2 and rej["bh"].sum() == 3 and rej["bonferroni"].sum() == 2
    # random p-values: the vectorised procedures agree with statsmodels everywhere
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(0, 0.12, 12) ** 1.5
        r = correct(q[None], rng.uniform(0.5, 60, (1, 12)), 0.05)
        assert (r["holm"][0] == multipletests(q, 0.05, "holm")[0]).all() and (r["bh"][0] == multipletests(q, 0.05, "fdr_bh")[0]).all()


# ---------------------------------------------------------------------------------------------------------------
# stage 3 - bayesian
# ---------------------------------------------------------------------------------------------------------------
def test_bayesian_posteriors(R):
    b = R["bayesian"]["tiers"]
    for t in D.TIERS:
        for m in ("open_rate", "ctr", "primary_rate"):
            assert b[t]["metrics"][m]["p_treatment_gt_control"] > 0.999
        assert b[t]["metrics"]["unsub_rate"]["p_treatment_gt_control"] < 0.001
    assert b[RV]["metrics"]["unsub_rate"]["p_reduction_ge"]["0.65"] > 0.9
    assert b[WL]["metrics"]["primary_rate"]["p_ratio_ge"]["1.5"] > 0.999


def test_hierarchical_pooling_helps_small_cohorts_on_rare_outcomes(R):
    h = R["bayesian_hierarchical"]["tiers"][RV]["primary_rate"]["rmse_vs_truth"]
    assert h["small_cohorts"]["hierarchical"] < 0.8 * h["small_cohorts"]["no_pooling"]
    assert h["all"]["hierarchical"] < h["all"]["no_pooling"]
    assert R["bayesian_hierarchical"]["tiers"][RV]["pyro_crosscheck_ctr"]["abs_diff_mu_d"] < 0.3


# ---------------------------------------------------------------------------------------------------------------
# stages 4 and 5
# ---------------------------------------------------------------------------------------------------------------
def test_bandits_beat_the_blast_and_random(R):
    for t, b in R["bandits"]["tiers"].items():
        base, rnd = b["policies"]["blast_generic"], b["policies"]["random"]
        for name in ("linucb", "linear_ts", "neural"):
            p = b["policies"][name]
            assert p["holdout_greedy_value"] > 1.5 * base["holdout_greedy_value"], (t, name)
            assert p["cumulative_regret"] < rnd["cumulative_regret"], (t, name)
            assert p["holdout_value_capture"] > 0.5, (t, name)


def test_survival_recovers_the_treatment_effect_and_times_sends(R):
    sv = R["survival"]
    assert 1.7 < sv["cox_gpu"]["arm_hazard_ratio_all"] < 2.4
    lo, hi = sv["cox_gpu"]["arm_hazard_ratio_ci_bootstrap"]
    assert lo < sv["cox_gpu"]["arm_hazard_ratio_all"] < hi
    assert sv["lifelines_check"]["coef_correlation_with_gpu_cox"] > 0.95
    assert sv["cox_gpu"]["c_index_test"] > 0.7 and sv["discrete_time"]["c_index_test"] > 0.7
    h = sv["timing"]["hit_rate"]["all"]
    assert h["model_timed"] > 1.5 * h["fixed_day_30"] and h["model_timed"] > h["random"]
    km = sv["km_curves"]                                                                     # the network must not attenuate the effect
    ratio = (1 - km["pred_micro_segment"][-1]) / (1 - km["pred_blast"][-1])
    assert 1.6 < ratio < 2.6, ratio


# ---------------------------------------------------------------------------------------------------------------
# stage 6
# ---------------------------------------------------------------------------------------------------------------
def test_cate_models_recover_effects(R):
    for t in D.TIERS:
        models = {**R["meta_learners"]["tiers"][t]["learners"], **R["dml_forests"]["tiers"][t], **R["deep_uplift"]["tiers"][t]}
        models = {k: v for k, v in models.items() if isinstance(v, dict) and "spearman" in v}
        assert len(models) >= 10
        best = max(m["spearman"] for m in models.values())
        assert best > 0.6, t
        for k, m in models.items():
            assert abs(m["ate_hat"] - m["ate_true"]) < 0.25 * m["ate_true"], (t, k)
            assert m["qini_coef"] > 0, (t, k)
        dml = R["dml_forests"]["tiers"][t]
        lo, hi = dml["linear_dml_ate"]["ci95"]
        assert lo < dml["ate_observed"] < hi, t


def test_fatigue_policy(R):
    fp = R["fatigue_policy"]["tiers"][RV]
    pol = fp["policies"]
    assert pol["fatigue_aware_net_value"]["value_capture_vs_oracle"] > 0.98
    assert pol["persuadables_only"]["value_capture_vs_oracle"] < pol["fatigue_aware_net_value"]["value_capture_vs_oracle"]
    assert fp["quadrant_confusion"]["accuracy"] > 0.75
    assert 0.01 < fp["sleeping_dog_summary"]["true_share"] < 0.10                           # fatigue casualties exist in Revinate
    for tier_ in R["fatigue_policy"]["tiers"].values():                                      # nobody gains by suppressing at the base LTV
        assert abs(tier_["ltv_sensitivity"][0]["gain_vs_send_all_per_1000"]) < 0.02 * tier_["policies"]["micro_segment_for_all"]["net_value_per_1000_usd"]


# ---------------------------------------------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------------------------------------------
def test_generator_is_reproducible_and_calibrated_at_small_n():
    sys.path.insert(0, str(ROOT / "data"))
    from data.synthetic_generator import calibration_report, generate
    a, b = generate(12_000, seed=5), generate(12_000, seed=5)
    pd.testing.assert_frame_equal(a, b)
    cal = calibration_report(a, CFG).set_index(["tier", "metric"])
    for (t, m), r in cal.iterrows():
        n0, n1 = len(arm(tier(a, t), 0)), len(arm(tier(a, t), 1))
        if m == "adr":
            assert abs(r.control - r.target_control) < 0.01 * r.target_control and abs(r.treatment - r.target_treatment) < 0.01 * r.target_treatment
        else:                                                                    # calibration is to the integer COUNT (<= 1 event off)
            assert abs((r.control - r.target_control) * n0) <= 1.0, (t, m)
            assert abs((r.treatment - r.target_treatment) * n1) <= 1.0, (t, m)
    assert a[a.campaign_type == 1].groupby("cohort_id").campaign_audience_size.first().max() < 5000
    assert "p0" not in generate(3000, seed=1, truth=False).columns


def test_design_matrix_is_stable():
    d = pd.DataFrame([GUEST_PRESETS[k] for k in list(GUEST_PRESETS)[:2]])
    X, cols = D.design_matrix(d)
    assert X.shape == (2, len(D.design_columns())) and cols == D.design_columns() and np.isfinite(X).all()


# ---------------------------------------------------------------------------------------------------------------
# api
# ---------------------------------------------------------------------------------------------------------------
def test_api_health_presets_benchmark(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["micro_cap"] == 5000 and all(h["models_loaded"].values())
    assert set(client.get("/presets").json()) == {"guests", "campaigns"}
    assert all(c["passed"] for c in client.get("/benchmark").json()["claims"])


def test_api_analyze_campaign_pass_and_review(client):
    ok = client.post("/analyze-campaign", json=list(CAMPAIGN_PRESETS.values())[0]).json()
    assert ok["verdict"].startswith("PASS") and ok["audience_check"]["micro_below_cap"]
    assert 10.0 < ok["headline"]["primary_ratio"] < 10.1 and ok["headline"]["unsubscribe_guardrail_met"]
    assert not ok["srm"]["srm_alert"]
    bad = client.post("/analyze-campaign", json=list(CAMPAIGN_PRESETS.values())[3]).json()
    assert bad["verdict"].startswith("REVIEW") and not bad["audience_check"]["micro_below_cap"]


def test_api_assign_microsegment(client):
    for name, g in GUEST_PRESETS.items():
        r = client.post("/assign-microsegment", json=g)
        assert r.status_code == 200, name
        j = r.json()
        assert j["below_5000_cap"] and j["segment_size"] < 5000 and j["segment_id"].startswith("WAI" if "Wailea" in name else "REV")
    anniv = client.post("/assign-microsegment", json=GUEST_PRESETS["Anniversary Fine-Dining Repeater (Hotel Wailea)"]).json()
    assert "Anniversary" in anniv["name"]


def test_api_predict_uplift(client):
    w = client.post("/predict-uplift", json=GUEST_PRESETS["Winter Spa & Wellness Escapist (Hotel Wailea)"]).json()
    assert w["p_outcome_micro"] > w["p_outcome_blast"] and w["uplift"] > 0 and w["send_timing"]["optimal_send_day"] >= 1
    r = client.post("/predict-uplift", json=GUEST_PRESETS["Engaged Resort Repeater (Revinate benchmark)"]).json()
    assert r["send_timing"] is None and r["quadrant"] in D.QUADRANTS
    dh = client.post("/predict-uplift", json=GUEST_PRESETS["Over-mailed Deal Hunter, 26 emails/30d (Revinate benchmark)"]).json()
    assert dh["quadrant"] == "Sleeping_Dog" and dh["action"] == "default_hold_or_blast"


def test_api_validation_and_latency(client):
    assert client.post("/predict-uplift", json={"property_cohort": WL}).status_code == 422
    g = dict(GUEST_PRESETS["Engaged Resort Repeater (Revinate benchmark)"], past_stays_count=99)
    assert client.post("/predict-uplift", json=g).status_code == 422
    body = GUEST_PRESETS["Anniversary Fine-Dining Repeater (Hotel Wailea)"]
    lat = []
    for _ in range(25):
        t0 = time.perf_counter()
        client.post("/predict-uplift", json=body)
        lat.append(time.perf_counter() - t0)
    assert np.percentile(lat, 95) < 0.15, np.percentile(lat, 95)


# ---------------------------------------------------------------------------------------------------------------
# end-to-end flow (src/flow.py, the dashboard's seventh tab and README section 7)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def flow():
    from src import flow as FL
    return FL


def test_batch_serving_matches_single_row(df):
    """The vectorised uplift / send-day predictors used by the flows must agree with the single-guest API functions."""
    from api import schemas as S
    import api.main as A
    from src.causal_ml import serving as SV
    from src.survival import repeat_booking_hazard as RH
    bundle = SV.load_bundle()
    g = df[df.property_cohort == WL].sample(40, random_state=3)
    batch = SV.predict_uplift_batch(bundle, WL, g)
    book, send = RH.predict_send_days(bundle["survival"], g)
    for i in range(5):
        one = A.predict_uplift(S.GuestFeatures(**g.iloc[i][[f for f in S.GuestFeatures.model_fields]].to_dict()))
        assert one.uplift == pytest.approx(batch.uplift.iloc[i], abs=1e-6)
        assert one.net_value_usd == pytest.approx(batch.net_value_usd.iloc[i], abs=1e-4)
        assert one.quadrant == batch.quadrant.iloc[i]
        assert one.send_timing["predicted_booking_day"] == pytest.approx(book[i]) and one.send_timing["optimal_send_day"] == pytest.approx(send[i])


def test_flow_a_contact_journeys(df, R, flow):
    js = flow.pick_journeys(df, R)
    assert len(js) == 6
    assert {r.property_cohort for _, r in js} == {WL, RV} and {int(r.campaign_type) for _, r in js} == {0, 1}
    assert sum(r.property_cohort == WL for _, r in js) >= 2 and sum(r.property_cohort == RV for _, r in js) >= 2
    for _, row in js:
        steps = flow.journey_steps(df, row, R)
        assert len(steps) == 12
        assert all(x["ok"] in (True, False, None) and x["detail"] and x["population"] and x["short"] for x in steps)
        assert steps[0]["step"] == "Contact & campaign" and steps[-1]["step"].startswith("Ground truth")
        micro = int(row.campaign_type) == 1
        assert ("below the 5,000 cap" in steps[0]["detail"]) == micro                      # micro audiences are always under the cap
        timing = next(x for x in steps if x["step"].startswith("Send timing"))
        assert (timing["ok"] is None) == (row.property_cohort == RV)                        # the survival model is Hotel Wailea only
        got = next(x for x in steps if x["step"] in (flow.PRIMARY_LABEL[WL], flow.PRIMARY_LABEL[RV]))
        assert got["ok"] == bool(row.y_primary == 1)
    assert any(x["ok"] is False for _, r in js for x in flow.journey_steps(df, r, R))      # the examples include misses, not only wins


def test_flow_b_cohort_pipelines(df, R, flow):
    traces = [flow.trace_scenario(n, c, df, R) for n, c in flow.SCENARIOS.items()]
    assert len(traces) == 6 and sum(t["ctx"]["tier"] == WL for t in traces) >= 2 and sum(t["ctx"]["tier"] == RV for t in traces) >= 2
    cohorts = {c["cohort_id"]: c for c in R["cohorts"]}
    for t in traces:
        assert [s["stage"] for s in t["stages"]] == [p[0] for p in flow.PIPELINE]
        assert all(s["metrics"] and s["headline"] and s["ok"] in (True, False, None) for s in t["stages"])
        c = cohorts[t["ctx"]["cohort_id"]]
        freq = next(s for s in t["stages"] if s["stage"].endswith("Frequentist"))["metrics"]
        prim = next(v for k, v in freq.items() if "C -> T" in k and k.split(" C")[0] not in ("Open", "CTR", "Unsubscribe"))
        assert f"{100 * c['primary_control']:.2f}% -> {100 * c['primary_treatment']:.2f}%" in prim        # flow numbers equal the benchmark's cohort table
        surv = next(s for s in t["stages"] if s["stage"].endswith("Survival timing"))
        assert (surv["ok"] is None) == (t["ctx"]["tier"] == RV)
        dec = t["stages"][-1]
        assert dec["headline"].startswith(("SHIP", "HOLD")) and t["scorecard"]["Decision"] == dec["headline"][:4]
    decisions = {t["scorecard"]["Decision"] for t in traces}
    assert decisions == {"SHIP", "HOLD"}                                                       # a strong cohort ships, the no-signal cohort is held


def test_flow_overall_metrics_and_diagrams(R, flow):
    gm = {r["Metric"]: r for r in flow.global_metrics(R)}
    conv = gm["Revinate benchmark: email conversion (primary)"]
    assert conv["Blast (control)"] == "0.22%" and conv["Micro-segment"] == "2.21%" and conv["Change"].startswith("10.0")
    assert gm["Revinate benchmark: unsubscribe rate"]["Change"] == "-72%" and gm["Hotel Wailea: repeat-guest rate (primary)"]["Micro-segment"] == "12.82%"
    sm = flow.stage_metrics(R)
    assert len(sm) == 12 and all(r["Revinate benchmark"] and r["Hotel Wailea"] and r["Verdict"] for r in sm)
    nodes = [("A<1", True), ("B", False), ("C", None), ("D", True), ("E", True), ("F", True), ("G", True)]
    mm, dot = flow.mermaid_chain(nodes), flow.dot_chain(nodes)
    assert mm.count(":::ok") == 5 and mm.count(":::bad") == 1 and mm.count(":::na") == 1 and "&lt;" in mm and "A<1" not in mm
    assert dot.count("fillcolor") == 7 and dot.count("rank=same") == 2

