"""Pytest suite: data calibration, the 22.83% / 16.75% / >12% / 37.8% / 8.1% / -58% claims, every stage, and the API.

    pytest tests -q

The fixtures reuse data/email_sends.parquet and outputs/results_summary.json from a previous `python run_all.py`; if either is
missing they are produced first (the full benchmark takes a few minutes on a GPU).  Everything is SIMULATED and calibrated.
"""
from __future__ import annotations

import json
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
DATA = ROOT / "data" / "email_sends.parquet"
RES = ROOT / "outputs" / "results_summary.json"
L, F, T = D.LEISURE, D.FNB, D.TRIGGER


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


def stream(df, s):
    return df[df.campaign_stream == s]


def tol(n: int) -> float:
    """Integer-count calibration: a rate matches its target to within half a count."""
    return 0.5 / n + 1e-9


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def test_run_is_error_free(R):
    assert R["errors"] == {}, R["errors"]


def test_dataset_size_and_schema(df):
    assert len(df) == 120_000
    assert {s: len(stream(df, s)) for s in D.STREAMS} == {L: 50_000, F: 40_000, T: 30_000}
    must = set(D.NUM_PRE) | {"campaign_stream", "guest_segment", "deployment_mode", "send_day_of_week", "send_hour_local", "trigger_lag_minutes",
                             "opened", "clicked", "converted", "unsubscribed", "revenue_usd", "hours_to_open", "open_event", "slot_id", "enroll_day"}
    assert must <= set(df.columns)
    assert set(df.guest_segment) == set(D.SEGMENTS)


def test_feature_ranges_match_spec(df):
    assert df.distance_to_resort_miles.between(5, 1500).all()
    assert df.decision_horizon_days.between(1, 120).all()
    assert df.send_hour_local.between(0, 23).all()
    assert set(df.send_day_of_week) == set(D.DAYS)
    assert df.historical_open_rate.between(0, 1).all() and df.historical_ctor.between(0, 1).all() and (df.pre_campaign_rpe_usd >= 0).all()
    assert set(df.trigger_lag_minutes.dropna()) == set(D.LAGS)
    assert set(df.deployment_mode) == {0, 1}


def test_local_vs_fly_in_separation(df):
    """Distance separates the local F&B / Spa drive market from fly-in leisure travellers."""
    loc = stream(df, F).distance_to_resort_miles.median()
    fly = stream(df, L).distance_to_resort_miles.median()
    assert loc < 100 < 300 < fly
    assert stream(df, F).decision_horizon_days.median() < stream(df, L).decision_horizon_days.median()


def test_funnel_is_consistent(df):
    assert (df.clicked <= df.opened).all() and (df.converted <= df.opened).all() and (df.unsubscribed <= df.opened).all()
    assert ((df.revenue_usd > 0) == (df.converted == 1)).all()


@pytest.mark.parametrize("s,n", [(L, 25_000), (F, 20_000), (T, 15_000)])
def test_randomisation_exact_and_no_srm(df, s, n):
    d = stream(df, s)
    assert (int((d.deployment_mode == 0).sum()), int((d.deployment_mode == 1).sum())) == (n, n)
    assert not M.srm_from_df(d)["srm_alert"]


def test_control_is_the_thursday_10am_batch(df):
    c = df[df.deployment_mode == 0]
    assert (c.send_day_of_week == "Thursday").all() and (c.send_hour_local == 10).all() and (c.slot_id == D.CONTROL_SLOT).all()
    assert c.trigger_lag_minutes.isna().all()
    assert c[c.campaign_stream == T].hours_to_next_batch.between(0, 168).all()


def test_treatment_slots_are_uniformly_randomised(df):
    for s in (L, F):
        t = stream(df, s)
        t = t[t.deployment_mode == 1]
        counts = t.slot_id.value_counts()
        assert len(counts) == 28 and counts.max() - counts.min() <= 1
        assert np.allclose(t.assign_propensity, 1 / 28)
    t = stream(df, T)
    t = t[t.deployment_mode == 1]
    assert t.trigger_lag_minutes.value_counts().nunique() == 1                  # exactly 3,750 per lag


def test_pre_campaign_covariates_balanced_across_arms(df):
    """Randomisation check: standardised mean differences of the CUPED covariates are tiny."""
    for s in D.STREAMS:
        d = stream(df, s)
        for c in D.CUPED_COVARIATES + ["decision_horizon_days", "contacts_last_30d", "distance_to_resort_miles"]:
            smd = abs(d[d.deployment_mode == 1][c].mean() - d[d.deployment_mode == 0][c].mean()) / d[c].std()
            assert smd < 0.04, (s, c, smd)


def test_pre_period_signal_exists_for_cuped(df):
    for s in D.STREAMS:
        d = stream(df, s)
        assert d[["pre_campaign_rpe_usd", "revenue_usd"]].corr().iloc[0, 1] > 0.08
    assert df[["historical_open_rate", "opened"]].corr().iloc[0, 1] > 0.15


# ---------------------------------------------------------------------------------------------------------------
# the benchmark claims (exact to the integer count)
# ---------------------------------------------------------------------------------------------------------------
def test_leisure_wednesday_vs_thursday_rates_exact(df):
    c, p = M.cell_stats(df[M.control_mask(df, L)]), M.cell_stats(df[M.peak_mask(df, L, CFG)])
    assert abs(p["open_rate"] - 0.2283) <= tol(p["n_sends"]) and abs(p["ctor"] - 0.1675) <= tol(p["n_open"])
    assert abs(c["open_rate"] - 0.1410) <= tol(c["n_sends"]) and abs(c["ctor"] - 0.0980) <= tol(c["n_open"])
    assert abs(p["conversion_rate"] - 0.0245) <= tol(p["n_sends"]) and abs(c["conversion_rate"] - 0.0092) <= tol(c["n_sends"])
    assert abs(p["rpe_usd"] - 14.80) < 0.006 and abs(c["rpe_usd"] - 5.45) < 0.006


def test_leisure_wednesday_is_the_best_day(df):
    dt = M.day_table(df, L).set_index("day")
    assert dt.open_rate.idxmax() == "Wednesday" and dt.ctor.idxmax() == "Wednesday" and dt.rpe_usd.idxmax() == "Wednesday"
    assert dt.open_rate.idxmin() in ("Thursday", "Friday")
    assert abs(dt.loc["Thursday", "open_rate"] - 0.141) < 0.025                  # treated Thursday slots sit on the control cell


def test_fnb_midweek_ctor_above_12_percent(df):
    pk = df[M.peak_mask(df, F, CFG)]
    for day, tgt in (("Tuesday", 0.126), ("Wednesday", 0.129)):
        a = M.cell_stats(pk[pk.send_day_of_week == day])
        assert a["ctor"] > 0.12 and abs(a["ctor"] - tgt) <= tol(a["n_open"]), (day, a["ctor"])
    a, c = M.cell_stats(pk), M.cell_stats(df[M.control_mask(df, F)])
    assert abs(a["open_rate"] - 0.246) <= tol(a["n_sends"]) and abs(a["conversion_rate"] - 0.031) <= tol(a["n_sends"])
    assert abs(a["rpe_usd"] - 6.90) < 0.006 and abs(c["rpe_usd"] - 3.15) < 0.006 and abs(c["ctor"] - 0.074) <= tol(c["n_open"])
    dt = M.day_table(df, F).set_index("day")
    assert set(dt.rpe_usd.nlargest(2).index) == {"Tuesday", "Wednesday"} and set(dt.ctor.nlargest(2).index) == {"Tuesday", "Wednesday"}


def test_trigger_headline_rates_exact(df):
    p, c = M.cell_stats(df[M.peak_mask(df, T, CFG)]), M.cell_stats(df[M.control_mask(df, T)])
    assert abs(p["open_rate"] - 0.378) <= tol(p["n_sends"]) and abs(p["ctor"] - 0.284) <= tol(p["n_open"])
    assert abs(p["conversion_rate"] - 0.081) <= tol(p["n_sends"]) and abs(p["rpe_usd"] - 48.60) < 0.006
    assert p["conversion_rate"] > 4 * c["conversion_rate"] and p["rpe_usd"] > 4 * c["rpe_usd"]       # vs its OWN (assumed) batch control


def test_trigger_beats_every_scheduled_cell_by_about_3_3x(df):
    """The brief says '>3.3x on conversion and RPE'; at the calibrated figures the multiples are 3.31x and 3.28x - about 3.3x, not clearly above it."""
    p = M.cell_stats(df[M.peak_mask(df, T, CFG)])
    for s in D.STREAMS:                                                          # every scheduled Thursday batch: a big, clear multiple
        c = M.cell_stats(df[M.control_mask(df, s)])
        assert p["conversion_rate"] / c["conversion_rate"] > 3.3 and p["rpe_usd"] / c["rpe_usd"] > 3.3
    lw, fw = M.cell_stats(df[M.peak_mask(df, L, CFG)]), M.cell_stats(df[M.peak_mask(df, F, CFG)])
    assert 3.2 < p["conversion_rate"] / lw["conversion_rate"] < 3.4 and 3.2 < p["rpe_usd"] / lw["rpe_usd"] < 3.4     # Leisure Wednesday: about 3.3x
    assert p["rpe_usd"] / fw["rpe_usd"] > 3.3                                    # F&B Tue+Wed: RPE clears 3.3x ...
    assert 2.4 < p["conversion_rate"] / fw["conversion_rate"] < 2.8              # ... but conversion is only ~2.6x - reported, not hidden
    # no randomised treated slot of any scheduled stream beats the trigger
    slots = pd.concat([M.slot_table(df, s) for s in (L, F)])
    assert slots.conversion_rate.max() < p["conversion_rate"] and slots.rpe_usd.max() < p["rpe_usd"]


def test_trigger_effect_decays_with_lag(df):
    lt = M.lag_table(df).set_index("lag_minutes")
    assert lt.loc[15, "conversion_rate"] > lt.loc[240, "conversion_rate"] > lt.loc[1440, "conversion_rate"]
    assert lt.loc[1440, "conversion_rate"] > M.cell_stats(df[M.control_mask(df, T)])["conversion_rate"]
    assert lt.loc[1440, "unsub_rate"] > lt.loc[60, "unsub_rate"]                  # a late trigger no longer calms fatigue


def test_unsubscribe_falls_58_percent_in_aligned_cells(df):
    pu = M.pooled_unsub_reduction(df, CFG)
    assert abs(pu["reduction"] - 0.58) < 0.01
    for s in D.STREAMS:
        sm = M.stream_summary(df, s, CFG)
        assert 0.52 < sm["unsub_reduction_peak"] < 0.64
        assert sm["unsub_reduction_all_treated"] < sm["unsub_reduction_peak"]      # misaligned random slots do not get the full benefit


def test_every_calibration_cell_passes(R):
    bad = [r for r in R["calibration"] if not r["passed"]]
    assert not bad, bad


def test_headline_claims_and_the_honest_shortfalls(R):
    cc = [c for c in R["claims_check"] if not c["claim"].startswith("[Stage")]       # the brief's headline claims; the stage verdicts are tested below
    short = {c["claim"] for c in cc if c["status"] == "SHORTFALL"}
    fails = [c["claim"] for c in cc if c["status"] == "FAIL"]
    assert not fails, fails
    assert all("strictly above 3.3x" in s for s in short)                         # the only honest shortfalls: the '> 3.3x' readings that do not clear
    assert sum("Leisure Wednesday" in s for s in short) == 2 and sum("F&B/Spa Tue+Wed" in s and "conversion" in s for s in short) == 1
    assert len(short) == 3
    for c in cc:
        if "CTOR above 12%" in c["claim"]:
            assert c["passed"] and "includes 12%" in c["note"]                    # a point-estimate claim - the interval is reported, not hidden


def test_randomised_sto_arm_beats_the_batch_but_less_than_wednesday(df):
    for s in (L, F):
        sm = M.stream_summary(df, s, CFG)
        assert sm["treated_all"]["rpe_usd"] > sm["control"]["rpe_usd"]
        assert sm["treated_all"]["rpe_usd"] < sm["peak"]["rpe_usd"]


def test_generator_is_reproducible_and_calibrated_at_small_n():
    sys.path.insert(0, str(ROOT / "data"))
    from data.synthetic_generator import calibration_report, generate
    a, b = generate(20_000, cfg=CFG), generate(20_000, cfg=CFG)
    assert a.equals(b) and len(a) == 20_000
    rep = calibration_report(a, CFG)
    rep = rep[rep.metric != "unsub_reduction"]                                    # at n = 20k a handful of unsubscribes make the pooled ratio coarse
    assert rep.passed.all(), rep[~rep.passed]


def test_design_matrix_is_stable(df):
    X, cols = D.design_matrix(df.head(500))
    X2, _ = D.design_matrix(df.head(1))
    assert X.shape == (500, len(cols)) and X.dtype == np.float32 and np.isfinite(X).all()
    assert np.allclose(X[0], X2[0])


# ---------------------------------------------------------------------------------------------------------------
# Stage 1 - temporal
# ---------------------------------------------------------------------------------------------------------------
def test_stage1_horizon_clusters_use_intent_not_segment_labels(R):
    tc = R["temporal_clusters"]
    m = tc["methods"][tc["best_method"]]
    assert m["ari_vs_segment"] > 0.10 and m["silhouette"] > 0.05
    assert tc["serving_agreement"] > 0.99                                         # the CPU numpy server reproduces the GPU labels
    assert {"label", "n", "mean_decision_horizon_days", "mean_distance_miles"} <= set(tc["profile"][0])
    assert tc["profile"][0]["mean_decision_horizon_days"] != tc["profile"][-1]["mean_decision_horizon_days"]
    assert tc.get("timing_clusters") and tc["timing_clusters"].get("profile")


def test_stage1_send_window_scorer_recovers_the_surface(R):
    sw = R["send_window_scorer"]
    for s in (L, F):
        e = sw["surface_eval"][s]["open"]["treated_oof"]
        assert e["personalised"]["top1_hit"] > 5 * e["personalised"]["top1_baseline"]
        assert e["personalised"]["regret_abs"] < e["random_slot"]["regret_abs"] / 3
        assert e["personalised"]["spearman_mean"] > 0.5
    assert sw["best_day"][L]["predicted_top_day"] == "Wednesday"
    assert set(sw["best_day"][F]["predicted_top2_days"]) == {"Tuesday", "Wednesday"}
    assert np.array(sw["heatmaps"][L]["open"]).shape == (7, 4)


# ---------------------------------------------------------------------------------------------------------------
# Stage 2 - frequentist
# ---------------------------------------------------------------------------------------------------------------
def test_ctor_is_a_ratio_metric_with_delta_method_interval(df, R):
    m = R["frequentist_tests"]["streams"][L]["comparisons"]["peak"]["metrics"]["ctor"]
    p = M.cell_stats(df[M.peak_mask(df, L, CFG)])
    assert abs(m["treated"]["ratio"] - p["n_click"] / p["n_open"]) < 1e-9
    lo, hi = m["treated"]["ci"]
    assert lo < m["treated"]["ratio"] < hi and hi - lo > 0.04                      # about +-2.6 pts for 815 opens
    assert m["treated"]["var"] > 0 and m["p_value"] < 1e-5
    naive = np.sqrt(p["ctor"] * (1 - p["ctor"]) / p["n_open"])                    # a plain binomial SE ignores the click / open covariance
    assert abs(m["treated"]["se"] - naive) / naive < 0.5


def test_fnb_ctor_above_12_is_a_point_estimate_not_established(R):
    fc = R["frequentist_tests"]["streams"][F]["claims"]
    for k in ("Tuesday", "Wednesday", "Tue_Wed_pooled"):
        assert fc[k]["ratio"] > 0.12 and not fc[k]["lower_bound_exceeds_threshold"]
        assert fc[k]["p_one_sided_gt_threshold"] > 0.05


def test_cuped_and_cupac_reduce_variance(R):
    for s in D.STREAMS:
        pk = R["variance_reduction"]["streams"][s]["peak"]
        for k in ("cuped", "cupac", "cupac_cuped"):
            assert pk[k]["variance_reduction_pct"] > 0
            assert pk[k]["ci_width"] < pk["naive"]["ci_width"] + 1e-9
        assert abs(pk["cuped"]["effect"] - pk["naive"]["effect"]) < 0.25 * abs(pk["naive"]["effect"]) + 1.0    # unbiased: the estimate barely moves


def test_sequential_peeking_inflates_but_msprt_and_obf_hold(R):
    aa = R["sequential"]["aa_pooled"]
    assert aa["naive_peeking_fpr"] > 0.10 > 0.05 >= aa["msprt_fpr"]
    assert aa["obf_fpr"] < 0.09 and aa["fixed_horizon_fpr"] < 0.09
    for s in D.STREAMS:
        assert R["sequential"]["streams"][s]["stop_day"]["msprt"] is not None


def test_multiplicity_controls_false_discoveries_across_84_cells(R):
    mt = R["multiple_testing"]
    assert mt["n_hypotheses"] == 84 and len(mt["cells"]) == 84
    pr = mt["families"]["two_sided"]["procedures"]
    assert pr["bh"]["fdp"] <= 0.05 and pr["holm"]["fdp"] <= 0.05 and pr["bonferroni"]["fdp"] <= 0.05
    assert pr["bonferroni"]["n_discoveries"] <= pr["holm"]["n_discoveries"] <= pr["bh"]["n_discoveries"] <= pr["none"]["n_discoveries"]
    ns = mt["null_study"]["procedures"]
    assert ns["none"]["mean_false_rejections"] > 2 and ns["bh"]["mean_false_rejections"] < 0.2


# ---------------------------------------------------------------------------------------------------------------
# Stage 3 - Bayesian
# ---------------------------------------------------------------------------------------------------------------
def test_bayesian_posteriors_and_the_trigger_multiple_coin_flip(R):
    bz = R["bayesian"]
    for s in D.STREAMS:
        mm = bz["streams"][s]["peak"]["metrics"]
        assert mm["open_rate"]["p_treatment_better"] > 0.999 and mm["conversion_rate"]["p_treatment_better"] > 0.99
        assert mm["rpe"]["p_treatment_better"] > 0.99
    m = bz["multiples"]["trigger_peak_vs_leisure_peak"]
    assert 0.3 < m["rpe"]["p_gt"]["3.3"] < 0.7 and 0.3 < m["conversion"]["p_gt"]["3.3"] < 0.7    # '> 3.3x' is a coin flip
    assert bz["multiples"]["trigger_peak_vs_trigger_control"]["rpe"]["p_gt"]["3.3"] > 0.99


def test_hierarchical_model_finds_the_best_day_and_reports_its_rmse_honestly(R):
    h = R["bayesian_hierarchical"]["fits"]["open"]
    assert h["best_day"][L]["p_best"][2] > 0.9
    assert h["best_day"][F]["p_best"][1] + h["best_day"][F]["p_best"][2] > 0.9
    r = h["rmse_vs_truth"]["all"]
    assert r["hierarchical"] < r["complete_pooling_stream"] < r["complete_pooling_global"]
    short = [c for c in R["claims_check"] if "Hierarchical partial pooling beats raw" in c["claim"]][0]
    assert short["status"] == ("PASS" if r["hierarchical"] < r["no_pooling"] else "SHORTFALL")


# ---------------------------------------------------------------------------------------------------------------
# Stage 4 - bandits
# ---------------------------------------------------------------------------------------------------------------
def test_bandits_beat_thursday_and_random_and_are_reported_against_the_fixed_window(R):
    b = R["bandits"]
    v = b["holdout"]["value"]
    for k in ("linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"):
        assert v[k] > 2.5 * v["thursday_batch"] and v[k] > 2 * v["random_eligible"]
    assert v["thursday_batch"] < v["random_eligible"] < v["wednesday_for_all"] < v["oracle"]
    assert b["n_arms"] == 60 and b["holdout"]["oracle_vs_wednesday_headroom_usd"] > 0
    assert b["ipw"]["all_treated_rows"]["snipw_within_ci_of_truth"]               # the logged randomised data agree with the truth-surface value


def test_bandit_long_run_is_stable_for_every_learner(R):
    lr = R["bandits"]["long_run"]
    v60, v = R["bandits"]["holdout"]["value"], lr["holdout_value"]
    for k in ("linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"):
        assert v[k] > 0.8 * v60[k]                                               # no collapse at 4x the budget (the neural bandit once fell to half)


# ---------------------------------------------------------------------------------------------------------------
# Stage 5 - survival
# ---------------------------------------------------------------------------------------------------------------
def test_survival_open_decay_and_recovery_windows(R):
    sv = R["survival"]
    od = sv["open_decay"]
    med = {g["daypart"]: g["median_time_to_open_h"] for g in od["groups"] if g["stream"] == L and g["deployment_mode"] == 1}
    assert med["Night"] > med["Morning"] + 3
    assert od["cox"]["c_index_test"] > 0.65 and od["discrete_time"]["c_index_test"] > 0.65
    ar = sv["abandonment_recovery"]
    conv = [d["conv_rate"] for d in ar["decay"]]
    assert conv[0] > conv[1] > conv[2] > conv[3] > ar["headline"]["batch_conv_rate"]
    assert abs(ar["headline"]["pooled_le_1h_conv_rate"] - 0.081) < 0.001
    assert ar["bands"]["short"]["recommended_lag_model"] == ar["bands"]["short"]["truth_best_lag_conv"] == 15
    assert ar["time_since_abandon_check_max_abs_diff_h"] < 0.01


# ---------------------------------------------------------------------------------------------------------------
# Stage 6 - causal ML
# ---------------------------------------------------------------------------------------------------------------
def test_cate_models_recover_the_ranking_of_effects(R):
    ml = R["meta_learners"]
    best = ml["learners"][ml["best_by_qini"]["pooled"]]
    assert best["pooled"]["qini_coef"] > 1.0 and best["pooled"]["covers_true"]
    for s in D.STREAMS:
        assert best["streams"][s]["spearman"] > 0.4
    assert len(ml["learners"]) >= 7
    assert R["deep_uplift"]["models"]["tarnet"]["pooled"]["qini_coef"] > 1.0 and R["deep_uplift"]["models"]["dragonnet"]["pooled"]["qini_coef"] > 1.0
    assert R["dml_forests"]["models"]["dml_forest"]["pooled"]["spearman"] > 0.5
    assert abs(ml["truth"]["pooled"]["ate_true"] - 7.7) < 0.3


def test_no_estimated_policy_beats_send_everyone_and_the_report_says_so(R):
    fp = R["fatigue_policy"]
    gains = {k: v["pooled"]["truth"]["gain_vs_send_all_per_1000"] for k, v in fp["policies"].items()}
    assert gains["oracle"] > 0
    assert max(v for k, v in gains.items() if k not in ("oracle", "send_everyone")) < gains["oracle"]
    short = [c for c in R["claims_check"] if "net-value / fatigue-aware policy beats sending to everyone" in c["claim"]][0]
    assert short["status"] == ("PASS" if short["passed"] else "SHORTFALL")
    assert 0.05 < fp["sleeping_dogs"]["true_share"]["pooled"] < 0.15


def test_stage_claims_only_shortfall_where_documented(R):
    short = sorted(c["claim"] for c in R["claims_check"] if c["status"] == "SHORTFALL")
    assert not [c for c in R["claims_check"] if c["status"] == "FAIL"]
    allowed = ("strictly above 3.3x", "Hierarchical partial pooling beats raw", "beats the hindsight-best FIXED window", "doubly-robust ATE interval covers",
               "Deep uplift nets", "net-value / fatigue-aware policy", "fatigue flag finds")
    assert all(any(a in c for a in allowed) for c in short), short


# ---------------------------------------------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------------------------------------------
def test_api_health_presets_benchmark(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and all(h["models_loaded"].values())
    p = client.get("/presets").json()
    assert set(p) == {"guests", "campaigns"} and len(p["guests"]) == len(GUEST_PRESETS)
    b = client.get("/benchmark").json()
    assert b["n_rows"] == 120_000 and len(b["claims"]) > 30


def test_api_analyze_schedule_pass_and_review(client):
    first = list(CAMPAIGN_PRESETS.values())[0]
    r = client.post("/analyze-schedule", json=first).json()
    assert r["verdict"].startswith("PASS") and {m["metric"] for m in r["metrics"]} >= {"Open rate", "CTOR (clicks / opens)", "Conversion rate", "Unsubscribe rate"}
    assert r["benchmark_check"]["treatment open rate"]["consistent_with_benchmark"]
    weak = client.post("/analyze-schedule", json=CAMPAIGN_PRESETS["Leisure Stay Offer: a Thursday send slot (no real change)"]).json()
    assert not weak["verdict"].startswith("PASS")
    bad = {**first, "treatment": {"sends": 100, "opens": 20, "clicks": 30, "conversions": 1, "unsubscribes": 0, "revenue_usd": 10}}
    assert client.post("/analyze-schedule", json=bad).status_code == 422
    srm = client.post("/analyze-schedule", json={**first, "planned_treatment_share": 0.5}).json()
    assert srm["srm"]["checked"] and srm["srm"]["srm_alert"]                      # 3,572 vs 25,000 is not a 50 / 50 split


def test_api_optimize_send_time(client):
    g = list(GUEST_PRESETS.values())
    leisure = client.post("/optimize-send-time", json=g[0]).json()
    assert leisure["recommended_slot"]["day"] in ("Monday", "Tuesday", "Wednesday", "Sunday") and leisure["thursday_baseline"]["day"] == "Thursday"
    assert leisure["recommended_slot"]["expected_open_rate"] > leisure["thursday_baseline"]["expected_open_rate"]
    assert np.array(leisure["surface_open_by_slot"]).shape == (7, 4) and leisure["best_day"] == "Wednesday"
    assert leisure["horizon_cluster"]["label"]
    trig = client.post("/optimize-send-time", json=g[4]).json()
    assert trig["trigger"]["recommended_lag_minutes"] in D.LAGS


def test_api_predict_uplift(client):
    g = list(GUEST_PRESETS.values())
    up = client.post("/predict-uplift", json=g[4]).json()
    assert up["cate_rpe_usd"] > 5 and up["action"]                                # a cart abandoner gains the most from a trigger
    leisure = client.post("/predict-uplift", json=g[0]).json()
    assert up["cate_rpe_usd"] > leisure["cate_rpe_usd"]


def test_api_validation_and_latency(client):
    g = dict(list(GUEST_PRESETS.values())[0])
    assert client.post("/predict-uplift", json={**g, "distance_to_resort_miles": 9999}).status_code == 422
    assert client.post("/optimize-send-time", json={**g, "guest_segment": "Nobody"}).status_code == 422
    t0 = time.time()
    for _ in range(5):
        assert client.post("/predict-uplift", json=g).status_code == 200
        assert client.post("/optimize-send-time", json=g).status_code == 200
    assert (time.time() - t0) / 10 < 0.5


def test_api_process_never_initialises_cuda():
    import subprocess
    code = ("import sys; sys.path.insert(0, '.'); import api.main as A; from api import schemas as S; from src.presets import GUEST_PRESETS as G; A.load_state(force=True);"
            "g = S.GuestFeatures(**list(G.values())[0]); A.optimize_send_time(g); A.predict_uplift(g); import torch;"
            "print('CUDA_INIT', torch.cuda.is_initialized())")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert "CUDA_INIT False" in out.stdout, out.stderr[-800:]


# ---------------------------------------------------------------------------------------------------------------
# end-to-end flow (src/flow.py)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def flow(df, R):
    from src import flow as FL
    journeys = [(lbl, row, FL.journey_steps(df, row, R)) for lbl, row in FL.pick_journeys(df, R)]
    traces = [FL.trace_scenario(n, c, df, R) for n, c in FL.SCENARIOS.items()]
    return FL, journeys, traces


def test_flow_a_two_email_journeys_per_stream(df, R, flow):
    FL, journeys, _ = flow
    assert len(journeys) == 6
    for s in D.STREAMS:
        assert sum(r.campaign_stream == s for _, r, _ in journeys) == 2
    for lbl, row, steps in journeys:
        assert len(steps) == 12 and steps[0]["step"] == "Guest & campaign" and steps[-1]["step"] == "Ground truth (simulation)"
        assert {"Opened", "Clicked", "Booked (conversion)", "Unsubscribe guardrail", "Causal uplift (Stage 6)", "Revenue (RPE)", "Send plan (Stages 1, 4)"} <= {x["step"] for x in steps}
        assert all(x["detail"] and x["population"] and x["short"] for x in steps)
        assert row.guest_id in set(df.guest_id)                                    # a real simulated email, not a staged one


def test_flow_a_population_rates_come_from_the_data(df, R, flow):
    FL, journeys, _ = flow
    for _, row, steps in journeys:
        cell = FL._cell_of(df, row)
        by = {x["step"]: x for x in steps}
        assert f"{100 * cell.opened.mean():.1f}% in this cell" in by["Opened"]["population"]
        assert f"{100 * cell.converted.mean():.2f}% in this cell" in by["Booked (conversion)"]["population"]
        assert f"{len(cell):,} emails in this cell" in by["Guest & campaign"]["population"]
        # the step flags follow the email's own outcome
        assert by["Opened"]["ok"] == bool(row.opened) and by["Booked (conversion)"]["ok"] == bool(row.converted) and by["Unsubscribe guardrail"]["ok"] == (not row.unsubscribed)


def test_flow_a_journeys_show_the_paths_they_claim(df, R, flow):
    _, journeys, _ = flow
    ok = lambda steps: [x["ok"] for x in steps]                                    # noqa: E731
    j = {i: v for i, v in enumerate(journeys)}
    for i in (0, 2, 4):                                                            # aligned successes: treated, opened, clicked, booked, stayed, every step green
        _, row, steps = j[i]
        assert row.deployment_mode == 1 and row.converted == 1 and row.clicked == 1 and row.unsubscribed == 0
        # every step is green except, honestly, a send that is not at this guest's model-best slot (a random slot of the aligned window often is not)
        assert all(x["ok"] for x in steps if x["step"] != "Send plan (Stages 1, 4)")
    for i in (1, 5):                                                               # Thursday-batch misses: a control email that did not book but would have under STO
        _, row, steps = j[i]
        assert row.deployment_mode == 0 and row.converted == 0 and row.y1_conv == 1 and steps[3]["ok"] is False
    _, row, steps = j[3]                                                           # the fatigue example: an over-mailed guest whose unsubscribe the STO send caused
    assert row.contacts_last_30d >= 8 and row.unsubscribed == 1 and row.y0_unsub == 0 and steps[-4]["ok"] is False
    assert j[4][1].trigger_lag_minutes == 15 and j[5][1].hours_to_next_batch >= 48


def test_flow_b_two_scenarios_per_stream_through_thirteen_stages(df, R, flow):
    FL, _, traces = flow
    assert len(traces) == 6
    for s in D.STREAMS:
        assert sum(t["ctx"]["stream"] == s for t in traces) == 2
    for tr in traces:
        assert [x["stage"] for x in tr["stages"]] == [p[0] for p in FL.PIPELINE] and len(tr["stages"]) == 13
        assert all(x["metrics"] and x["headline"] for x in tr["stages"])
    assert [t["stages"][-1]["headline"].split(":")[0] for t in traces] == ["SHIP", "HOLD", "SHIP", "HOLD", "SHIP", "SHIP"]


def test_flow_b_numbers_match_the_data(df, R, flow):
    FL, _, traces = flow
    for tr in traces:
        t, c = FL._cell(df, tr["ctx"])
        assert tr["scorecard"]["Emails (window / batch)"] == f"{len(t):,} / {len(c):,}"
        fr = [x for x in tr["stages"] if x["stage"].startswith("4 ")][0]["metrics"]
        assert f"{100 * c.opened.mean():.2f}% -> {100 * t.opened.mean():.2f}%" in fr["Open rate C -> T"]
        assert f"${t.revenue_usd.mean():,.2f}" in fr["Revenue per email C -> T (Welch)"] and f"${c.revenue_usd.mean():,.2f}" in fr["Revenue per email C -> T (Welch)"]
    lw = traces[0]                                                                   # Leisure Wednesday, Destination planners: the aligned window is a clear SHIP
    assert float(lw["scorecard"]["RPE p"]) < 0.01 and all(x["ok"] for x in lw["stages"])
    thu = traces[1]                                                                  # a Thursday slot: indistinguishable from the batch
    assert float([x for x in thu["stages"] if x["stage"].startswith("4 ")][0]["headline"].split("p ")[-1].rstrip(")")) > 0.05 and thu["stages"][-1]["ok"] is False
    t_fast, t_late = traces[4], traces[5]                                            # the trigger window closes: the 24-hour trigger earns far less than the <= 1 hour one
    rpe = lambda tr: float(tr["scorecard"]["RPE C -> T"].split("-> $")[-1].replace(",", ""))   # noqa: E731
    assert rpe(t_fast) > 2 * rpe(t_late) and "leaves" in t_late["stages"][-1]["metrics"]["Decision"]


def test_flow_overall_and_stage_metrics(R, flow):
    FL, _, _ = flow
    gm, sm = FL.global_metrics(R), FL.stage_metrics(R)
    names = {r["Metric"] for r in gm}
    for s in D.STREAMS:
        assert {f"{D.STREAM_SHORT[s]}: {k}" for k in ("emails", "open rate", "CTOR (clicks / opens)", "conversion rate", "revenue per email (RPE)", "unsubscribe rate", "incremental revenue")} <= names
    rpe = [r for r in gm if r["Metric"] == "Leisure Stay Offers: revenue per email (RPE)"][0]
    assert rpe["Thursday 10:00 batch"] == "$5.45" and rpe["Aligned window"] == "$14.80"
    assert len(sm) == 13 and all(r[D.STREAM_SHORT[s]] for r in sm for s in D.STREAMS) and all(r["Verdict"] for r in sm)


def test_flow_diagrams(flow):
    FL, journeys, traces = flow
    nodes = [(f"{x['step']}\n{x['short']}", x["ok"]) for x in journeys[0][2]]
    dot, mm = FL.dot_chain(nodes), FL.mermaid_chain(nodes)
    assert dot.count("[label=") == len(nodes) == 12 and dot.startswith("digraph")
    assert mm.startswith("```mermaid") and mm.rstrip().endswith("```") and mm.count(":::") == 12 and "<br/>" in mm
    bad = FL.mermaid_chain([("a < b & c > d\nx", False)])
    assert "&lt;" in bad and "&gt;" in bad and "&amp;" in bad and ":::bad" in bad
    for tr in traces:
        assert FL.mermaid_chain([(f"{x['stage']}\n{x['headline']}", x["ok"]) for x in tr["stages"]]).count(":::") == 13


def test_flow_runs_on_cpu_without_cuda():
    import subprocess
    code = ("import sys; sys.path.insert(0, '.'); import pandas as pd, json; from src import flow as FL; df = pd.read_parquet('data/email_sends.parquet'); S = json.load(open('outputs/results_summary.json'));"
            "n = list(FL.SCENARIOS)[0]; FL.trace_scenario(n, FL.SCENARIOS[n], df, S); lbl, r = FL.pick_journeys(df, S)[0]; FL.journey_steps(df, r, S);"
            "import torch; print('CUDA_INIT', torch.cuda.is_initialized())")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert "CUDA_INIT False" in out.stdout, out.stderr[-800:]


def test_readme_has_the_flow_section_and_screenshots():
    txt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## 8. End-to-end flow" in txt and "### Flow A: email journeys" in txt and "### Flow B: analysis pipeline" in txt
    assert txt.count("```mermaid") == 2 + 12                                         # the two architecture diagrams + 6 journeys + 6 scenarios
    assert "Overall experiment metrics" in txt and "Metrics produced at each analysis stage" in txt and "Scenario scorecard" in txt
    from src import flow as FL
    shots = ["08a_streamlit_flow_overview", "08b_streamlit_flow_a_leisure", "08c_streamlit_flow_a_fnb", "08d_streamlit_flow_a_trigger", "08e_streamlit_flow_b_leisure",
             "08f_streamlit_flow_b_fnb", "08g_streamlit_flow_b_trigger_scorecard"]
    for sname in shots:
        assert f"outputs/screenshots/{sname}.png" in txt and (ROOT / "outputs" / "screenshots" / f"{sname}.png").exists(), sname
    for n in FL.SCENARIOS:
        assert n in txt
