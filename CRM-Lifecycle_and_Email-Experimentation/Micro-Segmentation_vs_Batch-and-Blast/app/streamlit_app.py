"""Streamlit dashboard: Revinate x Hotel Wailea - CRM Micro-Segmentation vs Batch-and-Blast.

    streamlit run app/streamlit_app.py

Tabs: 1 Executive Readout | 2 CRM Campaign Builder | 3 Segmentation Explorer | 4 Statistics Deep-Dive | 5 Bandits & Survival |
6 Causal ML & Fatigue Policy | 7 End-to-End Flow.  All numbers come from outputs/results_summary.json (run `python run_all.py` first); the builder calls
the same functions as the FastAPI endpoints.  Everything shown is a SIMULATION calibrated to the stated benchmark figures.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api.main as A  # noqa: E402
from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="CRM Micro-Segmentation vs Batch-and-Blast", page_icon=None, layout="wide")

EMAIL_COPY = {
    "Generic_10pct_Off": ("10% Off Your Next Stay", "A generic 10% discount, sent to everyone on the list - the batch-and-blast creative."),
    "Spa_Wellness_Credit": ("A spa credit is waiting for your return to Wailea", "Because you loved the spa on your last visit, a treatment credit is held for your next stay."),
    "Dining_Wine_Pairing": ("Your anniversary table: a private wine pairing awaits", "A chef's table and a sommelier pairing, timed for the weeks around your stay anniversary."),
    "Cabana_Excursion_Upgrade": ("Your cabana and a sunset excursion, on us", "An oceanfront cabana day and a private excursion, matched to how you spend on property."),
    "Anniversary_Suite_Upgrade": ("Celebrate in the suite you loved", "A complimentary suite-category upgrade for your anniversary return."),
    "Early_Bird_Lead_Time": ("Reserve early: your Oceanview suite, held for you", "You plan ahead - we hold your suite category with an early-booking benefit."),
}
TOP = {"Hotel_Wailea_Luxury": "Hotel Wailea", "Revinate_Hospitality_Benchmark": "Revinate benchmark"}


@st.cache_data(show_spinner=False)
def results() -> dict:
    p = ROOT / "outputs" / "results_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_resource(show_spinner=False)
def serving() -> dict:
    return A.load_state()


def img(name: str, caption: str | None = None) -> None:
    p = PLOTS / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.warning(f"plot {name} not found - run the benchmark")


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


def table(rows: list[dict] | pd.DataFrame, **kw) -> None:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True, height=min(35 * (len(df) + 1) + 3, 1100), **kw)


R = results()
if not R:
    st.error("outputs/results_summary.json not found. Run `python run_all.py` (or `python -m src.evaluation.benchmark_runner`) first.")
    st.stop()
ST = serving()

# ---------------------------------------------------------------------------------------------------------------
# header
# ---------------------------------------------------------------------------------------------------------------
st.title("Revinate x Hotel Wailea - CRM Micro-Segmentation vs Batch-and-Blast")
st.caption("Behavioural micro-segments of fewer than 5,000 contacts replace 50,000+ recipient generic blasts. "
           "SIMULATED data calibrated to the stated benchmark figures - not real Revinate or Hotel Wailea data.")
tabs = st.tabs(["1 Executive Readout", "2 CRM Campaign Builder", "3 Segmentation Explorer", "4 Statistics Deep-Dive",
                "5 Bandits & Survival", "6 Causal ML & Fatigue Policy", "7 End-to-End Flow"])

# ---------------------------------------------------------------------------------------------------------------
# 1 executive
# ---------------------------------------------------------------------------------------------------------------
with tabs[0]:
    rv, wl = R["arms"][D.REVINATE], R["arms"][D.WAILEA]
    st.subheader("Revinate global hospitality benchmark - 100,000 sends (50,000 blast vs 50,000 micro-segment)")
    c = st.columns(4)
    c[0].metric("Open rate", pct(rv["treatment"]["open_rate"], 1), f"{100 * (rv['treatment']['open_rate'] - rv['control']['open_rate']):+.1f} pts vs blast {pct(rv['control']['open_rate'], 1)}")
    c[1].metric("Click-through rate", pct(rv["treatment"]["ctr"]), f"{100 * (rv['treatment']['ctr'] - rv['control']['ctr']):+.2f} pts vs blast {pct(rv['control']['ctr'])}")
    c[2].metric("Email conversion", pct(rv["treatment"]["conversion_rate"]), f"x{rv['multiplier']:.2f} vs blast {pct(rv['control']['conversion_rate'])}")
    c[3].metric("Unsubscribe rate", pct(rv["treatment"]["unsub_rate"]), f"-{100 * rv['unsub_reduction']:.0f}% vs blast {pct(rv['control']['unsub_rate'])}", delta_color="inverse")
    st.subheader("Hotel Wailea (Relais & Chateaux, adults-only) - 20,000 guests")
    c = st.columns(4)
    c[0].metric("Repeat-guest rate", pct(wl["treatment"]["repeat_rate"]), f"{100 * (wl['treatment']['repeat_rate'] / wl['control']['repeat_rate'] - 1):+.1f}% vs blast {pct(wl['control']['repeat_rate'])}")
    c[1].metric("ADR of repeat bookers", f"${wl['treatment']['adr_usd']:,.2f}", f"${wl['treatment']['adr_usd'] - wl['control']['adr_usd']:+.2f} vs ${wl['control']['adr_usd']:,.2f}")
    iv = R["incremental_value"][D.WAILEA]
    c[2].metric("Incremental net revenue / 1,000 guests", f"${iv['incremental_net_revenue_per_1000_usd']:,.0f}", "after offer cost and OTA commission")
    c[3].metric("Unsubscribe rate", pct(wl["treatment"]["unsub_rate"]), f"-{100 * wl['unsub_reduction']:.0f}% vs blast {pct(wl['control']['unsub_rate'])}", delta_color="inverse")
    st.divider()
    st.subheader("Headline claims, checked")
    cc = pd.DataFrame(R["claims_check"])
    cc["result"] = cc.passed.map({True: "PASS", False: "FAIL"})
    cc["observed"] = cc.observed.map(lambda v: f"{v:.4f}" if isinstance(v, float) else (", ".join(f"{x:.2f}" for x in v) if isinstance(v, list) else str(v)))
    cc["target"] = cc.target.astype(str)
    table(cc[["result", "claim", "target", "observed", "note"]])
    st.caption("The 10x conversion multiplier is a point estimate (2.21% / 0.22% = 10.05x); with 110 control conversions its 95% interval is wide, "
               "so the check reports the interval and the posterior probability, not just a pass/fail.")
    img("01_engagement_funnel.png")
    img("02_audience_size_vs_ctr.png")
    st.subheader("Calibration to the integer count")
    cal = pd.DataFrame(R["calibration"])
    table(cal.assign(control=cal.control.round(5), treatment=cal.treatment.round(5), rel_lift_realised=cal.rel_lift_realised.round(4)))
    st.info("Targets marked 'assumed' in config/experiment_config.yaml (Wailea email funnel, ADRs, economics, LTVs) were not part of the brief.")

# ---------------------------------------------------------------------------------------------------------------
# 2 campaign builder
# ---------------------------------------------------------------------------------------------------------------
FIELDS = ["property_cohort", "past_stays_count", "days_since_last_stay", "historical_room_spend_usd", "spa_wellness_spend_usd",
          "fine_dining_wine_spend_usd", "excursion_cabana_spend_usd", "historical_booking_lead_time_days", "preferred_season_quarter",
          "email_engagement_score", "pre_campaign_repeat_rate", "contacts_last_30d", "rfm_score", "last_suite_category"]


def apply_preset(name: str) -> None:
    for k, v in GUEST_PRESETS[name].items():
        st.session_state[f"w_{k}"] = v
    st.session_state["preset_name"] = name


if "preset_name" not in st.session_state:
    apply_preset(next(iter(GUEST_PRESETS)))

with tabs[1]:
    st.subheader("Guest presets")
    cols = st.columns(3)
    for i, name in enumerate(GUEST_PRESETS):
        cols[i % 3].button(name, key=f"btn_{i}", on_click=apply_preset, args=(name,), width="stretch")
    st.caption(f"Loaded preset: **{st.session_state['preset_name']}**")
    left, right = st.columns([1, 1.25])
    with left:
        st.markdown("**Guest CRM profile (pre-campaign)**")
        g1, g2 = st.columns(2)
        tier = g1.selectbox("Property cohort", D.TIERS, key="w_property_cohort", format_func=lambda t: TOP[t])
        suite = g2.selectbox("Last suite category", D.SUITES, key="w_last_suite_category")
        stays = g1.number_input("Past stays (frequency)", 1, 12, key="w_past_stays_count")
        recency = g2.number_input("Days since last stay (recency)", 15, 730, key="w_days_since_last_stay")
        room = g1.number_input("Room spend $ (monetary)", 300.0, 18000.0, key="w_historical_room_spend_usd", step=100.0)
        lead = g2.number_input("Booking lead time (days)", 3, 240, key="w_historical_booking_lead_time_days")
        spa = g1.number_input("Spa & wellness spend $", 0.0, 20000.0, key="w_spa_wellness_spend_usd", step=50.0)
        din = g2.number_input("Fine dining & wine spend $", 0.0, 20000.0, key="w_fine_dining_wine_spend_usd", step=50.0)
        cab = g1.number_input("Excursion & cabana spend $", 0.0, 20000.0, key="w_excursion_cabana_spend_usd", step=50.0)
        season = g2.selectbox("Preferred season", D.SEASONS, key="w_preferred_season_quarter")
        eng = g1.slider("Email engagement score", 0.0, 1.0, key="w_email_engagement_score")
        prer = g2.slider("Pre-campaign repeat rate", 0.0, 1.0, key="w_pre_campaign_repeat_rate")
        cont = g1.number_input("Emails received, last 30 days", 0, 30, key="w_contacts_last_30d")
        rfm = g2.number_input("RFM score (3-15)", 3, 15, key="w_rfm_score")
    guest = S.GuestFeatures(property_cohort=tier, past_stays_count=stays, days_since_last_stay=recency, historical_room_spend_usd=room,
                            spa_wellness_spend_usd=spa, fine_dining_wine_spend_usd=din, excursion_cabana_spend_usd=cab,
                            historical_booking_lead_time_days=lead, preferred_season_quarter=season, email_engagement_score=eng,
                            pre_campaign_repeat_rate=prer, contacts_last_30d=cont, rfm_score=rfm, last_suite_category=suite)
    seg = up = None
    try:
        seg, up = A.assign_microsegment(guest), A.predict_uplift(guest)
    except Exception as e:                                                       # artifacts missing
        right.error(f"Serving artifacts unavailable: {e}")
    if seg and up:
        with right:
            st.markdown(f"**Micro-segment: {seg.name}**  ({seg.segment_id}, {seg.segment_size:,} guests - "
                        f"{'below' if seg.below_5000_cap else 'ABOVE'} the 5,000 cap)")
            st.caption(seg.rule)
            m = st.columns(4)
            m[0].metric("P(outcome) if blasted", pct(up.p_outcome_blast))
            m[1].metric("P(outcome) if micro-segmented", pct(up.p_outcome_micro), f"x{up.p_outcome_micro / max(up.p_outcome_blast, 1e-9):.1f}")
            m[2].metric("Unsubscribe uplift", f"{100 * up.unsubscribe_uplift:+.2f} pts", delta_color="inverse")
            m[3].metric("Net value of sending", f"${up.net_value_usd:,.2f}")
            st.markdown(f"**Persuasion quadrant:** {up.quadrant.replace('_', ' ')} &nbsp;|&nbsp; **Decision:** "
                        f"`{up.action}` &nbsp;|&nbsp; outcome = {up.outcome_definition}")
            subj, body = EMAIL_COPY[seg.recommended_offer]
            timing = f"Send on day <b>{up.send_timing['optimal_send_day']:.0f}</b> after campaign start (predicted booking window ~day {up.send_timing['predicted_booking_day']:.0f})." if up.send_timing else "Send-time model is trained on Hotel Wailea guests."
            st.markdown(f"""<div style="border:1px solid #c2c2c2;border-radius:8px;padding:14px 18px;margin-top:8px">
<div style="color:#666;font-size:12px">Personalised email preview - offer: {seg.recommended_offer.replace('_', ' ')}</div>
<div style="font-size:18px;font-weight:600;margin:4px 0">{subj}</div>
<div style="font-size:14px">{body}</div>
<div style="color:#666;font-size:12px;margin-top:8px">{timing}</div></div>""", unsafe_allow_html=True)
    st.divider()
    st.subheader("Campaign preview - what a planned send is expected to deliver")
    pcol, tcol = st.columns([1, 2])
    n_aud = pcol.number_input("Planned audience (contacts)", 100, 120000, 2000, step=100, key="w_audience")
    cap = R["config"]["micro_cap"]
    if n_aud >= cap:
        pcol.warning(f"{n_aud:,} contacts is not below the {cap:,} cap: split into {math.ceil(n_aud / (cap - 1))} micro-segment sends.")
    else:
        pcol.success(f"{n_aud:,} contacts is below the {cap:,}-contact cap.")
    if seg:
        lift = pd.DataFrame(R["segmentation"]["tiers"][tier]["segment_lift"])
        row = lift[lift.segment_hat == seg.segment_id]
        if len(row):
            r = row.iloc[0]
            prim = "Repeat guests" if tier == D.WAILEA else "Email conversions"
            lines = [("Opens", "open"), ("Clicks", "ctr"), (prim, "primary"), ("Unsubscribes", "unsub")]
            table([{"metric": lab, "batch-and-blast rate": pct(r[f"{k}_control"]), "micro-segment rate": pct(r[f"{k}_treatment"]),
                    "expected (blast)": round(n_aud * r[f"{k}_control"], 1), "expected (micro)": round(n_aud * r[f"{k}_treatment"], 1)} for lab, k in lines])
            tcol.caption(f"Rates = observed in this segment's simulated guests (n={int(r.n_control + r.n_treatment):,}).")
    st.divider()
    st.subheader("Campaign read-out (same function as POST /analyze-campaign)")
    pname = st.selectbox("Campaign preset", list(CAMPAIGN_PRESETS))
    req = S.AnalyzeCampaignRequest(**CAMPAIGN_PRESETS[pname])
    out = A.analyze_campaign(req)
    (st.success if out.verdict.startswith("PASS") else st.warning)(out.verdict)
    table([{"metric": m.metric, "blast": pct(m.rate_control), "micro": pct(m.rate_treatment), "ratio": None if m.ratio is None else round(m.ratio, 2),
            "95% Fieller CI": None if None in m.ratio_ci_fieller else f"{m.ratio_ci_fieller[0]:.2f} - {m.ratio_ci_fieller[1]:.2f}",
            "p-value": f"{m.p_value:.2g}", "P(micro better), Bayes": round(m.p_treatment_better_bayes, 4), "significant": m.significant} for m in out.metrics])
    st.json({"audience_check": out.audience_check, "srm": out.srm}, expanded=False)

# ---------------------------------------------------------------------------------------------------------------
# 3 segmentation
# ---------------------------------------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Stage 1 - GPU behavioural micro-segmentation with a hard < 5,000 cap")
    seg_res = R["segmentation"]["tiers"]
    rows = []
    for t, v in seg_res.items():
        for m, x in v["methods"].items():
            rows.append({"tier": TOP[t], "method": m + (" (selected)" if m == v["best_method"] else ""), "segments before cap": x["n_segments_raw"],
                         "largest before cap": x["max_size_raw"], "segments after cap": x["n_segments"], "largest after cap": x["max_size"],
                         "silhouette": round(x["silhouette"], 3), "Davies-Bouldin": round(x["davies_bouldin"], 3),
                         "purity vs archetype (audit)": round(x.get("archetype_purity", float("nan")), 3), "all < 5,000": x["all_below_cap"]})
    table(rows)
    img("05_segment_sizes_vs_cap.png")
    img("06_segmentation_methods.png")
    img("07_segment_profiles.png")
    tsel = st.radio("Segment table", D.TIERS, format_func=lambda t: TOP[t], horizontal=True)
    sg = pd.DataFrame(seg_res[tsel]["segments"])[["segment_id", "name", "size", "recommended_offer", "recommended_action", "rule"]]
    lf = pd.DataFrame(seg_res[tsel]["segment_lift"])[["segment_hat", "open_rel_lift", "ctr_rel_lift", "primary_rel_lift"]].rename(columns={"segment_hat": "segment_id"})
    table(sg.merge(lf, on="segment_id", how="left").round(3))
    st.caption(f"Naming accuracy vs the hidden archetypes (audit only): {seg_res[tsel]['naming_accuracy_vs_archetype']['row_accuracy']:.0%}. "
               "K-Means wins ties on silhouette because its decision rule is the nearest-centroid assignment used at serving time.")

# ---------------------------------------------------------------------------------------------------------------
# 4 statistics
# ---------------------------------------------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Stage 2 - frequentist, variance reduction, sequential testing, multiplicity")
    fq = R["frequentist_tests"]["tiers"]
    rows = []
    for t, v in fq.items():
        for k, m in v["metrics"].items():
            rows.append({"tier": TOP[t], "metric": k, "control": pct(m["rate_control"]), "micro": pct(m["rate_treatment"]), "ratio": round(m.get("ratio", float("nan")), 3),
                         "Fieller 95% CI": "-" if "ratio_ci_fieller" not in m else f"{m['ratio_ci_fieller'][0]:.2f} - {m['ratio_ci_fieller'][1]:.2f}",
                         "z-test p": f"{m['p_value']:.2g}", "Fisher p": f"{m['fisher_p']:.2g}"})
    table(rows)
    img("03_ratio_intervals.png")
    st.markdown("**CUPED / CUPAC** - variance reduction versus the unadjusted estimator")
    vr = R["variance_reduction"]["tiers"]
    table([{"tier": TOP[t], "metric": m, "CUPED %": round(x["cuped"]["variance_reduction_pct"], 1), "CUPAC %": round(x["cupac"]["variance_reduction_pct"], 1),
            "both %": round(x["cupac_plus_cuped"]["variance_reduction_pct"], 1), "corr(CUPAC, y)": round(x["corr_cupac_with_y_control"], 3)}
           for t, b in vr.items() for m, x in b.items()])
    img("08_variance_reduction.png")
    img("09_sequential_monitoring.png")
    img("10_multiple_testing.png")
    st.subheader("Stage 3 - Bayesian")
    img("04_beta_binomial_posteriors.png")
    bb = R["bayesian"]["tiers"][D.REVINATE]["metrics"]["primary_rate"]
    st.markdown(f"Revinate conversion ratio posterior: mean **{bb['ratio_mean']:.2f}x**, 95% HDI [{bb['ratio_hdi'][0]:.2f}, {bb['ratio_hdi'][1]:.2f}]; "
                + ", ".join(f"P(>= {k}x) = {v:.3f}" for k, v in bb["p_ratio_ge"].items()))
    img("11_hierarchical_pooling.png")
    hc = R["bayesian_hierarchical"]["tiers"][D.REVINATE]["primary_rate"]["rmse_vs_truth"]["small_cohorts"]
    st.caption(f"Smallest third of Revinate cohorts - RMSE of the conversion log-ratio vs truth: no pooling {hc['no_pooling']:.2f}, complete pooling {hc['complete_pooling']:.2f}, "
               f"hierarchical {hc['hierarchical']:.2f}. Where counts are plentiful (Hotel Wailea) no-pooling is as good or better.")

# ---------------------------------------------------------------------------------------------------------------
# 5 bandits & survival
# ---------------------------------------------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Stage 4 - contextual bandits: offer x send slot x subject style (36 arms)")
    bd = R["bandits"]["tiers"]
    table([{"tier": TOP[t], "policy": n, "cumulative regret": round(p["cumulative_regret"], 1), "holdout value": round(p["holdout_greedy_value"], 4),
            "x vs blast": round(p["holdout_value_vs_blast"], 2), "value capture vs oracle": pct(p["holdout_value_capture"], 0),
            "oracle offer chosen (last 20%)": f"{p['pct_oracle_offer_last20pct']:.0f}%"} for t, b in bd.items() for n, p in b["policies"].items()])
    img("12_bandit_regret.png")
    st.subheader("Stage 5 - time-to-repeat-booking (Hotel Wailea)")
    sv = R["survival"]
    c = st.columns(4)
    c[0].metric("Cox C-index (held-out)", f"{sv['cox_gpu']['c_index_test']:.3f}", f"lifelines {sv['lifelines_check'].get('c_index_test', float('nan')):.3f}")
    c[1].metric("Treatment hazard ratio", f"{sv['cox_gpu']['arm_hazard_ratio_all']:.2f}", f"95% CI {sv['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][0]:.2f}-{sv['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][1]:.2f}")
    c[2].metric("Re-bookings in window, model-timed", pct(sv["timing"]["hit_rate"]["all"]["model_timed"], 1), f"vs fixed day-30 {pct(sv['timing']['hit_rate']['all']['fixed_day_30'], 1)}")
    c[3].metric("Micro-segment guests re-book earlier by", f"{sv['rmst_365']['diff_days_earlier']:.0f} days", "RMST over 365 days")
    img("14_survival_timing.png")
    img("13_cohort_hazard_curves.png")

# ---------------------------------------------------------------------------------------------------------------
# 6 causal
# ---------------------------------------------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Stage 6 - uplift models (S/T/X/R, EconML DML, TARNet, DragonNet)")
    allm = []
    for t in D.TIERS:
        merged = {**R["meta_learners"]["tiers"][t]["learners"], **{k: v for k, v in R["dml_forests"]["tiers"][t].items() if k.startswith("dml_")},
                  **R["deep_uplift"]["tiers"][t]}
        allm += [{"tier": TOP[t], "model": k, "Qini coef": round(v["qini_coef"], 5), "CATE RMSE": round(v["rmse"], 4), "Spearman vs truth": round(v["spearman"], 3),
                  "top-30% value capture": round(v.get("top30_value_capture", float("nan")), 3)} for k, v in merged.items()]
    table(allm)
    img("15_qini_curves.png")
    img("16_cate_model_comparison.png")
    st.subheader("Persuasion quadrants and the contact-fatigue guardrail")
    img("17_persuasion_quadrants.png")
    img("18_fatigue_policy.png")
    fp = R["fatigue_policy"]["tiers"]
    table([{"tier": TOP[t], "policy": n, "contacted": pct(p["contact_share"], 0), "incremental outcomes / 1,000": round(p["incremental_primary_per_1000"], 1),
            "unsubscribes change / 1,000": round(p["unsub_change_per_1000"], 2), "net value / 1,000 $": round(p["net_value_per_1000_usd"]),
            "capture vs oracle": pct(p["value_capture_vs_oracle"], 1)} for t, b in fp.items() for n, p in b["policies"].items()])
    st.warning("Honest reading: at the assumed economics, sending the micro-campaign to everyone is already near-optimal, and the estimated "
               "unsubscribe-uplift model is too noisy (95-340 unsubscribe events per arm) to beat it by suppressing sleeping dogs. The "
               "guardrail's value here is monitoring the 72% unsubscribe reduction, not suppression.")

# ---------------------------------------------------------------------------------------------------------------
# 7 end-to-end flow
# ---------------------------------------------------------------------------------------------------------------
def wrap(txt: str, w: int = 24, lines: int = 3) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(str(txt).replace('"', "'"), w)[:lines])


@st.cache_data(show_spinner=False)
def load_sends() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "crm_sends.parquet")


@st.cache_data(show_spinner="Tracing the six analysis scenarios through all eleven stages ...")
def run_scenarios() -> list[dict]:
    from src.flow import SCENARIOS, trace_scenario
    df = load_sends()
    return [trace_scenario(n, c, df, R) for n, c in SCENARIOS.items()]


with tabs[6]:
    from src import flow as FL
    if not (ROOT / "data" / "crm_sends.parquet").exists():
        st.error("data/crm_sends.parquet not found. Run `python data/synthetic_generator.py` (or `python run_all.py`) first.")
        st.stop()
    DF = load_sends()
    st.header("End-to-end flow")
    st.markdown("Two flows, each with six worked examples (three per tier). **Flow A** follows individual contacts through the micro-segmentation "
                "funnel, stage by stage, beside the population rate for the same cohort and arm. **Flow B** pushes a whole micro-segment cohort "
                "through eleven analysis stages with the metrics each stage's own method produces, ending in a ship / hold decision. "
                "Green = healthy / supports shipping, red = a miss, unsubscribe, misfit offer or wasted send, grey = not applicable.")
    st.subheader("Overall experiment metrics")
    table(FL.global_metrics(R))
    rv, wl = R["arms"][D.REVINATE], R["arms"][D.WAILEA]
    oc = st.columns(5)
    oc[0].metric("Revinate conversion", f"x{rv['multiplier']:.2f}", f"{pct(rv['control']['conversion_rate'])} -> {pct(rv['treatment']['conversion_rate'])}", delta_color="off", delta_arrow="off")
    oc[1].metric("Revinate unsubscribes", f"-{100 * rv['unsub_reduction']:.0f}%", f"{pct(rv['control']['unsub_rate'])} -> {pct(rv['treatment']['unsub_rate'])}", delta_color="off", delta_arrow="off")
    oc[2].metric("Wailea repeat guests", f"{100 * (wl['treatment']['repeat_rate'] / wl['control']['repeat_rate'] - 1):+.1f}%", f"{pct(wl['control']['repeat_rate'])} -> {pct(wl['treatment']['repeat_rate'])}", delta_color="off", delta_arrow="off")
    oc[3].metric("Largest micro-audience", f"{R['cap']['max_micro_audience']:,}", f"cap {R['cap']['micro_cap']:,}; blasts >= {R['cap']['min_blast_audience']:,}", delta_color="off", delta_arrow="off")
    tot = sum(v["total_incremental_net_revenue_usd"] for v in R["incremental_value"].values())
    oc[4].metric("Incremental net revenue", f"${tot / 1e6:.2f}M", "both tiers, after offer cost", delta_color="off", delta_arrow="off")
    st.markdown("**Metrics produced at each analysis stage (whole experiment)**")
    st.table(pd.DataFrame(FL.stage_metrics(R)).set_index("Stage"))

    st.subheader("Flow A - contact journeys (6 real simulated contacts)")
    st.caption("Each box shows the step and this contact's value; the table below gives the detail beside the cohort-arm population rate. "
               f"Hotel Wailea contacts are drawn with a send-day error no larger than the model's mean ({R['survival']['timing']['mae_days_vs_true_window']['model']:.0f} days), and the 'Sure Thing' example is one "
               f"the serving model also classifies that way (quadrant accuracy {R['fatigue_policy']['tiers'][D.WAILEA]['quadrant_confusion']['accuracy']:.0%}); red nodes where the model and the ground truth disagree are real misses.")
    for lbl, row in FL.pick_journeys(DF, R):
        steps = FL.journey_steps(DF, row, R)
        nodes = [(sp["step"] + "\n" + wrap(sp["short"], 22, 2), sp["ok"]) for sp in steps]
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \ncontact #{int(row.guest_id)} - {'micro-segment' if row.campaign_type else 'batch-and-blast'} - "
                        f"{TOP[row.property_cohort]} - {row.cohort_name}")
            st.graphviz_chart(FL.dot_chain(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": sp["step"], "Reached / OK": {True: "yes", False: "no", None: "n/a"}[sp["ok"]],
                                    "This contact": sp["detail"], "Population rate (same cohort-arm)": sp["population"]} for sp in steps]).set_index("Stage"))

    st.subheader("Flow B - analysis pipeline (6 micro-segment cohorts)")
    st.caption("Stage boxes show each stage's headline metric (green = supports shipping, red = does not, grey = not applicable). "
               "Cohort-level numbers come from the same estimators as the benchmark; tier-level reference rows are quoted beside them.")
    traces = run_scenarios()
    for tr in traces:
        nodes = [(s_["stage"] + "\n" + wrap(s_["headline"], 26, 3), s_["ok"]) for s_ in tr["stages"]]
        with st.container(border=True):
            st.markdown(f"**{tr['name']}**  \n{TOP[tr['ctx']['tier']]} - cohort {tr['ctx']['cohort_id']}: {tr['cohort_name']}")
            st.graphviz_chart(FL.dot_chain(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": s_["stage"], "Metric": k, "Value": v} for s_ in tr["stages"] for k, v in s_["metrics"].items()]).set_index("Stage"))
    st.markdown("**Scenario scorecard**")
    st.table(pd.DataFrame([t_["scorecard"] for t_ in traces]).set_index("Scenario"))
    st.caption("Predicted uplift is the serving model's mean over the cohort; truth is the generator's average individual effect (audit only). "
               "The Revinate deal-hunter cohort has no conversions in either arm, so it is held: the platform correctly declines to claim a lift it cannot see. "
               "Cohorts with a zero or tiny control count (REV-C09, REV-C11) show huge or undefined raw ratios - read the absolute lift and the hierarchical estimate instead.")
    with st.expander("Pipeline run timings"):
        tm = R["timings_s"]
        table(pd.DataFrame({"stage": list(tm), "seconds": list(tm.values())}))

