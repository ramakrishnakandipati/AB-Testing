"""Multi-tab Streamlit dashboard: Partner Hub Mobile Sticky CTA experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"

st.set_page_config(page_title="Partner Hub Sticky CTA Experiment", layout="wide", page_icon="📱")


@st.cache_data
def load():
    s = json.loads((OUT / "results_summary.json").read_text())
    p = json.loads((OUT / "plot_data.json").read_text())
    df = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    return s, p, df


if not (OUT / "results_summary.json").exists():
    st.error("Run `python run_all.py` first to generate results.")
    st.stop()
S, P, DF = load()
ARMS = {0: "No sticky bar (static CTA)", 1: "Immediate persistent sticky bar", 2: "Smart scroll-triggered sticky bar"}
PRESETS = {
    "Compact iPhone SE - Vacation Rental Host": dict(partner_segment="Individual Vacation Rental Host", mobile_os="iOS",
        viewport_height_px=667, page_length_px=9200, traffic_source="Organic SEO", intent_score=0.45,
        pre_exp_engagement_score=48.0, historical_partner_leads=1),
    "Standard Android - First-Time Host (paid)": dict(partner_segment="First-Time Host", mobile_os="Android",
        viewport_height_px=844, page_length_px=9800, traffic_source="Paid Search Partner Ads", intent_score=0.72,
        pre_exp_engagement_score=54.0, historical_partner_leads=2),
    "Pro Max iOS - Boutique Hotelier (retargeting)": dict(partner_segment="Boutique Hotelier", mobile_os="iOS",
        viewport_height_px=932, page_length_px=10100, traffic_source="Retargeting", intent_score=0.84,
        pre_exp_engagement_score=63.0, historical_partner_leads=4),
}

st.title("📱 Partner Hub - Mobile Sticky CTA Bar Experiment")
st.caption(f"AB Tasty 50/50 randomised test · {S['n_sessions']:,} mobile sessions · "
           f"GPU: {S['hardware'].get('gpu_name', 'CPU fallback')}")

tabs = st.tabs(["Executive Overview", "End-to-End Flow", "Frequentist & Sequential", "Bayesian & Survival",
                "Causal ML & HTE", "Bandit Policy", "Live Scenario Simulator"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    h = S["headline"]
    c = st.columns(3)
    for col, (k, lbl) in zip(c, [("cta_clicked", "CTA click"), ("registration_started", "Registration start"),
                                  ("lower_funnel_completed", "Onboarding completed")]):
        col.metric(lbl, f"{h[k]['treatment']:.2%}", f"{h[k]['rel_lift']:+.1%} vs control {h[k]['control']:.2%}")
    srm = S["srm"]
    if srm["srm_alert"]:
        st.error("SRM ALERT")
    else:
        st.success(f"SRM check passed (chi2 p = {srm['p_value']:.3f})")
    ft = pd.DataFrame(S["funnel"])
    ft["arm"] = ft.variant.map({0: "Control", 1: "Treatment"})
    st.plotly_chart(px.bar(ft[ft.stage.isin(["scroll_25", "scroll_50", "scroll_75", "scroll_100", "cta_clicked",
                                              "registration_started", "property_details_step", "lower_funnel_completed"])],
                           x="stage", y="rate_of_sessions", color="arm",
                           barmode="group", log_y=True, title="Funnel (share of sessions, log scale)"),
                    use_container_width=True)
    g = pd.DataFrame(S["guardrails"]).T
    st.subheader("Guardrails")
    st.dataframe(g.style.format({"control": "{:.4f}", "treatment": "{:.4f}", "delta": "{:+.4f}"}), use_container_width=True)
    st.image(str(OUT / "plots" / "scroll_dropoff.png"))

# ---------------------------------------------------------------- flow
with tabs[1]:
    from src.flow import PIPELINE, SCENARIOS, global_metrics, journey_steps, pick_journeys, trace_scenario
    from src.bandits.contextual_bandits import choose_arm, load_policy
    from src.causal_ml.meta_learners import load_model, predict_cate

    st.header("End-to-end flow")
    st.markdown("Two flows, each with worked examples: **A** follows individual partner sessions through the funnel; "
                "**B** pushes a visitor scenario through all seven analysis stages with the metrics each stage produces.")
    st.subheader("Overall experiment metrics")
    st.dataframe(pd.DataFrame(global_metrics(S)), use_container_width=True, hide_index=True)
    oc = st.columns(4)
    oc[0].metric("Registration start lift", f"{S['headline']['registration_started']['rel_lift']:+.1%}")
    oc[1].metric("P(sticky > control)", f"{S['bayesian']['registration_started']['prob_treatment_beats_control']:.3f}")
    oc[2].metric("Late-scroll hazard ratio", f"{S['survival']['treatment_vs_control_late_hazard_ratio']:.1f}x")
    oc[3].metric("Bandit regret vs uniform", f"{S['bandits']['policies']['thompson']['total_regret']:.0f} vs "
                 f"{S['bandits']['policies']['uniform']['total_regret']:.0f}")

    # ---- Flow A
    st.subheader("Flow A - visitor journey (4 real sessions)")
    for lbl, row in pick_journeys(DF):
        steps = journey_steps(DF, row)
        dot = ["digraph G { rankdir=LR; node [shape=box, style=\"rounded,filled\", fontname=Helvetica, fontsize=10];"]
        for i, sp in enumerate(steps):
            col = "#c7f0d2" if sp["ok"] else "#f8c9c9"
            dot.append(f'n{i} [label="{sp["step"]}\n{sp["population"].split(" / ")[0]}", fillcolor="{col}"];')
            if i:
                dot.append(f"n{i - 1} -> n{i};")
        dot.append("}")
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \nsession #{int(row.session_id)} · arm: {'treatment' if row.variant else 'control'}")
            st.graphviz_chart("\n".join(dot), use_container_width=True)
            st.dataframe(pd.DataFrame([{"Stage": sp["step"], "Reached": "yes" if sp["ok"] else "no", "This session": sp["detail"],
                                        "Arm population rate": sp["population"]} for sp in steps]),
                         use_container_width=True, hide_index=True)

    # ---- Flow B
    st.subheader("Flow B - analysis pipeline (3 scenarios x 7 stages)")
    _m, _pol = load_model(), load_policy()
    traces = [trace_scenario(n, c, DF, S, lambda x: predict_cate(_m, [x])[0], lambda x: choose_arm(_pol, x))
              for n, c in SCENARIOS.items()]
    for tr in traces:
        with st.container(border=True):
            st.markdown(f"**{tr['name']}**")
            dot = ["digraph G { rankdir=LR; node [shape=box, style=\"rounded,filled\", fillcolor=\"#dbe8ff\", fontname=Helvetica, fontsize=10];"]
            for i, s_ in enumerate(tr["stages"]):
                dot.append(f'n{i} [label="{s_["stage"]}\n{s_["headline"]}"];')
                if i:
                    dot.append(f"n{i - 1} -> n{i};")
            dot.append("}")
            st.graphviz_chart("\n".join(dot), use_container_width=True)
            cols = st.columns(len(tr["stages"]))
            for col, s_ in zip(cols, tr["stages"]):
                col.markdown(f"**{s_['stage']}**")
                for k, v in s_["metrics"].items():
                    col.caption(f"{k}: **{v}**")
    st.subheader("Overall scorecard across examples")
    st.dataframe(pd.DataFrame([t["scorecard"] for t in traces]), use_container_width=True, hide_index=True)
    st.caption("Segment-level tests are noisy (1.9k-5k sessions each); the pooled Bayesian and CATE stages stabilise them, "
               "but per-segment CATE predictions can still be inflated versus ground truth - decisions should use the pooled/bandit stages, "
               "not a single segment z-test.")

# ---------------------------------------------------------------- frequentist
with tabs[2]:
    f = S["frequentist_tests"]
    st.subheader("Step-to-step ratio tests (delta method)")
    st.dataframe(pd.DataFrame(f["delta_method"]).T, use_container_width=True)
    st.subheader("Variance reduction: CUPED vs CUPAC (GPU)")
    vr = pd.DataFrame([{"metric": m, "method": k, "CI width reduction %": v[k].get("ci_width_reduction_pct", 0.0),
                        "ATE": v[k]["ate"], "p": v[k]["p_value"]} for m, v in S["variance_reduction"].items()
                       for k in ("naive", "cuped", "cuped_multi", "cupac")])
    st.dataframe(vr, use_container_width=True)
    st.subheader("Sequential monitoring (daily looks)")
    metric = st.selectbox("KPI", ["registration_started", "cta_clicked", "lower_funnel_completed"])
    sq = S["sequential"][metric]
    d = pd.DataFrame(sq["looks"])
    st.write(f"mSPRT stops on day **{sq['msprt_stop_day']}**, O'Brien-Fleming on day **{sq['obf_stop_day']}**")
    fig = go.Figure([go.Scatter(x=d.day, y=d.z.abs(), name="|z|"),
                     go.Scatter(x=d.day, y=d.obf_boundary, name="OBF boundary", line=dict(dash="dash"))])
    st.plotly_chart(fig, use_container_width=True)
    a = S["sequential"]["aa_type1"]
    st.info(f"A/A false-positive rate when peeking daily - naive: {a['naive_peeking']:.1%}, mSPRT: {a['msprt']:.1%}, OBF: {a['obf']:.1%}")
    st.subheader("Multiple testing (BH / Holm) across stages × slices")
    mt = pd.DataFrame(S["multiple_testing"]["table"])
    st.dataframe(mt, use_container_width=True, height=320)

# ---------------------------------------------------------------- bayes / survival
with tabs[3]:
    b = S["bayesian"]
    cols = st.columns(2)
    for col, k in zip(cols, ["registration_started", "lower_funnel_completed"]):
        r = b[k]
        col.metric(f"P(sticky > control) - {k}", f"{r['prob_treatment_beats_control']:.4f}")
        col.write(f"Expected loss (ship) {r['expected_loss_choose_treatment']:.5f} · rel. lift HDI95 "
                  f"[{r['hdi95_rel_lift'][0]:+.1%}, {r['hdi95_rel_lift'][1]:+.1%}]")
    st.image(str(OUT / "plots" / "bayesian_posteriors.png"))
    hb = pd.DataFrame(S["hierarchical_bayes"]["registration_started"]["buckets"])
    st.subheader("Hierarchical Bayes - per bucket lift in registration start")
    fig = px.scatter(hb, x="lift_mean", y="bucket", error_x="lift_sd", color="prob_lift_positive")
    fig.add_vline(x=0, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True, height=700)
    sv = S["survival"]
    st.subheader("Scroll-depth survival / hazard")
    st.write(f"Control hazard past 50% scroll: **{sv['control_hazard_50_85']:.4f}** vs before 50%: {sv['control_hazard_0_50']:.4f} "
             f"· Sticky bar keeps **{sv['treatment_vs_control_late_hazard_ratio']:.1f}x** control hazard at 50-85% · "
             f"Cox HR = {sv['cox']['treatment_hr']:.2f}")
    st.image(str(OUT / "plots" / "survival_hazard.png"))

# ---------------------------------------------------------------- causal ML
with tabs[4]:
    m = {}
    for grp in ("meta_learners", "dml_forests", "deep_uplift"):
        for name, v in S[grp]["registration_started"]["metrics"].items():
            m[name] = v
    mt = pd.DataFrame(m).T[["rmse_vs_true_cate", "rank_corr_vs_true_cate", "compact_sign_accuracy", "qini_coefficient"]]
    st.dataframe(mt.style.format("{:.3f}").background_gradient(cmap="Blues"), use_container_width=True)
    st.image(str(OUT / "plots" / "cate_heatmap_viewport_segment.png"))
    ca, cb = st.columns(2)
    ca.image(str(OUT / "plots" / "qini.png"))
    cb.image(str(OUT / "plots" / "guardrail_misclick.png"))
    st.caption("Compact (667px) viewports have a negative true effect under the immediate bar; the best learners "
               "(X/R) recover that sign, which drives the suppression rule.")

# ---------------------------------------------------------------- bandit
with tabs[5]:
    pol = S["bandits"]["policies"]
    t = pd.DataFrame([{"policy": k, "total regret": v["total_regret"], "mean reward": v["mean_reward"],
                       "arm share (compact)": np.round(v["arm_share_compact"], 2).tolist()}
                      for k, v in pol.items() if "total_regret" in v])
    st.dataframe(t, use_container_width=True)
    st.image(str(OUT / "plots" / "bandit_regret.png"))
    st.caption("Arms: 0 = static CTA · 1 = immediate sticky bar · 2 = smart scroll-triggered bar (best on compact phones).")

# ---------------------------------------------------------------- live
with tabs[6]:
    st.subheader("Live scenario simulator")
    choice = st.radio("Preset", list(PRESETS), horizontal=True)
    base = PRESETS[choice]
    c1, c2, c3 = st.columns(3)
    seg = c1.selectbox("Partner segment", sorted(DF.partner_segment.unique()), index=sorted(DF.partner_segment.unique()).index(base["partner_segment"]))
    osv = c1.selectbox("Mobile OS", ["iOS", "Android"], index=["iOS", "Android"].index(base["mobile_os"]))
    vp = c2.selectbox("Viewport height (px)", [667, 844, 932], index=[667, 844, 932].index(base["viewport_height_px"]))
    src = c2.selectbox("Traffic source", sorted(DF.traffic_source.unique()), index=sorted(DF.traffic_source.unique()).index(base["traffic_source"]))
    intent = c3.slider("Intent score", 0.0, 1.0, base["intent_score"])
    plen = c3.slider("Page length (px)", 7500, 10500, base["page_length_px"])
    ctx = dict(base, partner_segment=seg, mobile_os=osv, viewport_height_px=vp, traffic_source=src,
               intent_score=intent, page_length_px=plen)
    try:
        from src.bandits.contextual_bandits import choose_arm, load_policy
        from src.causal_ml.meta_learners import load_model, predict_cate
        cate = predict_cate(load_model(), [ctx])[0]
        bandit = choose_arm(load_policy(), ctx)
        arm = int(bandit["arm"])
    except Exception as exc:
        st.error(f"Model artifacts unavailable: {exc}")
        st.stop()
    left, right = st.columns([1, 2])
    bar = {0: "", 1: "<div class='bar'>List your property</div>", 2: "<div class='bar'>List your property</div>"}[arm]
    tall = 330 if vp == 667 else 380 if vp == 844 else 420
    left.markdown(f"""
<style>.phone{{width:210px;height:{tall}px;border:10px solid #111;border-radius:28px;position:relative;background:#f4f6fb;overflow:hidden;margin:auto}}
.phone .content{{padding:10px;font-size:11px;color:#444}} .phone .blk{{height:34px;background:#dfe5f1;border-radius:6px;margin:8px 0}}
.bar{{position:absolute;bottom:0;left:0;right:0;background:#003580;color:#fff;text-align:center;padding:12px;font-weight:600;font-size:13px}}</style>
<div class='phone'><div class='content'><b>Booking.com Partner Hub</b><div class='blk'></div><div class='blk'></div>
<div class='blk'></div><div class='blk'></div><div class='blk'></div><div class='blk'></div></div>{bar}</div>
<p style='text-align:center;font-size:12px'>{vp}px viewport · policy: <b>{ARMS[arm]}</b></p>""", unsafe_allow_html=True)
    right.metric("Predicted CATE on registration start", f"{cate * 100:+.2f} pp",
                 "show sticky bar" if cate > 0 else "suppress / delay on this viewport", delta_color="off")
    sc = bandit["scores"]
    sc = sc if isinstance(sc, dict) else dict(enumerate(sc))
    right.plotly_chart(px.bar(x=[ARMS[int(k)] for k in sc], y=[float(v) for v in sc.values()],
                              labels={"x": "arm", "y": "score"}, title="Bandit arm scores"), use_container_width=True)
    if vp <= 680:
        right.warning("Compact viewport: the immediate bar raises mis-taps (~5% vs 1.4%) and the CATE is ≈ 0 or negative - "
                      "the bandit avoids the immediate bar (static or smart scroll-triggered is preferred).")
