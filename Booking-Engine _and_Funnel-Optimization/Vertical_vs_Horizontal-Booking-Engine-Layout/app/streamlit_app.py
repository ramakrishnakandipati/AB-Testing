"""Streamlit dashboard.  Run:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.data.generator import DEVICES, SEGMENTS, SOURCES
from src.flow import STAGES, global_metrics, scorecard, trace_example
from src.inference import DEFAULTS, SCENARIOS, Predictor
from src.utils.gpu_utils import gpu_info
from src.visualization import plots as P

st.set_page_config(page_title="Booking Engine Layout A/B", page_icon="🏨", layout="wide")
MET = ROOT / "output" / "metrics"


@st.cache_data
def load_summary():
    p = MET / "evaluation_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_csv(name):
    p = MET / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_sessions():
    p = ROOT / "output" / "data" / "sessions.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_resource
def load_predictor():
    return Predictor()


S = load_summary()
st.title("🏨 Arenaturist Booking Engine — Horizontal Bar vs Vertical Step-by-Step")
if S is None:
    st.error("No results found. Run `python scripts/run_pipeline.py` first.")
    st.stop()
if S.get("fast"):
    st.warning("Results come from a `--fast` smoke run (small budgets). Re-run the full pipeline for final numbers.")

f, b = S["frequentist"], S["bayesian"]
g = gpu_info()
st.caption(f"{S['n_sessions']:,} sessions · seed {S['seed']} · device: {g.get('device_name', 'CPU')}")

tab1, tabF, tab2, tab3, tab4 = st.tabs(["📈 Executive Overview", "🧭 End-to-End Flow", "🔬 Frequentist · CUPED · Bayesian", "🧠 Causal ML & Policy", "⚡ Live Inference"])

# ------------------------------------------------------------------------------ tab 1
with tab1:
    c0, c1 = S["control_cvr"], S["treatment_cvr"]
    k = st.columns(5)
    k[0].metric("Control CVR (Horizontal)", f"{c0:.3%}")
    k[1].metric("Treatment CVR (Vertical)", f"{c1:.3%}")
    k[2].metric("Relative lift", f"{c1 / c0 - 1:+.1%}")
    k[3].metric("Incremental bookings", f"{S['incremental_bookings']:.0f}")
    k[4].metric("Incremental revenue", f"${S['incremental_revenue']:,.0f}")
    z = f["z_test"]
    st.info(f"Two-proportion z-test: Δ = {z['ate'] * 100:.3f} pp, 95% CI [{z['ci_low'] * 100:.3f}, {z['ci_high'] * 100:.3f}] pp, p = {z['p_value']:.4f}. "
            f"Bayesian P(Vertical > Horizontal) = {b['beta_binomial']['prob_treatment_better']:.1%}.")
    st.plotly_chart(P.fig_funnel(S["funnel"]), use_container_width=True)
    st.caption("Conversion is a rare event (~0.2–0.3%); step-level rates move more clearly than final bookings.")

# ------------------------------------------------------------------------------ flow tab
with tabF:
    st.subheader("End-to-end flow: from raw sessions to a layout decision")
    DF, CELLS, PR = load_sessions(), load_csv("bayes_segment_posteriors.csv"), load_predictor()
    COMP = load_csv("model_comparison.csv")
    if DF is None or not PR.ready:
        st.error("Sessions parquet / models missing — run `python scripts/run_pipeline.py`.")
    else:
        G = global_metrics(S, COMP, DF)
        st.plotly_chart(P.fig_flow(STAGES, G), use_container_width=True)
        st.caption("Headline experiment-wide metric at each stage. Below, two worked examples are pushed through the same six stages.")
        names = list(SCENARIOS)
        cA, cB = st.columns(2)
        ea = cA.selectbox("Example A", names, 0, key="flow_a")
        eb = cB.selectbox("Example B", names, 3, key="flow_b")
        TA, TB = (trace_example(n, SCENARIOS[n], DF, CELLS, PR) for n in (ea, eb))
        for col, t in ((cA, TA), (cB, TB)):
            sc = t["scenario"]
            col.info(f"**{t['name']}** — {sc['device_type']} · {sc['traveler_segment']} · {sc['traffic_source']} · "
                     f"{'international' if sc['is_international'] else 'domestic'} · "
                     f"{'returning' if sc['is_returning_guest'] else 'new'} · season {sc['seasonality_index']}")

        def stage_header(i):
            st.markdown(f"#### {STAGES[i - 1][0]} — {STAGES[i - 1][1]}")
            st.caption("Experiment-wide: " + " · ".join(f"{k}: **{v}**" for k, v in G[i].items()))

        # 1 data
        stage_header(1)
        for col, t in zip(st.columns(2), (TA, TB)):
            s1 = t["stages"][1]
            a, b_, c_ = col.columns(3)
            a.metric("Matching sessions", f"{s1['n']:,}", f"{s1['share']:.1%} of traffic", delta_color="off")
            b_.metric("CVR Horizontal", f"{s1['cvr_ctrl']:.3%}", f"{s1['conv_ctrl']} bookings", delta_color="off")
            c_.metric("CVR Vertical", f"{s1['cvr_treat']:.3%}", f"{s1['conv_treat']} bookings", delta_color="off")
            col.caption(f"Date-selected rate {s1['date_ctrl']:.1%} → {s1['date_treat']:.1%} · checkout-started {s1['checkout_ctrl']:.2%} → {s1['checkout_treat']:.2%}")
        # 2 frequentist
        stage_header(2)
        for col, t in zip(st.columns(2), (TA, TB)):
            s2 = t["stages"][2]
            a, b_, c_ = col.columns(3)
            a.metric("Δ CVR (z-test)", f"{s2['ate'] * 100:+.3f} pp", f"p = {s2['p']:.3f}", delta_color="off")
            b_.metric("95% CI (pp)", f"[{s2['ci_low'] * 100:.2f}, {s2['ci_high'] * 100:.2f}]")
            c_.metric("CUPED var. red.", f"{s2['cuped_vr']:.1%}")
            col.caption(f"Date-selection step: Δ {s2['date_ate'] * 100:+.2f} pp (p = {s2['date_p']:.3f}) — the earlier funnel step is far better powered than bookings.")
        # 3 bayes
        stage_header(3)
        for col, t in zip(st.columns(2), (TA, TB)):
            s3 = t["stages"][3]
            a, b_, c_ = col.columns(3)
            a.metric("P(Vertical > Horizontal)", f"{s3['p_better']:.1%}")
            b_.metric("Pooled Δ CVR", f"{s3['pooled_diff'] * 100:+.3f} pp", f"raw {s3['raw_diff'] * 100:+.3f}", delta_color="off")
            c_.metric("Median rel. lift", f"{s3['rel_lift']:+.0%}")
            col.caption(f"95% credible interval [{s3['lo'] * 100:.2f}, {s3['hi'] * 100:.2f}] pp — hierarchical pooling shrinks noisy raw segment estimates toward the global effect.")
        # 4 causal
        stage_header(4)
        for col, t, k in zip(st.columns(2), (TA, TB), ("a", "b")):
            s4 = t["stages"][4]
            a, b_, c_ = col.columns(3)
            a.metric("Consensus uplift", f"{s4['consensus'] * 100:+.3f} pp")
            b_.metric("True segment uplift", f"{s4['true_cell'] * 100:+.3f} pp")
            c_.metric("|error|", f"{s4['abs_err'] * 100:.3f} pp", f"{s4['agree']:.0%} models > 0", delta_color="off")
            col.plotly_chart(P.fig_family_cate(s4["by_family"], s4["true_cell"], s4["consensus"]), use_container_width=True, key=f"fam_{k}")
        # 5 decision
        stage_header(5)
        for col, t in zip(st.columns(2), (TA, TB)):
            s5 = t["stages"][5]
            a, b_ = col.columns(2)
            a.metric("Recommended layout", s5["layout"].replace("_", " ").title())
            b_.metric("P(book) H → V", f"{s5['p_h']:.3%} → {s5['p_v']:.3%}")
            col.caption(f"{s5['verdict']} · expected booking value ${s5['value']:,.0f} · {s5['latency']:.0f} ms")
        # 6 policy
        stage_header(6)
        for col, t in zip(st.columns(2), (TA, TB)):
            s6 = t["stages"][6]
            a, b_, c_ = col.columns(3)
            a.metric("Δ revenue / 1k (est.)", f"${s6['rev_1k_est']:,.0f}")
            b_.metric("Δ revenue / 1k (truth)", f"${s6['rev_1k_true']:,.0f}")
            c_.metric("Δ bookings / 1k (est | truth)", f"{s6['bookings_1k_est']:.2f} | {s6['bookings_1k_true']:.2f}")
        st.markdown("#### Overall scorecard")
        st.table(scorecard([TA, TB] if ea != eb else [TA], G).set_index("Stage"))
        st.caption("Honest read: segment-level estimates (stages 2–3) are directionally right but noisy; the per-session CATE (stage 4) cannot beat a "
                   "constant-effect baseline at a ~0.3% base rate (compare PEHE in stage 4 with the constant-ATE PEHE) — treat stage-5 recommendations as a prior, not a promise.")

# ------------------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("CUPED variance reduction")
    cu = f["cuped_conversion"]
    a, c = st.columns([2, 1])
    a.plotly_chart(P.fig_cuped(f), use_container_width=True)
    c.metric("Variance reduction (conversion)", f"{cu['variance_reduction']:.1%}")
    c.metric("CI width: raw → CUPED", f"{cu['ci_width_raw'] * 100:.3f} → {cu['ci_width_adj'] * 100:.3f} pp")
    c.metric("Revenue variance reduction", f"{f['cuped_revenue']['variance_reduction']:.1%}")
    st.subheader("Bayesian Beta-Binomial")
    curves = load_csv("beta_posteriors.csv")
    bb = b["beta_binomial"]
    a, c = st.columns([2, 1])
    a.plotly_chart(P.fig_posteriors(curves, bb), use_container_width=True)
    c.metric("P(Vertical > Horizontal)", f"{bb['prob_treatment_better']:.2%}")
    c.metric("Median relative lift", f"{bb['rel_lift_median']:+.1%}")
    c.metric("95% credible interval", f"[{bb['rel_lift_ci'][0]:+.0%}, {bb['rel_lift_ci'][1]:+.0%}]")
    c.metric("Expected loss if shipping Vertical", f"{bb['expected_loss_choose_treatment'] * 100:.4f} pp")
    st.subheader("Sequential monitoring (mSPRT)")
    traj = load_csv("msprt_trajectory.csv")
    st.plotly_chart(P.fig_msprt(traj), use_container_width=True)
    m = f["msprt"]
    st.write(f"mSPRT first significant at n = **{m['msprt_first_significant_n']}** sessions; naive peeking would have declared at n = {m['naive_peeking_first_significant_n']} "
             f"(false-positive-prone). Final always-valid p = {m['final_p_always_valid']:.4f}.")
    cells = load_csv("bayes_segment_posteriors.csv")
    st.subheader("Hierarchical Bayes (GPU SVI): Device × Traveler")
    st.plotly_chart(P.fig_bayes_segments(cells), use_container_width=True)
    st.dataframe(cells.round(5), use_container_width=True)

# ------------------------------------------------------------------------------ tab 3
with tab3:
    comp = load_csv("model_comparison.csv")
    st.subheader("Unified model benchmark")
    st.dataframe(comp.round(5), use_container_width=True, hide_index=True)
    a, c = st.columns(2)
    a.plotly_chart(P.fig_model_bars(comp, "pehe"), use_container_width=True)
    c.plotly_chart(P.fig_model_bars(comp, "qini"), use_container_width=True)
    qdf = load_csv("qini_curves.csv")
    sel = st.multiselect("Qini curves", sorted(qdf["model"].unique()), default=[S["best_model_by_qini"], "Consensus (mean)", "DragonNet", "CausalForestDML"])
    if sel:
        st.plotly_chart(P.fig_qini(qdf, sel), use_container_width=True)
    pol = S["policy_consensus"]
    st.subheader("Offline policy evaluation (consensus CATE routing)")
    st.plotly_chart(P.fig_policy(pol), use_container_width=True)
    st.caption(f"Personalised routing sends {pol['personalized']['share_vertical']:.0%} of sessions to Vertical.")
    st.json({k: v for k, v in pol["personalized"].items() if k.startswith("ope_")}, expanded=False)

# ------------------------------------------------------------------------------ tab 4
with tab4:
    pr = load_predictor()
    st.subheader("Pick a scenario or edit the session")
    cols = st.columns(len(SCENARIOS))
    if "sess" not in st.session_state:
        st.session_state.sess = dict(DEFAULTS)
    for col, (name, sc) in zip(cols, SCENARIOS.items()):
        if col.button(name, use_container_width=True):
            st.session_state.sess = dict(sc)
    s = st.session_state.sess
    c = st.columns(4)
    s["device_type"] = c[0].selectbox("Device", DEVICES, DEVICES.index(s["device_type"]))
    s["traffic_source"] = c[1].selectbox("Traffic source", SOURCES, SOURCES.index(s["traffic_source"]))
    s["traveler_segment"] = c[2].selectbox("Traveler", SEGMENTS, SEGMENTS.index(s["traveler_segment"]))
    s["seasonality_index"] = c[3].slider("Seasonality", 0.4, 1.8, float(s["seasonality_index"]), 0.05)
    c = st.columns(4)
    s["lead_time_days"] = c[0].number_input("Lead time (days)", 0, 365, int(s["lead_time_days"]))
    s["length_of_stay"] = c[1].number_input("Length of stay", 1, 21, int(s["length_of_stay"]))
    s["pre_session_pageviews"] = c[2].number_input("Pre-session pageviews", 0, 100, int(s["pre_session_pageviews"]))
    s["page_load_ms"] = c[3].number_input("Page load (ms)", 200, 15000, int(s["page_load_ms"]), 100)
    c = st.columns(3)
    s["is_returning_guest"] = int(c[0].checkbox("Returning guest", bool(s["is_returning_guest"])))
    s["is_international"] = int(c[1].checkbox("International", bool(s["is_international"])))
    s["browser_viewport_width"] = c[2].number_input("Viewport width (px)", 300, 2560, int(s["browser_viewport_width"]))
    if not pr.ready:
        st.error("Models not found — run the pipeline.")
    else:
        rec = pr.recommend([s])[0]
        up = pr.predict_uplift([s])[0]
        r = st.columns(4)
        r[0].metric("Recommended layout", rec["recommended_layout"].replace("_", " ").title())
        r[1].metric("P(book) Horizontal → Vertical", f"{rec['p_conversion_horizontal']:.3%} → {rec['p_conversion_vertical']:.3%}")
        r[2].metric("Consensus uplift", f"{rec['consensus_cate'] * 100:+.3f} pp")
        r[3].metric("Δ revenue / 1k sessions", f"${rec['incremental_revenue_per_1k_sessions_usd']:,.0f}")
        st.caption(f"{up['model_agreement_positive']:.0%} of models predict a positive effect · inference {rec['latency_ms']:.0f} ms")
        d = pd.Series(up["cate_by_model"]).mul(100).sort_values()
        st.bar_chart(d, horizontal=True)
        st.caption("Per-model CATE in percentage points. Individual-level CATE on a ~0.3% outcome is noisy; trust the consensus and segment-level patterns.")
