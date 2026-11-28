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

tab1, tab2, tab3, tab4 = st.tabs(["📈 Executive Overview", "🔬 Frequentist · CUPED · Bayesian", "🧠 Causal ML & Policy", "⚡ Live Inference"])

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
