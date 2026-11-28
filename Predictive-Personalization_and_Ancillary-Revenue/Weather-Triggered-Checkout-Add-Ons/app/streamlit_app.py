"""Multi-tab Streamlit dashboard with a live weather-triggered Checkout Add-On simulator.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="Weather-Triggered Checkout Add-Ons", layout="wide", page_icon="🌦️")

PRESETS = {
    "Rainy beach weekend (family)": dict(property_type="Beach Resort", guest_segment="Family with Kids", forecast_condition="Rain_Thunderstorms",
                                         length_of_stay_nights=4, base_room_cart_usd=310.0, lead_time_days=3, historical_ancillary_spend_usd=85.0,
                                         pre_checkout_browse_score=0.7, precipitation_prob=0.9, temp_high_f=66.0, uv_index=2),
    "Sunny beach getaway (couple)": dict(property_type="Beach Resort", guest_segment="Leisure Couple", forecast_condition="Sunny_Clear",
                                         length_of_stay_nights=3, base_room_cart_usd=420.0, lead_time_days=4, historical_ancillary_spend_usd=120.0,
                                         pre_checkout_browse_score=0.8, precipitation_prob=0.05, temp_high_f=84.0, uv_index=9),
    "Snowed-in mountain lodge": dict(property_type="Mountain Lodge", guest_segment="Wellness Seeker", forecast_condition="Snow_Cold",
                                     length_of_stay_nights=3, base_room_cart_usd=380.0, lead_time_days=6, historical_ancillary_spend_usd=60.0,
                                     pre_checkout_browse_score=0.6, precipitation_prob=0.6, temp_high_f=24.0, uv_index=2),
    "Heatwave theme-park family": dict(property_type="Family Theme-Park Resort", guest_segment="Family with Kids", forecast_condition="Extreme_Heat",
                                       length_of_stay_nights=5, base_room_cart_usd=520.0, lead_time_days=10, historical_ancillary_spend_usd=40.0,
                                       pre_checkout_browse_score=0.5, precipitation_prob=0.02, temp_high_f=101.0, uv_index=11),
    "Overcast city business trip": dict(property_type="Urban Luxury Hotel", guest_segment="Solo Business Traveler", forecast_condition="Overcast_Mild",
                                        length_of_stay_nights=2, base_room_cart_usd=290.0, lead_time_days=2, historical_ancillary_spend_usd=25.0,
                                        pre_checkout_browse_score=0.3, precipitation_prob=0.25, temp_high_f=61.0, uv_index=4),
}


@st.cache_data
def load_results() -> dict:
    p = ROOT / "outputs" / "results_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def load_plot_data() -> dict:
    p = ROOT / "outputs" / "plot_data.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource
def load_models():
    from src.causal_ml.meta_learners import load_model
    from src.ranking import checkout_ranker as rk
    return rk.load(), load_model()


def plot(name: str, caption: str | None = None) -> None:
    f = PLOTS / f"{name}.png"
    if f.exists():
        st.image(str(f), caption=caption, use_container_width=True)


R = load_results()
if not R:
    st.error("No results found. Run `python run_all.py` first.")
    st.stop()
A = R["arms"]

st.title("🌦️ Weather-Triggered Checkout Add-Ons")
st.caption("Optimizely Hospitality benchmark · dynamic weather-contextual upsells vs a static default menu · "
           f"{R['n_sessions']:,} randomized checkout sessions · GPU: {R['hardware'].get('gpu_name', 'CPU fallback')}")

tabs = st.tabs(["Overview", "Frequentist & CUPED", "Bayesian", "Sequential", "Bandits & Ranker", "Causal CATE",
                "Live Checkout Simulator", "End-to-End Flow"])

# ------------------------------------------------------------------ Overview
with tabs[0]:
    srm = R["srm"]
    (st.error if srm["srm_alert"] else st.success)(
        f"SRM check: control {srm['n_control']:,} vs treatment {srm['n_treatment']:,} - chi2={srm['chi2']:.2f}, p={srm['p_value']:.3f} "
        + ("(ALERT)" if srm["srm_alert"] else "(no mismatch, p ≥ 0.001)"))
    c = st.columns(5)
    L = A["lift"]
    c[0].metric("AOV (primary KPI)", f"${A['treatment']['aov']:.2f}", f"{100 * L['aov']['rel']:+.1f}% vs ${A['control']['aov']:.2f}")
    c[1].metric("Ancillary attach rate", f"{100 * A['treatment']['attach_rate']:.1f}%", f"{100 * L['attach_rate']['rel']:+.1f}% rel.")
    c[2].metric("Ancillary rev / order", f"${A['treatment']['ancillary_revenue_per_order']:.2f}", f"${L['ancillary_revenue_per_order']['abs']:+.2f}")
    c[3].metric("Checkout completion", f"{100 * A['treatment']['checkout_completion_rate']:.1f}%", f"{100 * L['checkout_completion_rate']['abs']:+.2f} pp")
    c[4].metric("On-site refunds (of attached)", f"{100 * A['treatment']['refund_rate_of_attached']:.1f}%",
                f"{100 * L['refund_rate_of_attached']['abs']:+.1f} pp", delta_color="inverse")
    g = R["guardrails"]
    st.write("**Guardrails:** " + " · ".join(f"{k.replace('_', ' ')}: {'🔴 breached' if v['breached'] else '🟢 ok'}" for k, v in g.items()))
    a, b = st.columns(2)
    with a:
        plot("aov_lift_by_weather")
    with b:
        plot("guardrails")
    st.subheader("AOV lift by segment")
    k1, k2 = st.columns(2)
    k1.dataframe(pd.DataFrame(R["aov_by_property"]).round(3), hide_index=True)
    k2.dataframe(pd.DataFrame(R["aov_by_segment"]).round(3), hide_index=True)

# ------------------------------------------------------------------ Frequentist
with tabs[1]:
    F, V = R["frequentist_tests"], R["variance_reduction"]["aov"]
    w, bs = F["aov"]["welch"], F["aov"]["bootstrap"]
    st.subheader("Skewed AOV: Welch, Mann-Whitney, GPU bootstrap")
    st.table(pd.DataFrame([
        {"test": "Welch t", "estimate": f"${w['diff']:.2f}", "95% CI": f"[{w['ci_low']:.2f}, {w['ci_high']:.2f}]", "p": f"{w['p_value']:.2e}"},
        {"test": f"Percentile bootstrap ({bs['n_resamples']:,} resamples on {bs['device']})", "estimate": f"${bs['diff_mean']:.2f}",
         "95% CI": f"[{bs['diff_ci'][0]:.2f}, {bs['diff_ci'][1]:.2f}]", "p": f"P(>0)={bs['prob_gt_zero']:.3f}"},
        {"test": "Mann-Whitney U", "estimate": f"P(sup)={F['aov']['mann_whitney']['prob_superiority']:.3f}", "95% CI": "-", "p": f"{F['aov']['mann_whitney']['p_value']:.2e}"}]))
    a, b = st.columns(2)
    with a:
        plot("aov_distribution")
    with b:
        plot("variance_reduction")
    st.write(f"CI width reduction: **CUPED {V['cuped']['ci_width_reduction_pct']:.1f}%** · **CUPAC (XGBoost GPU) {V['cupac_xgboost']['ci_width_reduction_pct']:.1f}%** · "
             f"CUPAC (LightGBM) {V['cupac_lightgbm']['ci_width_reduction_pct']:.1f}%")
    st.subheader("Multiple-testing correction (BH-FDR & Holm)")
    mt = pd.DataFrame(R["multiple_testing"]["table"])
    st.dataframe(mt[["family", "level", "n", "abs_lift", "rel_lift", "p_value", "p_bh", "p_holm", "reject_bh", "reject_holm"]].round(5), hide_index=True)

# ------------------------------------------------------------------ Bayesian
with tabs[2]:
    B = R["bayesian"]
    c = st.columns(4)
    c[0].metric("P(Weather > Static)", f"{B['p_treatment_better']:.4f}")
    c[1].metric("Expected AOV gain", f"${B['expected_aov_gain_usd']:.2f}")
    c[2].metric("95% HDI", f"[{B['hdi95_gain_usd'][0]:.1f}, {B['hdi95_gain_usd'][1]:.1f}]")
    c[3].metric("Expected loss if shipped", f"${B['expected_loss_ship_treatment_usd']:.4f}")
    plot("bayesian_posteriors")
    H = R["hierarchical_bayes"]
    st.subheader("Hierarchical model: weather × property × segment")
    plot("hierarchical_weather_heatmap")
    st.dataframe(pd.DataFrame(H["by_weather"]).T.round(2), use_container_width=True)

# ------------------------------------------------------------------ Sequential
with tabs[3]:
    S = R["sequential"]
    st.write(f"mSPRT always-valid p < 0.05 on **day {S['aov']['msprt_stop_day']}**; O'Brien-Fleming boundary crossed on **day {S['aov']['obf_stop_day']}**.")
    aa = S["aa_type1"]
    st.write(f"A/A false-positive rate with continuous peeking: naive z **{aa['naive_peeking']:.0%}** vs mSPRT **{aa['msprt']:.1%}** vs OBF **{aa['obf']:.1%}**.")
    plot("sequential_monitoring")

# ------------------------------------------------------------------ Bandits & ranker
with tabs[4]:
    Bd = R["bandits"]
    st.dataframe(pd.DataFrame({k: {"expected net revenue / checkout ($)": v["mean_expected_reward_last20pct"],
                                   "lift vs static (%)": v["lift_vs_static_pct"], "final regret ($)": v["final_cumulative_regret"]}
                               for k, v in Bd.items() if k != "learned_slate_by_weather"}).T.round(2))
    a, b = st.columns(2)
    with a:
        plot("bandit_regret")
    with b:
        plot("ranker_ndcg")
    st.write("**Learned LinUCB slate by forecast**")
    st.json(Bd["learned_slate_by_weather"])
    st.caption(f"Ranker serving latency p95 = {R['ranking']['latency_ms']['p95']:.2f} ms (budget 15 ms)")

# ------------------------------------------------------------------ Causal
with tabs[5]:
    rows = {}
    for sect in ("meta_learners", "dml_forests", "deep_uplift"):
        for k, v in R[sect]["aov"]["metrics"].items():
            rows[f"{sect}:{k}"] = v
    st.dataframe(pd.DataFrame(rows).T.round(3))
    a, b = st.columns(2)
    with a:
        plot("qini")
    with b:
        plot("cate_by_weather_segment")

# ------------------------------------------------------------------ Live simulator
with tabs[6]:
    st.subheader("Checkout add-on simulator")
    preset = st.selectbox("Scenario preset", list(PRESETS))
    p = dict(PRESETS[preset])
    with st.expander("Adjust booking & forecast", expanded=False):
        c1, c2, c3 = st.columns(3)
        p["forecast_condition"] = c1.selectbox("Forecast", D.CONDITIONS, D.CONDITIONS.index(p["forecast_condition"]))
        p["property_type"] = c2.selectbox("Property", D.PROPERTIES, D.PROPERTIES.index(p["property_type"]))
        p["guest_segment"] = c3.selectbox("Guest segment", D.SEGMENTS, D.SEGMENTS.index(p["guest_segment"]))
        p["length_of_stay_nights"] = c1.slider("Nights", 1, 10, p["length_of_stay_nights"])
        p["precipitation_prob"] = c2.slider("Precipitation prob", 0.0, 1.0, float(p["precipitation_prob"]))
        p["temp_high_f"] = c3.slider("High (°F)", 20, 102, int(p["temp_high_f"]))
    try:
        rk, cate = load_models()
        from src.causal_ml.meta_learners import predict_cate
        top = __import__("src.ranking.checkout_ranker", fromlist=["x"]).rank_items(rk, p, 3)
        uplift = predict_cate(cate, [p])[0]
    except Exception as exc:                                    # models missing
        st.error(f"Models not available: {exc}")
        st.stop()
    icon = {"outdoor": "☀️", "indoor": "🏨"}
    left, right = st.columns(2)

    def card(col, title, items, sub):
        with col:
            st.markdown(f"##### {title}")
            st.caption(sub)
            for it in items:
                st.markdown(f"<div style='border:1px solid #d0d5dd;border-radius:10px;padding:10px 14px;margin-bottom:8px'>"
                            f"{icon[it['kind']]} <b>{it['name']}</b><br><span style='color:#667085'>${it['price_usd']:.0f}"
                            f"{'' if it.get('p_purchase') is None else f' · {it['p_purchase']:.0%} likely · {it['p_refund']:.0%} refund risk'}"
                            f"</span></div>", unsafe_allow_html=True)

    st_items = [dict(name=D.ITEM_NAMES[i], price_usd=float(D.PRICES[i]), kind="outdoor" if D.OUTDOOR[i] else "indoor") for i in D.STATIC_MENU]
    card(left, "Control · static menu", st_items, "Same three add-ons for every guest, every forecast")
    card(right, "Treatment · weather-triggered", top, f"{p['forecast_condition'].replace('_', ' ')} · {p['precipitation_prob']:.0%} precip · {p['temp_high_f']:.0f}°F")
    st.metric("Predicted AOV uplift for this guest (X-learner CATE)", f"${uplift:+.2f}")

# ------------------------------------------------------------------ Flow
@st.cache_data
def load_sessions() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "sessions.parquet")


@st.cache_resource
def load_flow_models():
    import torch
    from src.bandits.contextual_bandits import MODEL_PATH
    rk, cate = load_models()
    return rk, cate, torch.load(MODEL_PATH, map_location="cpu")


@st.cache_data
def run_scenarios() -> list[dict]:
    from src.flow import SCENARIOS, trace_scenario
    rk, cate, bandit = load_flow_models()
    return [trace_scenario(n, c, load_sessions(), R, rk, cate, bandit) for n, c in SCENARIOS.items()]


def dot_flow(nodes: list[tuple[str, bool]], rankdir: str = "LR") -> str:
    """Graphviz chain; node = (label, ok). Green = healthy / reached, red = guardrail or miss."""
    d = [f'digraph G {{ rankdir={rankdir}; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10]; edge [color="#98a2b3"];']
    for i, (lbl, ok) in enumerate(nodes):
        d.append(f'n{i} [label="{lbl}", fillcolor="{"#c7f0d2" if ok else "#f8c9c9"}"];')
        if i:
            d.append(f"n{i - 1} -> n{i};")
    return "\n".join(d + ["}"])


def wrap(txt: str, w: int = 26) -> str:
    import textwrap
    return "\\n".join(textwrap.wrap(txt.replace('"', ""), w))


with tabs[7]:
    from src.flow import PIPELINE, global_metrics, journey_steps, pick_journeys, stage_metrics
    if not (ROOT / "data" / "sessions.parquet").exists():
        st.error("data/sessions.parquet missing - run `python data/synthetic_generator.py`.")
        st.stop()
    DF = load_sessions()
    st.header("End-to-end flow")
    st.markdown("Two flows, each with worked examples. **Flow A** follows individual guest checkouts through the funnel, "
                "stage by stage, next to the arm's population rate. **Flow B** pushes a booking scenario "
                "(forecast × property × guest segment) through all seven analysis stages with the metrics each stage's method produces.")

    st.subheader("Overall experiment metrics")
    st.dataframe(pd.DataFrame(global_metrics(R)), hide_index=True, use_container_width=True)
    oc = st.columns(5)
    oc[0].metric("AOV lift", f"{A['lift']['aov']['rel']:+.1%}", f"${A['lift']['aov']['abs']:+.2f}")
    oc[1].metric("Bayes P(T>C)", f"{R['bayesian']['p_treatment_better']:.3f}")
    oc[2].metric("CUPAC CI shrink", f"{R['variance_reduction']['aov']['cupac_xgboost']['ci_width_reduction_pct']:.0f}%")
    oc[3].metric("LinUCB vs static", f"{R['bandits']['linucb']['lift_vs_static_pct']:+.0f}%")
    oc[4].metric("Ranker p95 latency", f"{R['ranking']['latency_ms']['p95']:.1f} ms")
    st.markdown("**Metrics produced at each analysis stage (whole experiment)**")
    st.dataframe(pd.DataFrame(stage_metrics(R)), hide_index=True, use_container_width=True)

    # ---- Flow A
    st.subheader("Flow A - guest checkout journey (5 real sessions)")
    for lbl, row in pick_journeys(DF):
        steps = journey_steps(DF, row)
        nodes = [(f"{sp['step']}\\n{wrap(sp['population'], 22)}", sp["ok"]) for sp in steps]
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \nsession #{int(row.session_id)} · {'treatment' if row.variant else 'control'} · "
                        f"{row.forecast_condition.replace('_', ' ')}")
            st.graphviz_chart(dot_flow(nodes), use_container_width=True)
            st.table(pd.DataFrame([{"Stage": sp["step"], "Reached / OK": "yes" if sp["ok"] else "no", "This session": sp["detail"],
                                    "Arm population rate": sp["population"]} for sp in steps]).set_index("Stage"))

    # ---- Flow B
    st.subheader("Flow B - analysis pipeline (4 booking scenarios)")
    st.caption("Stage boxes show each stage's headline metric (green = supports shipping, red = does not).")
    traces = run_scenarios()
    for tr in traces:
        nodes = [(f"{s['stage']}\\n{wrap(s['headline'], 22)}", s["ok"]) for s in tr["stages"]]
        with st.container(border=True):
            c = tr["ctx"]
            st.markdown(f"**{tr['name']}**  \n{c['forecast_condition'].replace('_', ' ')} · {c['property_type']} · {c['guest_segment']}")
            st.graphviz_chart(dot_flow(nodes), use_container_width=True)
            rows = [{"Stage": s["stage"], "Metric": k, "Value": v} for s in tr["stages"] for k, v in s["metrics"].items()]
            st.table(pd.DataFrame(rows).set_index("Stage"))
    st.markdown("**Scenario scorecard**")
    st.dataframe(pd.DataFrame([t["scorecard"] for t in traces]), hide_index=True, use_container_width=True)
    st.caption("CATE is the X-learner prediction at the segment's median covariates; truth is the generator's average individual effect, "
               "so gaps show model shrinkage, not a bug in the flow.")
    t_ = R["timings_sec"]
    with st.expander("Pipeline run timings"):
        st.dataframe(pd.DataFrame({"stage": list(t_), "seconds": list(t_.values())}), hide_index=True)
