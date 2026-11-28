"""THN Predictive Intent Messaging - executive dashboard with a live intent-layer simulator.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api.main as A  # noqa: E402
from api.schemas import VisitorTelemetry  # noqa: E402
from src import domain as D  # noqa: E402
from src.causal_ml import serving  # noqa: E402
from src.presets import PRESETS  # noqa: E402
from src.propensity.calibration_optimizer import SERVING_PATH  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="THN Predictive Intent Messaging", layout="wide")


@st.cache_data
def results() -> dict:
    return json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_serving() -> bool:
    A.STATE["cfg"] = load_config()
    A.STATE["prop"] = joblib.load(SERVING_PATH)
    A.STATE["uplift"] = joblib.load(serving.BUNDLE_PATH)
    A._score(VisitorTelemetry(brand="Abigails_Hotel", referrer_channel="Organic_Direct"))      # warm-up
    return True


def plot(name: str, caption: str = "") -> None:
    f = PLOTS / name
    if f.exists():
        st.image(str(f), caption=caption, width="stretch")


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


R = results()
BL = D.BRAND_LABEL
st.title("THN Predictive Intent Messaging")
st.caption("Real-time bounce-propensity scoring serves non-rate-eroding direct-booking incentives only to visitors who "
           "are about to leave - protecting ADR and recapturing OTA commission. 120,000 simulated sessions: "
           "Abigail's Hotel (50k) and SENTIDO Resorts (70k), 50/50 randomised.")
tabs = st.tabs(["1. Dual-Brand Executive Readout", "2. Predictive Intent Simulator", "3. Calibration & ADR Non-Inferiority",
                "4. Causal ML, Matrix & Bandits", "5. Statistics Deep-Dive", "6. End-to-End Flow"])

# ======================================================================================================== TAB 1
with tabs[0]:
    cols = st.columns(2)
    for col, b in zip(cols, D.BRANDS):
        a, F = R["brands"][b], R["frequentist_tests"]["brands"][b]
        z, fie, tost, srm = F["booking"]["z_test"], F["booking"]["fieller_ci"], F["adr"]["tost"], F["srm"]
        bay, vr = R["bayesian"]["brands"][b], R["variance_reduction"][b]["booked"]
        iv = R["incremental_value"][b]
        with col:
            st.subheader(BL[b])
            k = st.columns(3)
            k[0].metric("Direct bookings", f"{pct(a['treatment']['booking_cvr'])}",
                        f"{a['lift']['booking_cvr']['rel']:+.1%} vs {pct(a['control']['booking_cvr'])}")
            k[1].metric("ADR (preserved)", f"${a['treatment']['adr_usd']:.2f}",
                        f"{a['lift']['adr_usd']['abs']:+.2f} vs ${a['control']['adr_usd']:.2f}")
            k[2].metric("Direct channel share", pct(a["treatment"]["direct_share"], 1),
                        f"{100 * a['lift']['direct_share']['abs']:+.1f} pp")
            k = st.columns(3)
            k[0].metric("OTA commission saved", f"${iv['commission_saved_total_usd'] / 1000:.1f}k")
            k[1].metric("Net revenue / visitor", f"${a['treatment']['net_revenue_per_visitor']:.2f}",
                        f"{a['lift']['net_revenue_per_visitor']['abs']:+.2f}")
            k[2].metric("P(Treatment > Control)", f"{bay['booking']['prob_treatment_better']:.4f}",
                        f"HDI {bay['booking']['rel_lift_hdi95'][0]:+.0%}..{bay['booking']['rel_lift_hdi95'][1]:+.0%}")
            (st.error if srm["srm_alert"] else st.success)(
                f"SRM: {srm['n_control']:,} vs {srm['n_treatment']:,} (chi2 p={srm['p_value']:.3f}) - "
                f"{'ALERT' if srm['srm_alert'] else 'no mismatch'}")
            (st.success if tost["noninferior"] else st.error)(
                f"ADR non-inferiority (margin -$2.00): dADR {tost['diff']:+.2f}, 90% CI [{tost['ci90_low']:+.2f}, "
                f"{tost['ci90_high']:+.2f}], p={tost['p_noninferiority']:.1e} | Bayesian P(ADR preserved) = "
                f"{bay['adr']['prob_adr_preserved']:.3f}")
            st.write(f"**Fieller 95% CI on relative lift:** [{fie['low']:+.0%}, {fie['high']:+.0%}] | "
                     f"**CUPED** CI -{vr['cuped']['ci_width_reduction_pct']:.1f}% | "
                     f"**CUPAC** CI -{vr['cupac_xgboost']['ci_width_reduction_pct']:.1f}%")
    plot("01_brand_lift.png", "Direct-booking CVR by brand with Fieller intervals")
    c2 = st.columns(2)
    with c2[0]:
        plot("14_ota_shift.png")
    with c2[1]:
        plot("08_bayesian_posteriors.png")

# ======================================================================================================== TAB 2
WIDGETS = ["brand", "referrer_channel", "user_loyalty_status", "device_type", "rate_comparison_hover_count",
           "date_picker_changes", "time_on_booking_engine_sec", "scroll_velocity_up_spikes", "idle_hesitation_sec"]


def apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[f"w_{k}"] = v
    st.session_state["preset"] = name


def widget_preview(brand: str, d, action_id: int, copy: str) -> str:
    """Self-contained HTML mock of the hotel direct booking engine with the THN widget."""
    name = "Abigail's Hotel" if brand == "Abigails_Hotel" else "SENTIDO Resorts"
    adr = 245 if brand == "Abigails_Hotel" else 211
    accent = "#0f766e" if brand == "Abigails_Hotel" else "#b45309"
    widget = ""
    if action_id:
        icon = {1: "&#9989;", 2: "&#127873;", 3: "&#128274;"}[action_id]
        title = {1: "Best Price Guarantee", 2: "Exclusive Direct Perk", 3: "Flexible Booking"}[action_id]
        widget = (f"<div style='border:2px solid {accent};background:#f0fdfa;border-radius:12px;padding:14px;margin:12px 0'>"
                  f"<div style='font-weight:700;color:{accent}'>{icon} {title}</div>"
                  f"<div style='margin-top:4px;color:#134e4a'>{copy}</div>"
                  f"<div style='font-size:12px;margin-top:6px;color:#64748b'>Powered by The Hotels Network - room rate unchanged</div></div>")
    else:
        widget = "<div style='margin:12px 0;color:#64748b;font-size:13px'>No overlay shown - clean booking experience.</div>"
    return (f"<div style='font-family:Segoe UI,Arial;border:1px solid #cbd5e1;border-radius:14px;padding:18px;background:#fff'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center'>"
            f"<b style='font-size:20px;color:{accent}'>{name}</b><span style='color:#64748b'>Direct Booking Engine</span></div>"
            f"<hr style='border:none;border-top:1px solid #e2e8f0'>"
            f"<div style='display:flex;justify-content:space-between;background:#f8fafc;padding:12px;border-radius:10px'>"
            f"<div><b>Deluxe Room - King</b><br><span style='color:#64748b'>Free Wi-Fi - 2 guests</span></div>"
            f"<div style='text-align:right'><span style='font-size:24px;font-weight:700'>${adr}</span>"
            f"<span style='color:#64748b'> / night</span></div></div>{widget}"
            f"<div style='background:{accent};color:#fff;text-align:center;padding:10px;border-radius:10px;font-weight:600'>"
            f"Book Direct</div></div>")


with tabs[1]:
    load_serving()
    st.markdown("**One-click scenarios** - the layer scores the live telemetry and decides: show a message, or suppress to "
                "protect ADR.")
    cols = st.columns(4)
    for c, name in zip(cols, PRESETS):
        c.button(name, key=f"btn_{name}", on_click=apply_preset, args=(name,), width="stretch")
    if "preset" not in st.session_state:
        apply_preset(list(PRESETS)[0])
    left, right = st.columns([1, 1.15])
    with left:
        st.caption(f"Active preset: {st.session_state['preset']}")
        brand = st.selectbox("Brand", D.BRANDS, key="w_brand", format_func=BL.get)
        ch = st.selectbox("Referrer channel", D.CHANNELS, key="w_referrer_channel")
        c1, c2 = st.columns(2)
        loy = c1.selectbox("Loyalty status", D.LOYALTY, key="w_user_loyalty_status")
        dev = c2.selectbox("Device", D.DEVICES, key="w_device_type")
        hover = st.slider("Rate-comparison hovers", 0, 12, key="w_rate_comparison_hover_count")
        dchg = st.slider("Date-picker changes", 0, 12, key="w_date_picker_changes")
        tob = st.slider("Time on booking engine (s)", 5, 480, key="w_time_on_booking_engine_sec")
        ups = st.slider("Upward-scroll spikes", 0, 10, key="w_scroll_velocity_up_spikes")
        idle = st.slider("Idle hesitation (s)", 0, 240, key="w_idle_hesitation_sec")
        base = PRESETS[st.session_state["preset"]]
        v = VisitorTelemetry(brand=brand, referrer_channel=ch, user_loyalty_status=loy, device_type=dev,
                             rate_comparison_hover_count=hover, date_picker_changes=dchg, time_on_booking_engine_sec=tob,
                             scroll_velocity_up_spikes=ups, idle_hesitation_sec=idle,
                             historical_direct_cvr=base["historical_direct_cvr"], past_site_visits=base["past_site_visits"])
    dec = A.score_intent(v)
    with right:
        k = st.columns(4)
        k[0].metric("Bounce propensity", pct(dec.p_bounce, 0), f"tau* = {pct(dec.tau_star, 0)}", delta_color="off")
        k[1].metric("Causal uplift (CVR)", f"{100 * dec.tau_cvr:+.2f} pp")
        k[2].metric("ADR erosion", f"${dec.expected_adr_erosion_usd:.0f}")
        k[3].metric("Net RevPAR gain", f"${dec.expected_net_revpar_gain_usd:+.2f}")
        (st.success if dec.action_id else st.info)(f"**Decision: {dec.action}** - quadrant **{dec.quadrant}** "
                                                    f"(scored in {dec.latency_ms:.1f} ms)")
        st.caption(dec.rationale)
        st.markdown(widget_preview(v.brand, v, dec.action_id, dec.message_copy), unsafe_allow_html=True)

# ======================================================================================================== TAB 3
with tabs[2]:
    P = R["propensity"]
    rows = [{"model": m, "ROC-AUC": v["raw"]["roc_auc"], "PR-AUC": v["raw"]["pr_auc"], "log-loss": v["raw"]["log_loss"],
             "ECE raw": v["raw"]["ece"], "ECE Platt": v["platt"]["ece"], "ECE isotonic": v["isotonic"]["ece"]}
            for m, v in P["models"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({c: "{:.4f}" for c in rows[0] if c != "model"}), hide_index=True)
    c = st.columns(2)
    with c[0]:
        plot("03_propensity_roc_pr.png", "GPU XGBoost / CatBoost / LightGBM / Deep Tabular MLP")
    with c[1]:
        plot("04_calibration_reliability.png", "Platt vs isotonic calibration")
    c = st.columns(2)
    with c[0]:
        plot("05_threshold_optimizer.png", f"ADR-safe tau* = {P['threshold']['tau_star']:.3f}")
    with c[1]:
        plot("02_adr_tost_noninferiority.png", "TOST ADR non-inferiority bounds (margin -$2.00)")
    h = P["threshold"]["holdout_at_tau_star"]
    st.info(f"Holdout at tau*: {100 * h['share']:.0f}% of traffic gated, +{h['inc_bookings_per_1000_visitors']:.1f} incremental "
            f"bookings per 1,000 visitors, dADR {h['d_adr']:+.2f}, perk cost ${h['perk_cost_per_treated']:.2f} vs OTA "
            f"commission saved ${h['commission_saved_per_treated']:.2f} per treated visitor.")

# ======================================================================================================== TAB 4
with tabs[3]:
    pol = R["adr_policy"]
    c = st.columns(2)
    with c[0]:
        plot("12_propensity_uplift_matrix.png", "2D Propensity x Uplift targeting matrix")
    with c[1]:
        plot("13_policy_comparison.png", "Joint policy keeps ADR and suppresses Sure Things")
    c = st.columns(3)
    with c[0]:
        plot("10_qini.png")
    with c[1]:
        plot("11_cate_comparison.png")
    with c[2]:
        plot("09_bandit_regret.png")
    j, d = pol["policies"]["joint_propensity_uplift"], pol["policies"]["deployed_trigger_rule"]
    st.info(f"Joint policy ({pol['learner']}): {100 * j['show_rate']:.0f}% of visitors messaged, margin/visitor "
            f"${j['margin_per_visitor']:.2f} vs ${d['margin_per_visitor']:.2f} for the deployed trigger rule; "
            f"{100 * pol['sure_things_suppressed_joint']:.0f}% of Sure Things suppressed; dADR {j['delta_adr_vs_control']:+.2f}.")
    ml = [{"learner": k, "AUUC": v["auuc"], "Qini coef": v["qini_coef"], "corr(true CATE)": v["corr_true_cate"],
           "top-decile uplift": v["top_decile_uplift"]} for k, v in R["meta_learners"].items()
          if isinstance(v, dict) and "qini_coef" in v]
    st.dataframe(pd.DataFrame(ml), hide_index=True)
    bd = pd.DataFrame([{"bandit": k, "final cum. regret ($)": v["final_cumulative_regret"],
                        "policy EV / visitor ($)": v["policy_value_ev_per_visitor"]}
                       for k, v in R["bandits"]["algorithms"].items()])
    st.dataframe(bd, hide_index=True)

# ======================================================================================================== TAB 5
with tabs[4]:
    c = st.columns(2)
    with c[0]:
        plot("06_variance_reduction.png", "CUPED vs CUPAC")
    with c[1]:
        plot("07_sequential.png", "mSPRT / O'Brien-Fleming monitoring")
    mt = pd.DataFrame(R["multiple_testing"]["table"])
    st.write(f"Multiple testing: {R['multiple_testing']['n_tests']} tests - raw {R['multiple_testing']['n_reject_raw']}, "
             f"BH {R['multiple_testing']['n_reject_bh']}, Holm {R['multiple_testing']['n_reject_holm']}")
    st.dataframe(mt[["family", "level", "n", "cvr_control", "cvr_treatment", "rel_lift", "p_value", "p_bh", "p_holm"]],
                 hide_index=True)
    st.json(R["sequential"]["aa_type1"])


# ======================================================================================================== TAB 6
def dot_flow(nodes: list[tuple[str, bool]]) -> str:
    """Graphviz chain; node = (label, ok). Green = reached / healthy, red = miss, leakage or wasted message."""
    d = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10]; edge [color="#98a2b3"];']
    for i, (lbl, ok) in enumerate(nodes):
        d.append(f'n{i} [label="{lbl}", fillcolor="{"#c7f0d2" if ok else "#f8c9c9"}"];')
        if i:
            d.append(f"n{i - 1} -> n{i};")
    return "\n".join(d + ["}"])


def wrap(txt: str, w: int = 22) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(txt.replace('"', ""), w)[:4])


@st.cache_data
def load_sessions() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "sessions.parquet")


@st.cache_data
def run_scenarios() -> list[dict]:
    from src.flow import SCENARIOS, trace_scenario
    return [trace_scenario(n, c, load_sessions(), R) for n, c in SCENARIOS.items()]


with tabs[5]:
    from src.flow import global_metrics, journey_steps, pick_journeys, stage_metrics
    DF = load_sessions()
    st.header("End-to-end flow")
    st.markdown("Two flows, each with worked examples. **Flow A** follows individual visitors through the predictive-intent "
                "funnel, stage by stage, next to the population rate for the same brand x channel. **Flow B** pushes a "
                "brand x channel scenario through nine analysis stages with the metrics each stage's method produces.")
    st.subheader("Overall experiment metrics")
    st.dataframe(pd.DataFrame(global_metrics(R)), hide_index=True, width="stretch")
    oc = st.columns(5)
    ab, se = R["brands"]["Abigails_Hotel"], R["brands"]["SENTIDO_Resorts"]
    oc[0].metric("Abigail's lift", f"{ab['lift']['booking_cvr']['rel']:+.1%}", f"ADR {ab['lift']['adr_usd']['abs']:+.2f} USD")
    oc[1].metric("SENTIDO lift", f"{se['lift']['booking_cvr']['rel']:+.1%}", f"ADR {se['lift']['adr_usd']['abs']:+.2f} USD")
    oc[2].metric("Best propensity AUC", f"{R['propensity']['models'][R['propensity']['best_by_auc']]['raw']['roc_auc']:.3f}",
                 f"tau* {R['propensity']['threshold']['tau_star']:.2f}", delta_color="off")
    oc[3].metric("OTA commission saved", f"${sum(v['commission_saved_total_usd'] for v in R['incremental_value'].values()) / 1000:.0f}k")
    pj = R["adr_policy"]["policies"]["joint_propensity_uplift"]
    oc[4].metric("Joint-policy margin / visitor", f"${pj['margin_per_visitor']:.2f}", f"dADR {pj['delta_adr_vs_control']:+.2f}")
    st.markdown("**Metrics produced at each analysis stage (whole experiment)**")
    st.dataframe(pd.DataFrame(stage_metrics(R)), hide_index=True, width="stretch")

    st.subheader("Flow A - visitor journey (6 real sessions)")
    st.caption("Green = healthy / reached; red = no conversion, OTA leakage, or a message wasted on a non-persuadable visitor.")
    for lbl, row in pick_journeys(DF):
        steps = journey_steps(DF, row, R)
        nodes = [(sp["step"] + "\n" + wrap(sp["population"]), sp["ok"]) for sp in steps]
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \nsession #{int(row.session_id)} - {'treatment' if row.variant else 'control'} - "
                        f"{BL[row.brand]} - {row.referrer_channel.replace('_', ' ')}")
            st.graphviz_chart(dot_flow(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": sp["step"], "Reached / OK": "yes" if sp["ok"] else "no",
                                    "This session": sp["detail"], "Population rate (same slice)": sp["population"]}
                                   for sp in steps]).set_index("Stage"))

    st.subheader("Flow B - analysis pipeline (4 brand x channel scenarios)")
    st.caption("Stage boxes show each stage's headline metric (green = supports shipping, red = does not).")
    traces = run_scenarios()
    for tr in traces:
        nodes = [(s_["stage"] + "\n" + wrap(s_["headline"]), s_["ok"]) for s_ in tr["stages"]]
        with st.container(border=True):
            c = tr["ctx"]
            st.markdown(f"**{tr['name']}**  \n{BL[c['brand']]} - {c['referrer_channel'].replace('_', ' ')}")
            st.graphviz_chart(dot_flow(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": s_["stage"], "Metric": k, "Value": v} for s_ in tr["stages"]
                                   for k, v in s_["metrics"].items()]).set_index("Stage"))
    st.markdown("**Scenario scorecard**")
    st.dataframe(pd.DataFrame([t_["scorecard"] for t_ in traces]), hide_index=True, width="stretch")
    st.caption("Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual "
               "effect. Organic direct bookers show no significant lift: the layer correctly leaves them alone.")
    with st.expander("Pipeline run timings"):
        tm = R["timings_s"]
        st.dataframe(pd.DataFrame({"stage": list(tm), "seconds": list(tm.values())}), hide_index=True)
