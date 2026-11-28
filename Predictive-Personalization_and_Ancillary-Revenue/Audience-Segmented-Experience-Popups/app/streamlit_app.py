"""Multi-tab Streamlit dashboard with a live popup-modal simulator.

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
from api.schemas import SessionContext  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="Audience-Segmented Experience Popups", layout="wide")


@st.cache_data
def results() -> dict:
    return json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_serving() -> bool:
    A.STATE["cfg"] = load_config()
    A.STATE["uplift"] = joblib.load(A.MODEL_PATH)
    return True


def plot(name: str, caption: str = "") -> None:
    f = PLOTS / name
    if f.exists():
        st.image(str(f), caption=caption, width="stretch")


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


R = results()
arms, G = R["arms"], R["guardrails"]
st.title("Audience-Segmented Experience Popups")
st.caption("Optimizely Hospitality benchmark: the same offer (15% off + complimentary breakfast, 2+ nights) served by "
           "audience-specific triggers vs a site-wide blanket modal. 110,000 simulated sessions, 50/50 randomised.")

tabs = st.tabs(["Overview", "Funnel & Guardrails", "Frequentist & Fieller", "CUPED & CUPAC", "Sequential", "Bayesian",
                "Audience & Timing", "Bandits", "Causal & Quadrants", "Popup Simulator", "End-to-End Flow"])

# --------------------------------------------------------------------------------------------------------- overview
with tabs[0]:
    c, t = arms["control"], arms["treatment"]
    k = st.columns(4)
    k[0].metric("Booking CVR (primary)", pct(t["booking_cvr"]), f"{arms['lift']['booking_cvr']['rel']:+.1%} vs blanket")
    k[1].metric("Conversion multiplier", f"{arms['multiplier']:.2f}x", "same discount budget")
    k[2].metric("Dismissed | shown", pct(t["dismissed_given_shown"], 1),
                f"{100 * arms['lift']['dismissed_given_shown']['abs']:+.1f} pp", delta_color="inverse")
    k[3].metric("Net margin / visitor", f"${t['net_margin_per_visitor']:.2f}",
                f"{arms['lift']['net_margin_per_visitor']['rel']:+.0%}")
    srm = R["frequentist_tests"]["srm"]
    (st.error if srm["srm_alert"] else st.success)(
        f"SRM check: control {srm['n_control']:,} vs treatment {srm['n_treatment']:,} - chi2={srm['chi2']:.3f}, "
        f"p={srm['p_value']:.3f} -> {'ALERT (p<0.001)' if srm['srm_alert'] else 'no sample-ratio mismatch'}")
    plot("01_lift_breakdown.png", "Booking CVR: blanket modal vs segmented popups")
    seg = pd.DataFrame(R["segments"])[["audience_segment", "n_control", "cvr_control", "cvr_treatment", "rel_lift",
                                       "shown_control", "shown_treatment", "margin_control", "margin_treatment"]]
    st.dataframe(seg.style.format({"cvr_control": "{:.2%}", "cvr_treatment": "{:.2%}", "rel_lift": "{:+.0%}",
                                   "shown_control": "{:.1%}", "shown_treatment": "{:.1%}",
                                   "margin_control": "${:.2f}", "margin_treatment": "${:.2f}"}), hide_index=True)
    plot("07_segment_device_heatmap.png")

# ---------------------------------------------------------------------------------------------- funnel & guardrails
with tabs[1]:
    plot("02_funnel_guardrails.png")
    rows = [{"guardrail": k, "control": v["control"], "treatment": v["treatment"], "delta": v["delta"],
             "breached": v["breached"]} for k, v in G.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    im = R["incremental_margin"]
    st.info(f"Net incremental margin per visitor: ${im['incremental_margin_per_visitor']:.2f}. Discount spent on visitors "
            f"who would have booked anyway: ${im['discount_on_organic_bookers_per_visitor_control']:.2f} / visitor "
            f"(blanket) vs ${im['discount_on_organic_bookers_per_visitor_treatment']:.2f} (segmented).")
    st.dataframe(pd.DataFrame(R["devices"]), hide_index=True)

# -------------------------------------------------------------------------------------------------------- frequentist
with tabs[2]:
    b = R["frequentist_tests"]["booking"]
    z, f, d = b["z_test"], b["fieller_ci"], b["delta_ci"]
    k = st.columns(4)
    k[0].metric("z-test p-value", f"{z['p_value']:.1e}")
    k[1].metric("Fisher exact p", f"{b['fisher']['p_value']:.1e}")
    k[2].metric("Fieller 95% CI (lift)", f"[{f['low']:.0%}, {f['high']:.0%}]")
    k[3].metric("Naive normal CI (lift)", f"[{d['naive_low']:.0%}, {d['naive_high']:.0%}]")
    st.caption("At +213% the ratio's sampling distribution is right-skewed: Fieller's interval is asymmetric "
               "around the point estimate, the naive normal interval is not.")
    plot("03_fieller_vs_naive_ci.png")
    mt = pd.DataFrame(R["multiple_testing"]["table"])
    st.subheader("Multiple testing across audience / device slices")
    st.write(f"{R['multiple_testing']['n_tests']} tests - raw rejections {R['multiple_testing']['n_reject_raw']}, "
             f"BH-FDR {R['multiple_testing']['n_reject_bh']}, Holm {R['multiple_testing']['n_reject_holm']}")
    st.dataframe(mt[["family", "level", "n", "cvr_control", "cvr_treatment", "rel_lift", "p_value", "p_bh", "p_holm"]],
                 hide_index=True)

# ---------------------------------------------------------------------------------------------------- variance reduction
with tabs[3]:
    v = R["variance_reduction"]["booked"]
    st.dataframe(pd.DataFrame([{"method": m, "ATE (pp)": 100 * v[m]["ate"], "CI width (pp)": 100 * v[m]["ci_width"],
                                "variance reduction %": v[m].get("variance_reduction_pct", 0.0),
                                "CI narrowing %": v[m].get("ci_width_reduction_pct", 0.0),
                                "corr(Y, X)": v[m].get("corr_with_y", float("nan"))}
                               for m in ("naive", "cuped", "cupac_xgboost", "cupac_lightgbm")]), hide_index=True)
    plot("04_variance_reduction.png", "CUPED uses historical CVR; CUPAC uses cross-fitted GPU XGBoost/LightGBM predictions")

# -------------------------------------------------------------------------------------------------------- sequential
with tabs[4]:
    sq = R["sequential"]
    st.write(f"mSPRT stops on day **{sq['booked']['msprt_stop_day']}**, O'Brien-Fleming boundary crossed on day "
             f"**{sq['booked']['obf_stop_day']}**. A/A false-positive rates (14 daily looks): "
             f"naive peeking {sq['aa_type1']['naive_peeking']:.1%}, mSPRT {sq['aa_type1']['msprt']:.1%}, "
             f"OBF {sq['aa_type1']['obf']:.1%}.")
    plot("05_sequential.png")
    st.dataframe(pd.DataFrame(sq["booked"]["looks"])[["day", "n", "diff", "z", "p_always_valid", "obf_boundary"]],
                 hide_index=True)

# ---------------------------------------------------------------------------------------------------------- bayesian
with tabs[5]:
    bb, hb = R["bayesian"], R["bayesian_hierarchical"]
    k = st.columns(4)
    k[0].metric("P(segmented > blanket)", f"{bb['overall']['prob_treatment_better']:.4f}")
    k[1].metric("Expected loss (ship)", f"{bb['overall']['expected_loss_choose_treatment']:.2e}")
    ci = bb["overall"]["rel_lift_ci95"]
    k[2].metric("Relative lift 95% CrI", f"[{ci[0]:.0%}, {ci[1]:.0%}]")
    k[3].metric("Hierarchical odds ratio", f"{hb['global_logit_effect']['implied_odds_ratio']:.2f}")
    plot("08_bayesian_posteriors.png")
    st.caption(f"Hierarchical logit (tier x device x stage, {hb['n_cells']} cells, GPU SVI): mean shrinkage in the "
               f"thinnest cells {hb['mean_shrinkage_thin_cells']:.2f}.")
    st.dataframe(pd.DataFrame(hb["cells"]).head(30), hide_index=True)

# ------------------------------------------------------------------------------------------------- audience & timing
with tabs[6]:
    sg = R["segmentation"]
    k = st.columns(3)
    k[0].metric("Persona classifier accuracy", f"{sg['classifier']['accuracy']:.1%}")
    k[1].metric("Macro F1", f"{sg['classifier']['macro_f1']:.3f}")
    k[2].metric("Latency / prediction", f"{sg['latency']['mean_ms']:.1f} ms")
    st.dataframe(pd.DataFrame(sg["classifier"]["confusion_matrix"], index=sg["classifier"]["labels"],
                              columns=sg["classifier"]["labels"]))
    st.dataframe(pd.DataFrame(sg["clusters"]["profiles"]), hide_index=True)
    plot("09_survival_trigger_timing.png")
    sv = R["survival"]["by_segment"]
    st.dataframe(pd.DataFrame([{"segment": s, "recommended delay (s)": x["recommended_delay_sec"],
                                "value": x["value_at_recommended"], "value @ 3s blanket": x["value_blanket_3s"],
                                "value @ 35s rule": x["value_rule_35s"]} for s, x in sv.items()]), hide_index=True)
    st.caption("Trigger value = P(still browsing at t) x readiness(t); the readiness curve is a modelling assumption, "
               "so recommended delays are a heuristic, not an estimated causal optimum.")

# ---------------------------------------------------------------------------------------------------------- bandits
with tabs[7]:
    bd = R["bandits"]
    base = bd["baselines_ev_per_visitor"]
    rows = [{"policy": n, "expected margin / visitor ($)": a["policy_value_ev_per_visitor"],
             "final regret": a["final_cumulative_regret"]} for n, a in bd["algorithms"].items()]
    rows += [{"policy": k, "expected margin / visitor ($)": v, "final regret": None} for k, v in base.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    plot("10_bandit_regret.png")
    best = max(bd["algorithms"].items(), key=lambda kv: kv[1]["policy_value_ev_per_visitor"])
    st.write(f"Action mix per segment ({best[0]}):")
    st.dataframe(pd.DataFrame(best[1]["action_mix_by_segment"]).T)

# ------------------------------------------------------------------------------------------------ causal & quadrants
with tabs[8]:
    ml, dm, du, q = R["meta_learners"], R["dml_forests"]["metrics"], R["deep_uplift"]["metrics"], R["quadrants"]
    rows = [{"model": k, "corr(true CATE)": v["corr_true_cate"], "PEHE": v["pehe"]} for k, v in ml.items()
            if isinstance(v, dict) and "corr_true_cate" in v]
    rows += [{"model": k, "corr(true CATE)": v["corr_true_cate"], "PEHE": v["pehe"]} for k, v in dm.items() if k[0] != "_"]
    rows += [{"model": k, "corr(true CATE)": v["corr_true_cate"], "PEHE": v["pehe"]} for k, v in du.items()
             if isinstance(v, dict) and "corr_true_cate" in v]
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(rows).sort_values("corr(true CATE)", ascending=False), hide_index=True)
    with c2:
        plot("12_cate_comparison.png")
    c1, c2 = st.columns(2)
    with c1:
        plot("11_qini.png")
    with c2:
        plot("13_quadrant_confusion.png")
    plot("06_quadrants_truth.png")
    pv = q["policy_value_usd_per_visitor"]
    st.write(f"Policy value ($ margin / visitor): blanket {pv['blanket_modal']:.2f} | shipped segment rules "
             f"{pv['segmented_rules']:.2f} | model-targeted {pv['model_targeted']:.2f} | oracle {pv['oracle']:.2f}. "
             f"Do-Not-Disturb recall {q['dnd_recall']:.0%} (chance {q['dnd_chance_recall']:.1%}).")

# --------------------------------------------------------------------------------------------------------- simulator
PRESETS = {
    "First-time browser, mobile web (scrolling)": dict(audience_segment="First_Time_Browser", device_type="Mobile_Web",
        loyalty_tier="None", funnel_stage="Browse", time_on_site_sec=41, pages_viewed=4, scroll_depth_pct=58,
        exit_intent_detected=0, cart_value_usd=0, historical_cvr=0.0, past_90d_sessions=0, member_login_or_search=0),
    "Gold member, mobile app (search)": dict(audience_segment="Loyalty_Member", device_type="Mobile_App",
        loyalty_tier="Gold", funnel_stage="Search", time_on_site_sec=22, pages_viewed=3, scroll_depth_pct=30,
        exit_intent_detected=0, cart_value_usd=0, historical_cvr=0.05, past_90d_sessions=6, member_login_or_search=1),
    "Cart abandoner, desktop checkout": dict(audience_segment="Cart_Abandoner", device_type="Desktop",
        loyalty_tier="None", funnel_stage="Checkout", time_on_site_sec=140, pages_viewed=8, scroll_depth_pct=72,
        exit_intent_detected=1, cart_value_usd=780, historical_cvr=0.02, past_90d_sessions=2, member_login_or_search=0),
    "Sure Thing: platinum member, high intent": dict(audience_segment="Loyalty_Member", device_type="Desktop",
        loyalty_tier="Platinum", funnel_stage="Rate_Select", time_on_site_sec=210, pages_viewed=11, scroll_depth_pct=90,
        exit_intent_detected=0, cart_value_usd=0, historical_cvr=0.22, past_90d_sessions=24, member_login_or_search=1),
}
MODAL = """<div style='position:relative;height:300px;background:#e2e8f0;border-radius:10px;overflow:hidden;
font-family:Segoe UI,Arial'><div style='padding:14px;color:#64748b'>[hotel site content]</div>
<div style='position:absolute;inset:0;background:rgba(15,23,42,.65);display:flex;align-items:center;justify-content:center'>
<div style='background:#fff;border-radius:12px;padding:22px 26px;width:70%;text-align:center'>
<div style='float:right;color:#94a3b8'>&#10005;</div><h3 style='margin:0 0 6px'>SPECIAL OFFER</h3>
<div style='color:#334155'>15% Off + Complimentary Breakfast on 2+ Night Stays</div>
<div style='margin-top:12px;background:#0f766e;color:#fff;border-radius:8px;padding:8px'>Claim offer</div></div></div></div>"""


def treatment_mock(kind: str, copy: str, fired: bool, show: bool) -> str:
    base = "<div style='position:relative;height:300px;background:#e2e8f0;border-radius:10px;overflow:hidden;font-family:Segoe UI,Arial'><div style='padding:14px;color:#64748b'>[hotel site content - page stays usable]</div>"
    if not show:
        note = "trigger not met yet" if not fired else "popup suppressed (no incremental value)"
        return base + f"<div style='position:absolute;bottom:14px;left:14px;color:#64748b;font-size:13px'>No popup - {note}</div></div>"
    if kind == "Discovery_Badge":
        box = ("position:absolute;bottom:14px;left:14px;width:46%;background:#fff;border-left:5px solid #0d9488;"
               "border-radius:8px;padding:12px;box-shadow:0 4px 14px rgba(0,0,0,.25)")
        return base + f"<div style='{box}'><b>Welcome!</b><br>{copy}</div></div>"
    if kind == "Member_Banner":
        box = "position:absolute;top:0;left:0;right:0;background:#0f766e;color:#fff;padding:12px 16px"
        return base + f"<div style='{box}'>&#9733; {copy}</div></div>"
    ov = ("position:absolute;inset:0;background:rgba(127,29,29,.55);display:flex;align-items:center;"
          "justify-content:center")
    return base + (f"<div style='{ov}'><div style='background:#fff;border-radius:12px;padding:20px;width:68%;"
                   f"text-align:center'><h3 style='margin:0 0 6px;color:#b91c1c'>Wait - don't lose your room!</h3>{copy}"
                   f"<div style='margin-top:12px;background:#b91c1c;color:#fff;border-radius:8px;padding:8px'>Complete booking</div>"
                   f"</div></div></div>")


with tabs[9]:
    load_serving()
    st.subheader("Live popup simulator")
    name = st.selectbox("Visitor preset", list(PRESETS))
    p = PRESETS[name]
    c1, c2, c3 = st.columns(3)
    seg = c1.selectbox("Audience", ["First_Time_Browser", "Loyalty_Member", "Cart_Abandoner"],
                       index=["First_Time_Browser", "Loyalty_Member", "Cart_Abandoner"].index(p["audience_segment"]),
                       key=f"seg{name}")
    dev = c2.selectbox("Device", ["Mobile_Web", "Mobile_App", "Desktop"],
                       index=["Mobile_Web", "Mobile_App", "Desktop"].index(p["device_type"]), key=f"dev{name}")
    tier = c3.selectbox("Loyalty tier", ["None", "Silver", "Gold", "Platinum"],
                        index=["None", "Silver", "Gold", "Platinum"].index(p["loyalty_tier"]), key=f"tier{name}")
    s1, s2, s3 = st.columns(3)
    tos = s1.slider("Time on site (s)", 1, 600, p["time_on_site_sec"], key=f"tos{name}")
    scroll = s2.slider("Scroll depth (%)", 0, 100, p["scroll_depth_pct"], key=f"sc{name}")
    pages = s3.slider("Pages viewed", 1, 15, p["pages_viewed"], key=f"pg{name}")
    e1, e2, e3 = st.columns(3)
    stage = e1.selectbox("Funnel stage", ["Browse", "Search", "Rate_Select", "Checkout"],
                         index=["Browse", "Search", "Rate_Select", "Checkout"].index(p["funnel_stage"]), key=f"st{name}")
    exit_i = int(e2.checkbox("Exit intent detected", bool(p["exit_intent_detected"]), key=f"ex{name}"))
    event = int(e3.checkbox("Logged in / searched", bool(p["member_login_or_search"]), key=f"ev{name}"))
    cart = st.slider("Cart value ($)", 0, 1800, int(p["cart_value_usd"]), key=f"ct{name}")
    ctx = SessionContext(**{**p, "audience_segment": seg, "device_type": dev, "loyalty_tier": tier,
                            "time_on_site_sec": tos, "scroll_depth_pct": scroll, "pages_viewed": pages,
                            "funnel_stage": stage, "exit_intent_detected": exit_i, "member_login_or_search": event,
                            "cart_value_usd": float(cart)})
    dec = A.trigger_decision(ctx)
    left, right = st.columns(2)
    with left:
        st.markdown("**Control - site-wide blanket modal** (fires 3 s after landing for everyone)")
        st.markdown(MODAL, unsafe_allow_html=True)
        st.caption(f"P(book) = {dec.p_book_blanket:.2%}")
    with right:
        st.markdown(f"**Treatment - {dec.popup_type.replace('_', ' ')}**")
        st.markdown(treatment_mock(dec.popup_type, dec.copy_text, dec.trigger_fired, dec.show_popup),
                    unsafe_allow_html=True)
        st.caption(f"P(book) = {dec.p_book_segmented:.2%} | rule: {dec.trigger_rule}")
    k = st.columns(4)
    k[0].metric("Decision", "SHOW popup" if dec.show_popup else "SUPPRESS")
    k[1].metric("Quadrant", dec.quadrant.replace("_", " "))
    k[2].metric("Uplift vs blanket", f"{dec.uplift_pp:+.2f} pp")
    k[3].metric("Margin: segmented / blanket / none",
                f"${dec.margin_if_segmented_usd:.1f} / ${dec.margin_if_blanket_usd:.1f} / ${dec.margin_if_suppressed_usd:.1f}")
    st.info(dec.rationale)


# ------------------------------------------------------------------------------------------------------ end-to-end flow
def dot_flow(nodes: list[tuple[str, bool]]) -> str:
    """Graphviz chain; node = (label, ok). Green = reached / healthy, red = miss or guardrail trip."""
    d = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10]; edge [color="#98a2b3"];']
    for i, (lbl, ok) in enumerate(nodes):
        d.append(f'n{i} [label="{lbl}", fillcolor="{"#c7f0d2" if ok else "#f8c9c9"}"];')
        if i:
            d.append(f"n{i - 1} -> n{i};")
    return "\n".join(d + ["}"])


def wrap(txt: str, w: int = 24) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(txt.replace('"', ""), w)[:4])


@st.cache_data
def load_sessions() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "sessions.parquet")


@st.cache_data
def run_scenarios() -> list[dict]:
    from src.flow import SCENARIOS, trace_scenario
    return [trace_scenario(n, c, load_sessions(), R) for n, c in SCENARIOS.items()]


with tabs[10]:
    from src.flow import global_metrics, journey_steps, pick_journeys, stage_metrics
    DF = load_sessions()
    st.header("End-to-end flow")
    st.markdown("Two flows, each with worked examples. **Flow A** follows individual visitors through the popup funnel, "
                "stage by stage, next to the arm's population rate for the same audience. **Flow B** pushes an "
                "audience x device scenario through all nine analysis stages with the metrics each stage's method produces.")
    st.subheader("Overall experiment metrics")
    st.dataframe(pd.DataFrame(global_metrics(R)), hide_index=True, width="stretch")
    oc = st.columns(5)
    oc[0].metric("Booking lift", f"{arms['lift']['booking_cvr']['rel']:+.1%}", f"{arms['multiplier']:.2f}x")
    oc[1].metric("Bayes P(seg > blanket)", f"{R['bayesian']['overall']['prob_treatment_better']:.3f}")
    oc[2].metric("CUPAC CI shrink", f"{R['variance_reduction']['booked']['cupac_xgboost']['ci_width_reduction_pct']:.0f}%")
    oc[3].metric("Persona accuracy", f"{R['segmentation']['classifier']['accuracy']:.1%}")
    oc[4].metric("Margin / visitor", f"${arms['treatment']['net_margin_per_visitor']:.2f}",
                 f"{arms['lift']['net_margin_per_visitor']['rel']:+.0%}")
    st.markdown("**Metrics produced at each analysis stage (whole experiment)**")
    st.dataframe(pd.DataFrame(stage_metrics(R)), hide_index=True, width="stretch")

    st.subheader("Flow A - visitor journey (6 real sessions)")
    for lbl, row in pick_journeys(DF):
        steps = journey_steps(DF, row)
        nodes = [(sp["step"] + "\n" + wrap(sp["population"], 22), sp["ok"]) for sp in steps]
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \nsession #{int(row.session_id)} - {'treatment' if row.variant else 'control'} - "
                        f"{row.audience_segment.replace('_', ' ')}")
            st.graphviz_chart(dot_flow(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": sp["step"], "Reached / OK": "yes" if sp["ok"] else "no",
                                    "This session": sp["detail"], "Arm population rate": sp["population"]}
                                   for sp in steps]).set_index("Stage"))

    st.subheader("Flow B - analysis pipeline (4 audience x device scenarios)")
    st.caption("Stage boxes show each stage's headline metric (green = supports shipping, red = does not).")
    traces = run_scenarios()
    for tr in traces:
        nodes = [(s["stage"] + "\n" + wrap(s["headline"], 22), s["ok"]) for s in tr["stages"]]
        with st.container(border=True):
            c = tr["ctx"]
            st.markdown(f"**{tr['name']}**  \n{c['audience_segment'].replace('_', ' ')} - {c['device_type'].replace('_', ' ')}")
            st.graphviz_chart(dot_flow(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": s["stage"], "Metric": k, "Value": v} for s in tr["stages"]
                                   for k, v in s["metrics"].items()]).set_index("Stage"))
    st.markdown("**Scenario scorecard**")
    st.dataframe(pd.DataFrame([t["scorecard"] for t in traces]), hide_index=True, width="stretch")
    st.caption("Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual effect.")
    with st.expander("Pipeline run timings"):
        tm = R["timings_s"]
        st.dataframe(pd.DataFrame({"stage": list(tm), "seconds": list(tm.values())}), hide_index=True)
