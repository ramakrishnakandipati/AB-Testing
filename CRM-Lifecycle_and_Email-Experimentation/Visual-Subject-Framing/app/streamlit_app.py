"""Streamlit dashboard: Visual Subject Framing & Descriptive Copy - The Papandayan / Hotel Woodstock.  SIMULATED data.

    streamlit run app/streamlit_app.py

Reads outputs/results_summary.json and outputs/plots/*.png from the benchmark; per-guest tools call the same CPU-only functions as the API.
This process never touches CUDA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import main as API  # noqa: E402
from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src import flow as FL  # noqa: E402
from src.presets import GUEST_PRESETS, HEROES, SUBJECTS  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="Visual Subject Framing Experiment", layout="wide")

TAB_NAMES = ["1 Executive Readout", "2 Creative Mockup Simulator", "3 Factorial & Statistics", "4 Bayesian & Hotels",
             "5 Bandits & Click Velocity", "6 Causal ML & Policy", "7 End-to-End Flow"]


@st.cache_data
def results() -> dict:
    return API.load_state().get("results", {})


R = results()
st.title("Visual Subject Framing & Descriptive Copy")
st.caption("The Papandayan (Bandung) and Hotel Woodstock - 2x2 factorial: hero imagery x subject-line specificity. "
           "SIMULATED data calibrated to the quoted figures; Cells 2 and 3 are derived assumptions.")
if not R:
    st.error("No results found - run `python run_all.py` first.")
    st.stop()
tabs = st.tabs(TAB_NAMES)


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


def plot(name: str) -> None:
    p = PLOTS / name
    if p.exists():
        st.image(str(p), use_container_width=True)


# ------------------------------------------------------------------------------------------------------------------------------
with tabs[0]:
    ov = R["overview"]
    ct = pd.DataFrame(ov["cell_table"])
    c = st.columns(4)
    me = ov["main_effects"]
    c[0].metric("Open lift: descriptive vs vague", f"{me['copy_descriptive']['open_rate']['rel']:+.1%}")
    c[1].metric("CTR lift: room vs lifestyle", f"{me['visual_room']['ctr']['rel']:+.1%}")
    c[2].metric("Best cell RPE (Cell 3)", f"${ct.loc[ct.cell == 3, 'rpe_usd'].iloc[0]:.2f}", f"{ct.loc[ct.cell == 3, 'rpe_usd_rel_lift'].iloc[0]:+.0%} vs control")
    c[3].metric("SRM check", "pass" if not ov["srm"]["srm_alert"] else "ALERT", f"p={ov['srm']['p_value']:.2f}")
    show = ct.assign(cell=ct.cell.map(D.CELL_NAMES))[["cell", "n_sends", "open_rate", "ctr", "ctor", "booking_cvr", "rpe_usd", "unsub_rate"]]
    st.dataframe(show.style.format({"open_rate": "{:.2%}", "ctr": "{:.2%}", "ctor": "{:.2%}", "booking_cvr": "{:.2%}", "rpe_usd": "${:.2f}", "unsub_rate": "{:.2%}"}),
                 hide_index=True, height=190, use_container_width=True)
    st.caption("Cells 0 and 1 are the quoted figures; Cells 2 and 3 are derived assumptions (logit-additive with a positive interaction).")
    plot("01_cell_funnel.png")
    plot("02_interaction.png")
    st.subheader("What held up and what did not")
    flags = {"Hierarchical pooling beats per-property estimates": R["stage3_hierarchical"]["beats_baseline"],
             "A bandit beats always sending Cell 3": R["stage4_bandits"]["any_beats_baseline"],
             "Personalised creative policy beats Room-Hero-to-all": R["stage6_policy"]["beats_baseline"]}
    st.table(pd.DataFrame({"claim": list(flags), "result": ["yes" if v else "NO (shortfall)" for v in flags.values()]}))
    st.info("In this simulation Room Hero + Descriptive wins in every segment, so contextual routing has almost no headroom over a single best creative.")

# ------------------------------------------------------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Email creative mockup and per-guest recommendation")
    names = list(GUEST_PRESETS)
    if "guest" not in st.session_state:
        st.session_state.guest = dict(GUEST_PRESETS[names[1]])
    cols = st.columns(len(names))
    for col, nm in zip(cols, names):
        if col.button(nm, key=f"p_{nm}", use_container_width=True):
            st.session_state.guest = dict(GUEST_PRESETS[nm])
    g = st.session_state.guest
    a, b, c3 = st.columns(3)
    g["property_name"] = a.selectbox("Property", D.PROPERTIES, D.PROPERTIES.index(g["property_name"]))
    g["campaign_type"] = a.selectbox("Campaign", D.CAMPAIGNS, D.CAMPAIGNS.index(g["campaign_type"]))
    g["guest_segment"] = b.selectbox("Segment", D.SEGMENTS, D.SEGMENTS.index(g["guest_segment"]))
    g["device_type"] = b.selectbox("Device", D.DEVICES, D.DEVICES.index(g["device_type"]))
    g["contacts_last_30d"] = int(c3.slider("Contacts in last 30 days", 0, 15, int(g["contacts_last_30d"])))
    g["days_to_checkin"] = int(c3.slider("Days to check-in", 1, 60, int(g["days_to_checkin"])))
    guest = S.Guest(**g)
    cr = API.select_creative(S.CreativeRequest(guest=guest))
    up = API.predict_uplift(S.UpliftRequest(guest=guest))
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Recommended creative**")
        st.write(f"{cr.cell_name} (cell {cr.cell})" + ("  - **suppress: fatigue guardrail**" if cr.fatigue_suppressed else ""))
        st.dataframe(pd.DataFrame({"cell": [D.CELL_NAMES[int(k)] for k in cr.scores], "predicted CTR": [pct(v) for v in cr.scores.values()]}),
                     hide_index=True, height=180)
        st.metric("CATE of Room Hero vs Lifestyle (CTR)", f"{up.cate_ctr * 100:+.2f} pp", up.recommended_visual)
        for n in up.segment_notes:
            st.caption(n)
    with m2:
        pick = st.radio("Preview", [f"Recommended (cell {cr.cell})"] + [D.CELL_NAMES[k] for k in range(4)], horizontal=False)
        cell = cr.cell if pick.startswith("Recommended") else [k for k in range(4) if D.CELL_NAMES[k] == pick][0]
        room, desc = D.factors_of(cell)
        subj = SUBJECTS["Descriptive" if desc else "Vague"]
        hero = ("<div style='background:linear-gradient(135deg,#c9b79c,#8a7556);height:150px;display:flex;align-items:center;justify-content:center;color:#fff'>"
                "Suite interior - bed, balcony, finishes (no people)</div>") if room else (
            "<div style='background:linear-gradient(135deg,#4aa3c7,#f4b860);height:150px;display:flex;align-items:center;justify-content:center;color:#fff'>"
            "Guests at the pool / restaurant (3 people)</div>")
        st.markdown(f"<div style='border:1px solid #bbb;border-radius:8px;padding:12px;max-width:420px;background:#fff;color:#222'>"
                    f"<div style='font-size:12px;color:#777'>{D.PROPERTY_SHORT[g['property_name']]}</div>"
                    f"<div style='font-weight:700;margin:6px 0'>{subj}</div>{hero}"
                    f"<div style='text-align:center;margin-top:10px'><span style='background:#0b6e4f;color:#fff;padding:8px 18px;border-radius:4px'>View my upgrade</span></div></div>",
                    unsafe_allow_html=True)
        st.caption(HEROES["Room_Hero" if room else "Lifestyle"])

# ------------------------------------------------------------------------------------------------------------------------------
with tabs[2]:
    f = R["stage2_factorial"]
    scope = st.selectbox("Slice", ["All sends", "The Papandayan", "Hotel Woodstock", "Pre-arrival upgrades", "Promotional offers"])
    req = {"All sends": S.FactorialRequest(), "The Papandayan": S.FactorialRequest(property_name="The_Papandayan"),
           "Hotel Woodstock": S.FactorialRequest(property_name="Hotel_Woodstock"),
           "Pre-arrival upgrades": S.FactorialRequest(campaign_type="Pre_Arrival_Upgrade"),
           "Promotional offers": S.FactorialRequest(campaign_type="Promotional_Stay_Offer")}[scope]
    fr = API.analyze_factorial(req)
    cl, cr_ = st.columns(2)
    for col, title, eff in ((cl, "Room Hero vs Lifestyle", fr.visual_room_effects), (cr_, "Descriptive vs Vague", fr.copy_descriptive_effects)):
        col.markdown(f"**{title}**")
        col.dataframe(pd.DataFrame([e.model_dump() for e in eff]).style.format({"level0": "{:.4f}", "level1": "{:.4f}", "rel_lift": "{:+.1%}", "ci_low": "{:+.1%}",
                                                                                "ci_high": "{:+.1%}", "p_value": "{:.2e}"}), hide_index=True, height=215)
    st.metric("CTR additive interaction", f"{fr.ctr_additive_interaction * 100:+.2f} pp", f"p={fr.ctr_interaction_p_value:.1e}")
    plot("03_property_ctr.png")
    st.subheader("Variance reduction, sequential testing, multiple testing")
    st.json(R["stage2_variance_reduction"]["headline_full_vs_control"], expanded=False)
    st.json(R["stage2_sequential"]["aa_type1"], expanded=False)
    mt = R["stage2_multiple_testing"]
    st.write({k: mt[k] for k in ("n_hypotheses", "raw_rejections", "bh_rejections", "holm_rejections")})
    for s_ in ("stage2_factorial", "stage2_variance_reduction", "stage2_sequential"):
        for cav in R[s_].get("caveats", []):
            st.caption("- " + cav)

# ------------------------------------------------------------------------------------------------------------------------------
with tabs[3]:
    plot("04_bayes_posteriors.png")
    bm = R["stage3_bayesian"]["metrics"]["rpe_usd"]
    st.dataframe(pd.DataFrame([{"cell": D.CELL_NAMES[k], "mean": bm[str(k)]["mean"], "95% CrI": f"{bm[str(k)]['ci95'][0]:.2f} - {bm[str(k)]['ci95'][1]:.2f}",
                                "P(best)": bm[str(k)]["p_best"], "expected loss": bm[str(k)]["expected_loss"]} for k in range(4)]),
                 hide_index=True, height=190)
    h = R["stage3_hierarchical"]
    st.markdown(f"**Hierarchical pooling across hotels beats raw per-property estimates: {'yes' if h['beats_baseline'] else 'NO'}**")
    st.json({"rmse_vs_truth": h["rmse_vs_truth"], "heldout": h.get("heldout")}, expanded=False)
    for cav in h.get("caveats", []):
        st.caption("- " + cav)

# ------------------------------------------------------------------------------------------------------------------------------
with tabs[4]:
    plot("06_bandit_regret.png")
    bd = R["stage4_bandits"]
    st.json({"benchmarks": bd["benchmarks"], "beats_baseline": bd["beats_baseline"]}, expanded=False)
    plot("05_click_velocity.png")
    sv = R["stage5_survival"]
    st.dataframe(pd.DataFrame([{"cell": D.CELL_NAMES[int(k)], "clicks within 2h": f"{v['click_within_2h_share_observed']:.1%}",
                                "median hours to click": round(v["median_hours_to_click_observed"], 2),
                                "HR vs control": sv["hazard_ratio_vs_control_cox"].get(k, {}).get("hr", 1.0)}
                               for k, v in sv["by_cell"].items()]), hide_index=True, height=190)
    for cav in sv.get("caveats", []) + bd.get("caveats", []):
        st.caption("- " + cav)

# ------------------------------------------------------------------------------------------------------------------------------
with tabs[5]:
    plot("07_cate_segment.png")
    plot("08_learner_recovery.png")
    pol = R["stage6_policy"]
    st.markdown(f"**Personalised policy beats sending Room Hero to everyone: {'yes' if pol['beats_baseline'] else 'NO'}**")
    st.json({"share_room_hero": pol["share_room_hero"], "share_suppressed": pol["share_suppressed"], "policy_no_guardrail": pol["policy_no_guardrail"],
             "policy_with_fatigue_guardrail": pol["policy_with_fatigue_guardrail"]}, expanded=False)
    st.json(R["stage6_dml"]["econml_ate"], expanded=False)
    for s_ in ("stage6_meta_learners", "stage6_dml", "stage6_policy"):
        for cav in R[s_].get("caveats", []):
            st.caption("- " + cav)

# ------------------------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Tracing 8 email journeys and 8 scenario pipelines ...")
def flow_data() -> dict:
    df = FL._df()
    S = API.load_state()["results"]
    journeys = [{"label": lab, "steps": FL.journey_steps(df, row, S)} for lab, row in FL.pick_journeys(df)]
    return {"journeys": journeys, "scenarios": FL.all_scenarios(), "global": FL.global_metrics(S), "stages": FL.stage_metrics(S)}


def steps_table(steps: list[dict]) -> str:
    rows = ["| Step | Result | Metrics |", "|---|---|---|"]
    for s in steps:
        mark = {True: "OK", False: "STOP", None: "info"}[s["ok"]] if s["ok"] is None or isinstance(s["ok"], bool) else str(s["ok"])
        met = "<br>".join(f"<b>{k}</b>: {v}" for k, v in s["metrics"].items()).replace("|", "&#124;")
        rows.append(f"| {s['stage']} | [{mark}] {s['headline'].replace('|', '&#124;')} | {met} |")
    return "\n".join(rows)


with tabs[6]:
    fd = flow_data()
    st.subheader("End-to-end flow")
    st.caption("Two flows, two examples for each of the four property x campaign combinations (8 per flow). Green = the step succeeded or passed, orange = "
               "drop-off or failed gate, grey = informational. SIMULATED data.")
    with st.container(border=True, key="flow_overall"):
        st.markdown("#### Overall experiment metrics")
        st.dataframe(pd.DataFrame(fd["global"]), hide_index=True, height=35 * len(fd["global"]) + 40, use_container_width=True)
    with st.container(border=True, key="flow_stages"):
        st.markdown("#### Metrics at each pipeline stage (whole experiment)")
        st.dataframe(pd.DataFrame(fd["stages"]), hide_index=True, height=35 * len(fd["stages"]) + 40, use_container_width=True)
    st.markdown("### Flow A - email journeys (one real send each)")
    for i, j in enumerate(fd["journeys"]):
        with st.container(border=True, key=f"flow_a_{i}"):
            st.markdown(f"#### A{i + 1}. {j['label']}")
            st.graphviz_chart(FL.dot_chain([(s["stage"].split(" ", 1)[1], s["ok"]) for s in j["steps"]]), use_container_width=True)
            st.markdown(steps_table(j["steps"]), unsafe_allow_html=True)
    st.markdown("### Flow B - analysis pipeline (one scenario each, 12 stages)")
    for i, sc in enumerate(fd["scenarios"]):
        with st.container(border=True, key=f"flow_b_{i}"):
            st.markdown(f"#### B{i + 1}. {sc['name']}  -  **{'SHIP' if sc['ship'] else 'HOLD'}**")
            st.graphviz_chart(FL.dot_chain([(s["stage"].split(" ", 1)[1], s["ok"]) for s in sc["stages"]]), use_container_width=True)
            st.markdown(steps_table(sc["stages"]), unsafe_allow_html=True)
