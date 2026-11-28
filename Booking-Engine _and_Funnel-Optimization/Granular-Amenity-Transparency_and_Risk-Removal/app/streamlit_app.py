"""Multi-tab Streamlit dashboard over the benchmark results, with live re-analysis and preloaded scenarios."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.e2e_tab import render as render_e2e  # noqa: E402
from src.bayesian.beta_binomial import beta_binomial_ab, posterior_density_grid  # noqa: E402
from src.frequentist.hypothesis_tests import two_proportion_ztest  # noqa: E402
from src.frequentist.multiple_testing import benjamini_hochberg, e_bh, holm_bonferroni  # noqa: E402
from src.utils.gpu_backend import gpu_report  # noqa: E402
from src.utils.metrics import srm_check  # noqa: E402

st.set_page_config(page_title="Booking Experimentation Platform", page_icon="🧪", layout="wide")
BLUE, GREY, GREEN, RED, AMBER = "#0b6bcb", "#8a94a6", "#1a9850", "#d73027", "#f1a340"

SCENARIOS = {
    "Risk-removal win (+31% CVR)": dict(cc=1437, nc=60070, tc=1882, nt=59930, cancel_c=0.19, cancel_t=0.24,
                                         note="Clear winner: significant lift, cancellation guardrail within limits."),
    "Inconclusive hero test (too early)": dict(cc=370, nc=3100, tc=395, nt=3050, cancel_c=0.19, cancel_t=0.19,
                                                note="Lift looks positive but the interval still spans zero."),
    "SRM incident (broken assignment)": dict(cc=1200, nc=50000, tc=1900, nt=60000, cancel_c=0.19, cancel_t=0.2,
                                              note="Arms are 50k vs 60k: results are untrustworthy no matter what the lift says."),
    "Cancellation guardrail breach": dict(cc=1437, nc=60070, tc=2050, nt=59930, cancel_c=0.19, cancel_t=0.31,
                                           note="Conversion rises but cancellations jump 12 points: do not ship."),
}


@st.cache_data(show_spinner=False)
def load_results():
    p = ROOT / "outputs" / "results_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


R = load_results()
st.title("Booking.com Experimentation Platform")
st.caption("Granular amenity transparency, risk removal, scarcity cues and hero visuals: synthetic 120k-session factorial experiment")
if R is None:
    st.error("No results found. Run `python run_all.py` (or `python -m src.evaluation.benchmark_runner`) first.")
    st.stop()

_t = st.tabs(["Overview", "End-to-end flow", "Experiment analyzer", "Frequentist & CUPED", "Sequential", "Multiple testing",
              "Bayesian", "Bandits", "Uplift / CATE", "Interactions & guardrails"])
tabs = [_t[0]] + list(_t[2:]) + [_t[1]]  # keep the original tabs[0..8] indices; the end-to-end tab is tabs[9] but displayed second


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


# ------------------------------------------------------------------ Overview
with tabs[0]:
    g = R["gpu"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions simulated", f"{R['n_sessions']:,}")
    c2.metric("Compute device", f"{g['device']}", g["device_name"] or "CPU fallback")
    c3.metric("Pipeline runtime", f"{R['runtime_seconds']:.0f}s")
    c4.metric("Concurrent background tests", f"{R['multiple_testing']['n_tests']:,}")
    st.subheader("Experiment readout")
    rows = []
    for name, label in [("hero_visual", "Hero visual (beach vs cityscape)"), ("risk_transparency", "Risk-removal copy"), ("scarcity_cue", "Scarcity cue")]:
        f = R["frequentist"][name]
        z = f["ztest"]
        rows.append({"Experiment": label, "Metric": f["metric"], "Control": pct(z["p_control"]), "Treatment": pct(z["p_treatment"]),
                     "Relative lift": f"{z['relative_lift'] * 100:+.1f}%", "95% CI (abs)": f"[{z['ci_low'] * 100:+.2f}, {z['ci_high'] * 100:+.2f}] pp",
                     "p-value": f"{z['p_value']:.2e}", "SRM": f["srm"]["status"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Generator calibration (targets vs realised)")
    cal = pd.DataFrame(R["calibration"])
    st.dataframe(cal.round(4), hide_index=True, use_container_width=True)
    st.caption("Realised lifts vary a few points around target between random draws because conversion is a rare (~2.4%) event.")
    st.json(g, expanded=False)

# ------------------------------------------------------------------ Analyzer
with tabs[1]:
    st.subheader("Analyze any experiment (live: SRM, z-test, GPU Bayesian Monte Carlo, guardrail)")
    sc = st.selectbox("Preloaded scenario", list(SCENARIOS))
    s = SCENARIOS[sc]
    st.info(s["note"])
    a, b = st.columns(2)
    cc = a.number_input("Control conversions", 0, 10_000_000, s["cc"], key=f"cc{sc}")
    nc = a.number_input("Control visitors", 1, 100_000_000, s["nc"], key=f"nc{sc}")
    tc = b.number_input("Treatment conversions", 0, 10_000_000, s["tc"], key=f"tc{sc}")
    nt = b.number_input("Treatment visitors", 1, 100_000_000, s["nt"], key=f"nt{sc}")
    alpha = st.slider("Significance level", 0.001, 0.10, 0.05, 0.001)
    can_c, can_t = st.columns(2)
    cancel_c = can_c.number_input("Control cancellation rate", 0.0, 1.0, s["cancel_c"], 0.01, key=f"kc{sc}")
    cancel_t = can_t.number_input("Treatment cancellation rate", 0.0, 1.0, s["cancel_t"], 0.01, key=f"kt{sc}")
    srm = srm_check([nc, nt], [1, 1])
    z = two_proportion_ztest(int(cc), int(nc), int(tc), int(nt), alpha)
    bay = beta_binomial_ab(int(cc), int(nc), int(tc), int(nt))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relative lift", f"{z['relative_lift'] * 100:+.1f}%")
    m2.metric("p-value", f"{z['p_value']:.2e}")
    m3.metric("P(treatment > control)", f"{bay['prob_treatment_beats_control']:.3f}")
    m4.metric("Expected loss if shipped", f"{bay['expected_loss_choose_treatment'] * 100:.4f} pp")
    guard_ok = (cancel_t - cancel_c) <= 0.06
    if srm["alert"]:
        st.error(f"DO NOT SHIP: SRM detected (chi2={srm['chi2']:.1f}, p={srm['p_value']:.1e}). Fix assignment before reading any lift.")
    elif not guard_ok:
        st.error(f"DO NOT SHIP: cancellations up {(cancel_t - cancel_c) * 100:.1f} pp (limit 6 pp).")
    elif z["p_value"] < alpha and z["diff"] > 0:
        st.success("SHIP: significant positive lift and guardrails pass.")
    else:
        st.warning("INCONCLUSIVE: keep collecting data.")
    gc, gt = posterior_density_grid(int(cc), int(nc)), posterior_density_grid(int(tc), int(nt))
    fig = go.Figure()
    fig.add_scatter(x=gc[0], y=gc[1], name="control", fill="tozeroy", line_color=GREY)
    fig.add_scatter(x=gt[0], y=gt[1], name="treatment", fill="tozeroy", line_color=BLUE)
    fig.update_layout(title="Posterior conversion-rate distributions", xaxis_title="conversion rate", height=330, margin=dict(t=50, b=30))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Monte Carlo on {bay['device']} with {bay['n_samples']:,} samples. Difference 95% HDI: "
               f"[{bay['diff_hdi95'][0] * 100:+.3f}, {bay['diff_hdi95'][1] * 100:+.3f}] pp")

# ------------------------------------------------------------------ Frequentist & CUPED
with tabs[2]:
    st.subheader("CUPED variance reduction (theta = Cov(Y,X)/Var(X), computed on GPU)")
    rows = []
    for name, tag, label in [("hero_visual", "cuped", "Hero CTR (X = historical CTR)"), ("risk_transparency", "cuped", "Risk CVR (X = historical CVR)"),
                             ("scarcity_cue", "cuped", "Scarcity CVR (X = historical CVR)"), ("risk_transparency", "cuped_net_revenue", "Net revenue/session (X = historical CVR)")]:
        c = R["frequentist"][name][tag]
        rows.append({"Metric": label, "theta": round(c["theta"], 3), "Variance reduction": pct(c["variance_reduction"], 2),
                     "CI width ratio": round(c["ci_width_ratio"], 4), "p (raw)": f"{c['raw']['p_value']:.2e}", "p (CUPED)": f"{c['cuped']['p_value']:.2e}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("CUPED helps most when the pre-experiment covariate predicts the outcome. Rare outcomes like bookings (~2.4%) gain little; click-through gains more.")
    rv = R["frequentist"]["risk_transparency"]
    c1, c2 = st.columns(2)
    c1.markdown("**Net revenue per session (Welch t-test)**")
    c1.json(rv["net_revenue_welch"])
    c2.markdown("**Mann-Whitney U (robust to heavy tails)**")
    c2.json(rv["net_revenue_mannwhitney"])
    st.image(str(ROOT / "outputs" / "plots" / "cuped_ci.png")) if (ROOT / "outputs" / "plots" / "cuped_ci.png").exists() else None

# ------------------------------------------------------------------ Sequential
with tabs[3]:
    sq = R["sequential"]
    st.subheader("mSPRT: always-valid p-values allow continuous peeking")
    fig = go.Figure()
    fig.add_scatter(x=sq["msprt_ab"]["n"], y=sq["msprt_ab"]["always_valid_p"], name="A/B (risk removal)", line=dict(color=BLUE, width=3))
    fig.add_scatter(x=sq["msprt_aa"]["n"], y=sq["msprt_aa"]["always_valid_p"], name="A/A (shuffled)", line=dict(color=GREY, width=3))
    fig.add_hline(y=0.05, line_dash="dash", line_color=RED)
    fig.update_yaxes(type="log", title="always-valid p")
    fig.update_xaxes(title="sessions per arm")
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"A/B stops at **{sq['msprt_ab']['stop_n']:,}** sessions/arm; A/A stopped: **{sq['msprt_aa']['stopped']}**")
    ps = sq["peeking_simulation"]
    c1, c2 = st.columns(2)
    c1.metric(f"Naive z-test, {ps['n_peeks']} peeks: false-positive rate", pct(ps["naive_peeking_fpr"], 1), f"nominal {pct(ps['nominal_alpha'], 0)}", delta_color="off")
    c2.metric("mSPRT false-positive rate", pct(ps["msprt_fpr"], 1), f"nominal {pct(ps['nominal_alpha'], 0)}", delta_color="off")
    st.markdown("**O'Brien-Fleming alpha spending (5 looks)**")
    of = sq["obrien_fleming"]
    st.dataframe(pd.DataFrame({"information": of["information_fraction"], "alpha spent": of["alpha_spent"],
                               "cumulative alpha": of["cumulative_alpha"], "|z| boundary": of["z_boundary_approx"]}).round(5),
                 hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ Multiple testing
with tabs[4]:
    mt = R["multiple_testing"]
    st.subheader(f"{mt['n_tests']:,} concurrent tests ({mt['n_true_effects']} contain a real effect)")
    al = st.slider("Target alpha / FDR", 0.01, 0.20, 0.05, 0.01, key="mt_alpha")
    p, e, truth = np.array(mt["p_values"]), np.array(mt["e_values"]), np.array(mt["is_true_effect"])
    meth = {"Uncorrected": p < al, "Holm-Bonferroni": holm_bonferroni(p, al), "Benjamini-Hochberg": benjamini_hochberg(p, al), "e-BH (e-values)": e_bh(e, al)}
    rows = [{"Method": k, "Rejections": int(v.sum()), "True": int((v & truth).sum()), "False": int((v & ~truth).sum()),
             "Empirical FDR": pct((v & ~truth).sum() / max(v.sum(), 1), 1), "Power": pct((v & truth).sum() / truth.sum(), 1)} for k, v in meth.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    fig = go.Figure()
    fig.add_histogram(x=p[~truth], name="true null", marker_color=GREY, nbinsx=30)
    fig.add_histogram(x=p[truth], name="true effect", marker_color=BLUE, nbinsx=30)
    fig.update_layout(barmode="stack", title="p-value distribution", xaxis_title="p-value", height=330)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ Bayesian
with tabs[5]:
    st.subheader("Beta-Binomial posteriors (GPU Monte Carlo)")
    rows = []
    for name in ("hero_visual", "risk_transparency", "scarcity_cue"):
        b = R["bayesian"][name]
        rows.append({"Experiment": name, "P(T>C)": round(b["prob_treatment_beats_control"], 4),
                     "Expected loss (ship T)": f"{b['expected_loss_choose_treatment']:.6f}",
                     "Rel. lift (mean)": pct(b["relative_lift_mean"], 1),
                     "Lift 95% HDI": f"[{b['relative_lift_hdi95'][0] * 100:.1f}%, {b['relative_lift_hdi95'][1] * 100:.1f}%]"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    h = R["bayesian"]["hierarchical_risk"]
    st.subheader("Hierarchical model: risk-removal effect by segment (log-odds)")
    fig = go.Figure()
    segs = [x["segment"] for x in h["segments"]]
    fig.add_scatter(x=[x["pooled_mean"] for x in h["segments"]], y=segs, mode="markers", name="partial pooling",
                    marker=dict(color=BLUE, size=11),
                    error_x=dict(type="data", symmetric=False, array=[x["pooled_ci_high"] - x["pooled_mean"] for x in h["segments"]],
                                 arrayminus=[x["pooled_mean"] - x["pooled_ci_low"] for x in h["segments"]]))
    fig.add_scatter(x=[x["unpooled_estimate"] for x in h["segments"]], y=segs, mode="markers", name="unpooled",
                    marker=dict(color=GREY, size=9, symbol="square"),
                    error_x=dict(type="data", array=[1.96 * x["unpooled_se"] for x in h["segments"]]))
    fig.update_layout(height=360, xaxis_title="effect on booking (log-odds)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Global effect {h['global_effect_mean']:.3f}; between-segment tau {h['between_segment_tau_mean']:.3f}. "
               "Partial pooling shrinks noisy segment estimates toward the global effect.")

# ------------------------------------------------------------------ Bandits
with tabs[6]:
    bd = R["bandits"]
    st.subheader("Contextual bandits for hero + copy routing")
    fig = go.Figure()
    for (name, v), col in zip(bd["policies"].items(), [GREY, AMBER, BLUE, GREEN]):
        fig.add_scatter(x=bd["rounds"], y=v["cumulative_regret"], name=f"{name} ({v['final_regret']:.0f})", line=dict(color=col, width=3))
    fig.update_layout(xaxis_title="sessions routed", yaxis_title="cumulative pseudo-regret", height=380)
    st.plotly_chart(fig, use_container_width=True)
    rows = [{"Policy": k, "Expected conversion": pct(v["expected_conversion"], 3), "Final regret": round(v["final_regret"], 1),
             **{f"share: {a}": f"{s / max(sum(v['arm_share_last_20pct']), 1) * 100:.0f}%" for a, s in zip(bd["arms"], v["arm_share_last_20pct"])}}
            for k, v in bd["policies"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Oracle conversion {pct(bd['oracle_conversion'], 3)}; uniform {pct(bd['uniform_conversion'], 3)}. With rare conversions and one dominant arm, "
               "context-free Thompson sampling can match or beat contextual policies; context pays off when effects differ more across segments.")

# ------------------------------------------------------------------ Uplift
with tabs[7]:
    task = st.radio("Treatment", ["risk", "risk_plus_scarcity"], horizontal=True, format_func=lambda x: "Risk removal" if x == "risk" else "Risk removal + Scarcity")
    cz = R["causal"][task]
    rows = [{"Model": k, "Corr w/ true effect": round(v["corr_with_true_tau"], 3), "PEHE": round(v["pehe"], 4), "AUUC (true tau)": round(v["auuc_true_tau"], 1),
             "AUUC (observed)": round(v["auuc"], 1), "Qini": round(v["qini_coefficient"], 1), "Uplift@20%": pct(v["uplift_at_20"], 2),
             "Uplift@30%": pct(v["uplift_at_30"], 2), "Fit (s)": v["fit_seconds"]} for k, v in cz.items() if not k.startswith("_") and "pehe" in v]
    st.dataframe(pd.DataFrame(rows).sort_values("Corr w/ true effect", ascending=False), hide_index=True, use_container_width=True)
    ro, rr = cz["_oracle"], cz["_random_baseline"]
    st.caption(f"Reference: random targeting AUUC(observed) {rr['auuc']:.1f}, oracle {ro['auuc']:.1f}. Observed-outcome AUUC/Qini are noisy at ~3% conversion; "
               "the 'true tau' columns use the simulator's ground truth and are the reliable comparison.")
    fig = go.Figure()
    for k, v in cz.items():
        if not k.startswith("_") and "curve" in v:
            fig.add_scatter(x=v["curve"]["x"], y=v["curve"]["qini"], name=k, mode="lines")
    fig.update_layout(title="Qini curves", xaxis_title="fraction targeted", yaxis_title="incremental bookings", height=400)
    st.plotly_chart(fig, use_container_width=True)
    model = st.selectbox("Segment-level effect for model", [k for k in cz if not k.startswith("_") and "by_segment" in cz[k]],
                         index=[k for k in cz if not k.startswith("_") and "by_segment" in cz[k]].index(cz["_best_model"]))
    seg = pd.DataFrame(cz[model]["by_segment"])
    fig = go.Figure()
    fig.add_bar(x=seg["segment"], y=seg["true"] * 100, name="ground truth", marker_color=GREY)
    fig.add_bar(x=seg["segment"], y=seg["pred"] * 100, name=model, marker_color=BLUE)
    fig.update_layout(barmode="group", yaxis_title="lift in booking probability (pp)", height=340)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ Interactions
with tabs[8]:
    ia = R["interaction"]
    ad, gd = ia["additivity"], ia["guardrail"]
    st.subheader("Does urgency + safety compound?")
    names = ["Neither", "Risk only", "Scarcity only", "Both"]
    vals = [ad["cvr"][k] * 100 for k in ("neither", "risk_only", "scarcity_only", "both")]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[GREY, BLUE, AMBER, GREEN], text=[f"{v:.2f}%" for v in vals], textposition="outside"))
    fig.add_hline(y=ad["predicted_both_additive"] * 100, line_dash="dash", annotation_text="additive prediction")
    fig.update_layout(yaxis_title="conversion rate (%)", height=360)
    st.plotly_chart(fig, use_container_width=True)
    lo, hi = ad["interaction_ratio_ci"]
    sig = lo > 1
    st.write(f"Interaction ratio **{ad['interaction_ratio']:.2f}** (95% CI {lo:.2f} to {hi:.2f}). "
             f"{'Significant synergy.' if sig else 'No statistically significant synergy beyond independent multiplicative effects at this sample size.'} "
             f"The combined cell can still exceed the additive prediction, which multiplicative effects produce on their own.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cancellation rate (both vs neither)", pct(gd["cancel_rate_both"], 1), f"{gd['cancel_delta'] * 100:+.1f} pp", delta_color="inverse")
    c2.metric("Net revenue / session", f"${gd['net_rev_per_session_both']:.2f}", f"{gd['net_revenue_delta']:+.2f} USD")
    c3.metric("Guardrails", "PASS" if gd["cancel_guardrail_ok"] and gd["net_revenue_positive"] else "FAIL")
    terms = pd.DataFrame(ia["booking_model"]["terms"])
    terms["significant"] = terms["p_value"] < 0.05
    st.markdown("**Logit on bookings: main effects and interactions (R=risk, S=scarcity, H=hero)**")
    st.dataframe(terms.round(4), hide_index=True, use_container_width=True)
    st.markdown("**Logit on cancellations (given booked)**")
    st.dataframe(pd.DataFrame(ia["cancellation_model"]["terms"]).round(4), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ End-to-end flow
with tabs[9]:
    render_e2e(R)
