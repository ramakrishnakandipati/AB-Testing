"""Streamlit dashboard: HMA Resort - Intent-Aligned Send Time Optimization & Behavioural Triggers.

    streamlit run app/streamlit_app.py

Tabs: 1 Executive Readout | 2 STO Scheduler Simulator | 3 Temporal Explorer | 4 Statistics Deep-Dive | 5 Bandits & Survival |
6 Causal ML & Fatigue Policy | 7 End-to-End Flow.  All numbers come from outputs/results_summary.json (run `python run_all.py` first); the simulator calls the
same functions as the FastAPI endpoints.  Everything shown is a SIMULATION calibrated to the stated benchmark figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api.main as A  # noqa: E402
from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
st.set_page_config(page_title="HMA Resort - Intent-Aligned STO", page_icon=None, layout="wide")

SHORT = {D.LEISURE: "Leisure Stay Offers", D.FNB: "F&B and Spa local offers", D.TRIGGER: "Booking-recovery trigger"}
EMAIL_COPY = {
    D.LEISURE: ("Your Wednesday planning window: a stay at HMA Resort, held for you", "Midweek is when travellers plan the next getaway - an offer timed for the decision you are making now."),
    D.FNB: ("This weekend at HMA: a table and a spa hour, reserved for you", "A short-window offer for guests nearby - it lands midweek, while weekend plans are still open."),
    D.TRIGGER: ("Your booking is still waiting - complete it in two minutes", "Sent within the hour of abandonment, while intent is still high."),
}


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


def pct(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def table(rows: list[dict] | pd.DataFrame, **kw) -> None:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True, height=min(35 * (len(df) + 1) + 3, 1100), **kw)


def notes(items: list[str] | None) -> None:
    for n in items or []:
        st.caption("- " + n)


R = results()
if not R:
    st.error("outputs/results_summary.json not found. Run `python run_all.py` (or `python -m src.evaluation.benchmark_runner`) first.")
    st.stop()
ST = serving()

# ---------------------------------------------------------------------------------------------------------------
# header
# ---------------------------------------------------------------------------------------------------------------
st.title("HMA Resort - Intent-Aligned Send Time Optimization & Behavioural Triggers")
st.caption("Intent-aligned send windows and event-driven recovery triggers replace the uniform Thursday-10:00 batch. "
           "SIMULATED data calibrated to the stated benchmark figures - not real HMA Resort data.")
tabs = st.tabs(["1 Executive Readout", "2 STO Scheduler Simulator", "3 Temporal Explorer", "4 Statistics Deep-Dive", "5 Bandits & Survival",
                "6 Causal ML & Fatigue Policy", "7 End-to-End Flow"])

# ---------------------------------------------------------------------------------------------------------------
# 1 executive
# ---------------------------------------------------------------------------------------------------------------
with tabs[0]:
    A_ = R["arms"]
    for s, ttl in ((D.LEISURE, "Leisure Stay Offers - Wednesday window vs the Thursday-10:00 batch"),
                   (D.FNB, "F&B and Spa local offers - Tuesday + Wednesday window vs the Thursday-10:00 batch"),
                   (D.TRIGGER, "Behavioural booking-recovery trigger (within 1 hour) vs the Thursday batch")):
        c, p = A_[s]["control"], A_[s]["peak"]
        st.subheader(ttl)
        m = st.columns(5)
        m[0].metric("Open rate", pct(p["open_rate"], 1), f"{100 * (p['open_rate'] - c['open_rate']):+.1f} pts vs {pct(c['open_rate'], 1)}")
        m[1].metric("CTOR (clicks / opens)", pct(p["ctor"], 1), f"{100 * (p['ctor'] - c['ctor']):+.1f} pts vs {pct(c['ctor'], 1)}")
        m[2].metric("Conversion rate", pct(p["conversion_rate"]), f"x{p['conversion_rate'] / c['conversion_rate']:.2f} vs {pct(c['conversion_rate'])}")
        m[3].metric("Revenue per email", f"${p['rpe_usd']:.2f}", f"x{p['rpe_usd'] / c['rpe_usd']:.2f} vs ${c['rpe_usd']:.2f}")
        m[4].metric("Unsubscribe rate", pct(p["unsub_rate"]), f"-{100 * A_[s]['unsub_reduction_peak']:.0f}% vs {pct(c['unsub_rate'])}", delta_color="inverse")
    st.divider()
    st.subheader("Headline claims, checked")
    cc = pd.DataFrame(R["claims_check"])
    cc["result"] = cc.status
    cc["observed"] = cc.observed.map(lambda v: f"{v:.4f}" if isinstance(v, float) else (str(v) if not isinstance(v, int) else str(v)))
    cc["95% interval"] = cc.ci.map(lambda v: "" if not v else f"{v[0]:.3f} - {v[1]:.3f}")
    cc["target"] = cc.target.astype(str)
    table(cc[["result", "claim", "target", "observed", "95% interval", "note"]])
    st.caption("SHORTFALL rows are readings of the brief's '>3.3x' that the data do not clear: at the brief's own figures the trigger's conversion multiple is "
               "3.31x vs Leisure Wednesday and 2.6x vs F&B Tue+Wed, and its RPE multiple is 3.28x vs Leisure Wednesday. "
               "The F&B 'CTOR > 12%' is a point-estimate claim: its 95% interval includes 12%.")
    img("04_trigger_vs_batch.png")
    img("01_leisure_day_of_week.png")
    img("02_fnb_day_of_week.png")
    st.subheader("Calibration to the integer count")
    cal = pd.DataFrame(R["calibration"])
    cal["observed"], cal["target"] = cal.observed.round(5), cal.target.round(5)
    table(cal[["stream", "cell", "metric", "observed", "target", "n_den", "assumed", "passed"]])
    st.info("Targets marked 'assumed' in config/experiment_config.yaml (F&B open and conversion control, every trigger-batch control rate, unsubscribe baselines, "
            "non-peak days, dayparts, lag decay) were not part of the brief.")

# ---------------------------------------------------------------------------------------------------------------
# 2 STO scheduler simulator
# ---------------------------------------------------------------------------------------------------------------
FIELDS = ["guest_segment", "campaign_stream", "distance_to_resort_miles", "decision_horizon_days", "historical_open_rate", "historical_ctor",
          "pre_campaign_rpe_usd", "contacts_last_30d", "past_stays_count", "days_since_last_stay", "cart_value_usd", "preferred_open_day",
          "preferred_open_daypart"]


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
    left, right = st.columns([1, 1.45])
    with left:
        st.markdown("**Guest CRM profile (pre-campaign)**")
        g1, g2 = st.columns(2)
        seg = g1.selectbox("Guest segment", D.SEGMENTS, key="w_guest_segment")
        stream = g2.selectbox("Email stream to plan", D.STREAMS, key="w_campaign_stream", format_func=lambda s: SHORT[s])
        dist = g1.number_input("Distance to resort (miles)", 5.0, 1500.0, key="w_distance_to_resort_miles", step=5.0)
        hor = g2.number_input("Decision horizon (days)", 1, 120, key="w_decision_horizon_days")
        hopen = g1.slider("Historical open rate", 0.0, 1.0, key="w_historical_open_rate")
        hctor = g2.slider("Historical CTOR", 0.0, 1.0, key="w_historical_ctor")
        prpe = g1.number_input("Historical revenue per email ($)", 0.0, 400.0, key="w_pre_campaign_rpe_usd", step=0.5)
        cont = g2.number_input("Emails received, last 30 days", 0, 30, key="w_contacts_last_30d")
        stays = g1.number_input("Past stays", 1, 12, key="w_past_stays_count")
        dsl = g2.number_input("Days since last stay", 10, 1500, key="w_days_since_last_stay")
        cart = g1.number_input("Abandoned cart value ($)", 0.0, 6000.0, key="w_cart_value_usd", step=50.0)
        pday = g2.selectbox("Usually opens on", ["None"] + D.DAYS, key="w_preferred_open_day")
        ppart = g1.selectbox("Usually opens in the", ["None"] + D.DAYPARTS, key="w_preferred_open_daypart")
    guest = S.GuestFeatures(guest_segment=seg, campaign_stream=stream, distance_to_resort_miles=dist, decision_horizon_days=hor, historical_open_rate=hopen,
                            historical_ctor=hctor, pre_campaign_rpe_usd=prpe, contacts_last_30d=cont, past_stays_count=stays, days_since_last_stay=dsl,
                            cart_value_usd=cart, preferred_open_day=pday, preferred_open_daypart=ppart)
    opt = up = None
    try:
        opt, up = A.optimize_send_time(guest), A.predict_uplift(guest)
    except Exception as e:                                                       # artifacts missing
        right.error(f"Serving artifacts unavailable: {e}")
    if opt and up:
        with right:
            hc = opt.horizon_cluster
            own_day, own_part = hc.get("guest_history_day"), hc.get("guest_history_daypart")
            usual = (f"{own_day} {own_part.lower()}" if own_day not in (None, "None") and own_part not in (None, "None") else
                     f"{hc.get('preferred_day', '?')} {str(hc.get('preferred_daypart', '')).lower()} (timing cluster)")
            st.markdown(f"**Decision-horizon profile: {hc.get('label', hc.get('decision_horizon_class', ''))}** - usually opens {usual}")
            if stream == D.TRIGGER and opt.trigger:
                lag = opt.trigger.get("recommended_lag_minutes")
                st.success(f"Send an event-driven recovery email **{lag} minutes** after abandonment (the recovery window closes fast: see tab 5).")
            else:
                rs, th = opt.recommended_slot, opt.thursday_baseline
                m = st.columns([1.5, 1, 1, 1])
                m[0].metric("Best send slot", rs.slot, f"vs {th.slot} (the uniform batch)")
                m[1].metric("Expected open rate", pct(rs.expected_open_rate, 1), f"{100 * (rs.expected_open_rate - th.expected_open_rate):+.1f} pts")
                m[2].metric("Expected CTOR", pct(rs.expected_ctor, 1), f"{100 * (rs.expected_ctor - th.expected_ctor):+.1f} pts")
                m[3].metric("RPE index vs Thursday", f"{opt.expected_rpe_gain_vs_thursday_pct:+.0f}%" if opt.expected_rpe_gain_vs_thursday_pct is not None else "n/a")
                surf = pd.DataFrame(opt.surface_open_by_slot, index=D.DAYS, columns=D.DAYPARTS)
                st.markdown("**Expected open rate by send slot**")
                st.dataframe(surf.style.format("{:.1%}").background_gradient(cmap="Blues", axis=None), width="stretch", height=300)
                table([{"rank": i + 1, "slot": t.slot, "expected open": pct(t.expected_open_rate, 1), "expected CTOR": pct(t.expected_ctor, 1)} for i, t in enumerate(opt.top_slots)])
            m = st.columns(3)
            m[0].metric("Uplift of the STO policy on RPE", f"${up.cate_rpe_usd:+.2f} / email")
            m[1].metric("Unsubscribe uplift", f"{100 * up.cate_unsubscribe:+.2f} pts", delta_color="inverse")
            m[2].metric("Net value of sending", f"${up.net_value_usd:+.2f}")
            st.markdown(f"**Decision:** `{up.action}` &nbsp;|&nbsp; {up.segment_note}")
            subj, body = EMAIL_COPY[stream]
            when = (f"{opt.trigger.get('recommended_lag_minutes')} minutes after abandonment" if stream == D.TRIGGER and opt.trigger
                    else f"{opt.recommended_slot.day} {opt.recommended_slot.daypart.lower()}")
            st.markdown(f"""<div style="border:1px solid #c2c2c2;border-radius:8px;padding:14px 18px;margin-top:8px">
<div style="color:#666;font-size:12px">Email preview - {SHORT[stream]}</div>
<div style="font-size:18px;font-weight:600;margin:4px 0">{subj}</div>
<div style="font-size:14px">{body}</div>
<div style="color:#666;font-size:12px;margin-top:8px">Scheduled: <b>{when}</b>. {opt.trigger.get('note') if stream == D.TRIGGER and opt.trigger else opt.note}</div></div>""", unsafe_allow_html=True)
    st.divider()
    st.subheader("Campaign read-out (same function as POST /analyze-schedule)")
    pname = st.selectbox("Campaign preset", list(CAMPAIGN_PRESETS))
    req = S.AnalyzeScheduleRequest(**CAMPAIGN_PRESETS[pname])
    out = A.analyze_schedule(req)
    (st.success if out.verdict.startswith("PASS") else st.warning)(out.verdict)
    table([{"metric": m.metric, "Thursday batch": f"{m.rate_control:.4f}", "treatment window": f"{m.rate_treatment:.4f}",
            "relative lift": None if m.relative_lift is None else f"{100 * m.relative_lift:+.1f}%",
            "95% CI of lift": "" if None in m.lift_ci else f"{100 * m.lift_ci[0]:+.1f}% to {100 * m.lift_ci[1]:+.1f}%", "p-value": f"{m.p_value:.2g}",
            "P(treatment better), Bayes": round(m.p_treatment_better_bayes, 4), "significant": m.significant} for m in out.metrics])
    st.json({"guardrails": out.guardrails, "benchmark_check": out.benchmark_check}, expanded=False)

# ---------------------------------------------------------------------------------------------------------------
# 3 temporal explorer
# ---------------------------------------------------------------------------------------------------------------
with tabs[2]:
    if "temporal_clusters" not in R or "send_window_scorer" not in R:
        st.error("A Stage 1 module did not run - see results_summary.json errors.")
    else:
        st.subheader("Stage 1 - guest decision-horizon clusters (unsupervised, GPU) and the send-window surface")
        tc = R["temporal_clusters"]
        mm = tc["methods"][tc["best_method"]]
        st.markdown(f"Horizon clustering by **{tc['best_method']}** (k = {tc['k']}, silhouette {mm['silhouette']:.3f}); ARI vs the CRM segment (evaluation only) "
                    f"**{mm.get('ari_vs_segment', float('nan')):.2f}**, NMI {mm.get('nmi_vs_segment', float('nan')):.2f}.")
        table([{"cluster": p["label"], "guests": p["n"], "mean horizon (days)": round(p["mean_decision_horizon_days"], 1), "mean distance (mi)": round(p["mean_distance_miles"]),
                "usually opens": f"{p.get('preferred_day', '')} {str(p.get('preferred_daypart', '')).lower()}", "open rate, Thursday batch": pct(p["open_control"], 1),
                "open rate, randomised STO": pct(p["open_treated"], 1), "RPE batch": f"${p['rpe_control']:.2f}", "RPE STO": f"${p['rpe_treated']:.2f}"} for p in tc["profile"]])
        img("09_horizon_clusters.png")
        tim = tc.get("timing_clusters")
        if tim and tim.get("profile"):
            st.markdown("**Timing clusters** (preferred day / daypart - a separate clustering of the open-timing history):")
            table([{"cluster": p.get("name", p.get("label")), "guests": p["n"], "usually opens": f"{p.get('preferred_day', '')} {str(p.get('preferred_daypart', '')).lower()}",
                    "open rate, Thursday batch": pct(p.get("open_control"), 1), "open rate, randomised STO": pct(p.get("open_treated"), 1)} for p in tim["profile"]])
        notes(tc.get("notes"))
        st.divider()
        sw = R["send_window_scorer"]
        st.markdown("**Send-window surface: expected open rate for each of the 28 slots** (model trained on the randomised-slot emails vs the simulator's truth)")
        s_sel = st.radio("Stream", [D.LEISURE, D.FNB], format_func=lambda s: SHORT[s], horizontal=True, key="tc_stream")
        hm = sw["heatmaps"][s_sel]
        c1, c2 = st.columns(2)
        for col, key, ttl in ((c1, "open", "Model prediction"), (c2, "true_open", "Simulator truth")):
            col.markdown(f"**{ttl}**")
            col.dataframe(pd.DataFrame(hm[key], index=D.DAYS, columns=D.DAYPARTS).style.format("{:.1%}").background_gradient(cmap="Blues", axis=None), width="stretch", height=300)
        ev = sw["surface_eval"]
        rows = []
        for s in (D.LEISURE, D.FNB):
            e = ev[s]["open"]["treated_oof"]
            for k, lab in (("personalised", "Per-guest model"), ("global_stream_mean", "One best slot for every guest"), ("random_slot", "Random slot"), ("control_thursday_10", "Thursday 10:00")):
                rows.append({"stream": SHORT[s], "policy": lab, "top-1 slot hit rate": round(e[k].get("top1_hit", float("nan")), 3), "top-3 hit rate": round(e[k].get("top3_hit", float("nan")), 3),
                             "open-rate regret vs best slot (pts)": round(100 * e[k]["regret_abs"], 2)})
        table(rows)
        img("07_send_window_surface.png")
        img("08_send_window_scorer_accuracy.png")
        img("03_daypart_heatmaps.png")
        notes(sw.get("notes"))
# ---------------------------------------------------------------------------------------------------------------
# 4 statistics
# ---------------------------------------------------------------------------------------------------------------
def _metric_rows(m: dict) -> list[dict]:
    """One row per metric from a hypothesis_tests comparison block (rates, the CTOR ratio metric and RPE have different shapes)."""
    rows = []
    for key, lab in (("open_rate", "Open rate"), ("ctor", "CTOR (clicks / opens, delta method)"), ("conversion_rate", "Conversion rate"), ("unsub_rate", "Unsubscribe rate"),
                     ("rpe", "Revenue per email ($)")):
        x = m[key]
        if key == "rpe":
            c, t, ci, rl = x["mean_control"], x["mean_treated"], x["diff_ci"], x["rel_lift"]
        elif key == "ctor":
            c, t, ci, rl = x["control"]["ratio"], x["treated"]["ratio"], x["diff_ci"], x["rel_lift"]
        else:
            c, t, ci, rl = x["control"]["rate"], x["treated"]["rate"], x["diff_ci"], x["rel_lift"]
        f = "{:.2f}" if key == "rpe" else "{:.4f}"
        rows.append({"metric": lab, "Thursday batch": f.format(c), "treatment": f.format(t), "difference": f.format(x["diff"]),
                     "95% CI of difference": f"{f.format(ci[0])} to {f.format(ci[1])}", "relative lift": f"{100 * rl:+.1f}%", "p-value": f"{x['p_value']:.2g}"})
    return rows


with tabs[3]:
    if not all(k in R for k in ("frequentist_tests", "variance_reduction", "sequential", "multiple_testing", "bayesian", "bayesian_hierarchical")):
        st.error("A statistics stage did not run - see results_summary.json errors.")
    else:
        st.subheader("Stage 2 - frequentist: ratio metrics, variance reduction, sequential testing, multiplicity")
        ft = R["frequentist_tests"]
        s_pick = st.radio("Stream", D.STREAMS, format_func=lambda s: SHORT[s], horizontal=True)
        which = st.radio("Treatment cell", ["peak", "all_treated"], format_func=lambda k: "Aligned peak window" if k == "peak" else "All randomised treated emails", horizontal=True)
        table(_metric_rows(ft["streams"][s_pick]["comparisons"][which]["metrics"]))
        img("15_ratio_intervals.png")
        st.markdown("**F&B CTOR above 12%:** a point-estimate claim, not an established one")
        fc = ft["streams"][D.FNB]["claims"]
        table([{"cell": k.replace("_", " "), "CTOR": round(fc[k]["ratio"], 4), "95% CI": f"{fc[k]['ci_two_sided'][0]:.3f} - {fc[k]['ci_two_sided'][1]:.3f}",
                "one-sided p vs 12%": round(fc[k]["p_one_sided_gt_threshold"], 3), "lower bound > 12%": fc[k]["lower_bound_exceeds_threshold"], "opens": fc[k]["n_opens"]}
               for k in ("Tuesday", "Wednesday", "Tue_Wed_pooled")])
        notes(ft.get("notes"))
        st.divider()
        st.markdown("**Variance reduction on the RPE effect (CUPED / CUPAC)**")
        vr = R["variance_reduction"]["streams"]
        table([{"stream": SHORT[s], "cell": cmp_, "naive CI width": round(vr[s][cmp_]["naive"]["ci_width"], 2),
                "CUPED": f"{vr[s][cmp_]['cuped']['variance_reduction_pct']:.1f}%", "CUPAC": f"{vr[s][cmp_]['cupac']['variance_reduction_pct']:.1f}%",
                "CUPAC + CUPED": f"{vr[s][cmp_]['cupac_cuped']['variance_reduction_pct']:.1f}%", "corr(pre-RPE, RPE)": round(vr[s][cmp_]["correlation_with_rpe"], 3)
                if not isinstance(vr[s][cmp_]["correlation_with_rpe"], dict) else None} for s in D.STREAMS for cmp_ in ("peak", "all_treated")])
        img("12_variance_reduction.png")
        notes(R["variance_reduction"].get("notes"))
        st.divider()
        st.markdown("**Sequential testing over the 21-day window (mSPRT, O'Brien-Fleming) and an A/A peeking study**")
        sq = R["sequential"]
        table([{"stream": SHORT[s], "naive daily z-test stops": sq["streams"][s]["stop_day"]["naive"], "mSPRT stops": sq["streams"][s]["stop_day"]["msprt"],
                "O'Brien-Fleming stops": sq["streams"][s]["stop_day"]["obf"]} for s in D.STREAMS])
        img("16_sequential_monitoring.png")
        notes(sq.get("notes"))
        st.divider()
        st.markdown("**Multiple testing across 7 days x 4 dayparts x 3 streams = 84 hypotheses**")
        mt = R["multiple_testing"]
        pr = mt["families"]["two_sided"]["procedures"]
        table([{"procedure": n, "discoveries": pr[k]["n_discoveries"], "false discoveries": pr[k]["false_discoveries"], "false-discovery proportion": round(pr[k]["fdp"], 3),
                "power": round(pr[k]["power"], 3)} for k, n in (("none", "No correction"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("bh", "Benjamini-Hochberg FDR"))])
        img("17_multiple_testing.png")
        notes(mt.get("notes"))
        st.divider()
        st.subheader("Stage 3 - Bayesian: Beta-Binomial, hurdle-LogNormal RPE and hierarchical pooling")
        bz = R["bayesian"]
        rows = []
        for s in D.STREAMS:
            mm = bz["streams"][s]["peak"]["metrics"]
            rows.append({"stream": SHORT[s], "P(open better)": round(mm["open_rate"]["p_treatment_better"], 4), "P(CTOR better)": round(mm["ctor"]["p_treatment_better"], 4),
                         "P(conversion better)": round(mm["conversion_rate"]["p_treatment_better"], 4), "P(unsubscribe lower)": round(mm["unsub_rate"]["p_treatment_better"], 4),
                         "P(RPE better)": round(mm["rpe"]["p_treatment_better"], 4), "RPE multiple": round(mm["rpe"]["multiple"]["mean"], 2) if isinstance(mm["rpe"]["multiple"], dict) else None})
        table(rows)
        mu = bz["multiples"]["trigger_peak_vs_leisure_peak"]
        st.caption(f"Trigger vs Leisure Wednesday: posterior P(RPE multiple > 3.3x) = {mu['rpe']['p_gt']['3.3']:.2f}, P(conversion multiple > 3.3x) = {mu['conversion']['p_gt']['3.3']:.2f} "
                   f"(HDI {mu['rpe']['hdi'][0]:.2f}-{mu['rpe']['hdi'][1]:.2f} for RPE): '>3.3x' is a coin-flip, not a finding.")
        pu = bz["pooled_unsub"]
        st.caption(f"Pooled unsubscribe reduction in the aligned cells: posterior mean {pct(pu['mean'], 1)}, 95% HDI {pct(pu['hdi'][0], 0)}-{pct(pu['hdi'][1], 0)}, P(>= 58%) = "
                   f"{pu['p_reduction_ge_claim']:.2f} - the -58% is a point estimate resting on few unsubscribes.")
        img("19_rpe_posteriors.png")
        notes(bz.get("notes"))
        img("18_hierarchical_pooling.png")
        notes(R["bayesian_hierarchical"].get("notes"))
# ---------------------------------------------------------------------------------------------------------------
# 5 bandits & survival
# ---------------------------------------------------------------------------------------------------------------
with tabs[4]:
    if "bandits" not in R:
        st.error("The bandit stage did not run - see results_summary.json errors.")
    else:
        b = R["bandits"]
        st.subheader("Stage 4 - contextual bandits route each guest to a (campaign type, day, daypart / trigger lag) action")
        v = b["holdout"]["value"]
        m = st.columns(5)
        m[0].metric("Thursday 10:00 batch", f"${v['thursday_batch']:.2f}")
        m[1].metric("Best learner (holdout)", f"${max(v[k] for k in v if k not in ('oracle', 'wednesday_for_all', 'thursday_batch', 'thursday_native_stream', 'random_eligible')):.2f}")
        m[2].metric("Best fixed window (hindsight)", f"${v['wednesday_for_all']:.2f}")
        m[3].metric("Oracle", f"${v['oracle']:.2f}")
        m[4].metric("Per-guest headroom over the fixed window", f"${b['holdout']['oracle_vs_wednesday_headroom_usd']:.2f}")
        rows = [{"policy": k, "holdout expected RPE": round(p["holdout_value"], 2), "% of oracle-vs-Thursday gap": round(p["pct_gap_oracle_vs_thursday_captured"], 1),
                 "% of headroom over best fixed window": round(p["pct_headroom_vs_wednesday_captured"], 1), "regret / email": round(p["mean_regret"], 2)}
                for k, p in b["policies"].items()]
        table(rows)
        img("10_bandit_policies.png")
        img("11_bandit_slot_choices.png")
        if b.get("long_run"):
            st.markdown("**Learning-budget sensitivity (long run)**")
            table([{"policy": k, "holdout value, 60k emails": round(b["holdout"]["value"].get(k, float("nan")), 2), "holdout value, long run": round(x, 2)}
                   for k, x in b["long_run"].get("holdout_value", {}).items()])
        ipw = b["ipw"]["all_treated_rows"]
        st.caption(f"Off-policy cross-check on the logged randomised emails: self-normalised IPW value ${ipw['snipw_value']['value']:.2f} "
                   f"[{ipw['snipw_value']['ci_low']:.2f}, {ipw['snipw_value']['ci_high']:.2f}] vs truth-surface value ${ipw['truth_surface_value']:.2f}.")
        notes(b.get("notes"))
    st.divider()
    if "survival" not in R:
        st.error("The survival stage did not run - see results_summary.json errors.")
    else:
        sv = R["survival"]
        st.subheader("Stage 5 - inbox open-decay and abandonment-recovery windows")
        od = sv["open_decay"]
        img("13_inbox_open_decay.png")
        table([{"stream": g["stream"], "group": g["group"], "open rate": round(g["open_rate"], 4), "median hours to open (openers)": g["median_time_to_open_h"],
                "opens within 1h": round(g["share_of_opens_within_1h"], 3), "within 4h": round(g["share_of_opens_within_4h"], 3),
                "within 24h": round(g["share_of_opens_within_24h"], 3)} for g in od["groups"]])
        hr = od["cox"]["key_hazard_ratios"]
        st.caption(f"Cox PH (GPU): held-out C-index {od['cox']['c_index_test']:.3f}; discrete-time hazard network C-index {od['discrete_time']['c_index_test']:.3f}. "
                   f"Hazard ratio of opening, STO vs batch: {hr['deployment_mode']['hazard_ratio']:.2f} "
                   f"({hr['deployment_mode']['hr_lo']:.2f}-{hr['deployment_mode']['hr_hi']:.2f}).")
        ar = sv["abandonment_recovery"]
        img("14_abandonment_recovery.png")
        head = ar["headline"]
        st.markdown(f"**Pooled <= 1 h trigger conversion {pct(head['pooled_le_1h_conv_rate'])}** (95% CI {pct(head['pooled_ci'][0])}-{pct(head['pooled_ci'][1])}) vs "
                    f"{pct(head['batch_conv_rate'])} for the Thursday batch = {head['pooled_vs_batch_multiple']:.1f}x. "
                    f"The trigger effect halves by about {head['effect_half_life_lag_min'] / 60:.1f} hours of delay.")
        table([{"lag (min)": d["lag_min"], "conversion": round(d["conv_rate"], 4), "95% CI": f"{d['ci'][0]:.3f}-{d['ci'][1]:.3f}", "open rate": round(d["open_rate"], 3),
                "CTOR": round(d["ctor"], 3), "RPE $": round(d["rpe_usd"], 2), "x batch": round(d["multiple_of_batch"], 2)} for d in ar["decay"]])
        notes(sv.get("notes"))

# ---------------------------------------------------------------------------------------------------------------
# 6 causal ML & fatigue policy
# ---------------------------------------------------------------------------------------------------------------
with tabs[5]:
    if not all(k in R for k in ("meta_learners", "dml_forests", "deep_uplift", "fatigue_policy")):
        st.error("A Stage 6 module did not run - see results_summary.json errors.")
    else:
        ml, dm, du, fp = R["meta_learners"], R["dml_forests"], R["deep_uplift"], R["fatigue_policy"]
        tr = ml["truth"]
        st.subheader("Stage 6 - causal ML: who benefits from the intent-aligned send?")
        st.markdown(f"Treatment = the randomised STO policy vs the Thursday batch; outcome = revenue per email. True average effect per email: pooled **${tr['pooled']['ate_true']:.2f}** "
                    f"(trigger ${tr[D.TRIGGER]['ate_true']:.2f}, F&B ${tr[D.FNB]['ate_true']:.2f}, Leisure ${tr[D.LEISURE]['ate_true']:.2f}); the effect is positive for "
                    f"{100 * tr['pooled']['share_positive']:.0f}% of guests by design.")
        names = {"linear_s": "Ridge S-learner", "s_xgb": "S-learner (XGBoost GPU)", "t_xgb": "T-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)", "r_xgb": "R-learner (XGBoost GPU)",
                 "t_cat": "T-learner (CatBoost GPU)", "t_lgbm": "T-learner (LightGBM)", "x_lgbm": "X-learner (LightGBM)", "dml_linear": "EconML LinearDML", "dml_forest": "EconML CausalForestDML",
                 "tarnet": "TARNet (PyTorch GPU)", "dragonnet": "DragonNet (PyTorch GPU)"}
        blocks = {k: {"pooled": v["pooled"], **v["streams"]} for k, v in ml["learners"].items()}
        for grp in (dm, du):
            for k, v in grp["models"].items():
                blocks[k] = {"pooled": v["pooled"], **v["streams"]}
        rows = [{"model": names.get(k, k), "Qini (pooled)": round(b["pooled"]["qini_coef"], 3), "Spearman pooled": round(b["pooled"]["spearman"], 3),
                 "Spearman Leisure": round(b[D.LEISURE]["spearman"], 3), "Spearman F&B": round(b[D.FNB]["spearman"], 3), "Spearman trigger": round(b[D.TRIGGER]["spearman"], 3),
                 "ATE (doubly robust)": f"${b['pooled']['ate_dr']:.2f} [{b['pooled']['ate_dr_ci95'][0]:.2f}, {b['pooled']['ate_dr_ci95'][1]:.2f}]" if "ate_dr_ci95" in b["pooled"] else "",
                 "CI covers truth": b["pooled"].get("covers_true")} for k, b in sorted(blocks.items(), key=lambda kv: -kv[1]["pooled"]["qini_coef"])]
        table(rows)
        img("20_qini_curves.png")
        img("21_cate_model_comparison.png")
        st.caption(f"Deep nets vs the best meta-learner: paired-bootstrap difference in Qini {du['qini_diff_best_meta_minus_tarnet_bootstrap']}")
        notes(ml.get("notes"))
        notes(dm.get("notes"))
        notes(du.get("notes"))
        st.markdown("**Estimated vs true effect by guest segment** (best meta-learner, EconML forest)")
        table([{"stream": SHORT[r["campaign_stream"]], "segment": r["guest_segment"], "n": r["n"], "true CATE": round(r["true_cate"], 2), "observed uplift": round(r["observed_uplift"], 2),
                **{f"{names.get(k, k)}": round(v["est"], 2) for k, v in r["models"].items()}} for r in dm["cate_by_segment"]])
        st.divider()
        st.subheader("Fatigue / unsubscribe guardrail and the net-RPE policy")
        nm = {"send_everyone": "Send everyone (STO)", "top30_uplift": "Top 30% by uplift", "top50_uplift": "Top 50% by uplift", "top70_uplift": "Top 70% by uplift", "top90_uplift": "Top 90% by uplift",
              "net_rpe_optimal": "Net-RPE optimal", "fatigue_aware": "Fatigue-aware", "net_value_optimal": "Net-value optimal", "net_rpe_optimal_shrunk": "Net-RPE optimal (shrunk CATE)",
              "fatigue_aware_shrunk": "Fatigue-aware (shrunk CATE)", "net_value_optimal_shrunk": "Net-value optimal (shrunk CATE)", "oracle": "Oracle (true effects)"}
        prow = []
        for k, p in fp["policies"].items():
            pl = p["pooled"]
            prow.append({"policy": nm.get(k, k), "share of emails sent": pct(pl["share_sent"], 1), "gain vs send-everyone, truth ($ / 1,000)": round(pl["truth"]["gain_vs_send_all_per_1000"], 1),
                         "held-out IPW ($ / 1,000)": f"{pl['ipw']['gain_vs_send_all_per_1000']:.1f} [{pl['ipw']['gain_ci95'][0]:.0f}, {pl['ipw']['gain_ci95'][1]:.0f}]",
                         "unsubscribes avoided / 1,000": round(pl["truth"]["unsubs_avoided_vs_send_all_per_1000"], 2)})
        table(prow)
        img("22_fatigue_policy.png")
        sd = fp["sleeping_dogs"]
        st.caption(f"True 'sleeping dogs' (guests whose unsubscribe risk the STO send raises): {pct(sd['true_share']['pooled'], 1)} pooled; "
                   f"{pct(sd['economic_share']['pooled'], 1)} are economically net-negative to send to. The model's fatigue flag finds them with precision "
                   f"{sd['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['precision']:.2f} and recall {sd['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['recall']:.2f}.")
        notes(fp.get("notes"))
        st.markdown("**Serving model on the six presets** (same function as POST /predict-uplift)")
        prows = []
        for name, g in GUEST_PRESETS.items():
            try:
                u = A.predict_uplift(S.GuestFeatures(**g))
                prows.append({"preset": name, "uplift on RPE ($)": round(u.cate_rpe_usd, 2), "unsubscribe uplift (pts)": round(100 * u.cate_unsubscribe, 3),
                              "net value ($)": round(u.net_value_usd, 2), "action": u.action})
            except Exception as e:                                                   # noqa: BLE001
                prows.append({"preset": name, "action": f"unavailable: {e}"})
        table(prows)


# ---------------------------------------------------------------------------------------------------------------
# 7 end-to-end flow
# ---------------------------------------------------------------------------------------------------------------
def wrap(txt: str, w: int = 24, lines: int = 3) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(str(txt).replace('"', "'"), w)[:lines])


@st.cache_data(show_spinner=False)
def load_sends() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "email_sends.parquet")


@st.cache_data(show_spinner="Tracing the six scenarios through all thirteen analysis stages ...")
def run_scenarios() -> list[dict]:
    from src.flow import SCENARIOS, trace_scenario
    df = load_sends()
    return [trace_scenario(n, c, df, R) for n, c in SCENARIOS.items()]


@st.cache_data(show_spinner="Tracing six emails through the programme ...")
def run_journeys() -> list[tuple[str, dict, list[dict]]]:
    from src import flow as FL
    df = load_sends()
    return [(lbl, row.to_dict(), FL.journey_steps(df, row, R)) for lbl, row in FL.pick_journeys(df, R)]


with tabs[6]:
    from src import flow as FL
    if not (ROOT / "data" / "email_sends.parquet").exists():
        st.error("data/email_sends.parquet not found. Run `python data/synthetic_generator.py` (or `python run_all.py`) first.")
        st.stop()
    st.header("End-to-end flow")
    st.markdown("Two flows, each with two worked examples for every email stream (six in all). **Flow A** follows individual emails through the programme, stage by "
                "stage, beside the population rate of the same cell. **Flow B** pushes a whole send window through thirteen analysis stages with the metrics each "
                "stage's own method produces, ending in a ship / hold decision. Green = healthy / supports shipping, red = a miss (no outcome, an unsubscribe, a "
                "misaligned send, no significant lift), grey = not applicable.")
    st.subheader("Overall experiment metrics")
    arms = R["arms"]
    oc = st.columns(5)
    for col, s, ttl in zip(oc[:3], D.STREAMS, ("Leisure RPE (Wednesday)", "F&B RPE (Tue + Wed)", "Trigger RPE (<= 1 h)")):
        c_, p_ = arms[s]["control"], arms[s]["peak"]
        col.metric(ttl, f"${p_['rpe_usd']:.2f}", f"x{p_['rpe_usd'] / c_['rpe_usd']:.2f} vs batch ${c_['rpe_usd']:.2f}", delta_color="off", delta_arrow="off")
    pu = R["pooled_unsub"]
    oc[3].metric("Unsubscribes, aligned cells", f"-{100 * pu['reduction']:.0f}%", f"{pct(pu['control_rate'], 2)} -> {pct(pu['peak_rate'], 2)}", delta_color="off", delta_arrow="off")
    tot = sum(v["total_incremental_revenue_usd"] for v in R["incremental_value"].values())
    oc[4].metric("Incremental revenue", f"${tot / 1e6:.2f}M", "aligned windows vs the batch", delta_color="off", delta_arrow="off")
    st.table(pd.DataFrame(FL.global_metrics(R)).set_index("Metric"))
    st.markdown("**Metrics produced at each analysis stage (whole experiment)**")
    st.table(pd.DataFrame(FL.stage_metrics(R)).set_index("Stage"))

    st.subheader("Flow A - email journeys (6 real simulated emails, 2 per stream)")
    st.caption("Each box shows the step and this email's value; the table gives the detail beside the population rate of the same cell (same stream, arm and send day / trigger lag). "
               "Red nodes are real misses: a batch email that does not book, an unsubscribe, or a send that is not at the model's best slot.")
    for lbl, row, steps in run_journeys():
        nodes = [(sp["step"] + "\n" + wrap(sp["short"], 22, 2), sp["ok"]) for sp in steps]
        with st.container(border=True):
            st.markdown(f"**{lbl}**  \nemail #{int(row['guest_id'])} - {'intent-aligned' if row['deployment_mode'] else 'Thursday batch'} - "
                        f"{SHORT[row['campaign_stream']]} - {row['guest_segment'].replace('_', ' ')}")
            st.graphviz_chart(FL.dot_chain(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": sp["step"], "Reached / OK": {True: "yes", False: "no", None: "n/a"}[sp["ok"]], "This email": sp["detail"],
                                    "Population rate (same cell)": sp["population"]} for sp in steps]).set_index("Stage"))

    st.subheader("Flow B - analysis pipeline (6 scenarios, 2 per stream)")
    st.caption("Stage boxes show each stage's headline metric (green = supports shipping, red = does not, grey = not applicable). Window-level numbers come from the same "
               "estimators as the benchmark, computed on this window and its own Thursday-batch control; stream-level reference rows are quoted beside them.")
    traces = run_scenarios()
    for tr in traces:
        nodes = [(s_["stage"] + "\n" + wrap(s_["headline"], 26, 3), s_["ok"]) for s_ in tr["stages"]]
        with st.container(border=True):
            st.markdown(f"**{tr['name']}**  \n{SHORT[tr['ctx']['stream']]} - window: {tr['window']}")
            st.graphviz_chart(FL.dot_chain(nodes), width="stretch")
            st.table(pd.DataFrame([{"Stage": s_["stage"], "Metric": k, "Value": v} for s_ in tr["stages"] for k, v in s_["metrics"].items()]).set_index("Stage"))
    st.markdown("**Scenario scorecard**")
    st.table(pd.DataFrame([t_["scorecard"] for t_ in traces]).set_index("Scenario"))
    st.caption("Pred uplift is the serving model's mean estimate of the randomised-policy effect (it cannot see which slot an email used); 'True window effect' is the simulator's "
               "expected effect of this window (audit only). A Thursday or Friday slot is held because nothing in the data separates it from the batch; the 24-hour trigger is "
               "shipped - it still beats the batch - but it leaves most of the value of a trigger within the hour on the table.")
    with st.expander("Pipeline run timings"):
        tm = R["timings_s"]
        table(pd.DataFrame({"stage": list(tm), "seconds": list(tm.values())}))
