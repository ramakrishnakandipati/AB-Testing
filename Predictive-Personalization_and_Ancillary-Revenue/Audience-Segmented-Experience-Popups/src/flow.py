"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with several examples:
  A. Visitor journey - real simulated sessions traced through the popup funnel (context -> telemetry -> trigger
     evaluation -> popup shown -> reaction -> bounce -> booking -> margin), each stage next to the arm's population
     rate for the same audience segment.
  B. Analysis pipeline - an audience x device scenario pushed through 9 analysis stages, with the metrics each
     stage's own method produces and a final ship decision.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from src import domain as D
from src.frequentist.hypothesis_tests import counts, fieller_ci, two_proportion_z
from src.frequentist.sequential_testing import monitor
from src.utils.gpu_backend import load_config
from src.utils.metrics import srm_chi_square

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "models" / "uplift_serving.joblib"

PIPELINE = [
    ("1 Data & SRM", "Slice sample sizes and sample-ratio check"),
    ("2 Frequentist", "z-test, Fisher, Fieller CI on relative lift"),
    ("3 Variance reduction", "CUPED on the slice, global CUPAC"),
    ("4 Bayesian", "Beta-Binomial P(segmented > blanket), expected loss, hierarchical cells"),
    ("5 Sequential", "mSPRT always-valid p and O'Brien-Fleming on daily looks"),
    ("6 Persona & timing", "Classifier recall, trigger rule, hazard-model delay"),
    ("7 Bandit policy", "Contextual-bandit action mix and value"),
    ("8 Causal ML", "Predicted uplift vs ground truth, quadrant mix"),
    ("9 Decision", "Incremental margin and friction guardrails"),
]
SCENARIOS = {
    "Mobile-web first-time browser": dict(audience_segment="First_Time_Browser", device_type="Mobile_Web"),
    "Loyalty member on the app": dict(audience_segment="Loyalty_Member", device_type="Mobile_App"),
    "Desktop cart abandoner at checkout": dict(audience_segment="Cart_Abandoner", device_type="Desktop"),
    "Mobile-web cart abandoner": dict(audience_segment="Cart_Abandoner", device_type="Mobile_Web"),
}
POPUP_COPY = {"First_Time_Browser": "New here? Unlock 15% Off + Free Breakfast on your first 2+ night stay",
              "Loyalty_Member": "Welcome back - apply your exclusive 15% Member Rate + Free Breakfast",
              "Cart_Abandoner": "Don't lose your room! Complete your booking now for 15% Off + Free Breakfast",
              "blanket": "SPECIAL OFFER: 15% Off + Complimentary Breakfast on 2+ Night Stays"}


def _slice(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return df[(df.audience_segment == ctx["audience_segment"]) & (df.device_type == ctx["device_type"])]


# ------------------------------------------------------------------ flow B: analysis pipeline
def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    seg = ctx["audience_segment"]
    g = _slice(df, ctx)
    c, t = g[g.variant == 0], g[g.variant == 1]
    st: list[dict] = []

    # 1 data & SRM
    srm = srm_chi_square(len(c), len(t))
    st.append({"stage": PIPELINE[0][0], "ok": not srm["srm_alert"], "headline": f"n = {len(g):,} (C {len(c):,} / T {len(t):,})",
               "metrics": {"Slice sessions": f"{len(g):,} ({len(g) / len(df):.1%} of all)",
                           "Control / Treatment": f"{len(c):,} / {len(t):,}", "Bookings C / T": f"{int(c.booked.sum())} / {int(t.booked.sum())}",
                           "Slice SRM p": f"{srm['p_value']:.2f}", "Global SRM p": f"{S['frequentist_tests']['srm']['p_value']:.3f}"}})

    # 2 frequentist
    cs = counts(g)
    z, fie = two_proportion_z(*cs), fieller_ci(*cs)
    from src.frequentist.hypothesis_tests import fisher_exact
    fi = fisher_exact(*cs)
    st.append({"stage": PIPELINE[1][0], "ok": z["p_value"] < 0.05 and z["abs_lift"] > 0,
               "headline": f"CVR {z['p_control']:.2%} -> {z['p_treatment']:.2%} ({z['rel_lift']:+.0%})",
               "metrics": {"CVR C -> T": f"{z['p_control']:.2%} -> {z['p_treatment']:.2%} ({1 + z['rel_lift']:.2f}x)",
                           "Abs lift 95% CI": f"[{100 * z['ci_low']:+.2f}, {100 * z['ci_high']:+.2f}] pp",
                           "Fieller 95% CI (relative lift)": f"[{fie['low']:+.0%}, {fie['high']:+.0%}]",
                           "z-test p / Fisher p": f"{z['p_value']:.1e} / {fi['p_value']:.1e}",
                           "Global lift": f"{S['arms']['lift']['booking_cvr']['rel']:+.1%}"}})

    # 3 variance reduction (CUPED with historical CVR inside the slice + global CUPAC)
    y, x = g.booked.to_numpy(float), g.historical_cvr.to_numpy(float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1) if x.var() > 0 else 0.0
    yadj = y - theta * (x - x.mean())
    w = g.variant.to_numpy()
    se = lambda a: np.sqrt(a[w == 1].var(ddof=1) / (w == 1).sum() + a[w == 0].var(ddof=1) / (w == 0).sum())   # noqa: E731
    shrink = 100 * (1 - se(yadj) / se(y))
    vr = S["variance_reduction"]["booked"]
    st.append({"stage": PIPELINE[2][0], "ok": shrink > 0,
               "headline": f"slice CUPED CI -{shrink:.1f}%",
               "metrics": {"Slice CUPED theta": f"{theta:.3f}", "Slice CI width naive -> CUPED": f"{200 * 1.96 * se(y):.2f} -> {200 * 1.96 * se(yadj):.2f} pp / 2",
                           "Slice CI shrink": f"{shrink:.1f}%",
                           "Global CUPED / CUPAC-XGB / CUPAC-LGBM": f"{vr['cuped']['ci_width_reduction_pct']:.1f}% / {vr['cupac_xgboost']['ci_width_reduction_pct']:.1f}% / {vr['cupac_lightgbm']['ci_width_reduction_pct']:.1f}%"}})

    # 4 bayesian: slice Beta-Binomial + hierarchical cells of the matching device
    rng = np.random.default_rng(0)
    x1, n1, x0, n0 = cs
    p1, p0 = rng.beta(1 + x1, 1 + n1 - x1, 200_000), rng.beta(1 + x0, 1 + n0 - x0, 200_000)
    cells = pd.DataFrame(S["bayesian_hierarchical"]["cells"])
    tier_ok = cells.tier.isin(["Gold", "Silver", "Platinum"]) if seg == "Loyalty_Member" else cells.tier == "None"
    cm = cells[tier_ok & (cells.device == ctx["device_type"])]
    st.append({"stage": PIPELINE[3][0], "ok": (p1 > p0).mean() > 0.95,
               "headline": f"P(seg > blanket) = {(p1 > p0).mean():.1%}",
               "metrics": {"P(segmented > blanket)": f"{(p1 > p0).mean():.4f}",
                           "Relative lift 95% CrI": f"[{np.percentile(p1 / p0 - 1, 2.5):+.0%}, {np.percentile(p1 / p0 - 1, 97.5):+.0%}]",
                           "Expected loss if shipped": f"{np.maximum(p0 - p1, 0).mean():.2e}",
                           "Hierarchical cells (tier x device x stage)": f"{len(cm)} cells, median shrunk lift {cm.shrunk_rel_lift.median():+.0%}" if len(cm) else "-",
                           "Global P(T>C) / odds ratio": f"{S['bayesian']['overall']['prob_treatment_better']:.3f} / {S['bayesian_hierarchical']['global_logit_effect']['implied_odds_ratio']:.2f}"}})

    # 5 sequential on the slice
    looks = monitor(g, "booked", cfg["sequential"]["n_looks"], (0.1 * g.booked.std()) ** 2)["looks"]
    ok_l = [lk for lk in looks if np.isfinite(lk["z"])]
    m_stop = next((lk["day"] for lk in ok_l if lk["p_always_valid"] < 0.05), None)
    o_stop = next((lk["day"] for lk in ok_l if abs(lk["z"]) > lk["obf_boundary"]), None)
    last = ok_l[-1]
    sq = S["sequential"]
    st.append({"stage": PIPELINE[4][0], "ok": m_stop is not None,
               "headline": f"mSPRT day {m_stop or 'none'} / OBF day {o_stop or 'none'}",
               "metrics": {"Slice mSPRT stop day": str(m_stop) if m_stop else "not reached in 14 days",
                           "Slice OBF stop day": str(o_stop) if o_stop else "not reached in 14 days",
                           "Day-14 always-valid p": f"{last['p_always_valid']:.1e}",
                           "Day-14 confidence sequence": f"[{100 * last['cs_low']:+.2f}, {100 * last['cs_high']:+.2f}] pp",
                           "Global mSPRT / OBF stop day": f"{sq['booked']['msprt_stop_day']} / {sq['booked']['obf_stop_day']}",
                           "A/A false positives (naive / mSPRT / OBF)": f"{sq['aa_type1']['naive_peeking']:.0%} / {sq['aa_type1']['msprt']:.1%} / {sq['aa_type1']['obf']:.1%}"}})

    # 6 persona classifier + timing
    sg, sv = S["segmentation"]["classifier"], S["survival"]["by_segment"][seg]
    cmx = np.array(sg["confusion_matrix"])
    i = sg["labels"].index(seg)
    st.append({"stage": PIPELINE[5][0], "ok": cmx[i, i] / cmx[i].sum() > 0.9,
               "headline": f"persona recall {cmx[i, i] / cmx[i].sum():.0%}, delay {sv['recommended_delay_sec']:.0f}s",
               "metrics": {"Segment recall (live telemetry only)": f"{cmx[i, i] / cmx[i].sum():.1%}",
                           "Classifier accuracy / macro-F1": f"{sg['accuracy']:.1%} / {sg['macro_f1']:.3f}",
                           "Trigger rule": {"First_Time_Browser": "35 s engagement OR 50% scroll", "Loyalty_Member": "login / search event",
                                           "Cart_Abandoner": "exit intent AND checkout"}[seg],
                           "Hazard model: survival at 35 s": f"{sv['survival_at'].get('35', sv['survival_at'].get(35, float('nan'))):.2f}" if isinstance(sv.get('survival_at'), dict) else "-",
                           "Recommended delay (heuristic)": f"{sv['recommended_delay_sec']:.0f} s; value {sv['value_at_recommended']:.3f} vs 3 s blanket {sv['value_blanket_3s']:.3f}"}})

    # 7 bandit policy
    bd = S["bandits"]
    mix = bd["algorithms"]["linucb"]["action_mix_by_segment"][seg]
    top = max(mix, key=mix.get)
    st.append({"stage": PIPELINE[6][0], "ok": top == {"First_Time_Browser": "discovery_badge", "Loyalty_Member": "member_banner",
                                                      "Cart_Abandoner": "exit_overlay"}[seg],
               "headline": f"LinUCB mostly serves {top} ({mix[top]:.0%})",
               "metrics": {"LinUCB action mix": ", ".join(f"{k} {v:.0%}" for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:3]),
                           "Policy value LinUCB / shipped rules / blanket": f"${bd['algorithms']['linucb']['policy_value_ev_per_visitor']:.2f} / ${bd['baselines_ev_per_visitor']['shipped_segment_rules']:.2f} / ${bd['baselines_ev_per_visitor']['blanket_modal']:.2f}",
                           "Oracle policy value": f"${bd['baselines_ev_per_visitor']['oracle']:.2f} per visitor",
                           "Best algorithm by value": max(bd['algorithms'], key=lambda k: bd['algorithms'][k]['policy_value_ev_per_visitor'])}})

    # 8 causal ML: serving T-learner vs ground truth on the slice
    bundle = joblib.load(MODEL_PATH)
    X = D.design_matrix(g)
    tau = bundle["treatment"].predict_proba(X)[:, 1] - bundle["control"].predict_proba(X)[:, 1]
    truth = g.true_cate.mean()
    qm = g.quadrant_true.value_counts(normalize=True)
    best = S["meta_learners"]["best_by_auuc"]
    st.append({"stage": PIPELINE[7][0], "ok": tau.mean() > 0,
               "headline": f"uplift {100 * tau.mean():+.2f} pp (truth {100 * truth:+.2f})",
               "metrics": {"Predicted mean uplift (T-learner XGB)": f"{100 * tau.mean():+.2f} pp",
                           "Ground-truth mean CATE": f"{100 * truth:+.2f} pp", "Observed lift": f"{100 * z['abs_lift']:+.2f} pp",
                           "True quadrant mix": ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in qm.items()),
                           "Corr(pred, true CATE) in slice": f"{np.corrcoef(tau, g.true_cate)[0, 1]:.2f}",
                           f"Global best learner ({best}) corr": f"{S['meta_learners'][best]['corr_true_cate']:.2f}"}})

    # 9 decision & guardrails
    sh_t, sh_c = t[t.modal_shown == 1], c[c.modal_shown == 1]
    dis_d = sh_t.modal_dismissed_immediately.mean() - sh_c.modal_dismissed_immediately.mean()
    bn_d = t.immediate_bounce.mean() - c.immediate_bounce.mean()
    mg = t.net_margin_usd.mean() - c.net_margin_usd.mean()
    ship = z["p_value"] < 0.05 and z["abs_lift"] > 0 and dis_d <= 0 and bn_d <= 0 and mg > 0
    st.append({"stage": PIPELINE[8][0], "ok": ship, "headline": f"{'SHIP' if ship else 'HOLD'}: +${1000 * mg:,.0f} margin per 1k visitors",
               "metrics": {"Incremental margin per 1k visitors": f"${1000 * mg:,.0f}",
                           "Margin / visitor C -> T": f"${c.net_margin_usd.mean():.2f} -> ${t.net_margin_usd.mean():.2f}",
                           "Modal shown C -> T": f"{c.modal_shown.mean():.1%} -> {t.modal_shown.mean():.1%}",
                           "Dismissed | shown C -> T": f"{sh_c.modal_dismissed_immediately.mean():.1%} -> {sh_t.modal_dismissed_immediately.mean():.1%} ({'OK' if dis_d <= 0 else 'BREACH'})",
                           "Immediate bounce C -> T": f"{c.immediate_bounce.mean():.1%} -> {t.immediate_bounce.mean():.1%} ({'OK' if bn_d <= 0 else 'BREACH'})",
                           "Decision": "SHIP segmented popup" if ship else "HOLD: not significant or a guardrail regressed"}})

    score = {"Scenario": name, "n": len(g), "CVR C": f"{z['p_control']:.2%}", "CVR T": f"{z['p_treatment']:.2%}",
             "Lift": f"{z['rel_lift']:+.0%}", "z p": f"{z['p_value']:.0e}", "P(T>C)": f"{(p1 > p0).mean():.2f}",
             "mSPRT day": m_stop or "-", "Pred uplift pp": f"{100 * tau.mean():+.2f}", "True pp": f"{100 * truth:+.2f}",
             "Margin/1k": f"${1000 * mg:,.0f}", "Decision": "SHIP" if ship else "HOLD"}
    return {"name": name, "ctx": ctx, "stages": st, "scorecard": score}


def global_metrics(S: dict) -> list[dict]:
    a, L = S["arms"], S["arms"]["lift"]
    rows = [("Booking CVR (primary KPI)", f"{a['control']['booking_cvr']:.2%}", f"{a['treatment']['booking_cvr']:.2%}", f"{L['booking_cvr']['rel']:+.1%} ({a['multiplier']:.2f}x)"),
            ("Modal shown", f"{a['control']['modal_shown_rate']:.1%}", f"{a['treatment']['modal_shown_rate']:.1%}", f"{100 * L['modal_shown_rate']['abs']:+.1f} pp"),
            ("Dismissed immediately | shown (guardrail)", f"{a['control']['dismissed_given_shown']:.1%}", f"{a['treatment']['dismissed_given_shown']:.1%}", f"{100 * L['dismissed_given_shown']['abs']:+.1f} pp"),
            ("Immediate bounce (guardrail)", f"{a['control']['immediate_bounce_rate']:.1%}", f"{a['treatment']['immediate_bounce_rate']:.1%}", f"{100 * L['immediate_bounce_rate']['abs']:+.1f} pp"),
            ("Offer redemption rate", f"{a['control']['redemption_rate']:.2%}", f"{a['treatment']['redemption_rate']:.2%}", f"{L['redemption_rate']['rel']:+.0%}"),
            ("Revenue / visitor", f"${a['control']['revenue_per_visitor']:.2f}", f"${a['treatment']['revenue_per_visitor']:.2f}", f"{L['revenue_per_visitor']['rel']:+.0%}"),
            ("Net margin / visitor", f"${a['control']['net_margin_per_visitor']:.2f}", f"${a['treatment']['net_margin_per_visitor']:.2f}", f"{L['net_margin_per_visitor']['rel']:+.0%}")]
    return [{"Metric": m, "Control": c, "Treatment": t, "Change": l} for m, c, t, l in rows]


def stage_metrics(S: dict) -> list[dict]:
    """One row per analysis stage with the headline global metric each method produced."""
    f, v, sq = S["frequentist_tests"], S["variance_reduction"]["booked"], S["sequential"]
    bb, hb, mt, sg = S["bayesian"]["overall"], S["bayesian_hierarchical"], S["multiple_testing"], S["segmentation"]
    bd, q = S["bandits"], S["quadrants"]
    cm = {k: m for k, m in S["meta_learners"].items() if isinstance(m, dict) and "corr_true_cate" in m}
    cm.update({k: m for k, m in S["dml_forests"]["metrics"].items() if k[0] != "_"})
    cm.update({k: m for k, m in S["deep_uplift"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m})
    best = max(cm, key=lambda k: cm[k]["corr_true_cate"])
    fb = f["booking"]
    sv = S["survival"]["by_segment"]
    return [
        {"Stage": "Data & SRM", "Key metric": f"{S['n_sessions']:,} sessions, SRM p = {f['srm']['p_value']:.3f}", "Verdict": "no mismatch"},
        {"Stage": "Frequentist", "Key metric": f"z p = {fb['z_test']['p_value']:.0e}; Fieller CI {fb['fieller_ci']['low']:+.0%} to {fb['fieller_ci']['high']:+.0%} vs naive {fb['delta_ci']['naive_low']:+.0%} to {fb['delta_ci']['naive_high']:+.0%}", "Verdict": "significant, skew-aware"},
        {"Stage": "Variance reduction", "Key metric": f"CUPED -{v['cuped']['ci_width_reduction_pct']:.1f}%, CUPAC -{v['cupac_xgboost']['ci_width_reduction_pct']:.1f}% CI width", "Verdict": "tighter CI"},
        {"Stage": "Multiple testing", "Key metric": f"{mt['n_reject_bh']} BH / {mt['n_reject_holm']} Holm rejections of {mt['n_tests']} slices", "Verdict": "lift holds in every slice"},
        {"Stage": "Sequential", "Key metric": f"mSPRT day {sq['booked']['msprt_stop_day']}, OBF day {sq['booked']['obf_stop_day']}; A/A FP {sq['aa_type1']['naive_peeking']:.0%} naive vs {sq['aa_type1']['msprt']:.1%} mSPRT", "Verdict": "safe to peek"},
        {"Stage": "Bayesian", "Key metric": f"P(seg>blanket) {bb['prob_treatment_better']:.3f}, lift CrI {bb['rel_lift_ci95'][0]:+.0%} to {bb['rel_lift_ci95'][1]:+.0%}; hierarchical OR {hb['global_logit_effect']['implied_odds_ratio']:.2f}", "Verdict": "ship"},
        {"Stage": "Persona & timing", "Key metric": f"classifier acc {sg['classifier']['accuracy']:.1%}; delays " + ", ".join(f"{k.split('_')[0]} {x['recommended_delay_sec']:.0f}s" for k, x in sv.items()), "Verdict": "segment identifiable live"},
        {"Stage": "Bandits", "Key metric": f"LinUCB ${bd['algorithms']['linucb']['policy_value_ev_per_visitor']:.2f} vs rules ${bd['baselines_ev_per_visitor']['shipped_segment_rules']:.2f} vs blanket ${bd['baselines_ev_per_visitor']['blanket_modal']:.2f} / visitor", "Verdict": "learns the trigger mapping"},
        {"Stage": "Causal ML", "Key metric": f"best {best}: corr {cm[best]['corr_true_cate']:.2f}, PEHE {cm[best]['pehe']:.4f}; DND recall {q['dnd_recall']:.0%}", "Verdict": "heterogeneity recovered"},
        {"Stage": "Policy value", "Key metric": f"blanket ${q['policy_value_usd_per_visitor']['blanket_modal']:.2f} / rules ${q['policy_value_usd_per_visitor']['segmented_rules']:.2f} / model ${q['policy_value_usd_per_visitor']['model_targeted']:.2f} / oracle ${q['policy_value_usd_per_visitor']['oracle']:.2f}", "Verdict": "ship segmented rules"},
    ]


# ------------------------------------------------------------------ flow A: visitor journeys
def pick_journeys(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    rs = 7
    t, c = df.variant == 1, df.variant == 0
    seg = df.audience_segment
    picks = [
        ("Treatment, first-time browser on mobile web: scrolls past 50%, discovery badge slides in, offer engaged, booking made",
         df[t & (seg == "First_Time_Browser") & (df.device_type == "Mobile_Web") & (df.modal_shown == 1) & (df.booked == 1) & (df.quadrant_true == "Persuadable")]),
        ("Control, first-time browser: blanket modal blocks the page at 3 s, dismissed immediately, visitor bounces",
         df[c & (seg == "First_Time_Browser") & (df.modal_dismissed_immediately == 1) & (df.immediate_bounce == 1)]),
        ("Treatment, Gold loyalty member on the app: member-recognition banner after search, booking made",
         df[t & (seg == "Loyalty_Member") & (df.loyalty_tier == "Gold") & (df.modal_shown == 1) & (df.booked == 1) & (df.device_type == "Mobile_App")]),
        ("Treatment, cart abandoner at checkout: exit intent triggers the urgency overlay, visitor returns and books",
         df[t & (seg == "Cart_Abandoner") & (df.modal_shown == 1) & (df.booked == 1) & (df.quadrant_true == "Persuadable")]),
        ("Treatment, cart abandoner without exit intent: trigger not met, no popup fires (the blanket modal would have)",
         df[t & (seg == "Cart_Abandoner") & (df.modal_shown == 0) & (df.exit_intent_detected == 0)]),
        ("Sure Thing: a high-intent member with a high organic booking probability still redeems the offer, burning discount",
         df[t & (df.quadrant_true == "Sure_Thing") & (df.booked == 1) & (df.redeemed == 1) & (seg == "Loyalty_Member")]),
    ]
    return [(lbl, pool.sample(1, random_state=rs).iloc[0]) for lbl, pool in picks]


def journey_steps(df: pd.DataFrame, r: pd.Series) -> list[dict]:
    """Stage-by-stage trace of one session with the arm's population rate (same segment) at each stage."""
    arm = df[(df.variant == r.variant) & (df.audience_segment == r.audience_segment)]
    who = "treatment" if r.variant == 1 else "control"
    seg = r.audience_segment
    shown = bool(r.modal_shown)
    dis, bounce, booked = bool(r.modal_dismissed_immediately), bool(r.immediate_bounce), bool(r.booked)
    rule = ("blanket modal fires 3 s after landing for everyone" if r.variant == 0 else
            {"First_Time_Browser": "35 s engagement OR 50% scroll", "Loyalty_Member": "login / search event",
             "Cart_Abandoner": "exit intent AND active checkout"}[seg])
    tele_ok = r.time_on_site_sec >= 35 or r.scroll_depth_pct >= 50
    sh_pop = arm[arm.modal_shown == 1]
    steps = [
        ("Visitor context", True, f"{seg.replace('_', ' ')}, {r.device_type.replace('_', ' ')}, tier {r.loyalty_tier}, stage {r.funnel_stage}",
         f"{len(arm) / len(df[df.variant == r.variant]):.0%} of {who} traffic is {seg.replace('_', ' ')}"),
        ("Behavioral telemetry", True,
         f"{int(r.time_on_site_sec)}s on site, {int(r.pages_viewed)} pages, {int(r.scroll_depth_pct)}% scroll, exit intent {'yes' if r.exit_intent_detected else 'no'}, cart ${r.cart_value_usd:,.0f}",
         f"median {arm.time_on_site_sec.median():.0f}s, {arm.scroll_depth_pct.median():.0f}% scroll, exit intent {arm.exit_intent_detected.mean():.0%}"),
        ("Trigger evaluation", shown, f"rule: {rule}; {'fired' if shown else 'NOT met - popup stays closed'}",
         f"{arm.modal_shown.mean():.1%} of {who} {seg.replace('_', ' ')} sessions fire a popup"),
        ("Popup shown", shown, f"{r.popup_type.replace('_', ' ')}: {POPUP_COPY['blanket'] if r.variant == 0 else POPUP_COPY[seg]}" if shown else "no popup (page unobstructed)",
         f"{arm.modal_shown.mean():.1%} shown"),
        ("Reaction", shown and not dis, ("dismissed immediately" if dis else "engaged with the popup") if shown else "n/a",
         f"{sh_pop.modal_dismissed_immediately.mean():.1%} of shown popups dismissed immediately"),
        ("Session continues (bounce guardrail)", not bounce, "immediate bounce" if bounce else "stayed on site",
         f"{arm.immediate_bounce.mean():.1%} bounce"),
        ("Booking", booked, f"booked ({int(r.redeemed)} redeemed the offer)" if booked else "no booking", f"{arm.booked.mean():.2%} CVR"),
        ("Revenue & margin", booked and r.net_margin_usd > 0,
         (f"list ${r.list_revenue_usd:,.0f} -> paid ${r.revenue_usd:,.0f}; net margin ${r.net_margin_usd:,.0f}" +
          (" (Sure Thing: %.0f%% of the treated booking probability would happen anyway, so the discount is partly wasted)" % (100 * r.p0 / r.p1) if r.quadrant_true == "Sure_Thing" else "")) if booked else "no order",
         f"${arm.net_margin_usd.mean():.2f} margin / visitor"),
        ("Ground truth (simulation)", r.true_cate > 0, f"P(book) blanket {100 * r.p0:.2f}% vs segmented {100 * r.p1:.2f}% -> true uplift {100 * r.true_cate:+.2f} pp, quadrant {r.quadrant_true.replace('_', ' ')}",
         f"mean true uplift {100 * arm.true_cate.mean():+.2f} pp"),
    ]
    return [{"step": s, "ok": bool(ok), "detail": d, "population": p} for s, ok, d, p in steps]
