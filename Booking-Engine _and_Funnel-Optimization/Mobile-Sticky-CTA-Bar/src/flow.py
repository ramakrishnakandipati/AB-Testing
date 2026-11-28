"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with several examples:
  A. Visitor journey  - real simulated sessions traced through the partner funnel (landing -> ... -> completion),
                        each step compared with the arm's population rate.
  B. Analysis pipeline - a visitor scenario (segment x OS x viewport) pushed through the 7 analysis stages,
                        with metrics from the stage's own method at every step and a final decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.frequentist.hypothesis_tests import two_proportion_z

ARMS = {0: "Static CTA (no sticky bar)", 1: "Immediate sticky bar", 2: "Smart scroll-triggered bar"}

PIPELINE = [
    ("1 Data & SRM", "Segment sample sizes, sample-ratio check"),
    ("2 Frequentist", "Segment z-test on registration start"),
    ("3 Bayesian", "P(sticky > control), expected loss, hierarchical bucket"),
    ("4 Survival", "Click hazard at 50-85% scroll depth"),
    ("5 Causal ML", "Predicted CATE vs ground truth"),
    ("6 Bandit routing", "Arm chosen by the contextual bandit"),
    ("7 Decision", "Expected impact and guardrails"),
]

SCENARIOS = {
    "Compact iPhone SE, Vacation Rental Host": dict(
        partner_segment="Individual Vacation Rental Host", mobile_os="iOS", viewport_height_px=667,
        page_length_px=9200, traffic_source="Organic SEO", intent_score=0.45,
        pre_exp_engagement_score=48.0, historical_partner_leads=1),
    "Standard Android, First-Time Host (paid)": dict(
        partner_segment="First-Time Host", mobile_os="Android", viewport_height_px=844,
        page_length_px=9800, traffic_source="Paid Search Partner Ads", intent_score=0.72,
        pre_exp_engagement_score=54.0, historical_partner_leads=2),
    "Pro Max iOS, Boutique Hotelier (retargeting)": dict(
        partner_segment="Boutique Hotelier", mobile_os="iOS", viewport_height_px=932,
        page_length_px=10100, traffic_source="Retargeting", intent_score=0.84,
        pre_exp_engagement_score=63.0, historical_partner_leads=4),
}


def _seg(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return df[(df.partner_segment == ctx["partner_segment"]) & (df.mobile_os == ctx["mobile_os"])
              & (df.viewport_height_px == ctx["viewport_height_px"])]


def _late_hazard(g: pd.DataFrame, lo: float = 50, hi: float = 85) -> float:
    """Clicks per at-risk 5% scroll bin inside [lo, hi)."""
    at_risk = ((np.minimum(g.max_scroll_depth_pct, hi) - lo).clip(lower=0) / 5.0).sum()
    clicks = ((g.cta_click_depth_pct >= lo) & (g.cta_click_depth_pct < hi)).sum()
    return float(clicks / at_risk) if at_risk > 0 else float("nan")


def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict, cate_fn, bandit_fn) -> dict:
    """Push one scenario through the 7 pipeline stages. cate_fn(ctx)->float, bandit_fn(ctx)->{arm, scores}."""
    g = _seg(df, ctx)
    c, t = g[g.variant == 0], g[g.variant == 1]
    bucket = f"{ctx['partner_segment']} | {ctx['mobile_os']} | {ctx['viewport_height_px']}"
    st: list[dict] = []

    # 1 data & SRM
    n_c, n_t = len(c), len(t)
    from src.utils.metrics import srm_chi_square
    srm = srm_chi_square(n_c, n_t)
    st.append({"stage": PIPELINE[0][0], "headline": f"n = {len(g):,} sessions (C {n_c:,} / T {n_t:,})",
               "metrics": {"Segment sessions": f"{len(g):,}", "Control / Treatment": f"{n_c:,} / {n_t:,}",
                           "Segment SRM p": f"{srm['p_value']:.2f}",
                           "Global SRM p": f"{S['srm']['p_value']:.2f}"}})

    # 2 frequentist
    z = two_proportion_z(int(t.registration_started.sum()), n_t, int(c.registration_started.sum()), n_c)
    zc = two_proportion_z(int(t.cta_clicked.sum()), n_t, int(c.cta_clicked.sum()), n_c)
    st.append({"stage": PIPELINE[1][0], "headline": f"reg. lift {z['abs_lift'] * 100:+.2f} pp (p = {z['p_value']:.3f})",
               "metrics": {"CTA click C -> T": f"{zc['p_control']:.2%} -> {zc['p_treatment']:.2%} ({zc['rel_lift']:+.0%})",
                           "Registration C -> T": f"{z['p_control']:.2%} -> {z['p_treatment']:.2%} ({z['rel_lift']:+.0%})",
                           "Abs. lift 95% CI": f"[{z['ci_low'] * 100:+.2f}, {z['ci_high'] * 100:+.2f}] pp",
                           "z-test p": f"{z['p_value']:.3f}",
                           "Global CUPAC CI shrink": f"{S['variance_reduction']['registration_started']['cupac']['ci_width_reduction_pct']:.1f}%"}})

    # 3 bayesian (segment Beta-Binomial + hierarchical bucket)
    rng = np.random.default_rng(0)
    pt = rng.beta(1 + t.registration_started.sum(), 1 + n_t - t.registration_started.sum(), 200_000)
    pc = rng.beta(1 + c.registration_started.sum(), 1 + n_c - c.registration_started.sum(), 200_000)
    d = pt - pc
    hb = next((b for b in S["hierarchical_bayes"]["registration_started"]["buckets"] if b["bucket"] == bucket), None)
    st.append({"stage": PIPELINE[2][0], "headline": f"P(T>C) = {(d > 0).mean():.0%}; pooled {hb['prob_lift_positive']:.0%}" if hb else f"P(T>C) = {(d > 0).mean():.0%}",
               "metrics": {"P(sticky > control), segment": f"{(d > 0).mean():.3f}",
                           "Expected loss if shipped": f"{np.maximum(-d, 0).mean() * 100:.3f} pp",
                           "Hierarchical lift (pooled)": f"{hb['lift_mean'] * 100:+.2f} pp" if hb else "-",
                           "Hierarchical P(lift>0)": f"{hb['prob_lift_positive']:.3f}" if hb else "-"}})

    # 4 survival
    hc, ht = _late_hazard(c), _late_hazard(t)
    sv = S["survival"]
    st.append({"stage": PIPELINE[3][0], "headline": f"late hazard ratio {ht / hc:.1f}x" if hc > 0 else "late hazard n/a",
               "metrics": {"Control hazard 50-85%": f"{hc:.4f}", "Treatment hazard 50-85%": f"{ht:.4f}",
                           "Segment hazard ratio": f"{ht / hc:.2f}" if hc > 0 else "-",
                           "Global Cox HR": f"{sv['cox']['treatment_hr']:.2f}",
                           "Share reaching 50% scroll": f"{(g.max_scroll_depth_pct >= 50).mean():.0%}"}})

    # 5 causal ML
    cate = float(cate_fn(ctx))
    truth = float(g.true_cate_reg.mean())
    st.append({"stage": PIPELINE[4][0], "headline": f"CATE {cate * 100:+.2f} pp (truth {truth * 100:+.2f})",
               "metrics": {"Predicted CATE (X-learner)": f"{cate * 100:+.2f} pp",
                           "Ground-truth segment CATE": f"{truth * 100:+.2f} pp",
                           "Global X-learner rank corr": f"{S['meta_learners']['registration_started']['metrics']['x']['rank_corr_vs_true_cate']:.2f}",
                           "Recommendation": "show sticky bar" if cate > 0 else "suppress / delay"}})

    # 6 bandit
    b = bandit_fn(ctx)
    arm = int(b["arm"])
    sc = b["scores"] if isinstance(b["scores"], dict) else dict(enumerate(b["scores"]))
    reward = {a: float(g[f"p_reg_arm{a}"].mean() - 0.5 * g[f"misclick_p_arm{a}"].mean()) for a in range(3)}
    oracle = max(reward, key=reward.get)
    st.append({"stage": PIPELINE[5][0], "headline": f"arm {arm}: {ARMS[arm]}",
               "metrics": {"Chosen arm": f"{arm} - {ARMS[arm]}",
                           "Oracle arm (segment truth)": f"{oracle} - {ARMS[oracle]}",
                           "Arm scores": ", ".join(f"{int(k)}: {float(v):+.4f}" for k, v in sc.items()),
                           "Bandit regret vs uniform (global)": f"{S['bandits']['policies']['thompson']['total_regret']:.0f} vs {S['bandits']['policies']['uniform']['total_regret']:.0f}"}})

    # 7 decision & guardrails
    gain = (g[f"p_reg_arm{arm}"].mean() - g["p_reg_arm0"].mean()) * 1000
    mis = g[f"misclick_p_arm{arm}"].mean() - g["misclick_p_arm0"].mean()
    breached = mis > S["guardrails"]["accidental_misclick"]["threshold"]
    st.append({"stage": PIPELINE[6][0], "headline": f"{gain:+.1f} registrations / 1k sessions",
               "metrics": {"Chosen policy": ARMS[arm],
                           "Extra registrations per 1k sessions (truth)": f"{gain:+.1f}",
                           "Immediate-bar gain per 1k (truth)": f"{(g.p_reg_arm1.mean() - g.p_reg_arm0.mean()) * 1000:+.1f}",
                           "Mis-tap delta (chosen vs static)": f"{mis * 100:+.2f} pp",
                           "Mis-tap guardrail": "BREACHED" if breached else "OK",
                           "Bandit matches oracle": "yes" if arm == oracle else "no"}})

    score = {"Scenario": name, "n": len(g), "Reg lift (pp)": f"{z['abs_lift'] * 100:+.2f}", "z p": f"{z['p_value']:.3f}",
             "P(T>C)": f"{(d > 0).mean():.2f}", "Hazard x": f"{ht / hc:.1f}" if hc > 0 else "-",
             "CATE (pp)": f"{cate * 100:+.2f}", "True CATE (pp)": f"{truth * 100:+.2f}",
             "Chosen arm": arm, "Oracle arm": oracle, "Gain /1k": f"{gain:+.1f}", "Mis-tap": "BREACH" if breached else "OK"}
    return {"name": name, "ctx": ctx, "stages": st, "scorecard": score}


def global_metrics(S: dict) -> list[dict]:
    h = S["headline"]
    rows = [{"Metric": "CTA click rate", "Control": f"{h['cta_clicked']['control']:.2%}",
             "Treatment": f"{h['cta_clicked']['treatment']:.2%}", "Lift": f"{h['cta_clicked']['rel_lift']:+.1%}"},
            {"Metric": "Registration start", "Control": f"{h['registration_started']['control']:.2%}",
             "Treatment": f"{h['registration_started']['treatment']:.2%}", "Lift": f"{h['registration_started']['rel_lift']:+.1%}"},
            {"Metric": "Onboarding completed", "Control": f"{h['lower_funnel_completed']['control']:.2%}",
             "Treatment": f"{h['lower_funnel_completed']['treatment']:.2%}", "Lift": f"{h['lower_funnel_completed']['rel_lift']:+.1%}"}]
    for k, lbl in [("accidental_misclick", "Mis-tap rate"), ("bounce", "Bounce rate")]:
        gd = S["guardrails"][k]
        rows.append({"Metric": lbl + " (guardrail)", "Control": f"{gd['control']:.2%}", "Treatment": f"{gd['treatment']:.2%}",
                     "Lift": f"{gd['delta'] * 100:+.2f} pp"})
    return rows


# ------------------------------------------------------------------ flow A: visitor journeys
def pick_journeys(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    rs = 7
    a = df[(df.variant == 1) & (df.cta_clicked == 1) & (df.lower_funnel_completed == 1) & (df.is_compact_viewport == 0)
           & df.cta_click_depth_pct.between(50, 85)]
    b = df[(df.variant == 0) & (df.cta_clicked == 0) & (df.intent_score > 0.6) & df.max_scroll_depth_pct.between(55, 85)]
    c = df[(df.variant == 1) & (df.is_compact_viewport == 1) & (df.accidental_misclick == 1) & (df.registration_started == 0)]
    d = df[(df.variant == 0) & (df.lower_funnel_completed == 1)]
    return [("Treatment: scrolled to the mid-page, tapped the sticky bar and finished onboarding", a.sample(1, random_state=rs).iloc[0]),
            ("Control: high-intent partner scrolls past 55% and the CTA is out of view - never clicks", b.sample(1, random_state=rs).iloc[0]),
            ("Treatment on a compact phone: bar crowds the screen, mis-tap, no registration", c.sample(1, random_state=rs).iloc[0]),
            ("Control: the baseline path - top CTA tapped early, onboarding completed", d.sample(1, random_state=rs).iloc[0])]


def journey_steps(df: pd.DataFrame, r: pd.Series) -> list[dict]:
    """Stage-by-stage trace of one session with the arm's population rate at each stage."""
    arm = df[df.variant == r.variant]
    n = len(arm)
    depth = r.max_scroll_depth_pct
    steps = [
        ("Landing page view", True, f"{r.partner_segment}, {r.mobile_os}, {int(r.viewport_height_px)}px, {int(r.page_length_px):,}px page", "100%"),
        ("Scroll depth", bool(depth >= 25), f"reached {depth:.0f}% (needs >=25% for the bar)", f"{(arm.max_scroll_depth_pct >= 25).mean():.0%} reach 25% / {(arm.max_scroll_depth_pct >= 50).mean():.0%} reach 50%"),
        ("CTA click", bool(r.cta_clicked), (f"clicked at {r.cta_click_depth_pct:.0f}% scroll after {r.time_to_cta_click_sec:.0f}s" if r.cta_clicked else f"no click (left at {depth:.0f}%)"),
         f"{arm.cta_clicked.mean():.2%}"),
        ("Registration start", bool(r.registration_started), "started registration" if r.registration_started else "did not register",
         f"{arm.registration_started.mean():.2%}"),
        ("Property details step", bool(r.property_details_step), "reached details" if r.property_details_step else "not reached",
         f"{arm.property_details_step.mean():.2%}"),
        ("Onboarding completed", bool(r.lower_funnel_completed),
         f"listing live, projected GMV ${r.projected_annual_partner_gmv_usd:,.0f}/yr" if r.lower_funnel_completed else "not completed",
         f"{arm.lower_funnel_completed.mean():.2%}"),
        ("Guardrail: mis-tap", not bool(r.accidental_misclick), "accidental mis-tap recorded" if r.accidental_misclick else "no mis-tap",
         f"{arm.accidental_misclick.mean():.2%} of {'treatment' if r.variant == 1 else 'control'}"),
    ]
    return [{"step": s, "ok": ok, "detail": d, "population": p} for s, ok, d, p in steps]
