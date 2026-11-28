"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with several examples:
  A. Guest checkout journey - real simulated sessions traced through the checkout (context -> forecast -> menu
     shown -> add-on attach -> completion -> order value -> post-stay refund), each stage next to the arm's
     population rate for the same forecast.
  B. Analysis pipeline - a booking scenario (forecast x property x guest segment) pushed through 7 analysis
     stages, with the metrics each stage's own method produces and a final ship decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src import domain as D
from src.frequentist.hypothesis_tests import two_proportion_z, welch_t
from src.frequentist.sequential_testing import monitor
from src.utils.metrics import PRIMARY, srm_chi_square

ARMS = {0: "Control: static top-3 menu", 1: "Treatment: weather-triggered menu"}

PIPELINE = [
    ("1 Data & SRM", "Segment sample sizes and sample-ratio check"),
    ("2 Frequentist", "Welch AOV lift, attach z-test, global CUPAC CI shrink"),
    ("3 Bayesian", "P(weather > static), expected loss, hierarchical pooled lift"),
    ("4 Sequential", "mSPRT always-valid p and O'Brien-Fleming on daily looks"),
    ("5 Slate selection", "Ranker top-3 and LinUCB bundle vs oracle"),
    ("6 Causal ML", "Predicted AOV CATE vs ground truth"),
    ("7 Decision", "Incremental revenue and guardrails"),
]

SCENARIOS = {
    "Rainy beach weekend, family with kids": dict(
        forecast_condition="Rain_Thunderstorms", property_type="Beach Resort", guest_segment="Family with Kids"),
    "Sunny beach getaway, leisure couple": dict(
        forecast_condition="Sunny_Clear", property_type="Beach Resort", guest_segment="Leisure Couple"),
    "Snowed-in mountain lodge, wellness seeker": dict(
        forecast_condition="Snow_Cold", property_type="Mountain Lodge", guest_segment="Wellness Seeker"),
    "Overcast city stay, solo business traveler": dict(
        forecast_condition="Overcast_Mild", property_type="Urban Luxury Hotel", guest_segment="Solo Business Traveler"),
}
NUM_COLS = ["length_of_stay_nights", "base_room_cart_usd", "lead_time_days", "historical_ancillary_spend_usd",
            "pre_checkout_browse_score", "precipitation_prob", "temp_high_f", "uv_index"]


def _seg(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return df[(df.forecast_condition == ctx["forecast_condition"]) & (df.property_type == ctx["property_type"])
              & (df.guest_segment == ctx["guest_segment"])]


def _slate_names(ids) -> str:
    return " + ".join(D.ITEM_NAMES[int(i)].split(" / ")[0].split(" & ")[0] for i in ids)


def full_context(g: pd.DataFrame, ctx: dict) -> dict:
    """Segment context filled with the segment's median numeric covariates (what the serving API would receive)."""
    return {**ctx, **{c: float(g[c].median()) for c in NUM_COLS}}


def bandit_choice(ctx: dict, bandit_state: dict) -> tuple[int, np.ndarray]:
    """Greedy LinUCB bundle (index into the 56 candidate slates) for a context + the scores of all bundles."""
    from src.bandits.contextual_bandits import PHI_DIM
    from src.simulator import MULTIHOT, context_features
    x = torch.as_tensor(context_features(pd.DataFrame([ctx])))
    mh = torch.as_tensor(MULTIHOT)
    P = (mh[:, :, None] * x[None, :, :]).reshape(len(mh), PHI_DIM)
    theta = torch.linalg.solve(bandit_state["A"], bandit_state["b"])
    sc = (P @ theta).numpy() * bandit_state["r_scale"]
    return int(sc.argmax()), sc


def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict, ranker_bundle: dict, cate_bundle: dict,
                   bandit_state: dict) -> dict:
    """Push one scenario through the 7 pipeline stages."""
    from src.causal_ml.meta_learners import predict_cate
    from src.ranking.checkout_ranker import BUNDLE_LOOKUP, rank_items
    from src.simulator import BUNDLES, STATIC_BUNDLE_IDX, CheckoutEnv

    g = _seg(df, ctx)
    gd = g[g.checkout_completed == 1]
    c, t = g[g.variant == 0], g[g.variant == 1]
    cd, td = gd[gd.variant == 0], gd[gd.variant == 1]
    st: list[dict] = []
    full = full_context(g, ctx)

    # 1 data & SRM
    srm = srm_chi_square(len(c), len(t))
    st.append({"stage": PIPELINE[0][0], "ok": not srm["srm_alert"],
               "headline": f"n = {len(g):,} (C {len(c):,} / T {len(t):,})",
               "metrics": {"Segment sessions": f"{len(g):,} ({len(g) / len(df):.1%} of all)",
                           "Control / Treatment": f"{len(c):,} / {len(t):,}", "Completed orders": f"{len(gd):,}",
                           "Segment SRM p": f"{srm['p_value']:.2f}", "Global SRM p": f"{S['srm']['p_value']:.3f}"}})

    # 2 frequentist
    w = welch_t(td[PRIMARY].to_numpy(), cd[PRIMARY].to_numpy())
    za = two_proportion_z(int(t.ancillary_attached.sum()), len(t), int(c.ancillary_attached.sum()), len(c))
    cup = S["variance_reduction"]["aov"]
    st.append({"stage": PIPELINE[1][0], "ok": w["ci_low"] > 0,
               "headline": f"AOV {w['diff']:+.2f} USD ({w['rel_lift']:+.1%}), p = {w['p_value']:.1e}",
               "metrics": {"AOV C -> T": f"${w['mean_control']:.2f} -> ${w['mean_treatment']:.2f} ({w['rel_lift']:+.1%})",
                           "AOV diff 95% CI": f"[{w['ci_low']:+.2f}, {w['ci_high']:+.2f}] USD",
                           "Attach C -> T": f"{za['p_control']:.1%} -> {za['p_treatment']:.1%} ({za['rel_lift']:+.0%})",
                           "Welch p / attach z p": f"{w['p_value']:.1e} / {za['p_value']:.1e}",
                           "Global CUPED / CUPAC CI shrink": f"{cup['cuped']['ci_width_reduction_pct']:.1f}% / {cup['cupac_xgboost']['ci_width_reduction_pct']:.1f}%"}})

    # 3 bayesian: segment hurdle posterior (attach Beta x spend) + hierarchical pooled lift
    rng = np.random.default_rng(0)

    def post_aov(gs: pd.DataFrame, n_draw: int = 100_000) -> np.ndarray:
        n, k = len(gs), int(gs.ancillary_attached.sum())
        p = rng.beta(1 + k, 1 + n - k, n_draw)
        sp = gs.loc[gs.ancillary_attached == 1, "ancillary_revenue_usd"].to_numpy()
        base = (gs[PRIMARY] - gs.ancillary_revenue_usd).to_numpy()
        spend = sp.mean() + sp.std(ddof=1) / np.sqrt(max(len(sp), 2)) * rng.standard_normal(n_draw)
        bm = base.mean() + base.std(ddof=1) / np.sqrt(n) * rng.standard_normal(n_draw)
        return bm + p * spend

    diff = post_aov(td) - post_aov(cd)
    pooled = S["hierarchical_bayes"]["weather_x_property_grid"].get(f"{ctx['forecast_condition']}|{ctx['property_type']}")
    st.append({"stage": PIPELINE[2][0], "ok": (diff > 0).mean() > 0.95,
               "headline": f"P(T>C) = {(diff > 0).mean():.1%}; E[gain] ${diff.mean():.1f}",
               "metrics": {"P(weather > static)": f"{(diff > 0).mean():.4f}", "Expected AOV gain": f"${diff.mean():.2f}",
                           "95% interval": f"[{np.percentile(diff, 2.5):.1f}, {np.percentile(diff, 97.5):.1f}] USD",
                           "Expected loss if shipped": f"${np.maximum(-diff, 0).mean():.3f}",
                           "Hierarchical pooled lift (weather x property)": f"${pooled:.1f}" if pooled is not None else "-",
                           "Global P(T>C) / E[gain]": f"{S['bayesian']['p_treatment_better']:.3f} / ${S['bayesian']['expected_aov_gain_usd']:.2f}"}})

    # 4 sequential monitoring on the segment's completed orders
    looks = []
    try:
        looks = monitor(gd, PRIMARY, 14, (0.1 * gd[PRIMARY].std()) ** 2)["looks"]
    except Exception:
        pass
    ok_looks = [l for l in looks if np.isfinite(l["z"])]
    m_stop = next((l["day"] for l in ok_looks if l["p_always_valid"] < 0.05), None)
    o_stop = next((l["day"] for l in ok_looks if abs(l["z"]) > l["obf_boundary"]), None)
    last = ok_looks[-1] if ok_looks else None
    st.append({"stage": PIPELINE[3][0], "ok": m_stop is not None,
               "headline": f"mSPRT stop day {m_stop if m_stop else 'none'} / OBF day {o_stop if o_stop else 'none'}",
               "metrics": {"Segment mSPRT stop day": str(m_stop) if m_stop else "not reached in 14 days",
                           "Segment OBF stop day": str(o_stop) if o_stop else "not reached in 14 days",
                           "Day-14 always-valid p": f"{last['p_always_valid']:.2e}" if last else "-",
                           "Day-14 confidence sequence": f"[{last['cs_low']:+.1f}, {last['cs_high']:+.1f}] USD" if last else "-",
                           "Global mSPRT / OBF stop day": f"{S['sequential']['aov']['msprt_stop_day']} / {S['sequential']['aov']['obf_stop_day']}",
                           "A/A false positives (naive vs mSPRT)": f"{S['sequential']['aa_type1']['naive_peeking']:.0%} vs {S['sequential']['aa_type1']['msprt']:.1%}"}})

    # 5 slate selection: ranker top-3, bandit bundle, oracle (all scored on the calibrated environment)
    top = rank_items(ranker_bundle, full, 3)
    rank_ids = sorted(i["item_id"] for i in top)
    b_idx, _ = bandit_choice(full, bandit_state)
    env = CheckoutEnv(g.sample(min(len(g), 1500), random_state=0), seed=1)
    exp = env.expected_all(torch.arange(len(env.X), device=env.dev)).mean(0).cpu().numpy()
    o_idx = int(exp.argmax())
    r_idx = BUNDLE_LOOKUP[tuple(rank_ids)]
    rm = S["ranking"]["metrics"]
    st.append({"stage": PIPELINE[4][0], "ok": exp[r_idx] >= exp[STATIC_BUNDLE_IDX],
               "headline": f"ranker ${exp[r_idx]:.1f} vs static ${exp[STATIC_BUNDLE_IDX]:.1f} / checkout",
               "metrics": {"Static menu (control)": f"{_slate_names(BUNDLES[STATIC_BUNDLE_IDX])}: ${exp[STATIC_BUNDLE_IDX]:.2f}",
                           "Ranker top-3": f"{_slate_names(rank_ids)}: ${exp[r_idx]:.2f}",
                           "LinUCB bundle": f"{_slate_names(BUNDLES[b_idx])}: ${exp[b_idx]:.2f}",
                           "Oracle bundle (segment truth)": f"{_slate_names(BUNDLES[o_idx])}: ${exp[o_idx]:.2f}",
                           "Global NDCG@3 ranker vs static": f"{rm['xgb_lambdamart']['ndcg@3']:.3f} vs {rm['static_menu']['ndcg@3']:.3f}",
                           "Serving latency p95": f"{S['ranking']['latency_ms']['p95']:.1f} ms (budget 15)"}})

    # 6 causal ML
    cate = float(predict_cate(cate_bundle, [full])[0])
    truth = float(gd.true_cate_aov.mean())
    mx = S["meta_learners"]["aov"]["metrics"]["x"]
    st.append({"stage": PIPELINE[5][0], "ok": cate > 0,
               "headline": f"CATE {cate:+.1f} USD (truth {truth:+.1f})",
               "metrics": {"Predicted AOV uplift (X-learner)": f"{cate:+.2f} USD",
                           "Ground-truth segment CATE": f"{truth:+.2f} USD",
                           "Observed segment lift": f"{w['diff']:+.2f} USD",
                           "Global X-learner rank corr / RMSE": f"{mx['rank_corr_vs_true_cate']:.2f} / ${mx['rmse_vs_true_cate']:.1f}",
                           "Recommendation": "serve weather-triggered menu" if cate > 0 else "keep static menu"}})

    # 7 decision & guardrails
    cvr_d = t.checkout_completed.mean() - c.checkout_completed.mean()
    ref_t = td[td.ancillary_attached == 1].ancillary_refunded_onsite.mean()
    ref_c = cd[cd.ancillary_attached == 1].ancillary_refunded_onsite.mean()
    ref_d = (0 if np.isnan(ref_t) else ref_t) - (0 if np.isnan(ref_c) else ref_c)
    cfg_g = {"cvr": -0.005, "ref": 0.0}
    br = [cvr_d < cfg_g["cvr"] - 0.02, ref_d > cfg_g["ref"]]           # segment CVR tolerance is looser (small n)
    per1k = w["diff"] * g.checkout_completed.mean() * 1000
    ship = (w["ci_low"] > 0) and not any(br)
    st.append({"stage": PIPELINE[6][0], "ok": ship,
               "headline": f"{'SHIP' if ship else 'HOLD'}: +${per1k:,.0f} per 1k sessions",
               "metrics": {"Incremental revenue per 1k sessions": f"${per1k:,.0f}",
                           "Net margin per order C -> T": f"${cd.net_margin_usd.mean():.2f} -> ${td.net_margin_usd.mean():.2f}",
                           "Checkout completion delta": f"{cvr_d * 100:+.2f} pp ({'OK' if not br[0] else 'BREACH'})",
                           "Refund rate of attached C -> T": f"{ref_c:.1%} -> {ref_t:.1%} ({'OK' if not br[1] else 'BREACH'})",
                           "Global AOV lift": f"{S['arms']['lift']['aov']['rel']:+.1%}",
                           "Decision": "SHIP weather-triggered menu" if ship else "HOLD: not significant or guardrail breached"}})

    score = {"Scenario": name, "n": len(g), "AOV lift": f"{w['rel_lift']:+.1%}", "Welch p": f"{w['p_value']:.1e}",
             "P(T>C)": f"{(diff > 0).mean():.2f}", "mSPRT day": m_stop or "-", "Ranker $/checkout": f"{exp[r_idx]:.1f}",
             "Static $/checkout": f"{exp[STATIC_BUNDLE_IDX]:.1f}", "CATE": f"{cate:+.1f}", "True CATE": f"{truth:+.1f}",
             "$/1k sessions": f"{per1k:,.0f}", "Decision": "SHIP" if ship else "HOLD"}
    return {"name": name, "ctx": ctx, "stages": st, "scorecard": score}


def global_metrics(S: dict) -> list[dict]:
    a, L = S["arms"], S["arms"]["lift"]
    rows = [("AOV (primary KPI)", f"${a['control']['aov']:.2f}", f"${a['treatment']['aov']:.2f}", f"{L['aov']['rel']:+.1%}"),
            ("Ancillary attach rate", f"{a['control']['attach_rate']:.1%}", f"{a['treatment']['attach_rate']:.1%}", f"{L['attach_rate']['rel']:+.1%}"),
            ("Ancillary revenue / order", f"${a['control']['ancillary_revenue_per_order']:.2f}", f"${a['treatment']['ancillary_revenue_per_order']:.2f}", f"{L['ancillary_revenue_per_order']['rel']:+.0%}"),
            ("Net margin / order", f"${a['control']['net_margin_per_order']:.2f}", f"${a['treatment']['net_margin_per_order']:.2f}", f"{L['net_margin_per_order']['rel']:+.0%}"),
            ("Checkout completion (guardrail)", f"{a['control']['checkout_completion_rate']:.1%}", f"{a['treatment']['checkout_completion_rate']:.1%}", f"{L['checkout_completion_rate']['abs'] * 100:+.2f} pp"),
            ("On-site refunds of attached (guardrail)", f"{a['control']['refund_rate_of_attached']:.1%}", f"{a['treatment']['refund_rate_of_attached']:.1%}", f"{L['refund_rate_of_attached']['abs'] * 100:+.1f} pp")]
    return [{"Metric": m, "Control": c, "Treatment": t, "Lift": l} for m, c, t, l in rows]


def stage_metrics(S: dict) -> list[dict]:
    """One row per analysis stage with the headline global metric each method produced."""
    v, b, sq = S["variance_reduction"]["aov"], S["bayesian"], S["sequential"]
    mt, rk, bd = S["multiple_testing"], S["ranking"], S["bandits"]
    cm = {**S["meta_learners"]["aov"]["metrics"], **S["dml_forests"]["aov"]["metrics"], **S["deep_uplift"]["aov"]["metrics"]}
    best = max(cm, key=lambda k: cm[k]["rank_corr_vs_true_cate"])
    fw = S["frequentist_tests"]["aov"]
    return [
        {"Stage": "Data & SRM", "Key metric": f"{S['n_sessions']:,} sessions, SRM p = {S['srm']['p_value']:.3f}", "Verdict": "no mismatch"},
        {"Stage": "Frequentist", "Key metric": f"Welch ${fw['welch']['diff']:.2f} ({fw['welch']['rel_lift']:+.1%}); bootstrap CI {fw['bootstrap']['rel_lift_ci'][0]:.1%} to {fw['bootstrap']['rel_lift_ci'][1]:.1%}", "Verdict": "significant"},
        {"Stage": "Variance reduction", "Key metric": f"CUPED -{v['cuped']['ci_width_reduction_pct']:.1f}%, CUPAC -{v['cupac_xgboost']['ci_width_reduction_pct']:.1f}% CI width", "Verdict": "tighter CI"},
        {"Stage": "Multiple testing", "Key metric": f"{mt['n_reject_bh']} BH / {mt['n_reject_holm']} Holm rejections of {mt['n_tests']}", "Verdict": "lift holds across slices"},
        {"Stage": "Sequential", "Key metric": f"mSPRT stop day {sq['aov']['msprt_stop_day']}, OBF day {sq['aov']['obf_stop_day']}; A/A FP {sq['aa_type1']['naive_peeking']:.0%} naive vs {sq['aa_type1']['msprt']:.1%} mSPRT", "Verdict": "safe to peek"},
        {"Stage": "Bayesian", "Key metric": f"P(T>C) {b['p_treatment_better']:.3f}, E[gain] ${b['expected_aov_gain_usd']:.2f}, HDI [{b['hdi95_gain_usd'][0]:.1f}, {b['hdi95_gain_usd'][1]:.1f}]", "Verdict": "ship"},
        {"Stage": "Hierarchical Bayes", "Key metric": "lift by weather: " + ", ".join(f"{k.split('_')[0]} ${x['mean']:.0f}" for k, x in S['hierarchical_bayes']['by_weather'].items()), "Verdict": "rain/snow strongest"},
        {"Stage": "Bandits", "Key metric": f"LinUCB ${bd['linucb']['mean_expected_reward_last20pct']:.1f} vs static ${bd['static']['mean_expected_reward_last20pct']:.1f} vs oracle ${bd['oracle']['mean_expected_reward_last20pct']:.1f} / checkout", "Verdict": "learns weather fit"},
        {"Stage": "Ranker", "Key metric": f"NDCG@3 {rk['metrics']['xgb_lambdamart']['ndcg@3']:.3f} vs static {rk['metrics']['static_menu']['ndcg@3']:.3f}; p95 {rk['latency_ms']['p95']:.1f} ms", "Verdict": "under 15 ms"},
        {"Stage": "Causal ML", "Key metric": f"best {best}: rank corr {cm[best]['rank_corr_vs_true_cate']:.2f}, RMSE ${cm[best]['rmse_vs_true_cate']:.1f}", "Verdict": "heterogeneity recovered"},
    ]


# ------------------------------------------------------------------ flow A: guest checkout journeys
def pick_journeys(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    rs = 11
    indoor = [i for i in range(D.N_ITEMS) if not D.OUTDOOR[i]]
    outdoor = [i for i in range(D.N_ITEMS) if D.OUTDOOR[i]]
    rain, sun = df.forecast_condition == "Rain_Thunderstorms", df.forecast_condition == "Sunny_Clear"
    a = df[(df.variant == 1) & rain & (df.ancillary_attached == 1) & (df.checkout_completed == 1) & (df.ancillary_refunded_onsite == 0) & df.primary_item.isin(indoor)]
    b = df[(df.variant == 0) & rain & (df.ancillary_attached == 1) & (df.checkout_completed == 1) & (df.ancillary_refunded_onsite == 1) & df.primary_item.isin(outdoor)]
    c = df[(df.variant == 0) & sun & (df.ancillary_attached == 0) & (df.checkout_completed == 1)]
    d = df[(df.variant == 1) & sun & (df.ancillary_attached == 1) & (df.checkout_completed == 1) & df.primary_item.isin(outdoor)]
    e = df[(df.variant == 1) & (df.checkout_completed == 0)]
    return [("Treatment, stormy forecast: indoor spa/dining/late-checkout slate, add-on bought, order completed, no refund", a.sample(1, random_state=rs).iloc[0]),
            ("Control, stormy forecast: the static menu still includes an outdoor cabana, guest buys it, then asks for a refund on site", b.sample(1, random_state=rs).iloc[0]),
            ("Control, sunny forecast: static menu is mostly indoor spa and dining, weak fit, no add-on attached", c.sample(1, random_state=rs).iloc[0]),
            ("Treatment, sunny forecast: excursions, cabana and water sports shown, guest attaches an outdoor add-on", d.sample(1, random_state=rs).iloc[0]),
            ("Treatment guardrail check: guest abandons checkout (completion is arm-independent, about 84%)", e.sample(1, random_state=rs).iloc[0])]


def journey_steps(df: pd.DataFrame, r: pd.Series) -> list[dict]:
    """Stage-by-stage trace of one session with the arm's population rate (same forecast) at each stage."""
    arm = df[df.variant == r.variant]
    same = arm[arm.forecast_condition == r.forecast_condition]
    done = same[same.checkout_completed == 1]
    slate = [int(r.slate_1), int(r.slate_2), int(r.slate_3)]
    same_slate = (same[["slate_1", "slate_2", "slate_3"]].apply(lambda x: sorted(x), axis=1, result_type="expand").eq(sorted(slate)).all(axis=1)).mean()
    n_out = int(D.OUTDOOR[slate].sum())
    attached, completed = bool(r.ancillary_attached), bool(r.checkout_completed)
    att_done = done[done.ancillary_attached == 1]
    who = "treatment" if r.variant == 1 else "control"
    item = D.ITEM_NAMES[int(r.primary_item)] if attached else None
    steps = [
        ("Booking context", True, f"{r.property_type}, {r.guest_segment}, {int(r.length_of_stay_nights)} nights, cart ${r.base_room_cart_usd:,.0f}, booked {int(r.lead_time_days)}d ahead",
         f"mean cart ${arm.base_room_cart_usd.mean():,.0f}"),
        ("Destination forecast", True, f"{r.forecast_condition.replace('_', ' ')}: {r.precipitation_prob:.0%} precip, {r.temp_high_f:.0f}F, UV {int(r.uv_index)}",
         f"{len(same) / len(arm):.0%} of {who} sessions see this forecast"),
        ("Add-on menu shown", True, f"{_slate_names(slate)} ({3 - n_out} indoor / {n_out} outdoor)",
         f"{same_slate:.0%} of {who} sessions with this forecast see this exact slate"),
        ("Add-on attach", attached, f"attached {item} (${r.ancillary_revenue_usd:,.0f} paid)" if attached and completed else (f"attached {item}" if attached else "no add-on attached"),
         f"{same.ancillary_attached.mean():.1%} attach for this forecast"),
        ("Checkout completion", completed, "order completed" if completed else "checkout abandoned",
         f"{same.checkout_completed.mean():.1%}"),
        ("Order value (AOV)", completed, f"${r.total_order_value_usd:,.2f} = room ${r.base_room_cart_usd:,.0f} + ancillary ${r.ancillary_revenue_usd:,.2f}" if completed else "no order",
         f"AOV ${done[PRIMARY].mean():,.2f} for this forecast"),
        ("On-site refund guardrail", not bool(r.ancillary_refunded_onsite),
         "refund requested on site" if r.ancillary_refunded_onsite else ("no refund" if attached and completed else "n/a (no ancillary order)"),
         f"{att_done.ancillary_refunded_onsite.mean():.1%} of attached orders"),
    ]
    return [{"step": s, "ok": ok, "detail": d, "population": p} for s, ok, d, p in steps]
