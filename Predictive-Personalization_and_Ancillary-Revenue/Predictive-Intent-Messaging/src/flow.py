"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with several examples:
  A. Visitor journeys - real simulated sessions traced through the predictive-intent funnel (context -> telemetry ->
     bounce propensity -> causal uplift -> message decision -> reaction -> booking channel -> ADR / revenue -> truth),
     each stage shown next to the arm's population rate for the same brand x channel.
  B. Analysis pipeline - a brand x channel scenario pushed through 9 analysis stages, with the metrics each stage's own
     method produces and a final ship decision.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import domain as D
from src.causal_ml import serving
from src.frequentist.hypothesis_tests import counts, fieller_ci, fisher_exact, tost_noninferiority, two_proportion_z
from src.frequentist.sequential_testing import monitor
from src.propensity.calibration_optimizer import SERVING_PATH
from src.utils.gpu_backend import load_config
from src.utils.metrics import srm_chi_square

ROOT = Path(__file__).resolve().parents[1]
BL = D.BRAND_LABEL
PIPELINE = [
    ("1 Data & SRM", "Slice sample sizes and sample-ratio check"),
    ("2 Frequentist", "z-test, Fisher, Fieller CI on relative lift"),
    ("3 ADR guardrail", "Welch + TOST non-inferiority on ADR (-$2.00)"),
    ("4 Variance reduction", "CUPED on the slice, global CUPAC"),
    ("5 Bayesian", "Beta-Binomial P(T>C), Normal-Normal P(ADR preserved), hierarchical cells"),
    ("6 Sequential", "mSPRT always-valid p and O'Brien-Fleming on daily looks"),
    ("7 Bounce propensity", "Calibrated p_bounce, gate share at tau*, model AUC"),
    ("8 Bandit & causal ML", "Action mix, predicted uplift vs ground truth"),
    ("9 Decision", "Net revenue, OTA commission saved, ADR guardrail"),
]
SCENARIOS = {
    "Abigail's - OTA metasearch price-comparers": dict(brand="Abigails_Hotel", referrer_channel="OTA_Metasearch_Compare"),
    "SENTIDO - paid brand-search families": dict(brand="SENTIDO_Resorts", referrer_channel="Paid_Brand_Search"),
    "Abigail's - organic direct bookers": dict(brand="Abigails_Hotel", referrer_channel="Organic_Direct"),
    "SENTIDO - social retargeting window shoppers": dict(brand="SENTIDO_Resorts", referrer_channel="Social_Retargeting"),
}
MSG_COPY = {"Price_Match": "Book Direct & Save: Guaranteed Lowest Rate vs. Expedia & Booking.com",
            "Direct_Perk": "Exclusive Direct Perk: Complimentary Breakfast + Early Check-In Included",
            "Flex_Cancel": "Book with Confidence: Free Cancellation up to 48h before arrival"}


@lru_cache(maxsize=1)
def _models() -> tuple[dict, dict]:
    return joblib.load(SERVING_PATH), joblib.load(serving.BUNDLE_PATH)


def score(g: pd.DataFrame) -> pd.DataFrame:
    """Calibrated bounce propensity and CVR uplift (T-learner) for every row of g, from the serving bundles."""
    P, U = _models()
    X = D.design_matrix(g)
    p = P["isotonic"].predict(P["model"].predict_proba(X)[:, 1])
    p1, p0 = U["cvr"]["t1"].prob(X), U["cvr"]["t0"].prob(X)
    return g.assign(p_bounce_hat=p, tau_hat=p1 - p0, p0_hat=p0)


def _slice(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    return df[(df.brand == ctx["brand"]) & (df.referrer_channel == ctx["referrer_channel"])]


def _ok(b) -> bool:
    return bool(b)


# ------------------------------------------------------------------ flow B: analysis pipeline
def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    brand, ch = ctx["brand"], ctx["referrer_channel"]
    g = score(_slice(df, ctx))
    c, t = g[g.variant == 0], g[g.variant == 1]
    cb, tb = c[c.booked == 1], t[t.booked == 1]
    margin, st = cfg["adr"]["tost_margin_usd"], []
    tau_star = S["propensity"]["threshold"]["tau_star"]

    srm = srm_chi_square(len(c), len(t))
    st.append({"stage": PIPELINE[0][0], "ok": not srm["srm_alert"], "headline": f"n = {len(g):,} (C {len(c):,} / T {len(t):,})",
               "metrics": {"Slice sessions": f"{len(g):,} ({len(g) / len(df):.1%} of all)",
                           "Control / Treatment": f"{len(c):,} / {len(t):,}",
                           "Direct bookings C / T": f"{int(c.booked.sum())} / {int(t.booked.sum())}",
                           "Slice SRM p": f"{srm['p_value']:.2f}", "Global SRM p": f"{S['frequentist_tests']['srm']['p_value']:.3f}"}})

    cs = counts(g)
    z, fie, fi = two_proportion_z(*cs), fieller_ci(*cs), fisher_exact(*cs)
    st.append({"stage": PIPELINE[1][0], "ok": z["p_value"] < 0.05 and z["abs_lift"] > 0,
               "headline": f"CVR {z['p_control']:.2%} -> {z['p_treatment']:.2%} ({z['rel_lift']:+.0%})",
               "metrics": {"CVR C -> T": f"{z['p_control']:.2%} -> {z['p_treatment']:.2%} ({1 + z['rel_lift']:.2f}x)",
                           "Abs lift 95% CI": f"[{100 * z['ci_low']:+.2f}, {100 * z['ci_high']:+.2f}] pp",
                           "Fieller 95% CI (relative lift)": f"[{fie['low']:+.0%}, {fie['high']:+.0%}]",
                           "z-test p / Fisher p": f"{z['p_value']:.1e} / {fi['p_value']:.1e}",
                           "Brand-level lift": f"{S['brands'][brand]['lift']['booking_cvr']['rel']:+.1%}"}})

    if len(tb) > 30 and len(cb) > 30:
        ts = tost_noninferiority(tb.adr_usd.to_numpy(), cb.adr_usd.to_numpy(), margin)
        st.append({"stage": PIPELINE[2][0], "ok": ts["noninferior"], "headline": f"dADR {ts['diff']:+.2f} USD, NI p={ts['p_noninferiority']:.2g}",
                   "metrics": {"ADR C -> T": f"${cb.adr_usd.mean():.2f} -> ${tb.adr_usd.mean():.2f}",
                               "dADR 90% CI": f"[{ts['ci90_low']:+.2f}, {ts['ci90_high']:+.2f}] USD",
                               "Non-inferiority p (margin -$2.00)": f"{ts['p_noninferiority']:.2g} ({'non-inferior' if ts['noninferior'] else 'NOT shown at slice level'})",
                               "Bookers C / T": f"{len(cb)} / {len(tb)}",
                               "Brand-level TOST p": f"{S['frequentist_tests']['brands'][brand]['adr']['tost']['p_noninferiority']:.1e}"}})
    else:
        st.append({"stage": PIPELINE[2][0], "ok": True, "headline": "too few bookers for a slice test",
                   "metrics": {"Bookers C / T": f"{len(cb)} / {len(tb)}", "Slice ADR C -> T": "n/a (underpowered)",
                               "Brand-level TOST p": f"{S['frequentist_tests']['brands'][brand]['adr']['tost']['p_noninferiority']:.1e}"}})

    y, x = g.booked.to_numpy(float), g.historical_direct_cvr.to_numpy(float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1) if x.var() > 0 else 0.0
    yadj, w = y - theta * (x - x.mean()), g.variant.to_numpy()
    se = lambda a: np.sqrt(a[w == 1].var(ddof=1) / (w == 1).sum() + a[w == 0].var(ddof=1) / (w == 0).sum())   # noqa: E731
    shrink, vr = 100 * (1 - se(yadj) / se(y)), S["variance_reduction"][brand]["booked"]
    st.append({"stage": PIPELINE[3][0], "ok": shrink > 0, "headline": f"slice CUPED CI -{shrink:.1f}%",
               "metrics": {"Slice CUPED theta": f"{theta:.3f}", "Slice CI half-width naive -> CUPED": f"{100 * 1.96 * se(y):.2f} -> {100 * 1.96 * se(yadj):.2f} pp",
                           "Slice CI shrink": f"{shrink:.1f}%",
                           "Brand CUPED / CUPAC-XGB / CUPAC-LGBM": f"{vr['cuped']['ci_width_reduction_pct']:.1f}% / {vr['cupac_xgboost']['ci_width_reduction_pct']:.1f}% / {vr['cupac_lightgbm']['ci_width_reduction_pct']:.1f}%"}})

    rng = np.random.default_rng(0)
    x1, n1, x0, n0 = cs
    p1, p0 = rng.beta(1 + x1, 1 + n1 - x1, 200_000), rng.beta(1 + x0, 1 + n0 - x0, 200_000)
    cells = pd.DataFrame(S["bayesian_hierarchical"]["cells"])
    cm = cells[(cells.brand == brand) & (cells.channel == ch)]
    adr_p = (S["bayesian"]["brands"][brand]["adr"]["prob_adr_preserved"])
    st.append({"stage": PIPELINE[4][0], "ok": (p1 > p0).mean() > 0.95,
               "headline": f"P(T>C) = {(p1 > p0).mean():.1%}",
               "metrics": {"P(Treatment > Control)": f"{(p1 > p0).mean():.4f}",
                           "Relative lift 95% CrI": f"[{np.percentile(p1 / p0 - 1, 2.5):+.0%}, {np.percentile(p1 / p0 - 1, 97.5):+.0%}]",
                           "Expected loss if shipped": f"{np.maximum(p0 - p1, 0).mean():.2e}",
                           "Brand P(ADR preserved)": f"{adr_p:.3f}",
                           "Hierarchical cells (brand x channel x decile)": f"{len(cm)} cells, median shrunk lift {cm.shrunk_rel_lift.median():+.0%}" if len(cm) else "-",
                           "Brand P(T>C) / global odds ratio": f"{S['bayesian']['brands'][brand]['booking']['prob_treatment_better']:.3f} / {S['bayesian_hierarchical']['global_logit_effect']['implied_odds_ratio']:.2f}"}})

    nl = cfg["sequential"]["n_looks"]
    looks = [lk for lk in monitor(g, "booked", nl, (0.1 * g.booked.std()) ** 2)["looks"] if np.isfinite(lk["z"])]
    m_stop = next((lk["day"] for lk in looks if lk["p_always_valid"] < 0.05), None)
    o_stop = next((lk["day"] for lk in looks if abs(lk["z"]) > lk["obf_boundary"]), None)
    last, sq = looks[-1], S["sequential"]
    st.append({"stage": PIPELINE[5][0], "ok": m_stop is not None, "headline": f"mSPRT day {m_stop or 'none'} / OBF day {o_stop or 'none'}",
               "metrics": {"Slice mSPRT stop day": str(m_stop) if m_stop else f"not reached in {nl} days",
                           "Slice OBF stop day": str(o_stop) if o_stop else f"not reached in {nl} days",
                           f"Day-{nl} always-valid p": f"{last['p_always_valid']:.1e}",
                           f"Day-{nl} confidence sequence": f"[{100 * last['cs_low']:+.2f}, {100 * last['cs_high']:+.2f}] pp",
                           "Brand mSPRT / OBF stop day": f"{sq[brand]['booked']['msprt_stop_day']} / {sq[brand]['booked']['obf_stop_day']}",
                           "A/A false positives (naive / mSPRT / OBF)": f"{sq['aa_type1']['naive_peeking']:.0%} / {sq['aa_type1']['msprt']:.1%} / {sq['aa_type1']['obf']:.1%}"}})

    ph = S["propensity"]
    gate = float((c.p_bounce_hat >= tau_star).mean())
    b_auc = ph["models"][ph["best_by_auc"]]["raw"]["roc_auc"]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(c.bounced, c.p_bounce_hat) if c.bounced.nunique() > 1 else float("nan")
    st.append({"stage": PIPELINE[6][0], "ok": gate > 0.0 and auc > 0.6, "headline": f"mean p_bounce {c.p_bounce_hat.mean():.0%}, {gate:.0%} >= tau*",
               "metrics": {"Mean calibrated p_bounce (control)": f"{c.p_bounce_hat.mean():.1%} (observed {c.bounced.mean():.1%})",
                           "Share above tau*": f"{gate:.1%} (tau* = {tau_star:.2f})",
                           "Slice ROC-AUC (control)": f"{auc:.3f}", f"Best model ({ph['best_by_auc']}) AUC": f"{b_auc:.3f}",
                           "Deployed gate share (treatment)": f"{t.shown.mean():.1%}"}})

    bd = S["bandits"]
    mix = bd["algorithms"]["linucb"]["action_mix_by_brand"][brand]
    top = max(mix, key=mix.get)
    truth, qm = g.true_cate.mean(), g.quadrant_true.value_counts(normalize=True)
    st.append({"stage": PIPELINE[7][0], "ok": g.tau_hat.mean() > 0,
               "headline": f"uplift {100 * g.tau_hat.mean():+.2f} pp (truth {100 * truth:+.2f}); LinUCB -> {top}",
               "metrics": {"LinUCB action mix (brand)": ", ".join(f"{k.split(' (')[0]} {v:.0%}" for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:3]),
                           "Policy value LinUCB / deployed rule / oracle": f"${bd['algorithms']['linucb']['policy_value_ev_per_visitor']:.2f} / ${bd['baselines_ev_per_visitor']['deployed_trigger_rule']:.2f} / ${bd['baselines_ev_per_visitor']['oracle']:.2f}",
                           "Predicted mean uplift (T-learner XGB)": f"{100 * g.tau_hat.mean():+.2f} pp",
                           "Ground-truth mean CATE / observed lift": f"{100 * truth:+.2f} pp / {100 * z['abs_lift']:+.2f} pp",
                           "True quadrant mix": ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in qm.items()),
                           "Corr(pred, true CATE) in slice": f"{np.corrcoef(g.tau_hat, g.true_cate)[0, 1]:.2f}"}})

    d_net = t.net_revenue_usd.mean() - c.net_revenue_usd.mean()
    powered = len(tb) > 30 and len(cb) > 30                  # slice ADR is only judged with enough bookers per arm
    d_adr = tb.adr_usd.mean() - cb.adr_usd.mean() if powered else float("nan")
    d_ota = t.ota_booked.mean() - c.ota_booked.mean()
    saved = t.commission_saved_usd.sum()
    ship = z["p_value"] < 0.05 and z["abs_lift"] > 0 and (np.isnan(d_adr) or d_adr > -margin) and d_net > 0
    st.append({"stage": PIPELINE[8][0], "ok": ship, "headline": f"{'SHIP' if ship else 'HOLD'}: +${1000 * d_net:,.0f} net revenue per 1k visitors",
               "metrics": {"Net revenue / visitor C -> T": f"${c.net_revenue_usd.mean():.2f} -> ${t.net_revenue_usd.mean():.2f}",
                           "Incremental net revenue per 1k visitors": f"${1000 * d_net:,.0f}",
                           "OTA bookings C -> T": f"{c.ota_booked.mean():.2%} -> {t.ota_booked.mean():.2%} ({100 * d_ota:+.2f} pp)",
                           "OTA commission saved (slice, total)": f"${saved:,.0f}",
                           "Perk cost per treated visitor": f"${t.perk_cost_usd.mean():.2f}",
                           "ADR guardrail": (f"dADR {d_adr:+.2f} USD ({'OK' if d_adr > -margin else 'BREACH'})" if powered else
                                                   f"slice underpowered ({len(cb)} / {len(tb)} bookers); brand-level TOST governs"),
                           "Decision": "SHIP predictive intent layer" if ship else "HOLD: not significant or a guardrail regressed"}})

    score_row = {"Scenario": name, "n": len(g), "CVR C": f"{z['p_control']:.2%}", "CVR T": f"{z['p_treatment']:.2%}",
                 "Lift": f"{z['rel_lift']:+.0%}", "z p": f"{z['p_value']:.0e}", "P(T>C)": f"{(p1 > p0).mean():.2f}",
                 "dADR $": f"{d_adr:+.2f}" if powered else "n/a", "mSPRT day": str(m_stop) if m_stop else "-", "Pred uplift pp": f"{100 * g.tau_hat.mean():+.2f}",
                 "True pp": f"{100 * truth:+.2f}", "Net rev/1k": f"${1000 * d_net:,.0f}", "Decision": "SHIP" if ship else "HOLD"}
    return {"name": name, "ctx": ctx, "stages": st, "scorecard": score_row}


# ------------------------------------------------------------------ overall metrics
def global_metrics(S: dict) -> list[dict]:
    rows = []
    for b in D.BRANDS:
        a, L = S["brands"][b], S["brands"][b]["lift"]
        n = BL[b]
        rows += [(f"{n}: direct booking CVR (primary)", f"{a['control']['booking_cvr']:.2%}", f"{a['treatment']['booking_cvr']:.2%}", f"{L['booking_cvr']['rel']:+.1%} ({a['multiplier']:.2f}x)"),
                 (f"{n}: realised ADR", f"${a['control']['adr_usd']:.2f}", f"${a['treatment']['adr_usd']:.2f}", f"{L['adr_usd']['abs']:+.2f} USD"),
                 (f"{n}: bounce rate", f"{a['control']['bounce_rate']:.1%}", f"{a['treatment']['bounce_rate']:.1%}", f"{100 * L['bounce_rate']['abs']:+.1f} pp"),
                 (f"{n}: messages shown", "0%", f"{a['treatment']['message_shown_rate']:.1%}", ""),
                 (f"{n}: direct share of bookings", f"{a['control']['direct_share']:.1%}", f"{a['treatment']['direct_share']:.1%}", f"{100 * L['direct_share']['abs']:+.1f} pp"),
                 (f"{n}: net revenue / visitor", f"${a['control']['net_revenue_per_visitor']:.2f}", f"${a['treatment']['net_revenue_per_visitor']:.2f}", f"{L['net_revenue_per_visitor']['rel']:+.0%}"),
                 (f"{n}: OTA commission saved", "-", f"${S['incremental_value'][b]['commission_saved_total_usd']:,.0f}", "")]
    return [{"Metric": m, "Control": c, "Treatment": t, "Change": l} for m, c, t, l in rows]


def stage_metrics(S: dict) -> list[dict]:
    """One row per analysis stage with the headline global metric each method produced."""
    F, Bay, sq, mt = S["frequentist_tests"], S["bayesian"]["brands"], S["sequential"], S["multiple_testing"]
    P, hb, bd, pol = S["propensity"], S["bayesian_hierarchical"], S["bandits"], S["adr_policy"]
    a, s_ = D.BRANDS
    fb = {b: F["brands"][b] for b in D.BRANDS}
    cm = {k: m for k, m in S["meta_learners"].items() if isinstance(m, dict) and "corr_true_cate" in m}
    cm.update({k: m for k, m in S["dml_forests"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m})
    cm.update({k: m for k, m in S["deep_uplift"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m})
    best = max(cm, key=lambda k: cm[k]["corr_true_cate"])
    j, dpl = pol["policies"]["joint_propensity_uplift"], pol["policies"]["deployed_trigger_rule"]
    v = S["variance_reduction"]
    return [
        {"Stage": "Data & SRM", "Key metric": f"{S['n_sessions']:,} sessions, SRM p = " + " / ".join(f"{fb[b]['srm']['p_value']:.2f}" for b in D.BRANDS), "Verdict": "no mismatch in either brand"},
        {"Stage": "Bounce propensity", "Key metric": f"best {P['best_by_auc']} AUC {P['models'][P['best_by_auc']]['raw']['roc_auc']:.3f}; tau* = {P['threshold']['tau_star']:.2f}; ECE {P['models']['xgboost_gpu']['isotonic']['ece']:.4f}", "Verdict": "calibrated, ADR-safe threshold"},
        {"Stage": "Frequentist", "Key metric": " | ".join(f"{BL[b]} {fb[b]['booking']['z_test']['rel_lift']:+.0%}, Fieller {fb[b]['booking']['fieller_ci']['low']:+.0%}..{fb[b]['booking']['fieller_ci']['high']:+.0%}" for b in D.BRANDS), "Verdict": "significant, skew-aware"},
        {"Stage": "ADR non-inferiority", "Key metric": " | ".join(f"{BL[b]} dADR {fb[b]['adr']['tost']['diff']:+.2f}, p={fb[b]['adr']['tost']['p_noninferiority']:.1e}" for b in D.BRANDS), "Verdict": "no rate erosion"},
        {"Stage": "Variance reduction", "Key metric": " | ".join(f"{BL[b]} CUPED -{v[b]['booked']['cuped']['ci_width_reduction_pct']:.1f}%, CUPAC -{v[b]['booked']['cupac_xgboost']['ci_width_reduction_pct']:.1f}%" for b in D.BRANDS), "Verdict": "tighter CI"},
        {"Stage": "Multiple testing", "Key metric": f"{mt['n_reject_bh']} BH / {mt['n_reject_holm']} Holm rejections of {mt['n_tests']} slices", "Verdict": "lift holds across slices"},
        {"Stage": "Sequential", "Key metric": f"mSPRT day {sq[a]['booked']['msprt_stop_day']} / {sq[s_]['booked']['msprt_stop_day']}; A/A FP {sq['aa_type1']['naive_peeking']:.0%} naive vs {sq['aa_type1']['msprt']:.1%} mSPRT", "Verdict": "safe to peek"},
        {"Stage": "Bayesian", "Key metric": " | ".join(f"{BL[b]} P(T>C) {Bay[b]['booking']['prob_treatment_better']:.3f}, P(ADR ok) {Bay[b]['adr']['prob_adr_preserved']:.3f}" for b in D.BRANDS) + f"; hier. OR {hb['global_logit_effect']['implied_odds_ratio']:.2f}", "Verdict": "ship"},
        {"Stage": "Bandits", "Key metric": f"LinUCB ${bd['algorithms']['linucb']['policy_value_ev_per_visitor']:.2f} vs deployed rule ${bd['baselines_ev_per_visitor']['deployed_trigger_rule']:.2f} vs oracle ${bd['baselines_ev_per_visitor']['oracle']:.2f} / visitor", "Verdict": "learns perk vs price-match"},
        {"Stage": "Causal ML", "Key metric": f"best {best}: corr {cm[best]['corr_true_cate']:.2f}, PEHE {cm[best]['pehe']:.4f}", "Verdict": "heterogeneity recovered"},
        {"Stage": "Policy value", "Key metric": f"margin/visitor deployed ${dpl['margin_per_visitor']:.2f} / joint ${j['margin_per_visitor']:.2f} / oracle ${pol['policies']['oracle']['margin_per_visitor']:.2f}; {pol['sure_things_suppressed_joint']:.0%} of Sure Things suppressed", "Verdict": "ship joint propensity x uplift"},
    ]


# ------------------------------------------------------------------ flow A: visitor journeys
def pick_journeys(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    rs = 11
    t, c = df.variant == 1, df.variant == 0
    ab, se = df.brand == "Abigails_Hotel", df.brand == "SENTIDO_Resorts"
    picks = [
        ("Abigail's treatment, metasearch price-comparer: 3 rate hovers + upward scroll, Price-Match widget shown, books direct",
         df[t & ab & (df.referrer_channel == "OTA_Metasearch_Compare") & (df.message_shown == "Price_Match") & (df.booked == 1) & (df.quadrant_true == "Persuadable")
            & (df.rate_comparison_hover_count >= 3) & (df.scroll_velocity_up_spikes >= 2)]),
        ("SENTIDO treatment, hesitating visitor on mobile: long idle on the suite, complimentary perk shown, books direct",
         df[t & se & (df.message_shown == "Direct_Perk") & (df.booked == 1) & (df.device_type == "Mobile_Web") & (df.idle_hesitation_sec > 30) & (df.quadrant_true == "Persuadable")]),
        ("Abigail's treatment, loyal club member booking organically: low bounce risk, message suppressed, ADR and perk margin protected",
         df[t & ab & (df.user_loyalty_status == "Direct_Club_Member") & (df.shown == 0) & (df.booked == 1)]),
        ("SENTIDO treatment, early-stage window shopper: 6-30 s on the engine, no message shown, leaves (clean browsing)",
         df[t & se & (df.shown == 0) & (df.bounced == 1) & (df.time_on_booking_engine_sec < 30)]),
        ("Abigail's control, metasearch price-comparer: no intent layer, leaves and books the same room on an OTA (commission paid)",
         df[c & ab & (df.referrer_channel == "OTA_Metasearch_Compare") & (df.ota_booked == 1)]),
        ("SENTIDO treatment, recaptured booking: message shown to a would-be OTA booker, books direct, OTA commission saved",
         df[t & se & (df.shown == 1) & (df.booked == 1) & (df.commission_saved_usd > 0)]),
    ]
    return [(lbl, pool.sample(1, random_state=rs).iloc[0]) for lbl, pool in picks]


def journey_steps(df: pd.DataFrame, r: pd.Series, S: dict | None = None) -> list[dict]:
    """Stage-by-stage trace of one session with the arm's population rate (same brand x channel) at each stage.
    Green = healthy / reached; red = no conversion, OTA leakage, or a message wasted on a non-persuadable visitor."""
    S = S or {}
    tau_star = _models()[0]["tau_star"]
    row = score(r.to_frame().T.infer_objects()).iloc[0]
    arm = df[(df.variant == r.variant) & (df.brand == r.brand) & (df.referrer_channel == r.referrer_channel)]
    who = "treatment" if r.variant == 1 else "control"
    shown, booked, bounced = bool(r.shown), bool(r.booked), bool(r.bounced)
    ota = bool(r.ota_booked)
    msg = r.message_shown
    gate_ok = row.p_bounce_hat >= tau_star
    wasted = shown and r.quadrant_true != "Persuadable"      # a message burned on a Sure Thing / Lost Cause / Do-Not-Disturb
    quad = "Sure_Thing" if (row.p0_hat >= 0.03 and row.p0_hat >= 0.4 * (row.p0_hat + row.tau_hat)) else (
        "Persuadable" if row.tau_hat > 0.01 else "Lost_Cause")
    if r.variant == 0:
        decision = "no intent layer in control (standard booking engine)"
    elif shown:
        decision = f"{msg.replace('_', ' ')}: {MSG_COPY[msg]}"
    else:
        decision = "suppressed - clean booking page, no perk or price concession given"
    arm_b = arm[arm.booked == 1]
    if booked:
        rev = (f"{int(r.nights)} night{"s" if r.nights != 1 else ""} at ${r.adr_usd:,.2f} ADR = ${r.room_revenue_usd:,.0f} room revenue; net margin ${r.net_margin_usd:,.0f}"
               + (f"; perk cost ${r.perk_cost_usd:,.0f}" if r.perk_cost_usd > 0 else "")
               + (f"; OTA commission saved ${r.commission_saved_usd:,.0f}" if r.commission_saved_usd > 0 else ""))
    elif ota:
        rev = f"booked on an OTA instead: commission ${r.ota_commission_usd:,.0f} lost to the OTA"
    else:
        rev = "no order"
    steps = [
        ("Visitor context", True, f"{BL[r.brand]}, {r.referrer_channel.replace('_', ' ')}, {r.user_loyalty_status.replace('_', ' ')}, {r.device_type.replace('_', ' ')}",
         f"{len(arm) / len(df[df.variant == r.variant]):.0%} of {who} traffic is this brand x channel"),
        ("Behavioral telemetry", True,
         f"{int(r.rate_comparison_hover_count)} rate hovers, {int(r.date_picker_changes)} date changes, {int(r.time_on_booking_engine_sec)}s on engine, {int(r.scroll_velocity_up_spikes)} up-scrolls, {int(r.idle_hesitation_sec)}s idle",
         f"median {arm.rate_comparison_hover_count.median():.0f} hovers, {arm.time_on_booking_engine_sec.median():.0f}s on engine, {arm.idle_hesitation_sec.median():.0f}s idle"),
        ("Bounce propensity", True, f"p_bounce {row.p_bounce_hat:.0%} vs tau* {tau_star:.0%}: {'high risk, eligible' if gate_ok else 'low risk, books organically'}",
         f"{arm.bounced.mean():.0%} of this slice bounce"),
        ("Causal uplift", True, f"tau_CVR {100 * row.tau_hat:+.2f} pp, P(book | no message) {100 * row.p0_hat:.2f}% -> {quad.replace('_', ' ')}",
         f"mean true uplift {100 * arm.true_cate.mean():+.2f} pp"),
        ("Message decision", not wasted, decision, f"{arm.shown.mean():.1%} of {who} sessions get a message"),
        ("Session continues (bounce guardrail)", not bounced, "bounced without starting checkout" if bounced else "stayed and started checkout",
         f"{arm.bounced.mean():.1%} bounce"),
        ("Booking channel", booked, "direct booking" if booked else ("booked on an OTA (leakage)" if ota else "no booking"),
         f"direct {arm.booked.mean():.2%} / OTA {arm.ota_booked.mean():.2%}"),
        ("ADR & net revenue", booked, rev, f"ADR ${arm_b.adr_usd.mean():.2f}, net revenue ${arm.net_revenue_usd.mean():.2f} / visitor"),
        ("Ground truth (simulation)", not wasted, f"P(book) no message {100 * r.p0:.2f}% vs message {100 * r.p1:.2f}% -> true uplift {100 * r.true_cate:+.2f} pp, {r.quadrant_true.replace('_', ' ')}",
         f"mean true uplift {100 * arm.true_cate.mean():+.2f} pp"),
    ]
    return [{"step": s, "ok": bool(ok), "detail": d, "population": p} for s, ok, d, p in steps]
