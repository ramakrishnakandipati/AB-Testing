"""End-to-end experiment flow: every stage evaluated on >= 2 worked examples, with stage metrics and an overall scorecard.

Pure computation (no Streamlit) so the dashboard tab and the README generator render identical numbers.
Stages: 0 data -> 1 trust (SRM) -> 2 frequentist + CUPED -> 3 sequential -> 4 multiple testing -> 5 Bayesian
-> 6 interaction + guardrails -> 7 personalisation (uplift + bandit) -> 8 overall scorecard.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bandits.contextual_bandits import ARMS, context_matrix  # noqa: E402
from src.bayesian.beta_binomial import beta_binomial_ab  # noqa: E402
from src.frequentist.hypothesis_tests import two_proportion_ztest, welch_ttest  # noqa: E402
from src.frequentist.multiple_testing import benjamini_hochberg, e_bh, holm_bonferroni  # noqa: E402
from src.utils.metrics import srm_check  # noqa: E402

EXPS = {  # key -> (label, assignment column, primary-metric column)
    "hero_visual": ("Hero visual", "exp_hero_visual", "hero_clicked"),
    "risk_transparency": ("Risk-removal copy", "exp_risk_transparency", "booked"),
    "scarcity_cue": ("Scarcity cue", "exp_scarcity_cue", "booked"),
}
STAGES = ["0 Data", "1 Trust (SRM)", "2 Frequentist + CUPED", "3 Sequential", "4 Multiple testing", "5 Bayesian",
          "6 Interaction + guardrails", "7 Personalisation", "8 Overall scorecard"]
# stress scenarios used as the second worked example where the simulator's own data are healthy
SCN_SRM = dict(cc=1200, nc=50000, tc=1900, nt=60000)
SCN_EARLY = dict(cc=370, nc=3100, tc=395, nt=3050)
SCN_BREACH = dict(cc=1437, nc=60070, tc=2050, nt=59930, cancel_c=0.19, cancel_t=0.31)
PROFILES = {
    "Leisure Family, iOS app, beach trip": dict(user_segment="Leisure Family", device_type="iOS App",
                                                destination_type="Beach/Resort"),
    "Business Traveler, desktop, city trip": dict(user_segment="Business Traveler", device_type="Desktop",
                                                  destination_type="Urban/Cityscape"),
}


def _pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def _p(x):
    return f"{x:.1e}" if x < 1e-3 else f"{x:.3f}"


def _ex(title, story, metrics, verdict, ok, **extra):
    return dict(title=title, story=story, metrics=metrics, verdict=verdict, ok=ok, **extra)


def guardrails(s: pd.DataFrame, col: str) -> dict:
    """Cancellation (among bookings) and net revenue per session, treatment vs control, for one factor."""
    t, c = s[s[col] == 1], s[s[col] == 0]
    canc = lambda d: float(d.loc[d.booked == 1, "cancelled_later"].mean())  # noqa: E731
    w = welch_ttest(c["net_revenue_usd"].values, t["net_revenue_usd"].values)
    delta = canc(t) - canc(c)
    rev_bad = w["diff"] < 0 and w["p_value"] < 0.05
    return dict(cancel_c=canc(c), cancel_t=canc(t), cancel_delta=delta, cancel_ok=bool(delta <= 0.06),
                net_c=float(c.net_revenue_usd.mean()), net_t=float(t.net_revenue_usd.mean()),
                net_delta=float(w["diff"]), net_p=float(w["p_value"]), net_ok=not rev_bad)


def _srm_example(title, story, counts):
    s = srm_check(counts, [1, 1])
    return _ex(title, story, {"Control n": f"{counts[0]:,}", "Treatment n": f"{counts[1]:,}", "chi-square": f"{s['chi2']:.2f}",
                              "p-value": _p(s["p_value"]), "Status": s["status"]},
               "Trust the data: proceed to analysis" if not s["alert"] else "STOP: assignment is broken, discard every lift number",
               not s["alert"], srm=s)


def _mt_examples(R):
    mt = R["multiple_testing"]
    p, e = np.array(mt["p_values"]), np.array(mt["e_values"])
    truth = np.array(mt["is_true_effect"])
    bh, ho, eb = benjamini_hochberg(p), holm_bonferroni(p), e_bh(e)
    fa = np.where((p < 0.05) & ~truth & ~bh)[0]                      # nominally significant null that BH rejects as noise
    fa = fa[np.argmin(p[fa])] if len(fa) else None
    hit = np.where(truth & bh & eb)[0]                                # real effect found by every correction
    hit = hit[np.argmin(p[hit])] if len(hit) else None
    miss = np.where(truth & ~bh)[0]                                   # real effect lost to the correction (power cost)
    miss = miss[np.argmin(p[miss])] if len(miss) else None
    return p, bh, ho, eb, truth, fa, hit, miss


def build(R: dict, sessions: pd.DataFrame, bg: pd.DataFrame, models: dict | None = None) -> dict:
    """models: optional {'uplift': {task: artifact}, 'linucb': LinUCB-like policy} for the personalisation stage."""
    F, B = R["frequentist"], R["bayesian"]
    out: dict = {"stages": {}}

    # ---------------------------------------------------------------- 0 data
    cal = pd.DataFrame(R["calibration"])
    cal["abs_rel_err_pp"] = (cal["observed_rel_lift"] - cal["target_rel_lift"]).abs() * 100
    shares = {lab: float(sessions[col].mean()) for lab, (_, col, _) in zip(EXPS, EXPS.values())}
    ex = []
    for label, prof in PROFILES.items():
        m = sessions
        for k, v in prof.items():
            m = m[m[k].astype(str) == v]
        r = m.iloc[0]
        ex.append(_ex(label, f"First matching session in the data (id {int(r.session_id)}), with the simulator's hidden ground truth next to the outcome.",
                      {"Hero (beach)": int(r.exp_hero_visual), "Risk copy": int(r.exp_risk_transparency), "Scarcity": int(r.exp_scarcity_cue),
                       "True P(book)": _pct(r.true_p_book, 2), "True effect of risk copy": f"{r.true_tau_book_risk * 100:+.2f} pp",
                       "Clicked / Booked": f"{int(r.hero_clicked)} / {int(r.booked)}"},
                      "Each session gets three independent coin-flip assignments, so every factor is orthogonal to the others", True))
    out["stages"][0] = dict(
        metrics={"Sessions": f"{len(sessions):,}", "Share in hero / risk / scarcity arm": " / ".join(_pct(v, 1) for v in shares.values()),
                 "Largest gap to a lift target (any row)": f"{cal['abs_rel_err_pp'].dropna().max():.1f} pp", "Background tests": f"{R['multiple_testing']['n_tests']:,}"},
        examples=ex, calibration=cal, ok=True)

    # ---------------------------------------------------------------- 1 SRM
    ex = [_srm_example("Example A: risk-removal test (real simulated data)", "Intended 50/50 split on the full 120k sessions.", F["risk_transparency"]["srm"]["counts"]),
          _srm_example("Example B: broken assignment (stress scenario)", "A bot filter dropped 10k control sessions: 50k vs 60k.", [SCN_SRM["nc"], SCN_SRM["nt"]])]
    out["stages"][1] = dict(metrics={"SRM alpha": "0.001 (strict, so it only fires on real breakage)", "Broken assignment caught": "yes" if not ex[1]["ok"] else "NO",
                                     "Healthy experiments (all 3 real tests)": f"{sum(not F[k]['srm']['alert'] for k in EXPS)} of 3"}, examples=ex, ok=not any(F[k]['srm']['alert'] for k in EXPS))

    # ---------------------------------------------------------------- 2 frequentist + CUPED
    ex = []
    for key, tag, nm in [("risk_transparency", "Risk CVR", "booking"), ("hero_visual", "Hero CTR", "click")]:
        f = F[key]
        z, cu = f["ztest"], f["cuped"]
        ex.append(_ex(f"Example {'A' if key.startswith('risk') else 'B'}: {EXPS[key][0]} ({tag})", f"Two-proportion z-test on the {nm} outcome, plus CUPED on the pre-experiment covariate.",
                      {"Control": _pct(z["p_control"]), "Treatment": _pct(z["p_treatment"]), "Relative lift": f"{z['relative_lift'] * 100:+.1f}%",
                       "95% CI (abs)": f"[{z['ci_low'] * 100:+.2f}, {z['ci_high'] * 100:+.2f}] pp", "p-value": _p(z["p_value"]),
                       "CUPED theta": f"{cu['theta']:.3f}", "Variance cut": _pct(cu["variance_reduction"], 1), "CI width ratio": f"{cu['ci_width_ratio']:.3f}"},
                      "Significant positive lift" if z["p_value"] < 0.05 and z["diff"] > 0 else "Not significant", z["p_value"] < 0.05 and z["diff"] > 0))
    nr = F["risk_transparency"]["cuped_net_revenue"]
    out["stages"][2] = dict(metrics={"Experiments significant": f"{sum(F[k]['ztest']['p_value'] < 0.05 for k in EXPS)} of 3",
                                     "Net-revenue CUPED variance cut": _pct(nr["variance_reduction"], 1),
                                     "Largest lift": f"{max(F[k]['ztest']['relative_lift'] for k in EXPS) * 100:+.1f}%"},
                            examples=ex, ok=True,
                            note=f"CUPED helps only where the pre-experiment covariate predicts the outcome: {_pct(F['hero_visual']['cuped']['variance_reduction'], 1)} variance cut on hero CTR, but just {_pct(F['risk_transparency']['cuped']['variance_reduction'], 1)} on booking and {_pct(nr['variance_reduction'], 1)} on net revenue.")

    # ---------------------------------------------------------------- 3 sequential
    sq, ps = R["sequential"], R["sequential"]["peeking_simulation"]
    ab, aa = sq["msprt_ab"], sq["msprt_aa"]
    full_n = int(ab["n"][-1])
    ex = [_ex("Example A: true effect (risk-removal vs control)", "mSPRT always-valid p-value watched as data arrives; stop the moment it crosses alpha.",
              {"Stopped early": "yes" if ab["stopped"] else "no", "Stop at n/arm": f"{ab['stop_n']:,}" if ab["stop_n"] else "-", "Full sample/arm": f"{full_n:,}",
               "Traffic saved": _pct(1 - ab["stop_n"] / full_n, 0) if ab["stop_n"] else "0%"},
              "Ship decision available early, valid despite peeking" if ab["stopped"] else "No early stop", bool(ab["stopped"]), traj=ab, kind="A/B"),
          _ex("Example B: no effect (A/A) with 20 peeks", "Same procedure on two identical arms: a correct method must almost never fire.",
              {"Stopped": "yes (false alarm)" if aa["stopped"] else "no", "Naive z-test FPR": _pct(ps["naive_peeking_fpr"], 1),
               "mSPRT FPR": _pct(ps["msprt_fpr"], 1), "Nominal alpha": _pct(ps["nominal_alpha"], 0)},
              "Peeking is safe with mSPRT; naive repeated z-tests inflate false positives ~5x", not aa["stopped"] and ps["msprt_fpr"] <= 0.05, traj=aa, kind="A/A")]
    out["stages"][3] = dict(metrics={"mSPRT false-positive rate": _pct(ps["msprt_fpr"], 1), "Naive peeking FPR": _pct(ps["naive_peeking_fpr"], 1),
                                     "Naive / mSPRT FPR ratio": f"{ps['naive_peeking_fpr'] / max(ps['msprt_fpr'], 1e-9):.0f}x"}, examples=ex, ok=ps["msprt_fpr"] <= 0.05)

    # ---------------------------------------------------------------- 4 multiple testing
    p, bh, ho, eb, truth, fa, hit, miss = _mt_examples(R)
    tab = {r["method"]: r for r in R["multiple_testing"]["table"]}
    ex = []

    def _test_ex(title, story, i, verdict, ok):
        r = bg.iloc[int(i)]
        ex.append(_ex(title, story, {"Test id": int(r.test_id), "Control / Treatment": f"{int(r.conv_control)}/{int(r.n_control)} vs {int(r.conv_treatment)}/{int(r.n_treatment)}",
                                     "Raw p-value": _p(p[i]), "Truth": "real effect" if truth[i] else "pure null", "Holm": "reject" if ho[i] else "keep",
                                     "BH": "reject" if bh[i] else "keep", "e-BH": "reject" if eb[i] else "keep"}, verdict, ok))
    if fa is not None:
        _test_ex("Example A: false alarm among 1,000 concurrent tests", "A truly null test that looks significant uncorrected (p < 0.05).", fa, "Correctly NOT shipped: BH keeps it as noise", not bh[fa])
    if hit is not None:
        _test_ex("Example B: genuine discovery", "A real effect that survives Holm, BH and e-BH.", hit, "Ship: survives every correction", bool(bh[hit]))
    if miss is not None:
        _test_ex("Example C: real effect lost to the correction", "The price of error control: a true but small effect that BH cannot certify.", miss, "Power cost: needs more traffic, not a different test", False)
    out["stages"][4] = dict(metrics={"Uncorrected FDR": _pct(tab["Uncorrected"]["empirical_fdr"], 1), "BH FDR": _pct(tab["Benjamini-Hochberg"]["empirical_fdr"], 1),
                                     "BH power": _pct(tab["Benjamini-Hochberg"]["power"], 0), "Holm power": _pct(tab["Holm-Bonferroni"]["power"], 0),
                                     "e-BH power": _pct(tab["e-BH (e-values)"]["power"], 0)}, examples=ex,
                            ok=tab["Benjamini-Hochberg"]["empirical_fdr"] <= 0.05, table=R["multiple_testing"]["table"])

    # ---------------------------------------------------------------- 5 Bayesian
    bl = B["risk_transparency"]
    early = beta_binomial_ab(SCN_EARLY["cc"], SCN_EARLY["nc"], SCN_EARLY["tc"], SCN_EARLY["nt"])
    hs = B["hierarchical_risk"]["segments"]
    ex = [_ex("Example A: risk-removal, full data", "Beta-Binomial posterior, 200k Monte Carlo draws on the GPU.",
              {"P(T > C)": f"{bl['prob_treatment_beats_control']:.3f}", "Expected loss if shipped": f"{bl['expected_loss_choose_treatment'] * 100:.4f} pp",
               "Rel. lift 95% HDI": f"[{bl['relative_lift_hdi95'][0] * 100:+.0f}%, {bl['relative_lift_hdi95'][1] * 100:+.0f}%]"},
              "Ship: certain the treatment is better and the downside is ~0", bl["prob_treatment_beats_control"] >= 0.95),
          _ex("Example B: same idea, only 3,100 sessions/arm (early look)", "Observed lift is positive, but there is little data.",
              {"P(T > C)": f"{early['prob_treatment_beats_control']:.3f}", "Expected loss if shipped": f"{early['expected_loss_choose_treatment'] * 100:.4f} pp",
               "Rel. lift 95% HDI": f"[{early['relative_lift_hdi95'][0] * 100:+.0f}%, {early['relative_lift_hdi95'][1] * 100:+.0f}%]"},
              "Keep collecting: probability is below 95% and the interval spans zero", early["prob_treatment_beats_control"] >= 0.95)]
    bz = next(x for x in hs if x["segment"] == "Business Traveler")
    ex.append(_ex("Example C: partial pooling on a thin segment (Business Traveler)", "Hierarchical model borrows strength from the other 4 segments.",
                  {"Segment-only estimate (log-odds)": f"{bz['unpooled_estimate']:.2f} (SE {bz['unpooled_se']:.2f})", "Pooled estimate": f"{bz['pooled_mean']:.2f}",
                   "Pooled 95% CI": f"[{bz['pooled_ci_low']:.2f}, {bz['pooled_ci_high']:.2f}]", "P(effect > 0)": f"{bz['prob_effect_positive']:.3f}"},
                  "Noisy per-segment estimate is shrunk toward the global effect", True))
    out["stages"][5] = dict(metrics={"Experiments with P(T>C) >= 0.95": f"{sum(B[k]['prob_treatment_beats_control'] >= 0.95 for k in EXPS)} of 3",
                                     "Global log-odds effect": f"{B['hierarchical_risk']['global_effect_mean']:.2f}",
                                     "Between-segment tau": f"{B['hierarchical_risk']['between_segment_tau_mean']:.3f}"},
                            examples=ex, ok=True)

    # ---------------------------------------------------------------- 6 interaction + guardrails
    ia = R["interaction"]
    ad, gd = ia["additivity"], ia["guardrail"]
    lo, hi = ad["interaction_ratio_ci"]
    breach = SCN_BREACH["cancel_t"] - SCN_BREACH["cancel_c"]
    bz2 = two_proportion_ztest(SCN_BREACH["cc"], SCN_BREACH["nc"], SCN_BREACH["tc"], SCN_BREACH["nt"])
    ex = [_ex("Example A: risk-removal + scarcity together (real data)", "2x2 factorial cells, then both-vs-neither guardrails.",
              {"Neither": _pct(ad["cvr"]["neither"]), "Risk only": _pct(ad["cvr"]["risk_only"]), "Scarcity only": _pct(ad["cvr"]["scarcity_only"]), "Both": _pct(ad["cvr"]["both"]),
               "Interaction ratio": f"{ad['interaction_ratio']:.2f} (CI {lo:.2f} to {hi:.2f})", "Cancellation": f"{_pct(gd['cancel_rate_none'], 1)} to {_pct(gd['cancel_rate_both'], 1)} ({gd['cancel_delta'] * 100:+.1f} pp)",
               "Net revenue / session": f"{gd['net_revenue_delta']:+.2f} USD"},
              "Ship both: effects stack, guardrails pass", bool(gd["cancel_guardrail_ok"] and gd["net_revenue_positive"])),
          _ex("Example B: conversion up but cancellations explode (stress scenario)", "Treatment lifts bookings yet 12 points more guests cancel.",
              {"Relative lift": f"{bz2['relative_lift'] * 100:+.1f}%", "p-value": _p(bz2["p_value"]), "Cancellation": f"{_pct(SCN_BREACH['cancel_c'], 0)} to {_pct(SCN_BREACH['cancel_t'], 0)} ({breach * 100:+.0f} pp)",
               "Limit": "6 pp", "Guardrail": "FAIL"},
              "DO NOT SHIP: a win on the primary metric does not outrank a breached guardrail", False)]
    out["stages"][6] = dict(metrics={"Interaction ratio": f"{ad['interaction_ratio']:.2f}", "Cancellation delta": f"{gd['cancel_delta'] * 100:+.1f} pp (limit 6)",
                                     "Net revenue delta": f"{gd['net_revenue_delta']:+.2f} USD", "Synergy significant": "yes" if lo > 1 else "no"},
                            examples=ex, ok=bool(gd["cancel_guardrail_ok"] and gd["net_revenue_positive"]))

    # ---------------------------------------------------------------- 7 personalisation
    ex = []
    cz = R["causal"]["risk"]
    best = cz["_best_model"]
    bandit = R["bandits"]["policies"]
    for label, prof in PROFILES.items():
        m = sessions
        for k, v in prof.items():
            m = m[m[k].astype(str) == v]
        ctx = pd.DataFrame([dict(**prof, booking_window_days=int(m.booking_window_days.median()), trip_purpose=str(m.trip_purpose.mode()[0]),
                                 historical_ctr=float(m.historical_ctr.median()), historical_cvr=float(m.historical_cvr.median()),
                                 pre_experiment_searches=int(m.pre_experiment_searches.median()))])
        truth_pp = float(m.true_tau_book_risk.mean() * 100)
        arm_true = [float(m[f"p_arm_h{i // 2}r{i % 2}"].mean()) for i in range(4)]
        met = {"Profile sessions": f"{len(m):,}", "True risk-copy effect (simulator)": f"{truth_pp:+.2f} pp"}
        ok, verdict, rec = True, "Models not loaded", None
        if models:
            X = np.hstack([context_matrix(ctx)[:, :-1], np.array([[1, 0]], dtype=np.float32)])
            pred = float(np.asarray(models["uplift"]["risk"]["model"].predict(X)).ravel()[0] * 100)
            met[f"{models['uplift']['risk']['name']} predicted uplift"] = f"{pred:+.2f} pp"
            met["Prediction error"] = f"{abs(pred - truth_pp):.2f} pp"
            scores = models["linucb_scores"](ctx)
            rec = int(np.argmax(scores))
            best_true = int(np.argmax(arm_true))
            met["LinUCB picks"] = ARMS[rec]
            met["Truly best arm"] = ARMS[best_true]
            met["Expected CVR: picked vs best"] = f"{_pct(arm_true[rec], 2)} vs {_pct(arm_true[best_true], 2)}"
            ok = rec == best_true or arm_true[best_true] - arm_true[rec] < 0.0005
            verdict = ("Serve the risk-removal variant to this profile" if pred >= 0.2 else "Low predicted uplift: keep control for this profile")
            verdict += "; bandit routing agrees with ground truth" if ok else "; bandit routing is sub-optimal here"
        ex.append(_ex(label, "Individual-level uplift from the best CATE model plus contextual-bandit arm choice.", met, verdict, ok, arm_true=arm_true, rec=rec))
    pol = {k: v for k, v in bandit.items()}
    out["stages"][7] = dict(metrics={"Best CATE model": f"{best} (corr {cz[best]['corr_with_true_tau']:.2f})", "Uplift@20% (best)": _pct(cz[best]["uplift_at_20"]),
                                     "Thompson regret": f"{pol['Thompson (Beta-Bernoulli)']['final_regret']:.0f}", "Uniform regret": f"{pol['Uniform random']['final_regret']:.0f}"},
                            examples=ex, ok=all(e["ok"] for e in ex))

    # ---------------------------------------------------------------- 8 scorecard
    rows = []
    for key, (label, col, _) in EXPS.items():
        f, b, z = F[key], B[key], F[key]["ztest"]
        g = guardrails(sessions, col)
        gates = {"SRM": not f["srm"]["alert"], "Significant": bool(z["p_value"] < 0.05 and z["diff"] > 0), "P(T>C) >= 0.95": b["prob_treatment_beats_control"] >= 0.95,
                 "Cancel guardrail": g["cancel_ok"], "Revenue guardrail": g["net_ok"]}
        rows.append(dict(key=key, experiment=label, metric=f["metric"], lift=z["relative_lift"], p=z["p_value"], p_beats=b["prob_treatment_beats_control"],
                         cancel_delta=g["cancel_delta"], net_delta=g["net_delta"], gates=gates, decision="SHIP" if all(gates.values()) else "HOLD"))
    best_pol = min((k for k in bandit if k != "Uniform random"), key=lambda k: bandit[k]["final_regret"])
    platform = {"Sessions / background tests": f"{R['n_sessions']:,} / {R['multiple_testing']['n_tests']:,}", "Experiments shipped": f"{sum(r['decision'] == 'SHIP' for r in rows)} of {len(rows)}",
                "FDR: uncorrected -> BH": f"{_pct(tab['Uncorrected']['empirical_fdr'], 0)} -> {_pct(tab['Benjamini-Hochberg']['empirical_fdr'], 0)}",
                "Peeking FPR: naive -> mSPRT": f"{_pct(ps['naive_peeking_fpr'], 0)} -> {_pct(ps['msprt_fpr'], 1)}",
                "Best bandit regret vs uniform": f"{best_pol} {bandit[best_pol]['final_regret']:.0f} vs {bandit['Uniform random']['final_regret']:.0f}",
                "Best CATE model (corr w/ true effect)": f"{best} ({cz[best]['corr_with_true_tau']:.2f})",
                "Interaction ratio": f"{ad['interaction_ratio']:.2f} (no synergy)", "Runtime": f"{R['runtime_seconds']:.0f}s on {R['gpu']['device_name'] or 'CPU'}"}
    out["stages"][8] = dict(rows=rows, platform=platform, ok=all(r["decision"] == "SHIP" for r in rows))
    out["stage_health"] = {i: bool(out["stages"][i]["ok"]) for i in out["stages"]}
    return out


def markdown(res: dict) -> str:
    """README rendering of the whole flow."""
    L = ["```mermaid", "flowchart LR", '  D["0 Data<br/>120k sessions"] --> S["1 SRM gate"] --> F["2 z-test + CUPED"] --> Q["3 mSPRT peeking"] --> M["4 BH / Holm / e-BH"]',
         '  M --> Y["5 Bayesian"] --> I["6 Interaction + guardrails"] --> P["7 Uplift + bandit"] --> C["8 Scorecard: SHIP / HOLD"]', "```", ""]
    for i, st in res["stages"].items():
        if i == 8:
            continue
        L += [f"#### Stage {STAGES[i]}", "", "**Stage metrics:** " + " | ".join(f"{k}: **{v}**" for k, v in st["metrics"].items()), ""]
        for e in st["examples"]:
            L += [f"- **{e['title']}** ({e['story']})", "  " + "; ".join(f"{k}: {v}" for k, v in e["metrics"].items()),
                  f"  -> {'PASS' if e['ok'] else 'FLAG'}: {e['verdict']}"]
        if st.get("note"):
            L += ["", f"_{st['note']}_"]
        L.append("")
    s8 = res["stages"][8]
    L += ["#### Stage 8 Overall scorecard", "", "| Experiment | Primary metric | Lift | p-value | P(T>C) | SRM | Sig. | Bayes | Cancel | Revenue | Decision |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    ok = lambda b: "pass" if b else "FAIL"  # noqa: E731
    for r in s8["rows"]:
        g = r["gates"]
        L.append(f"| {r['experiment']} | {r['metric']} | {r['lift'] * 100:+.1f}% | {_p(r['p'])} | {r['p_beats']:.3f} | {ok(g['SRM'])} | {ok(g['Significant'])} | {ok(g['P(T>C) >= 0.95'])} | "
                 f"{ok(g['Cancel guardrail'])} ({r['cancel_delta'] * 100:+.1f} pp) | {ok(g['Revenue guardrail'])} ({r['net_delta']:+.2f} USD) | **{r['decision']}** |")
    L += ["", "| Platform metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s8["platform"].items()]
    return "\n".join(L)


def load_models() -> dict | None:
    """Load the saved uplift models (served on CPU) and LinUCB state; None if the benchmark has not been run."""
    import joblib
    import torch

    from api.main import _serve_on_cpu
    from src.bandits.contextual_bandits import LinUCB
    from src.utils.gpu_backend import get_device

    d = ROOT / "outputs" / "models"
    if not (d / "uplift_risk.joblib").exists() or not (d / "linucb.pt").exists():
        return None
    art = joblib.load(d / "uplift_risk.joblib")
    _serve_on_cpu(art["model"])
    blob = torch.load(d / "linucb.pt", map_location="cpu")
    dev = get_device()
    pol = LinUCB(len(ARMS), blob["A"].shape[-1], dev, alpha=blob["alpha"])
    pol.A, pol.b = blob["A"].to(dev), blob["b"].to(dev)

    def scores(ctx: pd.DataFrame) -> np.ndarray:
        m, b = pol.scores(torch.as_tensor(context_matrix(ctx), device=dev))
        return (m + b).cpu().numpy()[0]

    return {"uplift": {"risk": art}, "linucb_scores": scores}
