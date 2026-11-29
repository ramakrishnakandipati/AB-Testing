"""Section 9 (decision, risks, next steps), Section 10 (appendix) and Section 11 (glossary and abbreviations)."""
from __future__ import annotations

import ast
import platform
import re
import sys

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from glossary_data import ABBREVIATIONS, DOMAIN, ML_TERMS, STATS_TERMS
from src.utils.gpu_backend import load_config

import api.main as A
from api import schemas as SC
from src.presets import GUEST_PRESETS


def build_s9() -> None:
    divider(ALL_SEC[8], "What the evidence supports, what could go wrong and what comes next")
    k = "Decision"
    shipped = [t["scorecard"]["Scenario"] for t in TR if t["scorecard"]["Decision"] == "SHIP"]
    held = [t["scorecard"]["Scenario"] for t in TR if t["scorecard"]["Decision"] == "HOLD"]
    bullet_slide(k, "Recommendation: move to behavioural micro-segments, with guardrails", [
        ("Evidence:", f"significant lift in both tiers (x{F[R]['metrics']['conversion_rate']['ratio']:.1f} conversion, +{100 * (F[W]['metrics']['repeat_rate']['ratio'] - 1):.0f}% repeat guests), unsubscribes -72% / -73%, ADR non-inferior, net revenue per contact up in both."),
        ("Where it ships:", f"{len(shipped)} of {len(TR)} worked cohorts pass every gate; {len(held)} is held for lack of any conversion signal."),
        ("Targeting:", "send the segment's matched offer to all net-positive cohorts; use the quadrant and unsubscribe-uplift outputs as a monitor, not a suppression rule."),
        ("Operating limits:", "every micro-campaign under 5,000 contacts; unsubscribe reduction above 65%; ADR within the TOST margin; contact pressure below 8 emails in 30 days."),
        ("Rollout:", "start with Hotel Wailea-type high-value cohorts, keep a persistent blast holdout, and re-test held cohorts as sends accumulate.")],
        callout_txt="Ship to cohorts with a visible signal; keep a holdout; treat the 10x as a planning figure with an interval, not a promise.")
    rows = [["Gate", "Rule", "Hotel Wailea", "Revinate"], ["Primary lift", "significant, positive", "yes (2.00x)", "yes (10.05x)"], ["Unsubscribes", "fall by > 65%", f"{100 * ARMS[W]['unsub_reduction']:.0f}%", f"{100 * ARMS[R]['unsub_reduction']:.0f}%"],
            ["ADR", "non-inferior (TOST)", "pass", "pass"], ["Net revenue per contact", "up", "yes", "yes"], ["Audience", "micro < 5,000", f"{max(c['audience_size'] for c in S['cohorts'] if c['property_cohort'] == W):,}", f"{max(c['audience_size'] for c in S['cohorts'] if c['property_cohort'] == R):,}"],
            ["SRM", "no mismatch", f"p = {ARMS[W]['srm']['p_value']:.2f}", f"p = {ARMS[R]['srm']['p_value']:.2f}"]]
    table_slide(k, "Ship / hold gates", rows, [3.2, 3.2, 2.9, 2.8], size=13, row_h=0.6, align=[L_, L_, CTR, CTR])
    bullet_slide("Risks", "Caveats and what to watch", [
        ("Synthetic by construction:", "effects are planted; the pipeline shows it recovers them, not that they exist in reality."),
        ("The 10x:", "point estimate; interval 8.4-12.4x; implied 52.6% click-to-conversion is aggressive."),
        ("Assumed numbers:", "Wailea funnel targets, ADRs, economics and LTVs were not given; the policy results depend on them."),
        ("Low-engagement cohorts:", "Lapsed Value Seekers and Deal Hunters beat their own blast look-alikes but stay poor click targets."),
        ("Unsubscribe uplift:", "95-340 events per arm: too noisy for suppression."),
        ("Environment:", "bandits run on a simulator built from the generator; survival timing is alignment, not a causal timing experiment."),
        ("Hardware:", "cuML / CuPy paths were not testable on this Windows machine.")])
    bullet_slide("Next steps", "From simulation to production", [
        ("Real data:", "retrain Stage 1 and Stage 6 on real CRM and send logs; keep control-only baselines and cross-fitting."),
        ("Always-on holdout:", "preserve causal measurement as segments and models evolve."),
        ("Online bandit:", "let LinUCB / Thompson allocate offers, slots and subjects with margin as the reward."),
        ("Timing experiment:", "randomise send day within segments to turn alignment into a causal timing estimate."),
        ("Guardrail dashboard:", "daily unsubscribe rate, contact pressure, ADR TOST, SRM and cohort-level HOLD list."),
        ("More tiers:", "add hotel groups to the hierarchical model so small properties borrow strength.")])


def build_s10() -> None:
    divider(ALL_SEC[9], "Supporting tables, configuration, tests, API examples and reproducibility")
    k = "Appendix"
    cfg = load_config()
    cohorts = S["cohorts"]
    nm = lambda c: short(c["cohort_name"], 46)  # noqa: E731
    per = 16
    for i in range(0, len(cohorts), per):
        ch = cohorts[i:i + per]
        rows = [["Cohort", "Name", "Audience", "Primary blast", "Primary micro", "Rel. lift", "Unsub blast", "Unsub micro"]] + [
            [c["cohort_id"], nm(c), f"{c['audience_size']:,}", pc(c["primary_control"]), pc(c["primary_treatment"]), "n/a" if c["primary_rel_lift"] is None else f"{c['primary_rel_lift']:+.0%}", pc(c["unsub_control"]), pc(c["unsub_treatment"])] for c in ch]
        table_slide(f"Appendix A{i // per + 1}", f"All 32 cohorts: sizes and outcomes ({i // per + 1}/{(len(cohorts) + per - 1) // per})", rows, [0.9, 4.4, 1.1, 1.3, 1.3, 1.0, 1.2, 1.2], size=10, row_h=0.42, align=[L_, L_] + [CTR] * 6)
    mt = {t: {r["cohort_id"]: r for r in MT[t]["cohorts"]["primary"]} for t in TIERS}
    allm = [(c, mt[c["property_cohort"]][c["cohort_id"]]) for c in cohorts]
    for i in range(0, len(allm), per):
        rows = [["Cohort", "Name", "Events C / T", "p (raw)", "q (BH)", "e-value", "Rejected by"]]
        for c, m in allm[i:i + per]:
            rej = ", ".join(lab for key, lab in (("reject_raw", "raw"), ("reject_bonferroni", "Bonf."), ("reject_holm", "Holm"), ("reject_bh", "BH"), ("reject_e_bh", "e-BH")) if m[key]) or "none"
            rows.append([c["cohort_id"], nm(c), f"{m['k_control']} / {m['k_treatment']}", pval(m["p_value"]), pval(m["q_value_bh"]), f"{m['e_value']:.1e}", rej])
        table_slide(f"Appendix B{i // per + 1}", f"Cohort-level multiplicity table, primary outcome ({i // per + 1}/{(len(allm) + per - 1) // per})", rows, [0.9, 4.3, 1.4, 1.2, 1.2, 1.2, 3.0], size=10, row_h=0.42, align=[L_, L_] + [CTR] * 4 + [L_])
    hc = {r["cohort_id"]: r for t in TIERS for r in HIER[t]["primary_rate"]["cohorts"]}
    allh = [c for c in cohorts]
    for i in range(0, len(allh), per):
        rows = [["Cohort", "Audience", "Events C / T", "No-pool ratio", "Hierarchical ratio (95% CrI)", "True ratio (audit)"]]
        for c in allh[i:i + per]:
            h = hc[c["cohort_id"]]
            rows.append([f"{c['cohort_id']} {short(c['cohort_name'], 38)}", f"{c['audience_size']:,}", f"{h['k_control']} / {h['k_treatment']}", f"{h['ratio_no_pooling']:.2f}", f"{h['ratio_hierarchical']:.2f} ({h['ratio_hier_ci'][0]:.2f}-{h['ratio_hier_ci'][1]:.2f})", f"{h['ratio_truth']:.2f}"])
        table_slide(f"Appendix C{i // per + 1}", f"Hierarchical vs unpooled cohort ratios ({i // per + 1}/{(len(allh) + per - 1) // per})", rows, [4.4, 1.1, 1.5, 1.4, 2.8, 1.5], size=10, row_h=0.42, align=[L_] + [CTR] * 5)
    segs = SG[R]["segments"]
    for i in range(0, len(segs), 14):
        rows = [["Segment", "Contacts", "Name", "Recommended offer", "Rule (shortened)"]] + [[s["segment_id"], f"{s['size']:,}", short(s["name"], 46), s["recommended_offer"].replace("_", " "), short(s["rule"], 70)] for s in segs[i:i + 14]]
        table_slide(f"Appendix D{i // 14 + 1}", f"Revinate micro-segments ({i // 14 + 1}/{(len(segs) + 13) // 14}): 28 segments, all below 5,000", rows, [1.0, 1.0, 4.0, 2.3, 4.2], size=9.5, row_h=0.34, align=[L_, CTR, L_, L_, L_])
    ex = cfg["experiment"]
    rows = [["Section", "Parameter", "Value"], ["experiment", "seed / alpha / micro_cap / batch_min / srm_alert_p", f"{ex['seed']} / {ex['alpha']} / {ex['micro_cap']:,} / {ex['batch_min']:,} / {ex['srm_alert_p']}"],
            ["segmentation", "k_grid (per tier)", str(cfg["segmentation"].get("k_grid"))], ["sequential", "n_looks / mixing_sd_frac", f"{cfg['sequential']['n_looks']} / {cfg['sequential']['mixing_sd_frac']}"],
            ["bayesian", "svi_steps / draws", f"{cfg['bayesian'].get('svi_steps')} / {cfg['bayesian'].get('n_draws', 2_000_000):,}"], ["survival", "interval_days / epochs / response window / fixed send day", f"{cfg['survival']['interval_days']} / {cfg['survival']['epochs']} / {cfg['survival']['response_window_days']} / {cfg['survival']['fixed_send_day']}"],
            ["generator", "nurture_lead_days", str(cfg["generator"]["nurture_lead_days"])], ["adr", "TOST margins (Wailea / Revinate)", f"${cfg['adr']['tost_margin_usd_wailea']} / ${cfg['adr']['tost_margin_usd_revinate']}"],
            ["economics (Wailea)", "margin / offer / LTV / send cost", f"{CFG['economics'][W]['margin_rate']:.0%} / ${CFG['economics'][W]['offer_cost_usd']:.0f} / ${CFG['economics'][W]['unsub_ltv_loss_usd']:.0f} / ${CFG['economics'][W]['send_cost_usd']}"],
            ["economics (Revinate)", "margin / offer / LTV / send cost", f"{CFG['economics'][R]['margin_rate']:.0%} / ${CFG['economics'][R]['offer_cost_usd']:.0f} / ${CFG['economics'][R]['unsub_ltv_loss_usd']:.0f} / ${CFG['economics'][R]['send_cost_usd']}"]]
    table_slide("Appendix E", "Key configuration (config/experiment_config.yaml)", rows, [2.4, 5.3, 4.4], size=12, row_h=0.5, align=[L_, L_, L_])
    rows = [["Stage", "Seconds"]] + [[kk, f"{v:.1f}"] for kk, v in TM.items()] + [["Total", f"{sum(TM.values()):.1f}"]]
    table_slide("Appendix F", f"Stage timings on {S['acceleration'].get('gpu_name')}", rows, [6.0, 3.0], size=12, row_h=0.33, align=[L_, CTR], highlight=[len(rows) - 1])
    tests = ast.parse((ROOT / "tests" / "test_pipeline.py").read_text(encoding="utf-8"))
    items = [(n.name, (ast.get_docstring(n) or "").split("\n")[0]) for n in tests.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    for i in range(0, len(items), 14):
        rows = [["Test", "What it asserts (docstring) or the area it covers"]] + [[n.replace("test_", ""), short(d or n.replace("test_", "").replace("_", " "), 96)] for n, d in items[i:i + 14]]
        table_slide(f"Appendix G{i // 14 + 1}", f"Test inventory: {len(items)} test functions, 40 pytest cases ({i // 14 + 1}/{(len(items) + 13) // 14})", rows, [5.2, 6.9], size=10, row_h=0.34, align=[L_, L_])
    g = SC.GuestFeatures(**GUEST_PRESETS["Anniversary Fine-Dining Repeater (Hotel Wailea)"])
    seg, up = A.assign_microsegment(g), A.predict_uplift(g)
    sl = content_slide("Appendix H", "API example: one Hotel Wailea guest through /assign-microsegment and /predict-uplift")
    rows = [["Request (guest CRM profile)", "Response"], ["\n".join(f"{kk}: {v}" for kk, v in g.model_dump().items()),
                                                         "\n".join([f"segment: {seg.segment_id} {seg.name} ({seg.segment_size:,} guests, below cap: {seg.below_5000_cap})", f"offer / action: {seg.recommended_offer} / {seg.recommended_action}",
                                                                    f"p_outcome blast / micro: {up.p_outcome_blast:.4f} / {up.p_outcome_micro:.4f}", f"uplift: {up.uplift:+.4f}; unsubscribe uplift: {up.unsubscribe_uplift:+.4f}",
                                                                    f"net value: ${up.net_value_usd:,.2f}; quadrant: {up.quadrant}", f"action: {up.action}", f"outcome: {up.outcome_definition}",
                                                                    f"send timing: day {up.send_timing['optimal_send_day']:.0f} (booking ~day {up.send_timing['predicted_booking_day']:.0f})" if up.send_timing else "send timing: n/a"])]]
    table(sl, rows, 0.6, 1.5, 12.1, [5, 7], row_h=4.6, header_h=0.4, size=11, align=[L_, L_])
    sl = content_slide("Appendix I", "Live Swagger responses: /analyze-campaign, /assign-microsegment, /predict-uplift")
    for q, nm_ in enumerate(("swagger_analyze", "swagger_assign", "swagger_uplift")):
        picture(sl, ASSETS / f"{nm_}.png", 0.6 + q * 4.1, 1.5, 3.95, 5.4)
    rows = [["Item", "Value"], ["Python / platform", f"{sys.version.split()[0]} / {platform.system()} {platform.release()}"], ["GPU / torch", f"{S['acceleration'].get('gpu_name')} ({S['acceleration'].get('gpu_mem_gb')} GB) / {S['acceleration'].get('torch')}"],
            ["Boosting libraries", "XGBoost 3.4, LightGBM 4.7, CatBoost 1.2 (GPU where available)"], ["Causal / Bayesian / survival", "EconML 0.17, Pyro 1.9, lifelines"], ["Serving / UI", "FastAPI + Pydantic v2; Streamlit 1.67"],
            ["Seed", str(cfg["experiment"]["seed"])], ["Data", "data/crm_sends.parquet (120,000 rows x 65 columns; git-ignored, regenerated by run_all.py)"], ["Tests", "40 pytest cases (calibration, caps, claims, stages, API, flows)"]]
    table_slide("Appendix J", "Environment and reproducibility", rows, [3.2, 8.9], size=12.5, row_h=0.55, align=[L_, L_])


def build_s11() -> None:
    divider(ALL_SEC[10], "Domain terms, machine-learning terms, statistics terms and abbreviations")
    bullet_slide("Glossary", "How to use the glossary", [
        ("Four lists:", "domain and CRM terms, machine-learning terms, statistics terms, and abbreviations."),
        ("Each entry:", "term, abbreviation, a one-line meaning and a high-level definition tied to this experiment."),
        ("Most important domain terms first:", "batch-and-blast, micro-segmentation, the 5,000 cap, RFM, ADR, OTA, repeat-guest rate, Persuadable / Sure Thing / Lost Cause / Sleeping Dog."),
        ("Numbers quoted:", "all figures are from the simulated, calibrated data, not real Revinate or Hotel Wailea data.")])
    glossary_slides("Glossary: domain and CRM terms", "Domain and CRM terms", DOMAIN, per=7)
    glossary_slides("Glossary: machine-learning terms", "Machine-learning terms", ML_TERMS, per=7)
    glossary_slides("Glossary: statistics terms", "Statistics terms", STATS_TERMS, per=7)
    for i in range(0, len(ABBREVIATIONS), 24):
        ch = ABBREVIATIONS[i:i + 24]
        sl = content_slide("Glossary: abbreviations", f"Abbreviations ({i // 24 + 1}/{(len(ABBREVIATIONS) + 23) // 24})")
        half = (len(ch) + 1) // 2
        for q, part in enumerate((ch[:half], ch[half:])):
            table(sl, [["Abbr.", "Meaning"]] + [list(r) for r in part], 0.6 + q * 6.15, 1.5, 5.95, [1.3, 4.6], row_h=0.4, size=11, align=[L_, L_], bold_first_col=True)
