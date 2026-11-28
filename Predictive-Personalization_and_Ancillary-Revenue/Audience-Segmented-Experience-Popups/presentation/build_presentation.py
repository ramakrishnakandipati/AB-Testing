"""Build the end-to-end deck (python-pptx, native charts and tables).

    python presentation/make_crops.py          # crop dashboard screenshots into story panels
    python presentation/build_presentation.py
Reads  outputs/results_summary.json, data/sessions.parquet, outputs/plots/*, presentation/assets/story_*.png
Writes presentation/Audience_Segmented_Popups_End_to_End.pptx
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from deck_lib import *  # noqa: E402,F403
from deck_lib import prs, _page, SECTIONS  # noqa: E402
from glossary_data import ABBREVIATIONS, DOMAIN, ML_TERMS, STATS_TERMS  # noqa: E402
from src import domain as D  # noqa: E402
from src import flow  # noqa: E402

OUT = HERE / "Audience_Segmented_Popups_End_to_End.pptx"
PLOTS, ASSETS = ROOT / "outputs" / "plots", HERE / "assets"

# ---------------------------------------------------------------- data
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
DF = pd.read_parquet(ROOT / "data" / "sessions.parquet")
TR = {t["name"]: t for t in (flow.trace_scenario(n, c, DF, S) for n, c in flow.SCENARIOS.items())}
A, L = S["arms"], S["arms"]["lift"]
C, T = A["control"], A["treatment"]
FW, VR, SEQ, MT = S["frequentist_tests"], S["variance_reduction"]["booked"], S["sequential"], S["multiple_testing"]
FB = FW["booking"]
BB, HB, SG, SV, BD = S["bayesian"], S["bayesian_hierarchical"], S["segmentation"], S["survival"]["by_segment"], S["bandits"]
Q, TM = S["quadrants"], S["timings_s"]
SEGS = ["First_Time_Browser", "Loyalty_Member", "Cart_Abandoner"]
SN = lambda s: s.replace("_", " ")  # noqa: E731
L_ = PP_ALIGN.LEFT
CTR = PP_ALIGN.CENTER

# unified CATE model table: (label, family, corr, pehe, top-decile uplift)
CATE = []
for k, lab in [("s_xgboost", "S-Learner (XGBoost GPU)"), ("t_xgboost", "T-Learner (XGBoost GPU)"), ("t_catboost", "T-Learner (CatBoost GPU)"),
               ("t_lightgbm", "T-Learner (LightGBM)"), ("x_xgboost", "X-Learner (XGBoost GPU)"), ("r_xgboost", "R-Learner (XGBoost GPU)")]:
    m = S["meta_learners"][k]
    CATE.append((lab, "Meta-learner", m["corr_true_cate"], m["pehe"], m["top_decile_uplift"], m["mean_tau_hat"]))
for k, lab, fam in [("linear_dml", "LinearDML (EconML)", "DML"), ("causal_forest", "CausalForestDML (EconML)", "DML")]:
    m = S["dml_forests"]["metrics"][k]
    CATE.append((lab, fam, m["corr_true_cate"], m["pehe"], m["top_decile"]["uplift_abs"], m["mean_pred_ate"]))
for k, lab in [("tarnet", "TARNet (PyTorch CUDA)"), ("dragonnet", "DragonNet (PyTorch CUDA)")]:
    m = S["deep_uplift"]["metrics"][k]
    CATE.append((lab, "Deep uplift", m["corr_true_cate"], m["pehe"], m["top_decile"]["uplift_abs"], m["mean_pred_ate"]))
TRUE_ATE = S["dml_forests"]["metrics"]["_true_mean_cate"]
BEST = max(CATE, key=lambda r: r[2])


def pval(x):
    return "<1e-100" if (x == 0 or x < 1e-100) else f"{x:.0e}"


def pp(x, d=2):
    return f"{100 * x:+.{d}f} pp"


def img_slide(kicker, title, img, caption=None, h=4.55, notes_txt=None):
    sl = content_slide(kicker, title)
    ch = h if caption else 5.4
    picture(sl, img, 0.6, 1.45, 12.1, ch)
    if caption:
        callout(sl, caption, 0.6, 1.45 + ch + 0.12, 12.1, 0.75, size=12.5)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


# ================================================================= 1. Title
sl = prs.slides.add_slide(BLANK)
rect(sl, 0, 0, 13.333, 7.5, NAVY)
text(sl, "OPTIMIZELY HOSPITALITY BENCHMARK  ·  EXPERIENCE POPUPS EXPERIMENT", 0.9, 1.35, 11.5, 0.4, 14, True, AMBER)
text(sl, "Audience-Segmented Experience Popups", 0.9, 1.85, 11.8, 1.0, 46, True, WHITE)
text(sl, "Same offer, smarter trigger: statistics, Bayesian inference, bandits, timing and causal ML, from simulation to a served decision",
     0.9, 3.0, 10.8, 0.9, 22, False, PALE)
for i, (v, l) in enumerate([(f"{S['n_sessions']:,}", "sessions"), ("12", "CATE models"), ("9", "pipeline stages"), (f"{L['booking_cvr']['rel']:+.0%}", "booking lift")]):
    x = 0.9 + i * 2.9
    rect(sl, x, 4.6, 2.6, 1.25, RGBColor(0x14, 0x3A, 0x66), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, v, x + 0.2, 4.68, 2.2, 0.7, 34, True, WHITE)
    text(sl, l, x + 0.2, 5.38, 2.2, 0.3, 13, False, PALE)
text(sl, "All data is synthetic and calibrated to the benchmark targets, with ground-truth individual effects built in so every method can be scored against the truth.",
     0.9, 6.35, 11.5, 0.6, 13, False, RGBColor(0x94, 0xA3, 0xB8), italic=True)
notes(sl, "Opening. One experiment followed end to end: a GPU-simulated 110k-session test, analysed with frequentist, sequential, Bayesian, timing, bandit and causal-ML methods, served by an API and a dashboard.")

toc_slide = content_slide("Contents", "Table of contents")

# ================================================================= 3. Executive summary
sl = content_slide("Executive summary", f"Segmented popups lift booking conversion {L['booking_cvr']['rel']:+.0%} ({A['multiplier']:.2f}x) with less friction and more margin")
cards = [(f"{T['booking_cvr']:.2%}", "Booking CVR (primary KPI)", TEAL, f"{C['booking_cvr']:.2%} → {T['booking_cvr']:.2%} ({A['multiplier']:.2f}x)"),
         (f"{T['dismissed_given_shown']:.1%}", "Dismissed immediately", GREEN, f"down from {C['dismissed_given_shown']:.1%}"),
         (f"{T['immediate_bounce_rate']:.1%}", "Immediate bounce", GREEN, f"down from {C['immediate_bounce_rate']:.1%}"),
         (f"${T['net_margin_per_visitor']:.2f}", "Net margin / visitor", TEAL, f"vs ${C['net_margin_per_visitor']:.2f} ({L['net_margin_per_visitor']['rel']:+.0%})")]
for i, (v, l, c, s_) in enumerate(cards):
    stat(sl, 0.6 + i * 3.08, 1.55, 2.9, 1.5, v, l, c, s_)
bullets(sl, [
    ("Mechanism:", "the identical offer (15% off + free breakfast) is shown by audience and behavior: a badge for first-time browsers, a banner for members, an urgency overlay for cart abandoners; the blanket modal fires for everyone at 3 s."),
    ("Evidence:", f"z-test p={pval(FB['z_test']['p_value'])}; Fieller 95% CI {FB['fieller_ci']['low']:+.0%} to {FB['fieller_ci']['high']:+.0%}; Bayesian P(segmented > blanket) = {BB['overall']['prob_treatment_better']:.3f}."),
    ("Efficiency:", f"CUPED / CUPAC shrink the CI by {VR['cuped']['ci_width_reduction_pct']:.0f}% / {VR['cupac_xgboost']['ci_width_reduction_pct']:.0f}%; mSPRT is safe to peek (A/A false positives {SEQ['aa_type1']['msprt']:.1%} vs {SEQ['aa_type1']['naive_peeking']:.0%} naive)."),
    ("Personalisation:", f"best CATE model ({BEST[0]}) correlates {BEST[2]:.2f} with the true effect; the best bandit earns ${max(a['policy_value_ev_per_visitor'] for a in BD['algorithms'].values()):.2f} per visitor vs ${BD['baselines_ev_per_visitor']['blanket_modal']:.2f} blanket."),
    ("Decision:", "ship the segmented popups; lift is largest for cart abandoners and members, and every audience x device slice improves."),
], 0.6, 3.35, 12.1, 3.5, 14.5)

# ================================================================= 4. Documentation, high level
sl = content_slide("Documentation, high level", "What the project is and where everything lives")
bullets(sl, [
    ("Goal:", "prove, model and serve audience-segmented popup triggers against a site-wide blanket modal."),
    ("Input:", f"{S['n_sessions']:,} simulated sessions (50/50 randomised, stratified by audience) with live behavioral telemetry."),
    ("Output:", "experiment readout, 12 CATE models, 4 bandits, timing and persona models, REST API, 11-tab dashboard, README."),
    ("Principle:", "every module logs GPU status and falls back to CPU (FORCE_CPU=1)."),
], 0.6, 1.5, 5.0, 3.6, 14)
rows = [["Layer", "Where", "What it does"],
        ["Config", "config/experiment_config.yaml", "offer, mix, triggers, targets, GPU flags"],
        ["Data", "data/synthetic_generator.py", "CUDA generator, potential outcomes"],
        ["Statistics", "src/frequentist, src/bayesian", "z / Fieller, CUPAC, mSPRT, Bayes"],
        ["Models", "segmentation, survival, bandits, causal_ml", "persona, hazard, bandits, uplift"],
        ["Evaluation", "src/evaluation, src/flow.py", "benchmark runner, plots, flows"],
        ["Serving", "api/main.py, schemas.py", "FastAPI, Pydantic v2"],
        ["UI", "app/streamlit_app.py", "11 tabs + popup simulator"],
        ["Verification", "tests, scripts/", "20 pytest checks, Playwright"]]
table(sl, rows, 5.9, 1.5, 6.9, [1.1, 2.7, 2.9], row_h=0.42, size=11, bold_first_col=True, align=[L_] * 3)
callout(sl, "Run it: python run_all.py  (generate → benchmark → tests → screenshots → README).  Smoke test: --n 20000 --skip-screenshots.",
        0.6, 5.75, 12.1, 0.8, size=13)

# ================================================================= 5. End-to-end flow, high level
sl = content_slide("End-to-end flow, high level", "Six steps from simulated sessions to a served trigger decision")
flow_row(sl, [
    ("1  Simulate", f"CUDA generator draws {S['n_sessions']:,} sessions with potential outcomes; calibrated to every benchmark target."),
    ("2  Analyse", "SRM, z / Fisher / Fieller, CUPED + CUPAC, mSPRT, BH-Holm, Bayesian."),
    ("3  Model", "Persona classifier, hazard timing, bandits and 12 causal models decide who gets which popup and when."),
    ("4  Serve", "FastAPI: /trigger-decision, /predict-uplift, /analyze-experiment, /health."),
    ("5  Explore", "Streamlit: 11 tabs, popup simulator, worked journeys and scenarios."),
    ("6  Verify", "20 pytest checks, Playwright screenshots, auto-generated README."),
], 0.6, 1.6, 12.1, 2.6, gap=0.26, size=13)
rows = [["Step", "Headline metric", "Value"],
        ["Simulate", "booking CVR control → treatment", f"{C['booking_cvr']:.2%} → {T['booking_cvr']:.2%}"],
        ["Analyse", "z-test p / Fieller CI on lift", f"{pval(FB['z_test']['p_value'])} / [{FB['fieller_ci']['low']:+.0%}, {FB['fieller_ci']['high']:+.0%}]"],
        ["Model", "best CATE corr / best bandit value", f"{BEST[2]:.2f} / ${max(a['policy_value_ev_per_visitor'] for a in BD['algorithms'].values()):.2f}"],
        ["Serve", "persona classifier latency", f"{SG['latency']['mean_ms']:.1f} ms"],
        ["Verify", "automated checks", "20 passed"]]
table(sl, rows, 0.6, 4.5, 12.1, [1.3, 4.2, 3.0], row_h=0.36, size=12, bold_first_col=True, align=[L_, L_, CTR])

# ================================================================= Section 1: design
divider("1  Hypothesis and design", "What we test, how the data is built, and the nine-stage analysis flow")

sl = content_slide("Hypothesis", "Same offer, different delivery: relevance beats interruption")
bullets(sl, [
    ("Hypothesis:", "serving the exact same promotion through audience-specific triggers and framing cuts dismissal and bounce and increases booking conversion versus a blanket entry modal."),
    ("Primary KPI:", "booking conversion rate; target +213% (3.13x) at the same discount budget."),
    ("Guardrails:", "immediate dismissal, immediate bounce, net margin per visitor (no cannibalization of organic bookers)."),
    ("Question beyond the average:", "who is a Persuadable, a Sure Thing, a Lost Cause, or a Do-Not-Disturb, and can we target the popup accordingly?"),
], 0.6, 1.5, 6.4, 4.6, 14.5)
rows = [["", "Control", "Treatment"], ["Popup", "Blanket full-screen modal", "Discovery badge / member banner / urgency overlay"],
        ["Fires", "3 s after landing, everyone", "Only when the audience's behavioral rule is met"],
        ["Offer", "15% off + free breakfast, 2+ nights", "identical"], ["Split", "50%", "50% (stratified by audience)"]]
table(sl, rows, 7.2, 1.55, 5.6, [1.1, 2.0, 2.5], row_h=0.78, size=11.5, bold_first_col=True, align=[L_] * 3)

sl = content_slide("Audiences and triggers", "Three audiences, three behavioral triggers, one offer")
rows = [["Audience", "Traffic", "Popup", "Trigger rule", "Copy"],
        ["First-Time Browser", "48%", "Bottom-left discovery badge", "35 s engagement OR 50% scroll", "New here? Unlock 15% Off + Free Breakfast on your first 2+ night stay"],
        ["Loyalty Member", "30%", "Inline member banner / toast", "login or search event", "Welcome back - apply your exclusive 15% Member Rate + Free Breakfast"],
        ["Cart Abandoner", "22%", "High-urgency exit overlay", "exit intent AND active checkout selection", "Don't lose your room! Complete your booking now for 15% Off + Free Breakfast"],
        ["Control (all)", "100%", "Blanket modal", "3 s after landing", "SPECIAL OFFER: 15% Off + Complimentary Breakfast on 2+ Night Stays"]]
table(sl, rows, 0.6, 1.5, 12.1, [1.6, 0.7, 2.0, 2.4, 4.0], row_h=0.78, size=11.5, bold_first_col=True, align=[L_, CTR, L_, L_, L_])
seg = pd.DataFrame(S["segments"])
rows = [["Audience", "Shown (T)", "Control CVR", "Treatment CVR", "Lift"]] + [
    [SN(r.audience_segment), f"{r.shown_treatment:.0%}", f"{r.cvr_control:.2%}", f"{r.cvr_treatment:.2%}", f"{r.rel_lift:+.0%}"] for r in seg.itertuples()]
table(sl, rows, 0.6, 5.45, 8.0, [2.2, 1.2, 1.4, 1.6, 1.0], row_h=0.34, size=11, bold_first_col=True, align=[L_] + [CTR] * 4)
text(sl, "Gating means only 54.5% of treatment sessions see a popup (control 96%).", 8.9, 5.55, 3.8, 1.0, 12.5, True, NAVY)

sl = content_slide("Data and calibration", "The generator hits every benchmark target on the realised sample")
tg = S["config"]["targets"]
rows = [["Metric", "Target C → T", "Realised C → T"],
        ["Booking CVR (pooled)", f"{tg['pooled_cvr']['control']:.2%} → {tg['pooled_cvr']['treatment']:.2%}", f"{C['booking_cvr']:.2%} → {T['booking_cvr']:.2%}"]]
for s in SEGS:
    r = seg[seg.audience_segment == s].iloc[0]
    rows.append([f"  CVR {SN(s)}", f"{tg['cvr'][s][0]:.2%} → {tg['cvr'][s][1]:.2%}", f"{r.cvr_control:.2%} → {r.cvr_treatment:.2%}"])
rows += [["Modal shown", f"{tg['modal_shown']['control']:.1%} → {tg['modal_shown']['treatment']:.1%}", f"{C['modal_shown_rate']:.1%} → {T['modal_shown_rate']:.1%}"],
         ["Dismissed | shown", f"{tg['dismissed_given_shown']['control']:.1%} → {tg['dismissed_given_shown']['treatment']:.1%}", f"{C['dismissed_given_shown']:.1%} → {T['dismissed_given_shown']:.1%}"],
         ["Immediate bounce", f"{tg['immediate_bounce']['control']:.1%} → {tg['immediate_bounce']['treatment']:.1%}", f"{C['immediate_bounce_rate']:.1%} → {T['immediate_bounce_rate']:.1%}"],
         ["Relative lift", "+213.1% (3.13x)", f"{L['booking_cvr']['rel']:+.1%} ({A['multiplier']:.2f}x)"]]
table(sl, rows, 0.6, 1.5, 7.2, [2.4, 2.4, 2.4], row_h=0.42, size=12, bold_first_col=True, align=[L_, CTR, CTR])
bullets(sl, [("How:", "logistic intercepts per segment x arm are found by bisection on the realised sample, so rates match to the last booking."),
             ("Why +213.9%, not +213.1%:", "the segment targets imply +213.5%; the brief's rounded pooled rates give +213.1%; sampling noise supplies the rest."),
             ("Stratified randomisation:", "equal audience mix in both arms, so SRM is trivially clean (p = 0.995).")], 8.1, 1.55, 4.7, 4.5, 13)

sl = content_slide("Simulation design", "Potential outcomes make the true individual effect known")
flow_row(sl, [("Latent intent z", "Drives telemetry (time, scroll, pages, exit intent) and historical CVR."),
              ("Exposure", "Control: blanket modal shown with p = 96%. Treatment: eligible by rule, delivered to hit 54.5%."),
              ("Booking Y0 / Y1", "One uniform draw u gives Y0 = u < p0 and Y1 = u < p1 (monotone coupling)."),
              ("Friction", "Dismissal and bounce drawn with arm-specific intercepts; bookers never bounce."),
              ("Economics", "Redeemed offer costs 15% + $14 breakfast; margin = revenue x 38% - breakfast.")],
         0.6, 1.5, 12.1, 2.35, gap=0.26, size=12.5)
bullets(sl, [("Heterogeneity:", "persuasion fades as natural intent rises; mobile and low-cart abandoners respond more; high-intent desktop members and extreme-intent browsers get a negative effect (Do-Not-Disturb)."),
             ("Ground truth stored:", "p0, p1, true uplift, y0, y1 and the true quadrant, used only to score models, never as features."),
             ("Quadrant mix (true):", ", ".join(f"{SN(k)} {v:.0%}" for k, v in DF.quadrant_true.value_counts(normalize=True).items()) + ".")],
        0.6, 4.2, 12.1, 2.6, 14)

sl = content_slide("Analysis flow", "Nine stages, each with its own method and metric")
st9 = [(p[0], p[1]) for p in flow.PIPELINE]
flow_row(sl, st9[:5], 0.6, 1.5, 12.1, 2.4, gap=0.22, size=11.5)
flow_row(sl, st9[5:], 0.6, 4.2, 12.1 * 4 / 5 - 0.1, 2.4, gap=0.22, size=11.5)
text(sl, "Every stage reports into results_summary.json and appears in the dashboard's End-to-End Flow tab.", 10.0, 4.5, 2.7, 2.0, 12, False, MUTED, italic=True)

sl = content_slide("Model inventory", "Every model and method in the flow, with its GPU engine")
rows = [["Stage", "Models / methods", "Engine"],
        ["2 Frequentist", "z-test, Fisher, Welch, delta-method CI, Fieller CI, bootstrap", "scipy + torch CUDA bootstrap"],
        ["3 Variance reduction", "CUPED, CUPAC-XGBoost, CUPAC-LightGBM (cross-fit)", "torch float64 + XGBoost GPU"],
        ["5 Sequential", "mSPRT, O'Brien-Fleming, naive peeking", "numpy"],
        ["4 Bayesian", "Beta-Binomial MC; hierarchical tier x device x stage", "torch CUDA (2M draws; SVI)"],
        ["6 Persona & timing", "XGBoost persona classifier, GPU KMeans, discrete-time hazard", "XGBoost GPU, torch CUDA"],
        ["7 Bandits", "Thompson, LinUCB, epsilon-greedy, neural bandit", "torch CUDA"],
        ["8 Causal ML", "S/T/X/R learners (XGB, CatBoost, LightGBM), LinearDML, CausalForestDML, TARNet, DragonNet", "XGBoost/CatBoost GPU, EconML, torch"],
        ["8 Quadrants", "Persuadable / Sure Thing / Lost Cause / Do-Not-Disturb classification + policy value", "from best CATE learner"]]
table(sl, rows, 0.6, 1.5, 12.1, [1.7, 6.4, 3.0], row_h=0.58, size=12, bold_first_col=True, align=[L_] * 3)

# ================================================================= Section 2: overall metrics
divider("2  Overall metrics", "Primary KPI, funnel and friction guardrails, margin, and where the lift comes from")

sl = content_slide("Overall metrics", "Headline KPIs")
tiles = [(f"{L['booking_cvr']['rel']:+.1%}", "Booking lift", TEAL, f"{A['multiplier']:.2f}x control"),
         (pp(L["modal_shown_rate"]["abs"], 1), "Modal shown", TEAL, f"{C['modal_shown_rate']:.1%} → {T['modal_shown_rate']:.1%}"),
         (pp(L["dismissed_given_shown"]["abs"], 1), "Dismissed | shown", GREEN, f"{C['dismissed_given_shown']:.1%} → {T['dismissed_given_shown']:.1%}"),
         (pp(L["immediate_bounce_rate"]["abs"], 1), "Immediate bounce", GREEN, f"{C['immediate_bounce_rate']:.1%} → {T['immediate_bounce_rate']:.1%}"),
         (f"{L['net_margin_per_visitor']['rel']:+.0%}", "Net margin / visitor", TEAL, f"${C['net_margin_per_visitor']:.2f} → ${T['net_margin_per_visitor']:.2f}"),
         (f"{L['revenue_per_visitor']['rel']:+.0%}", "Revenue / visitor", TEAL, f"${C['revenue_per_visitor']:.2f} → ${T['revenue_per_visitor']:.2f}"),
         (f"{S['n_sessions']:,}", "Sessions", NAVY, f"SRM p = {FW['srm']['p_value']:.3f}"),
         (f"{A['treatment']['n_bookings']:,}", "Treatment bookings", NAVY, f"control {A['control']['n_bookings']:,}")]
for i, (v, l, c, s_) in enumerate(tiles):
    stat(sl, 0.6 + (i % 4) * 3.08, 1.55 + (i // 4) * 1.75, 2.9, 1.5, v, l, c, s_)
callout(sl, "Same offer, same discount per redemption: the gain comes from showing it to the right people at the right moment.", 0.6, 5.2, 12.1, 0.8, size=14)

sl = content_slide("Overall metrics", "Control vs treatment on every metric, with significance")
rows = [["Metric", "Control", "Treatment", "Change", "p-value"],
        ["Booking CVR (primary)", f"{C['booking_cvr']:.2%}", f"{T['booking_cvr']:.2%}", f"{L['booking_cvr']['rel']:+.1%}", f"{pval(FB['z_test']['p_value'])}"],
        ["Modal shown", f"{C['modal_shown_rate']:.1%}", f"{T['modal_shown_rate']:.1%}", pp(L['modal_shown_rate']['abs'], 1), f"{pval(FW['modal_shown']['p_value'])}"],
        ["Dismissed | shown", f"{C['dismissed_given_shown']:.1%}", f"{T['dismissed_given_shown']:.1%}", pp(L['dismissed_given_shown']['abs'], 1), f"{pval(FW['dismissal']['p_value'])}"],
        ["Immediate bounce", f"{C['immediate_bounce_rate']:.1%}", f"{T['immediate_bounce_rate']:.1%}", pp(L['immediate_bounce_rate']['abs'], 1), f"{pval(FW['bounce']['p_value'])}"],
        ["Offer redemption", f"{C['redemption_rate']:.2%}", f"{T['redemption_rate']:.2%}", f"{L['redemption_rate']['rel']:+.0%}", "-"],
        ["Revenue / visitor", f"${C['revenue_per_visitor']:.2f}", f"${T['revenue_per_visitor']:.2f}", f"{L['revenue_per_visitor']['rel']:+.0%}", "-"],
        ["Net margin / visitor", f"${C['net_margin_per_visitor']:.2f}", f"${T['net_margin_per_visitor']:.2f}", f"{L['net_margin_per_visitor']['rel']:+.0%}", f"{pval(FW['net_margin']['p_value'])}"]]
table(sl, rows, 0.6, 1.55, 12.1, [3.2, 1.8, 1.8, 1.8, 1.6], row_h=0.5, size=13, bold_first_col=True, align=[L_] + [CTR] * 4, highlight=[1])
text(sl, "Dismissal is conditional on a popup being shown; bounce and booking are per visitor; a booked visitor never counts as a bounce.", 0.6, 5.8, 12.1, 0.6, 12, False, MUTED, italic=True)

sl = content_slide("Overall metrics", "Friction falls at every step of the funnel")
colbar(sl, ["Modal shown", "Dismissed | shown", "Immediate bounce", "Booked (x10)"],
       [("Control", [100 * C["modal_shown_rate"], 100 * C["dismissed_given_shown"], 100 * C["immediate_bounce_rate"], 1000 * C["booking_cvr"]]),
        ("Treatment", [100 * T["modal_shown_rate"], 100 * T["dismissed_given_shown"], 100 * T["immediate_bounce_rate"], 1000 * T["booking_cvr"]])],
       0.6, 1.5, 7.6, 4.9, [GREY, TEAL], fmt="0.0")
bullets(sl, ["Fewer popups (54.5% vs 96%) means fewer interruptions.", "Those shown are 3x less likely to be dismissed immediately.",
             "Bounce falls 19 points: less blocking, less annoyance.", "Booked is plotted x10 to share the axis (1.6% → 5.0%)."], 8.5, 1.7, 4.3, 4.5, 14)

sl = content_slide("Overall metrics", "Lift by audience: cart abandoners respond most")
colbar(sl, [SN(s) for s in SEGS], [("Control CVR %", [100 * seg[seg.audience_segment == s].cvr_control.iloc[0] for s in SEGS]),
                                  ("Treatment CVR %", [100 * seg[seg.audience_segment == s].cvr_treatment.iloc[0] for s in SEGS])],
       0.6, 1.5, 6.8, 4.5, [GREY, TEAL], fmt="0.00")
rows = [["Audience", "Lift", "Multiplier", "Margin C → T"]] + [
    [SN(r.audience_segment), f"{r.rel_lift:+.0%}", f"{1 + r.rel_lift:.2f}x", f"${r.margin_control:.2f} → ${r.margin_treatment:.2f}"] for r in seg.itertuples()]
table(sl, rows, 7.7, 1.8, 5.1, [1.8, 0.9, 1.0, 1.6], row_h=0.55, size=12, bold_first_col=True, align=[L_, CTR, CTR, CTR])
text(sl, "Abandoners have the strongest intent but are only shown a popup 28% of the time: the trigger is selective, the effect large.", 7.7, 4.4, 5.1, 1.4, 12.5, False, INK)

img_slide("Overall metrics", "Audience x device: every slice improves", PLOTS / "07_segment_device_heatmap.png",
          "Relative booking lift by audience and device; all nine cells are significant after BH and Holm correction.")

sl = content_slide("Overall metrics", "Margin: more bookings, and less discount wasted on organic bookers")
im_ = S["incremental_margin"]
stat(sl, 0.6, 1.55, 3.9, 1.5, f"${im_['incremental_margin_per_visitor']:.2f}", "Incremental margin / visitor", TEAL, "treatment minus control")
stat(sl, 4.7, 1.55, 3.9, 1.5, f"${im_['discount_on_organic_bookers_per_visitor_control']:.2f}", "Discount on organic bookers (control)", RED, "per visitor, blanket modal")
stat(sl, 8.8, 1.55, 3.9, 1.5, f"${im_['discount_on_organic_bookers_per_visitor_treatment']:.2f}", "Discount on organic bookers (treatment)", GREEN, "per visitor, segmented")
bullets(sl, [("Cannibalization:", "organic bookers who still see the blanket modal redeem the offer and burn margin; gating cuts that waste roughly in half."),
             ("Net effect:", f"margin per visitor ${C['net_margin_per_visitor']:.2f} → ${T['net_margin_per_visitor']:.2f}, Welch p = {pval(FW['net_margin']['p_value'])}."),
             ("Next lever:", "model-driven suppression for Sure Things and Do-Not-Disturbs (stage 8).")], 0.6, 3.5, 12.1, 3.0, 15)

sl = content_slide("Overall metrics", "Guardrails: all clear")
G = S["guardrails"]
rows = [["Guardrail", "Control", "Treatment", "Delta", "Rule", "Status"]]
nm = {"immediate_bounce_rate": "Immediate bounce", "dismissed_given_shown": "Dismissed | shown", "net_margin_per_visitor": "Net margin / visitor"}
for k, v in G.items():
    isd = k == "net_margin_per_visitor"
    f = (lambda x: f"${x:.2f}") if isd else (lambda x: f"{x:.1%}")
    rows.append([nm[k], f(v["control"]), f(v["treatment"]), f"${v['delta']:+.2f}" if isd else pp(v["delta"], 1),
                 "must not fall" if isd else "must not rise", "BREACH" if v["breached"] else "OK"])
table(sl, rows, 0.6, 1.6, 12.1, [2.6, 1.6, 1.6, 1.6, 1.8, 1.2], row_h=0.6, size=13, bold_first_col=True, align=[L_] + [CTR] * 5)
callout(sl, "No guardrail breached: segmented popups are less intrusive and more profitable, not just more convertible.", 0.6, 4.6, 12.1, 0.8, size=14)

# ================================================================= Section 3: stage-level metrics
divider("3  Stage-level metrics", "What each analysis stage measured, in the order the flow runs")

sl = content_slide("Stage 1-2: data and frequentist tests", "SRM is clean; every test agrees on a large, significant lift")
z = FB["z_test"]
rows = [["Test", "Result", "Detail"],
        ["Sample ratio (SRM)", f"p = {FW['srm']['p_value']:.3f}", f"{FW['srm']['n_control']:,} vs {FW['srm']['n_treatment']:,}, no alert (threshold 0.001)"],
        ["Two-proportion z", f"p = {pval(z['p_value'])}", f"z = {z['z']:.1f}; abs lift {pp(z['abs_lift'])}, 95% CI [{100 * z['ci_low']:.2f}, {100 * z['ci_high']:.2f}] pp"],
        ["Fisher exact", f"p = {pval(FB['fisher']['p_value'])}", f"odds ratio {FB['fisher']['odds_ratio']:.2f}"],
        ["Welch t (net margin)", f"p = {pval(FW['net_margin']['p_value'])}", f"${FW['net_margin']['mean_control']:.2f} → ${FW['net_margin']['mean_treatment']:.2f}, diff ${FW['net_margin']['diff']:.2f}"],
        ["GPU bootstrap (10k)", "rel. lift CI", f"{FB['bootstrap']['rel_lift_ci'][0]:+.1%} to {FB['bootstrap']['rel_lift_ci'][1]:+.1%} on {FB['bootstrap']['device']}"]]
table(sl, rows, 0.6, 1.6, 12.1, [2.2, 1.8, 6.5], row_h=0.62, size=12.5, bold_first_col=True, align=[L_, CTR, L_])
callout(sl, "Stratified randomisation gives identical audience mix in both arms, so SRM passes by construction (p = 0.995).", 0.6, 5.55, 12.1, 0.8, size=13)

sl = content_slide("Stage 2: relative-lift intervals", "At +213% the ratio is skewed: Fieller's interval is asymmetric")
picture(sl, PLOTS / "03_fieller_vs_naive_ci.png", 0.6, 1.45, 7.4, 4.5)
d_ = FB["delta_ci"]
rows = [["Interval (95%)", "Low", "High"], ["Fieller", f"{FB['fieller_ci']['low']:+.1%}", f"{FB['fieller_ci']['high']:+.1%}"],
        ["Delta (log ratio)", f"{d_['delta_log_low']:+.1%}", f"{d_['delta_log_high']:+.1%}"],
        ["Naive normal on ratio", f"{d_['naive_low']:+.1%}", f"{d_['naive_high']:+.1%}"],
        ["GPU bootstrap", f"{FB['bootstrap']['rel_lift_ci'][0]:+.1%}", f"{FB['bootstrap']['rel_lift_ci'][1]:+.1%}"]]
table(sl, rows, 8.3, 1.6, 4.5, [2.3, 1.1, 1.1], row_h=0.5, size=12, bold_first_col=True, align=[L_, CTR, CTR])
text(sl, f"Point estimate {d_['rel_lift']:+.1%}. Fieller and the bootstrap extend further right than left; the naive interval is forced symmetric and understates the upper tail.", 8.3, 4.3, 4.5, 1.8, 12.5)

sl = content_slide("Stage 3: variance reduction", "CUPAC with cross-fitted GPU models narrows the CI most")
picture(sl, PLOTS / "04_variance_reduction.png", 0.6, 1.45, 6.4, 4.3)
rows = [["Method", "corr(Y, X)", "Variance -", "CI width -"]] + [
    [n, f"{VR[k].get('corr_with_y', 0):.3f}" if k != "naive" else "-", f"{VR[k].get('variance_reduction_pct', 0):.1f}%" if k != "naive" else "-",
     f"{VR[k].get('ci_width_reduction_pct', 0):.1f}%" if k != "naive" else "-"]
    for n, k in [("Naive", "naive"), ("CUPED (historical CVR)", "cuped"), ("CUPAC XGBoost GPU", "cupac_xgboost"), ("CUPAC LightGBM", "cupac_lightgbm")]]
table(sl, rows, 7.3, 1.6, 5.5, [2.4, 1.0, 1.0, 1.0], row_h=0.5, size=11.5, bold_first_col=True, align=[L_, CTR, CTR, CTR])
text(sl, "Covariates are strictly pre-experiment (historical CVR, 90-day sessions, audience, device, tier). On a ~3% binary KPI, single-digit percent gains are what the signal allows; estimates stay unbiased (ATE unchanged).", 7.3, 4.5, 5.5, 2.0, 12)

sl = content_slide("Stage 3: multiple testing", "Lift survives BH and Holm correction in all slices")
mt = pd.DataFrame(MT["table"])
sub = mt[mt.family != "device"].head(11)
rows = [["Family", "Slice", "n", "CVR C", "CVR T", "Rel. lift", "p (Holm)"]] + [
    [r.family, SN(r.level).replace(" | ", " / "), f"{r.n:,}", f"{r.cvr_control:.2%}", f"{r.cvr_treatment:.2%}", f"{r.rel_lift:+.0%}", f"{pval(r.p_holm)}"] for r in sub.itertuples()]
table(sl, rows, 0.6, 1.5, 12.1, [1.6, 3.6, 1.0, 1.1, 1.1, 1.1, 1.2], row_h=0.38, size=10.5, bold_first_col=True, align=[L_, L_] + [CTR] * 5)
text(sl, f"{MT['n_tests']} tests (segment, device, segment x device): raw {MT['n_reject_raw']} rejections, BH {MT['n_reject_bh']}, Holm {MT['n_reject_holm']}. Full table in the appendix.", 0.6, 6.15, 12.1, 0.5, 12.5, True, NAVY)

sl = content_slide("Stage 5: sequential monitoring", "mSPRT and O'Brien-Fleming control false positives under daily peeking")
picture(sl, PLOTS / "05_sequential.png", 0.6, 1.45, 7.9, 3.4)
aa = SEQ["aa_type1"]
from src.frequentist.sequential_testing import obf_constant  # noqa: E402
obf_c = obf_constant(14)
rows = [["Method", "Stop day", "A/A false positives"], ["Naive daily peeking", "-", f"{aa['naive_peeking']:.1%}"],
        ["mSPRT (always-valid)", str(SEQ["booked"]["msprt_stop_day"]), f"{aa['msprt']:.1%}"],
        ["O'Brien-Fleming (calibrated)", str(SEQ["booked"]["obf_stop_day"]), f"{aa['obf']:.1%}"]]
table(sl, rows, 8.8, 1.6, 4.0, [2.0, 0.8, 1.2], row_h=0.55, size=11.5, bold_first_col=True, align=[L_, CTR, CTR])
bullets(sl, ["14 daily looks on cumulative data.", "The effect is so large mSPRT stops on day 1; naive peeking would have inflated errors to 26% in an A/A test.",
             f"OBF constant calibrated by Monte Carlo for 14 discrete looks (c = {obf_c:.2f} vs 1.96 for a single look; boundary c/sqrt(t))."], 0.6, 5.0, 12.1, 1.8, 13.5)

sl = content_slide("Stage 4: Bayesian", "P(segmented > blanket) = 1.000, expected loss of shipping ~ 0")
picture(sl, PLOTS / "08_bayesian_posteriors.png", 0.6, 1.45, 6.2, 3.6)
b = BB["overall"]
rows = [["Slice", "P(T > C)", "Rel. lift mean", "95% CrI"], ["Overall", f"{b['prob_treatment_better']:.4f}", f"{b['rel_lift_mean']:+.0%}", f"[{b['rel_lift_ci95'][0]:+.0%}, {b['rel_lift_ci95'][1]:+.0%}]"]]
for s in SEGS:
    x = BB["by_segment"][s]
    rows.append([SN(s), f"{x['prob_treatment_better']:.4f}", f"{x['rel_lift_mean']:+.0%}", f"[{x['rel_lift_ci95'][0]:+.0%}, {x['rel_lift_ci95'][1]:+.0%}]"])
table(sl, rows, 7.1, 1.6, 5.7, [1.8, 1.1, 1.2, 1.6], row_h=0.5, size=11.5, bold_first_col=True, align=[L_, CTR, CTR, CTR])
bullets(sl, [f"2,000,000 GPU Monte Carlo draws from Beta posteriors.", f"Expected loss if you ship the segmented popup: {b['expected_loss_choose_treatment']:.1e}; if you keep the blanket modal: {b['expected_loss_choose_control']:.3f} CVR.",
             "Uniform prior; result is data-dominated."], 0.6, 5.3, 12.1, 1.5, 13.5)

sl = content_slide("Stage 4: hierarchical Bayes", "Partial pooling stabilises thin tier x device x stage cells")
hc = pd.DataFrame(HB["cells"]).sort_values("n")
rows = [["Tier / device / stage", "n", "Raw lift", "Shrunk lift [95% CrI]"]] + [
    [f"{r.tier} / {SN(r.device)} / {SN(r.stage)}", f"{r.n:,}", f"{r.raw_rel_lift:+.0%}", f"{r.shrunk_rel_lift:+.0%} [{r.shrunk_ci_low:+.0%}, {r.shrunk_ci_high:+.0%}]"] for r in hc.head(8).itertuples()]
table(sl, rows, 0.6, 1.55, 7.6, [3.2, 0.8, 1.0, 2.6], row_h=0.44, size=11, bold_first_col=True, align=[L_] + [CTR] * 3)
gl = HB["global_logit_effect"]
stat(sl, 8.6, 1.55, 4.2, 1.4, f"{gl['implied_odds_ratio']:.2f}", "Global odds ratio", TEAL, f"logit {gl['mean']:.3f} (sd {gl['sd']:.3f})")
stat(sl, 8.6, 3.15, 4.2, 1.4, f"{HB['mean_shrinkage_thin_cells']:.2f}", "Mean shrinkage, thinnest cells", AMBER, f"all cells {HB['mean_shrinkage_all_cells']:.2f} (factor can be < 0, see appendix)")
text(sl, f"{HB['n_cells']} cells, {HB['svi_steps']} SVI steps on {HB['device']}. Shown: the eight thinnest cells; thin cells are pulled toward the pooled effect, large cells barely move.", 8.6, 4.8, 4.2, 1.6, 12)

sl = content_slide("Stage 6: persona classification", "Live telemetry identifies the audience with 97.8% accuracy in ~2 ms")
cl = SG["classifier"]
rows = [["True \\ Pred"] + [SN(x) for x in cl["labels"]]] + [[SN(cl["labels"][i])] + [f"{v:,}" for v in r] for i, r in enumerate(cl["confusion_matrix"])]
table(sl, rows, 0.6, 1.6, 6.8, [1.8, 1.6, 1.6, 1.6], row_h=0.55, size=12, bold_first_col=True, align=[L_] + [CTR] * 3)
stat(sl, 7.8, 1.6, 2.4, 1.3, f"{cl['accuracy']:.1%}", "Accuracy", TEAL, f"n = {cl['n_test']:,}")
stat(sl, 10.4, 1.6, 2.4, 1.3, f"{cl['macro_f1']:.3f}", "Macro F1", TEAL)
stat(sl, 7.8, 3.1, 2.4, 1.3, f"{SG['latency']['mean_ms']:.1f} ms", "Latency / prediction", GREEN, f"p95 {SG['latency']['p95_ms']:.1f} ms")
stat(sl, 10.4, 3.1, 2.4, 1.3, "XGBoost", "Model (CUDA)", NAVY, "no segment label used")
pr = SG["clusters"]["profiles"]
rows = [["Intent cluster (GPU KMeans)", "n", "Time (s)", "Scroll %", "Exit intent", "CVR"]] + [
    [x["label"], f"{int(x['n']):,}", f"{x['time_on_site']:.0f}", f"{x['scroll']:.0f}", f"{x['exit_intent']:.0%}", f"{x['cvr']:.2%}"] for x in pr]
table(sl, rows, 0.6, 4.7, 12.1, [3.2, 1.2, 1.2, 1.2, 1.3, 1.1], row_h=0.38, size=11, bold_first_col=True, align=[L_] + [CTR] * 5)

sl = content_slide("Stage 6: trigger timing", "Hazard model: trigger earlier than users leave, not at a fixed 3 s")
picture(sl, PLOTS / "09_survival_trigger_timing.png", 0.6, 1.45, 7.6, 3.4)
rows = [["Audience", "Delay (s)", "Value", "3 s blanket", "35 s rule"]] + [
    [SN(s), f"{SV[s]['recommended_delay_sec']:.0f}", f"{SV[s]['value_at_recommended']:.3f}", f"{SV[s]['value_blanket_3s']:.3f}", f"{SV[s]['value_rule_35s']:.3f}"] for s in SEGS]
table(sl, rows, 8.4, 1.6, 4.4, [1.7, 0.7, 0.7, 0.9, 0.8], row_h=0.5, size=11, bold_first_col=True, align=[L_] + [CTR] * 4)
bullets(sl, [f"Discrete-time hazard on 5 s bins ({S['survival']['n_person_period']:,} person-periods) on CUDA.", "Trigger value = P(still browsing at t) x readiness(t); the readiness curve is a modelling assumption, so delays are a heuristic.",
             "The 35 s rule is within a few percent of the recommended delay; a 3 s blanket modal captures a fraction of the value."], 0.6, 5.1, 12.1, 1.8, 13)

sl = content_slide("Stage 7: contextual bandits", "Bandits learn which popup suits which visitor")
picture(sl, PLOTS / "10_bandit_regret.png", 0.6, 1.45, 6.6, 3.7)
rows = [["Policy", "Margin / visitor", "Final regret"]] + [[k, f"${a['policy_value_ev_per_visitor']:.2f}", f"{a['final_cumulative_regret']:,.0f}"] for k, a in BD["algorithms"].items()]
rows += [[k.replace("_", " "), f"${v:.2f}", "-"] for k, v in BD["baselines_ev_per_visitor"].items()]
table(sl, rows, 7.5, 1.55, 5.3, [2.4, 1.5, 1.4], row_h=0.38, size=11, bold_first_col=True, align=[L_, CTR, CTR])
text(sl, f"{BD['n_rounds']:,} simulated rounds, batches of {BD['batch']}. Actions: {', '.join(BD['actions'])}. In this simulator 'no popup' is competitive with the shipped rules (see caveats).", 0.6, 5.35, 12.1, 1.4, 12.5)

sl = content_slide("Stage 8: causal ML", "Uplift models recover who benefits; Qini beats random")
picture(sl, PLOTS / "11_qini.png", 0.6, 1.45, 5.6, 4.1)
picture(sl, PLOTS / "12_cate_comparison.png", 6.4, 1.45, 6.4, 4.7)
text(sl, f"True mean CATE {100 * TRUE_ATE:.2f} pp; best model {BEST[0]} correlates {BEST[2]:.2f} with the true individual effect (PEHE {BEST[3]:.4f}).", 0.6, 5.85, 5.6, 1.0, 12.5, True, NAVY)

sl = content_slide("Stage 8: persuasion quadrants", "Who to show the offer to: Persuadable, Sure Thing, Lost Cause, Do-Not-Disturb")
picture(sl, PLOTS / "13_quadrant_confusion.png", 0.6, 1.45, 5.0, 3.9)
pv = Q["policy_value_usd_per_visitor"]
rows = [["Policy", "Margin / visitor"], ["Blanket modal", f"${pv['blanket_modal']:.2f}"], ["Suppress all", f"${pv['suppress_all']:.2f}"],
        ["Segmented rules (shipped)", f"${pv['segmented_rules']:.2f}"], ["Model-targeted", f"${pv['model_targeted']:.2f}"], ["Oracle", f"${pv['oracle']:.2f}"]]
table(sl, rows, 6.0, 1.6, 3.4, [2.3, 1.1], row_h=0.5, size=12, bold_first_col=True, align=[L_, CTR], highlight=[4])
rc = Q["confusion"]["recall"]
rows = [["Quadrant", "Recall", "Precision"]] + [[SN(k), f"{rc[k]:.0%}", f"{Q['confusion']['precision'][k]:.0%}"] for k in D.QUADRANTS]
table(sl, rows, 9.7, 1.6, 3.1, [1.6, 0.8, 0.9], row_h=0.5, size=11.5, bold_first_col=True, align=[L_, CTR, CTR])
text(sl, f"Learner {Q['learner']}; accuracy {Q['confusion']['accuracy']:.1%}. Do-Not-Disturb recall {Q['dnd_recall']:.0%} (chance {Q['dnd_chance_recall']:.1%}): hard to find. Model targeting beats the blanket modal by ${Q['policy_value_usd_per_visitor']['gain_model_vs_blanket']:.2f} per visitor but does not beat the shipped rules.", 6.0, 4.9, 6.8, 1.9, 12.5)

# ================================================================= Section 4: models and comparison
divider("4  Models and comparison", "Every model in the flow, compared on the metrics that matter at its stage")

sl = content_slide("Comparison map", "Which model wins at each stage of the flow")
best_bandit = max(BD["algorithms"].items(), key=lambda kv: kv[1]["policy_value_ev_per_visitor"])
rows = [["Flow stage", "Candidates compared", "Winner", "Deciding metric"],
        ["Lift interval", "Naive, delta, Fieller, bootstrap", "Fieller / bootstrap", "asymmetric, right-skew aware"],
        ["Variance reduction", "Naive, CUPED, CUPAC-XGB, CUPAC-LGBM", "CUPAC (XGBoost GPU)", f"CI -{VR['cupac_xgboost']['ci_width_reduction_pct']:.1f}%"],
        ["Peeking control", "Naive, mSPRT, OBF", "mSPRT", f"A/A FP {SEQ['aa_type1']['msprt']:.1%}"],
        ["Bayesian", "Beta-Binomial, hierarchical", "Both agree", f"lift {b['rel_lift_mean']:+.0%} vs pooled {HB['pooled_rel_lift']:+.0%}"],
        ["Audience", "XGBoost classifier, KMeans", "XGBoost GPU", f"accuracy {cl['accuracy']:.1%}"],
        ["Policy learning", "Thompson, LinUCB, eps-greedy, neural", best_bandit[0], f"${best_bandit[1]['policy_value_ev_per_visitor']:.2f} / visitor"],
        ["CATE", "12 models (S/T/X/R, DML x2, deep x2)", BEST[0], f"corr {BEST[2]:.2f}, PEHE {BEST[3]:.4f}"],
        ["Targeting policy", "Blanket, rules, model, oracle", "Shipped rules ≈ model", f"${pv['segmented_rules']:.2f} vs ${pv['model_targeted']:.2f}"]]
table(sl, rows, 0.6, 1.5, 12.1, [1.8, 3.9, 2.6, 3.0], row_h=0.58, size=12, bold_first_col=True, align=[L_] * 4)

sl = content_slide("Comparison: testing methods", "Six ways to put an interval on the lift, ordered by information")
rows = [["Method", "Estimate", "95% interval", "Strength", "Limit"],
        ["Two-proportion z", f"{pp(z['abs_lift'])} abs", f"[{100 * z['ci_low']:.2f}, {100 * z['ci_high']:.2f}] pp", "simple, fast", "absolute scale only"],
        ["Fisher exact", f"OR {FB['fisher']['odds_ratio']:.2f}", "p only", "exact for small n", "no ratio CI"],
        ["Delta (log ratio)", f"{d_['rel_lift']:+.1%}", f"[{d_['delta_log_low']:+.1%}, {d_['delta_log_high']:+.1%}]", "asymmetric", "approximate"],
        ["Naive normal on ratio", f"{d_['rel_lift']:+.1%}", f"[{d_['naive_low']:+.1%}, {d_['naive_high']:+.1%}]", "easy", "symmetric, understates tail"],
        ["Fieller", f"{d_['rel_lift']:+.1%}", f"[{FB['fieller_ci']['low']:+.1%}, {FB['fieller_ci']['high']:+.1%}]", "right for ratios", "can be unbounded if p0 ~ 0"],
        ["GPU bootstrap", f"{FB['bootstrap']['rel_lift_mean']:+.1%}", f"[{FB['bootstrap']['rel_lift_ci'][0]:+.1%}, {FB['bootstrap']['rel_lift_ci'][1]:+.1%}]", "distribution-free", "needs resamples"],
        ["Bayesian Beta-Binomial", f"{b['rel_lift_mean']:+.1%}", f"[{b['rel_lift_ci95'][0]:+.1%}, {b['rel_lift_ci95'][1]:+.1%}]", "direct P(T>C)", "prior choice"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.2, 1.5, 2.6, 1.9, 2.4], row_h=0.6, size=11.5, bold_first_col=True, align=[L_, CTR, CTR, L_, L_])
text(sl, "All methods agree on the conclusion; the differences are in interval shape (+/- 1 point) which matters when lifts are this large.", 0.6, 6.4, 12.1, 0.5, 12.5, True, NAVY)

sl = content_slide("Comparison: variance reduction", "CI width of the CVR difference, by method (booking and margin)")
hbar(sl, ["Naive", "CUPED", "CUPAC XGBoost", "CUPAC LightGBM"], [100 * VR[k]["ci_width"] for k in ("naive", "cuped", "cupac_xgboost", "cupac_lightgbm")],
     0.6, 1.5, 6.0, 3.6, [GREY, AMBER, TEAL, DEEP], fmt="0.000", size=11)
text(sl, "Booking: CI width (pp)", 0.6, 5.1, 6.0, 0.3, 11.5, True, NAVY)
vm = S["variance_reduction"]["net_margin"]
hbar(sl, ["Naive", "CUPED", "CUPAC XGBoost", "CUPAC LightGBM"], [vm[k]["ci_width"] for k in ("naive", "cuped", "cupac_xgboost", "cupac_lightgbm")],
     6.9, 1.5, 5.9, 3.6, [GREY, AMBER, TEAL, DEEP], fmt="0.00", size=11)
text(sl, "Net margin: CI width ($)", 6.9, 5.1, 5.9, 0.3, 11.5, True, NAVY)
text(sl, f"ML-based CUPAC beats linear CUPED on both KPIs (booking -{VR['cupac_xgboost']['ci_width_reduction_pct']:.1f}% vs -{VR['cuped']['ci_width_reduction_pct']:.1f}%; margin -{vm['cupac_xgboost']['ci_width_reduction_pct']:.1f}% vs -{vm['cuped']['ci_width_reduction_pct']:.1f}%); XGBoost and LightGBM tie.", 0.6, 5.7, 12.1, 0.9, 13, True, NAVY)

sl = content_slide("Comparison: sequential methods", "False-positive rate under A/A with 14 daily looks")
colbar(sl, ["Naive peeking", "mSPRT", "O'Brien-Fleming"], [("False positive %", [100 * aa["naive_peeking"], 100 * aa["msprt"], 100 * aa["obf"]])],
       0.6, 1.5, 6.5, 4.4, [TEAL], fmt="0.0", size=12, legend=False)
rows = [["Method", "Valid under peeking?", "Stops (this test)"], ["Naive", "no (26%)", "-"], ["mSPRT", "yes, always-valid", f"day {SEQ['booked']['msprt_stop_day']}"],
        ["O'Brien-Fleming", "yes, at planned looks", f"day {SEQ['booked']['obf_stop_day']}"]]
table(sl, rows, 7.5, 1.7, 5.3, [1.6, 2.2, 1.5], row_h=0.6, size=12, bold_first_col=True, align=[L_, L_, CTR])
text(sl, "Target error rate is 5%. mSPRT is conservative (1.3%) but never inflates; OBF is calibrated to ~5% at the planned looks.", 7.5, 4.4, 5.3, 1.4, 12.5)

sl = content_slide("Comparison: Bayesian models", "Beta-Binomial and hierarchical pooling give the same answer")
rows = [["Model", "Lift estimate", "Interval", "Adds"], ["Frequentist (delta)", f"{d_['rel_lift']:+.1%}", f"[{d_['delta_log_low']:+.0%}, {d_['delta_log_high']:+.0%}]", "CI"],
        ["Beta-Binomial (2M GPU draws)", f"{b['rel_lift_mean']:+.1%}", f"[{b['rel_lift_ci95'][0]:+.0%}, {b['rel_lift_ci95'][1]:+.0%}]", "P(T>C), expected loss"],
        ["Hierarchical (30 cells, SVI)", f"{HB['pooled_rel_lift']:+.1%}", f"odds ratio {gl['implied_odds_ratio']:.2f}", "cell shrinkage"]]
table(sl, rows, 0.6, 1.6, 12.1, [3.4, 1.8, 2.8, 3.0], row_h=0.62, size=12.5, bold_first_col=True, align=[L_, CTR, CTR, L_])
bullets(sl, ["The conclusion is robust to the modelling choice.", "Hierarchical pooling matters for slice-level decisions: thin cells are pulled toward the pooled effect (mean shrinkage factor 0.45 in the thinnest quartile), so no slice is read from a noisy raw estimate.",
             "Pooled lift from the hierarchical model is within 0.2 points of the Beta-Binomial estimate."], 0.6, 4.4, 12.1, 2.2, 14)

sl = content_slide("Comparison: audience models", "Supervised classifier vs unsupervised intent clusters")
rows = [["Model", "Output", "Metric", "Use"], ["XGBoost persona classifier (GPU)", "audience segment", f"accuracy {cl['accuracy']:.1%}, F1 {cl['macro_f1']:.3f}, {SG['latency']['mean_ms']:.1f} ms", "real-time routing of the trigger rule"],
        ["KMeans intent clusters (GPU, k=4)", "behavioral personas", "cluster CVR " + " / ".join(f"{x['cvr']:.1%}" for x in pr), "discovering hesitation and intent profiles"]]
table(sl, rows, 0.6, 1.6, 12.1, [3.0, 2.0, 4.0, 3.1], row_h=0.8, size=12, bold_first_col=True, align=[L_] * 4)
bullets(sl, ["Accuracy is high because cart value, login events and exit intent almost identify the segment; in production the label usually exists, so the value is robustness and intent grouping.",
             "Clusters expose a 'hesitant exiter' group with high exit-intent: the natural target for the overlay."], 0.6, 4.4, 12.1, 2.3, 14)

sl = content_slide("Comparison: bandits", "Policy value per visitor: learned policies vs rules vs oracle")
names = list(BD["algorithms"]) + ["shipped rules", "no popup", "blanket modal", "uniform random", "oracle"]
vals = [a["policy_value_ev_per_visitor"] for a in BD["algorithms"].values()] + [BD["baselines_ev_per_visitor"][k] for k in ("shipped_segment_rules", "no_popup", "blanket_modal", "uniform_random", "oracle")]
cols = [TEAL] * len(BD["algorithms"]) + [AMBER, GREY, GREY, GREY, NAVY]
hbar(sl, names, vals, 0.6, 1.5, 7.2, 4.8, cols, fmt="$0.00", size=11)
bullets(sl, ["Linear bandits (LinUCB, Thompson, epsilon-greedy) cluster at about $16.8-16.9; the neural bandit lags ($15.6) with more regret.",
             "All learned policies beat the blanket modal ($4.65) by 3.5x.", "Learned policies beat the shipped rules by choosing 'no popup' where the popup adds little.",
             "Oracle ($18.2) is the ceiling."], 8.1, 1.7, 4.7, 4.5, 13)

sl = content_slide("Comparison: causal ML, all 12 models", "Individual-effect recovery against the known truth")
rows = [["Model", "Family", "Corr with true CATE", "PEHE", "Top-decile uplift", "Mean predicted ATE"]] + [
    [r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.4f}", pp(r[4], 1), pp(r[5])] for r in sorted(CATE, key=lambda r: -r[2])]
table(sl, rows, 0.6, 1.45, 12.1, [3.0, 1.5, 1.9, 1.1, 1.7, 1.9], row_h=0.38, size=11, bold_first_col=True, align=[L_, L_] + [CTR] * 4, highlight=[1])
text(sl, f"True mean CATE {pp(TRUE_ATE)}. Deep uplift (DragonNet, TARNet) leads; gradient-boosted meta-learners sit within 0.03 corr of each other; LinearDML trails because the true effect is non-linear.", 0.6, 6.4, 12.1, 0.55, 12, True, NAVY)

sl = content_slide("Comparison: causal ML", "Correlation and error by model")
srt = sorted(CATE, key=lambda r: -r[2])
hbar(sl, [r[0].split(" (")[0] + (" (" + r[0].split("(")[1] if "(" in r[0] else "") for r in srt], [r[2] for r in srt], 0.6, 1.5, 6.3, 5.2,
     [DEEP if r[1] == "Deep uplift" else (AMBER if r[1] == "DML" else TEAL) for r in srt], fmt="0.000", size=10)
hbar(sl, [r[0].split(" (")[0] for r in srt], [r[3] for r in srt], 7.1, 1.5, 5.7, 5.2, [GREY] * len(srt), fmt="0.0000", size=10)
text(sl, "Corr with true CATE (higher better)", 0.6, 1.2, 6.3, 0.3, 11.5, True, NAVY)
text(sl, "PEHE (lower better)", 7.1, 1.2, 5.7, 0.3, 11.5, True, NAVY)

sl = content_slide("Comparison: targeting policies", "Model-driven targeting vs rules vs blanket, in margin per visitor")
hbar(sl, ["Blanket modal", "Suppress all", "Segmented rules (shipped)", "Model-targeted", "Oracle"],
     [pv["blanket_modal"], pv["suppress_all"], pv["segmented_rules"], pv["model_targeted"], pv["oracle"]], 0.6, 1.5, 7.0, 4.3, [GREY, GREY, TEAL, AMBER, NAVY], fmt="$0.00", size=12)
bullets(sl, [f"Shipped rules reach {pv['segmented_rules'] / pv['oracle']:.0%} of the oracle; the model-targeted policy {pv['model_targeted'] / pv['oracle']:.0%}.",
             f"Model shows the popup to {pv['model_show_rate']:.0%} of visitors vs the oracle's {pv['oracle_show_rate']:.0%}; they agree on {pv['model_vs_oracle_agreement']:.0%} of decisions.",
             "The rules already encode most of the value; the model's job is to refine the margins (Sure Things, Do-Not-Disturbs)."], 7.9, 1.7, 4.9, 4.3, 13)

sl = content_slide("Comparison: cost across the flow", "Run time per stage on the RTX 3090")
order = ["frequentist_tests", "variance_reduction", "sequential", "multiple_testing", "bayesian", "bayesian_hierarchical", "segmentation", "survival", "bandits", "meta_learners", "dml_forests", "deep_uplift", "quadrants"]
hbar(sl, [k.replace("_", " ") for k in order], [TM[k] for k in order], 0.6, 1.45, 7.6, 5.2, [TEAL] * len(order), fmt="0.0", size=10.5)
tot = sum(TM.values())
stat(sl, 8.6, 1.6, 4.2, 1.4, f"{tot / 60:.1f} min", "Whole benchmark", NAVY, f"{tot:.0f} s, 110k sessions")
text(sl, "Causal models and the hierarchical SVI dominate; every classical test finishes in under a second. All stages log GPU status; CPU fallback via FORCE_CPU=1.", 8.6, 3.3, 4.2, 2.4, 13)

# ================================================================= Section 5: scenarios as story
divider("5  Scenarios as a story", "Following visitors and scenarios through the Streamlit dashboard")

img_slide("Dashboard story", "The End-to-End Flow tab opens with overall and per-stage metrics", ASSETS / "story_flow_overview.png",
          "Overall table, metric tiles, and one row per analysis stage; below it Flow A (visitor journeys) and Flow B (scenario pipeline).", h=4.7)

journeys = flow.pick_journeys(DF)
jstory = [
    "A first-time mobile-web visitor scrolls past 50%; the discovery badge slides in without blocking the page, the offer is engaged, and the visitor books. The true uplift for this visitor is positive.",
    "In control, the blanket modal covers the page 3 s after landing; this visitor dismisses it immediately and bounces. 80% of shown popups are dismissed immediately in this audience.",
    "A Gold member on the app searches; the member-recognition banner appears (66% of member sessions fire it), the visitor stays and books.",
    "A cart abandoner shows exit intent at checkout; the urgency overlay fires, the visitor returns and books. Only 28% of abandoner sessions fire a popup, but those are high-value.",
    "A cart abandoner without exit intent never triggers the overlay: the page stays clean. The blanket modal would have fired for this visitor.",
    "A Sure Thing: a high-intent member with a high organic booking probability still redeems the offer; the discount is partly wasted, which is the case for model-driven suppression.",
]
for i, ((lbl, row), cap) in enumerate(zip(journeys, jstory), 1):
    sl = content_slide(f"Flow A: visitor journey {i} of {len(journeys)}", lbl)
    picture(sl, ASSETS / f"story_journey_{i}.png", 0.6, 1.5, 12.1, 4.55)
    callout(sl, cap, 0.6, 6.15, 12.1, 0.8, size=12)
    notes(sl, "Green = reached or healthy, red = missed or a guardrail trip. The second line in each box is the arm's population rate for the same audience.")

sl = content_slide("Flow A: population view", "Across all visitors the trigger changes what is shown, dismissed and booked")
rows = [["Audience", "Shown C → T", "Dismissed | shown C → T", "Bounce C → T", "CVR C → T", "Margin / visitor C → T"]]
for s in SEGS:
    g = DF[DF.audience_segment == s]
    c_, t_ = g[g.variant == 0], g[g.variant == 1]
    rows.append([SN(s), f"{c_.modal_shown.mean():.0%} → {t_.modal_shown.mean():.0%}",
                 f"{c_[c_.modal_shown == 1].modal_dismissed_immediately.mean():.0%} → {t_[t_.modal_shown == 1].modal_dismissed_immediately.mean():.0%}",
                 f"{c_.immediate_bounce.mean():.0%} → {t_.immediate_bounce.mean():.0%}", f"{c_.booked.mean():.2%} → {t_.booked.mean():.2%}",
                 f"${c_.net_margin_usd.mean():.2f} → ${t_.net_margin_usd.mean():.2f}"])
table(sl, rows, 0.6, 1.55, 12.1, [2.0, 1.7, 2.3, 1.6, 2.1, 2.4], row_h=0.7, size=12.5, bold_first_col=True, align=[L_] + [CTR] * 5)
bullets(sl, ["Control interrupts 96% of everyone; treatment interrupts those whose behavior says an offer is welcome.", "Every audience sees less friction and converts more.",
             "The six journeys are single draws from these populations."], 0.6, 4.7, 12.1, 2.0, 14)

scap = {
    1: "Largest cell; first-time browsers convert at 2.5% vs 0.9%: relevance-gated discovery without interruption.",
    2: "Members on the app: the banner works in the app's native flow; lift is the largest of the member slices.",
    3: "Desktop abandoners: the urgency overlay at exit intent drives the strongest absolute CVR (about 8%).",
    4: "Mobile-web abandoners: the biggest relative lift (+345%) from a 1.7% baseline.",
}
for i, tr_ in enumerate(TR.values(), 1):
    t_ = tr_["stages"]
    sl = content_slide(f"Flow B: analysis pipeline scenario {i} of {len(TR)}", f"{tr_['name']}: {tr_['stages'][1]['headline']}, {tr_['stages'][-1]['headline'].split(':')[0]}")
    picture(sl, ASSETS / f"story_scenario_{i}.png", 0.6, 1.4, 12.1, 1.5)
    rows = [["Stage", "Headline", "Supporting metrics"]]
    for s_ in t_:
        mets = list(s_["metrics"].items())
        rows.append([s_["stage"], s_["headline"], "; ".join(f"{k}: {v}" for k, v in mets[1:3])[:125]])
    table(sl, rows, 0.6, 2.95, 12.1, [1.7, 3.0, 7.0], row_h=0.34, size=9, bold_first_col=True, align=[L_] * 3, header_h=0.3)
    text(sl, scap[i], 0.6, 6.5, 12.1, 0.45, 12, True, NAVY)

sl = content_slide("Flow B: scenario scorecard", "Four scenarios side by side: all SHIP")
sc = [t["scorecard"] for t in TR.values()]
rows = [list(sc[0])] + [[str(v) for v in r.values()] for r in sc]
table(sl, rows, 0.6, 1.5, 12.1, [2.6, 0.8, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.9, 0.9, 0.8, 0.8], row_h=0.45, size=10, bold_first_col=True, align=[L_] + [CTR] * 11, header_h=0.5)
picture(sl, ASSETS / "story_scorecard.png", 0.6, 4.1, 12.1, 2.8)

sims = [("story_simulator", "First-time mobile browser, 41 s and 58% scroll: trigger fires, badge shown",
         "Control (left) blocks the page for everyone; treatment (right) shows the discovery badge only after the rule is met. The decision panel shows quadrant, uplift and margin under each option."),
        ("story_simulator_member", "Gold member on the app: member banner after search",
         "A personalised banner replaces the blocking modal; booking probability rises with the segment-specific framing."),
        ("story_simulator_abandoner", "Cart abandoner at checkout with exit intent: urgency overlay",
         "The overlay appears only because exit intent and an active checkout selection coincide; uplift vs the blanket modal is about +5 pp."),
        ("story_simulator_surething", "Sure Thing: platinum member with high intent: suppress",
         "Baseline booking probability is already high, so the discount would mostly burn margin; the API recommends suppressing the popup.")]
for i, (img, ttl, cap) in enumerate(sims, 1):
    img_slide(f"Popup simulator: preset {i} of 4", ttl, ASSETS / img.replace("story_", "story_simpanel_"), cap, h=4.3) if False else img_slide(f"Popup simulator: preset {i} of 4", ttl, ASSETS / (img.replace("story_", "story_simpanel_") + ".png"), cap, h=4.3)

import joblib  # noqa: E402
import api.main as API  # noqa: E402
from api.schemas import ABANDONER_EX, BROWSER_EX, GOLD_EX, SessionContext  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

API.STATE["cfg"] = load_config()
API.STATE["uplift"] = joblib.load(API.MODEL_PATH)
API.STATE["results"] = {}
decs = [(n, API.trigger_decision(SessionContext(**ex))) for n, ex in
        [("First-time browser, mobile web (41 s, 58% scroll)", BROWSER_EX), ("Gold member, app, after search", GOLD_EX), ("Cart abandoner, desktop, exit intent", ABANDONER_EX)]]
sl = content_slide("API story", "POST /trigger-decision: the same decisions, served live in milliseconds")
rows = [["Field"] + [n for n, _ in decs]]
for lab, fn in [("Popup type", lambda d: d.popup_type.replace("_", " ")), ("Trigger fired", lambda d: "yes" if d.trigger_fired else "no"), ("Decision", lambda d: "SHOW" if d.show_popup else "SUPPRESS"),
                ("P(book) blanket / segmented", lambda d: f"{d.p_book_blanket:.2%} / {d.p_book_segmented:.2%}"), ("Uplift", lambda d: f"{d.uplift_pp:+.2f} pp"), ("Quadrant", lambda d: d.quadrant.replace("_", " ")),
                ("Margin: segmented / blanket / none", lambda d: f"${d.margin_if_segmented_usd:.1f} / ${d.margin_if_blanket_usd:.1f} / ${d.margin_if_suppressed_usd:.1f}"),
                ("Latency", lambda d: f"{d.latency_ms:.1f} ms"), ("Copy", lambda d: d.copy_text), ("Reason", lambda d: d.rationale)]:
    rows.append([lab] + [fn(d) for _, d in decs])
table(sl, rows, 0.6, 1.5, 12.1, [2.4, 3.2, 3.2, 3.3], row_h=0.46, size=10.5, bold_first_col=True, align=[L_, L_, L_, L_])

sl = content_slide("API story", "Swagger UI and a raw request / response")
picture(sl, ASSETS.parent.parent / "outputs" / "screenshots" / "api_swagger_docs.png", 0.6, 1.45, 5.6, 5.0)
picture(sl, ASSETS / "story_api_trigger_abandoner.png", 6.4, 1.45, 6.3, 4.0)
callout(sl, "Interactive docs at /docs; every endpoint ships with realistic hotel-session examples (first-time browser, Gold member, cart abandoner).", 6.4, 5.65, 6.3, 0.9, size=12)

ar = API.analyze(API.AnalyzeRequest(**{"control": {"sessions": 55000, "bookings": 880, "modals_shown": 52800, "dismissed_immediately": 41395, "immediate_bounces": 18810},
                                       "treatment": {"sessions": 55000, "bookings": 2756, "modals_shown": 29975, "dismissed_immediately": 7224, "immediate_bounces": 8140}}))
sl = content_slide("API story", "POST /analyze-experiment: a full readout from raw arm counts")
rows = [["Output", "Value"], ["SRM", f"p = {ar.srm_p_value:.3f}, alert = {ar.srm_alert}"], ["CVR control → treatment", f"{ar.cvr_control:.2%} → {ar.cvr_treatment:.2%} ({ar.multiplier:.2f}x, {ar.rel_lift_pct:+.1f}%)"],
        ["z-test / Fisher p", f"{pval(ar.z_p_value)} / {pval(ar.fisher_p_value)}"], ["Fieller 95% CI", f"[{ar.fieller_ci_pct[0]:+.1f}%, {ar.fieller_ci_pct[1]:+.1f}%]"],
        ["Naive 95% CI", f"[{ar.naive_ci_pct[0]:+.1f}%, {ar.naive_ci_pct[1]:+.1f}%]"], ["P(treatment better) / expected loss", f"{ar.p_treatment_better:.4f} / {ar.expected_loss_ship:.1e}"],
        ["Dismissal C → T", f"{ar.dismissal_rate['control']:.1%} → {ar.dismissal_rate['treatment']:.1%}"], ["Bounce C → T", f"{ar.bounce_rate['control']:.1%} → {ar.bounce_rate['treatment']:.1%}"],
        ["Guardrails OK / decision", f"{ar.guardrails_ok} / {ar.decision}"]]
table(sl, rows, 0.6, 1.5, 8.2, [2.8, 5.4], row_h=0.5, size=12, bold_first_col=True, align=[L_, L_])
text(sl, "Input: only per-arm counts (sessions, bookings, shown, dismissed, bounces). The same Fieller and Bayesian logic as the offline analysis, usable from any experimentation tool.", 9.1, 1.6, 3.7, 3.0, 13)

sl = content_slide("Dashboard tour", "Other tabs: funnel, frequentist, Bayesian, causal")
for i, nm_ in enumerate(["funnel", "frequentist", "bayesian", "causal"]):
    picture(sl, ASSETS / f"story_tour_{nm_}.png", 0.6 + (i % 2) * 6.1, 1.45 + (i // 2) * 2.7, 5.9, 2.55)
text(sl, "Each tab pairs a plot with the stage's table; the layout is built for screen-sharing.", 0.6, 6.85, 12.1, 0.2, 10, False, MUTED)

# ================================================================= Section 6: decision
divider("6  Decision and next steps", "Recommendation, limits of the evidence, and what to do next")

sl = content_slide("Decision", "Ship audience-segmented popups to all traffic")
bullets(sl, [("Why:", f"booking CVR {C['booking_cvr']:.2%} → {T['booking_cvr']:.2%} ({A['multiplier']:.2f}x), significant by every test, and consistent across all audience x device slices."),
             ("No cost to experience:", f"dismissal {pp(L['dismissed_given_shown']['abs'], 0)}, bounce {pp(L['immediate_bounce_rate']['abs'], 0)}; fewer interruptions overall."),
             ("Profitable:", f"net margin per visitor {L['net_margin_per_visitor']['rel']:+.0%}; discount wasted on organic bookers roughly halves."),
             ("Safe to monitor:", "mSPRT keeps error control under daily peeking; the effect is detectable on day 1."),
             ("Roll-out:", "serve /trigger-decision with the persona classifier; keep trigger rules as the baseline, use uplift scores to refine Sure Things and Do-Not-Disturbs.")], 0.6, 1.5, 12.1, 4.8, 15)

sl = content_slide("Limits of the evidence", "What the simulation can and cannot tell us")
bullets(sl, [("Calibrated, not observed:", "the headline lift reproduces by construction; the value is in the method behavior, interval coverage and model recovery."),
             ("Quadrants are relative to the blanket control:", "Sure Things etc. are defined against the blanket-modal baseline, not against showing no popup."),
             ("Do-Not-Disturb is hard to find:", f"model recall {Q['dnd_recall']:.0%}; model-targeted suppression does not beat the shipped rules in this simulation."),
             ("Bandit simulator:", "'no popup' is competitive with the shipped rules because non-shown treatment visitors are modelled as escaping the blanket modal's friction."),
             ("Timing heuristic:", "the readiness curve behind recommended trigger delays is a modelling assumption."),
             ("Hierarchical model:", "hand-written torch SVI on aggregated cell counts, not Pyro.")], 0.6, 1.5, 12.1, 5.2, 14.5)

sl = content_slide("Next steps", "From simulation to production")
flow_row(sl, [("1 Validate", "Replace the generator with real Optimizely exposure and booking logs; re-check SRM, CUPAC covariates."),
              ("2 Add a no-popup arm", "Measure Sure Things and Do-Not-Disturbs directly against a true no-popup holdout."),
              ("3 Online bandit", "Run LinUCB / Thompson over trigger timing and framing with a safety floor."),
              ("4 Timing", "Estimate the readiness curve from data; test the recommended delays."),
              ("5 Monitoring", "Track dismissal, bounce and margin guardrails with mSPRT dashboards.")],
         0.6, 1.8, 12.1, 3.0, gap=0.26, size=12.5)
callout(sl, "Largest expected upside: model-driven suppression for Sure Things plus timing optimisation, on top of the shipped trigger rules.", 0.6, 5.3, 12.1, 0.9, size=14)

# ================================================================= Appendix
divider("Appendix", "Reference material: structure, data, methods, detailed tables, reproduction", "APPENDIX")

sl = content_slide("Appendix: repository structure", "Where each piece of the flow lives")
rows = [["Path", "Content"], ["config/experiment_config.yaml", "offer, segment mix, device mix, trigger rules, targets, economics, guardrails, GPU flags"],
        ["data/synthetic_generator.py", "CUDA generator with potential outcomes and calibration report"],
        ["src/utils", "gpu_backend (CUDA detection, XGB/CatBoost/LightGBM params), metrics (SRM, guardrails, margin)"],
        ["src/frequentist", "hypothesis_tests, variance_reduction, sequential_testing, multiple_testing"],
        ["src/bayesian", "beta_binomial, hierarchical_audience"], ["src/segmentation, src/survival", "persona classifier + KMeans; discrete-time hazard"],
        ["src/bandits", "contextual_bandits (TS, LinUCB, eps-greedy, neural)"], ["src/causal_ml", "meta_learners, dml_and_forests, deep_uplift, persuasion_quadrants"],
        ["src/evaluation, src/flow.py", "benchmark_runner, visualizer, worked flows"], ["api, app", "FastAPI service; Streamlit dashboard"],
        ["scripts, tests, presentation", "Playwright, README injector; pytest; this deck"]]
table(sl, rows, 0.6, 1.5, 12.1, [3.0, 9.1], row_h=0.44, size=11.5, bold_first_col=True, align=[L_, L_])

sl = content_slide("Appendix: data dictionary", "Session-level columns")
rows = [["Column", "Meaning"], ["audience_segment / device_type / loyalty_tier / funnel_stage", "who the visitor is and where they are"],
        ["time_on_site_sec, pages_viewed, scroll_depth_pct", "behavioral telemetry (1-600 s, 1-15, 0-100%)"],
        ["exit_intent_detected, member_login_or_search, cart_value_usd", "trigger signals; cart $220-$1,800 for abandoners"],
        ["historical_cvr, past_90d_sessions", "pre-experiment covariates for CUPED / CUPAC"], ["variant", "0 = blanket modal, 1 = segmented popups"],
        ["modal_shown, modal_dismissed_immediately, immediate_bounce", "funnel and guardrail outcomes"], ["booked, redeemed", "primary KPI; offer redeemed"],
        ["list_revenue_usd, revenue_usd, net_margin_usd", "economics after discount and breakfast"],
        ["p0, p1, true_cate, y0, y1, quadrant_true, z_intent", "ground truth for scoring only (never features)"]]
table(sl, rows, 0.6, 1.5, 12.1, [5.4, 6.7], row_h=0.5, size=11.5, bold_first_col=True, align=[L_, L_])

sl = content_slide("Appendix: economics and configuration", "Constants used to compute margin")
rows = [["Parameter", "Value"], ["Offer", "15% off + complimentary breakfast, 2+ nights"], ["Breakfast cost", "$14 per redeemed booking"], ["Average daily rate", "$320 (lognormal spread)"],
        ["Mean nights", "2.6"], ["Margin rate", "38% of room revenue"], ["Redemption", "92% of bookers who were shown a popup"], ["Seed / sessions / days", "42 / 110,000 / 14"],
        ["Quadrant thresholds", "uplift 1 pp; Sure Thing p0 >= 3% and organic share >= 40%"], ["GPU", "XGBoost device=cuda, CatBoost GPU, torch CUDA"]]
table(sl, rows, 0.6, 1.5, 8.0, [3.0, 5.0], row_h=0.5, size=12, bold_first_col=True, align=[L_, L_])

sl = content_slide("Appendix: API", "Endpoints and schemas")
rows = [["Endpoint", "Request", "Response"], ["GET /health", "-", "CUDA / library status, models loaded"],
        ["POST /trigger-decision", "SessionContext (segment, device, tier, stage, telemetry)", "show_popup, popup_type, copy, trigger rule, P(book) x2, uplift, quadrant, margins, rationale"],
        ["POST /predict-uplift", "records: [SessionContext]", "uplift_pp, probabilities, quadrant, suppress flag, mean uplift"],
        ["POST /analyze-experiment", "control / treatment arm counts, alpha", "SRM, CVRs, Fieller and naive CIs, P(T>C), expected loss, guardrails, decision"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.4, 4.0, 5.7], row_h=0.8, size=11.5, bold_first_col=True, align=[L_] * 3)

sl = content_slide("Appendix: test suite", "20 automated checks")
bullets(sl, ["Size and audience mix; SRM passes and detects a real mismatch.", "Pooled and per-segment CVR within tolerance; lift within 2 pp of +213.1%.",
             "Dismissal, bounce and shown rates within 0.5 pp; trigger rules respected by every shown popup; bookers never bounce.",
             "Fieller CI asymmetric, contains the true lift; z / Fisher / bootstrap agree.", "CUPAC CI < CUPED CI < naive; adjusted estimate unbiased.",
             "mSPRT and OBF A/A error control; sequential detects the effect.", "True quadrants all present; Do-Not-Disturb has negative effect; serving uplift model recovers the true CATE.",
             "API contract: decisions, 422 on invalid input, SRM detection; end-to-end flow modules."], 0.6, 1.5, 12.1, 5.2, 14)

sl = content_slide("Appendix: reproduction", "Commands")
rows = [["Goal", "Command"], ["Everything", "python run_all.py"], ["Data only", "python data/synthetic_generator.py"], ["Benchmark + plots", "python -m src.evaluation.benchmark_runner"],
        ["Tests", "pytest tests -q"], ["API", "uvicorn api.main:app --port 8000"], ["Dashboard", "streamlit run app/streamlit_app.py"],
        ["Screenshots + README", "python scripts/capture_screenshots.py ; python scripts/update_readme.py"], ["This deck", "python presentation/make_crops.py ; python presentation/build_presentation.py"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.6, 9.5], row_h=0.5, size=12, bold_first_col=True, align=[L_, L_])

sl = content_slide("Appendix: all multiple-testing results", "Segment, device and segment x device slices")
allr = mt.copy()
rows = [["Family", "Slice", "n", "CVR C", "CVR T", "Rel. lift", "p BH", "p Holm"]] + [
    [r.family, SN(r.level).replace(" | ", " / "), f"{r.n:,}", f"{r.cvr_control:.2%}", f"{r.cvr_treatment:.2%}", f"{r.rel_lift:+.0%}", f"{pval(r.p_bh)}", f"{pval(r.p_holm)}"] for r in allr.itertuples()]
table(sl, rows, 0.6, 1.3, 12.1, [1.5, 3.4, 0.9, 1.0, 1.0, 1.0, 0.9, 0.9], row_h=0.3, size=9.5, bold_first_col=True, align=[L_, L_] + [CTR] * 6)

sl = content_slide("Appendix: hierarchical cells", "Twelve largest of the 30 tier x device x stage cells")
big = pd.DataFrame(HB["cells"]).sort_values("n", ascending=False).head(12)
rows = [["Tier / device / stage", "n", "x0 / n0", "x1 / n1", "Raw lift", "Shrunk lift [95%]", "Shrink"]] + [
    [f"{r.tier} / {SN(r.device)} / {SN(r.stage)}", f"{r.n:,}", f"{r.x0}/{r.n0}", f"{r.x1}/{r.n1}", f"{r.raw_rel_lift:+.0%}", f"{r.shrunk_rel_lift:+.0%} [{r.shrunk_ci_low:+.0%}, {r.shrunk_ci_high:+.0%}]", f"{r.shrinkage_factor:.2f}"] for r in big.itertuples()]
table(sl, rows, 0.6, 1.35, 12.1, [3.2, 0.9, 1.2, 1.2, 1.0, 2.6, 0.8], row_h=0.35, size=10, bold_first_col=True, align=[L_] + [CTR] * 6)
text(sl, "Shrink = share of the raw distance to the pooled lift removed. It can be negative where the cell's own baseline effect moves its relative lift away from the pooled value, so read it with the credible interval.", 0.6, 6.2, 12.1, 0.5, 11, False, MUTED, italic=True)

sl = content_slide("Appendix: quadrant confusion matrix", "Predicted vs true persuasion quadrant")
cm_ = Q["confusion"]["matrix"]
rows = [["True \\ Pred"] + [SN(k) for k in D.QUADRANTS]] + [[SN(a)] + [f"{cm_[a][b]:,}" for b in D.QUADRANTS] for a in D.QUADRANTS]
table(sl, rows, 0.6, 1.6, 8.5, [1.8] + [1.5] * 4, row_h=0.6, size=12, bold_first_col=True, align=[L_] + [CTR] * 4)
rows = [["Quadrant", "True share", "Predicted share"]] + [[SN(k), f"{Q['true_share'][k]:.1%}", f"{Q['predicted_share'][k]:.1%}"] for k in D.QUADRANTS]
table(sl, rows, 9.4, 1.6, 3.4, [1.5, 0.9, 1.0], row_h=0.55, size=11, bold_first_col=True, align=[L_, CTR, CTR])
text(sl, "The model over-predicts Persuadable (it is the majority class) and under-predicts Do-Not-Disturb.", 0.6, 4.7, 12.1, 0.6, 13, True, NAVY)

sl = content_slide("Appendix: audience x device", "Booking CVR by slice")
sd = pd.DataFrame(S["segment_device"])
rows = [["Audience", "Device", "n control", "n treatment", "CVR C", "CVR T", "Rel. lift", "Margin C → T"]] + [
    [SN(r.audience_segment), SN(r.device_type), f"{r.n_control:,}", f"{r.n_treatment:,}", f"{r.cvr_control:.2%}", f"{r.cvr_treatment:.2%}", f"{r.rel_lift:+.0%}", f"${r.margin_control:.2f} → ${r.margin_treatment:.2f}"] for r in sd.itertuples()]
table(sl, rows, 0.6, 1.4, 12.1, [2.0, 1.4, 1.1, 1.2, 1.0, 1.0, 1.0, 2.2], row_h=0.48, size=11, bold_first_col=True, align=[L_, L_] + [CTR] * 6)

# ================================================================= Glossary
divider("Glossary and abbreviations", "Domain, statistical and ML terms used in this deck, with plain-language definitions", "REFERENCE")


def glossary(kicker, title, items, per=10):
    for k in range(0, len(items), per):
        part = items[k:k + per]
        sl_ = content_slide(kicker, title + (f" ({k // per + 1} of {-(-len(items) // per)})" if len(items) > per else ""))
        rows_ = [["Term", "Abbrev.", "Meaning", "Plain-language definition"]] + [list(r) for r in part]
        table(sl_, rows_, 0.6, 1.45, 12.1, [2.2, 0.9, 3.0, 6.0], row_h=0.5, size=10.5, bold_first_col=True,
              align=[L_, CTR, L_, L_], header_h=0.32)


glossary("Glossary: domain terms", "Hospitality and experiment terms", DOMAIN, 9)
glossary("Glossary: statistics", "Statistical terms", STATS_TERMS, 9)
glossary("Glossary: ML and engineering", "Modelling and engineering terms", ML_TERMS, 8)

sl = content_slide("Abbreviations", "Abbreviations used in this deck")
per = -(-len(ABBREVIATIONS) // 3)
for j in range(3):
    part = ABBREVIATIONS[j * per:(j + 1) * per]
    table(sl, [["Abbrev.", "Stands for"]] + [list(r) for r in part], 0.6 + j * 4.1, 1.45, 3.9, [1.0, 2.9], row_h=0.42, size=10.5,
          bold_first_col=True, align=[L_, L_], header_h=0.32)

# ================================================================= fill TOC
secs = list(SECTIONS.items())
half = -(-len(secs) // 2)
for j, part in enumerate([secs[:half], secs[half:]]):
    for i, (name, pg) in enumerate(part):
        y = 1.65 + i * 0.62
        x = 0.8 + j * 6.2
        rect(toc_slide, x, y, 5.7, 0.5, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        text(toc_slide, name, x + 0.2, y, 4.6, 0.5, 15, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
        text(toc_slide, str(pg), x + 4.8, y, 0.7, 0.5, 15, True, TEAL, PP_ALIGN.RIGHT, MSO_ANCHOR.MIDDLE)
text(toc_slide, "Page numbers refer to each section's divider slide. Glossary and abbreviations close the deck.", 0.8, 6.55, 11.5, 0.4, 12, False, MUTED)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
