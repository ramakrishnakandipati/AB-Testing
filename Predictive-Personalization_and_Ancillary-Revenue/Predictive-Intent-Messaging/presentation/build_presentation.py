"""Build the end-to-end deck (python-pptx, native charts and tables).

    python presentation/make_crops.py          # crop dashboard screenshots into story panels
    python presentation/build_presentation.py
Reads  outputs/results_summary.json, data/sessions.parquet, outputs/plots/*, presentation/assets/story_*.png
Writes presentation/THN_Predictive_Intent_Messaging_End_to_End.pptx
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from deck_lib import *  # noqa: E402,F403
from deck_lib import prs, SECTIONS  # noqa: E402
from glossary_data import ABBREVIATIONS, DOMAIN, ML_TERMS, STATS_TERMS  # noqa: E402
from src import domain as D  # noqa: E402
from src import flow  # noqa: E402

OUT = HERE / "THN_Predictive_Intent_Messaging_End_to_End.pptx"
PLOTS, ASSETS = ROOT / "outputs" / "plots", HERE / "assets"

S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
DF = pd.read_parquet(ROOT / "data" / "sessions.parquet")
TR = [flow.trace_scenario(n, c, DF, S) for n, c in flow.SCENARIOS.items()]
BR = D.BRANDS
BL = D.BRAND_LABEL
AB, SE = BR
F, VR, SEQ, MT = S["frequentist_tests"]["brands"], S["variance_reduction"], S["sequential"], S["multiple_testing"]
BAY, HB, BD, P, POL = S["bayesian"]["brands"], S["bayesian_hierarchical"], S["bandits"], S["propensity"], S["adr_policy"]
TM, CFG = S["timings_s"], S["config"]
L_, CTR = PP_ALIGN.LEFT, PP_ALIGN.CENTER
MODELS = [("xgboost_gpu", "XGBoost (GPU, hist/cuda)"), ("catboost_gpu", "CatBoost (GPU)"), ("lightgbm", "LightGBM"),
          ("deep_tabular_mlp", "Deep tabular residual MLP (CUDA)")]
TAU = P["threshold"]["tau_star"]
ALL_SEC = ["Executive summary & business context", "High-level end-to-end documentation", "Data & simulation design",
           "Overall experiment metrics", "Flow-level metrics: the stage scoreboard", "Stage-level metrics & models",
           "Model comparison across the flow", "Scenario story: the Streamlit walk-through", "Decision, risks & next steps",
           "Appendix", "Glossary & abbreviations"]

# CATE model table: (label, family, corr, pehe, top-decile uplift, mean tau)
CATE = []
for k, lab in [("s_xgboost", "S-Learner (XGBoost GPU)"), ("t_xgboost", "T-Learner (XGBoost GPU)"), ("t_catboost", "T-Learner (CatBoost GPU)"),
               ("t_lightgbm", "T-Learner (LightGBM)"), ("x_xgboost", "X-Learner (XGBoost GPU)"), ("r_xgboost", "R-Learner (XGBoost GPU)")]:
    m = S["meta_learners"][k]
    CATE.append((lab, "Meta-learner", m["corr_true_cate"], m["pehe"], m["top_decile_uplift"], m["mean_tau_hat"]))
for k, lab in [("linear_dml", "LinearDML (EconML)"), ("causal_forest", "CausalForestDML (EconML)")]:
    m = S["dml_forests"]["metrics"][k]
    CATE.append((lab, "DML", m["corr_true_cate"], m["pehe"], m["top_decile"]["uplift_abs"], m["mean_pred_ate"]))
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


def table_slide(kicker, title, rows, col_w, size=11, row_h=None, caption=None, align=None, highlight=None, y=1.5):
    sl = content_slide(kicker, title)
    avail = 5.2 if not caption else 4.45
    rh = row_h or min(0.42, avail / len(rows))
    table(sl, rows, 0.6, y, 12.1, col_w, row_h=rh, size=size, align=align, highlight=highlight, bold_first_col=True)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    return sl


def bullet_slide(kicker, title, items, size=16, notes_txt=None, callout_txt=None):
    sl = content_slide(kicker, title)
    bullets(sl, items, 0.7, 1.55, 11.9, 4.6 if callout_txt else 5.3, size=size)
    if callout_txt:
        callout(sl, callout_txt, 0.6, 6.15, 12.1, 0.75, size=13)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


GTITLE = {"domain": "Domain and hotel terms", "machine-learning": "Machine-learning terms", "statistics": "Statistics terms"}


def glossary_slides(kicker, rows, per=9):
    for i in range(0, len(rows), per):
        chunk = rows[i:i + per]
        n = (len(rows) + per - 1) // per
        sl = content_slide(kicker, f"{GTITLE[kicker.split(': ')[-1].split()[0]]} ({i // per + 1}/{n})")
        table(sl, [["Term", "Abbr.", "Meaning", "Plain-language definition"]] + [list(r) for r in chunk], 0.6, 1.45, 12.1,
              [2.3, 0.8, 2.9, 6.1], row_h=0.55, size=10, align=[L_, CTR, L_, L_], bold_first_col=True)


# =============================================================================================== title
sl = prs.slides.add_slide(BLANK)
rect(sl, 0, 0, 13.333, 7.5, NAVY)
rect(sl, 0.9, 2.3, 0.12, 2.3, AMBER)
text(sl, "THN PREDICTIVE INTENT MESSAGING", 1.25, 2.0, 11, 0.4, 14, True, AMBER)
text(sl, "Preserving ADR while recapturing direct bookings", 1.25, 2.4, 11.5, 1.2, 38, True, WHITE)
text(sl, "End-to-end flow, models, metrics and scenarios for Abigail's Hotel and SENTIDO Resorts", 1.25, 3.85, 11, 0.9, 19, False, PALE)
text(sl, ["120,000 simulated sessions  ·  GPU-accelerated propensity, causal-uplift and bandit stack", "Simulated data: all figures are calibrated to stated targets"],
     1.25, 5.3, 11, 0.8, 14, False, PALE)

# =============================================================================================== exec summary
ab, se = S["brands"][AB], S["brands"][SE]
sl = content_slide("Executive summary", "Same room rate, far more direct bookings")
stat(sl, 0.6, 1.5, 2.9, 1.5, f"{ab['lift']['booking_cvr']['rel']:+.1%}", "Abigail's direct bookings", TEAL,
     f"{ab['control']['booking_cvr']:.2%} to {ab['treatment']['booking_cvr']:.2%}")
stat(sl, 3.65, 1.5, 2.9, 1.5, f"{se['lift']['booking_cvr']['rel']:+.1%}", "SENTIDO direct bookings", TEAL,
     f"{se['control']['booking_cvr']:.2%} to {se['treatment']['booking_cvr']:.2%}")
stat(sl, 6.7, 1.5, 2.9, 1.5, f"{ab['lift']['adr_usd']['abs']:+.2f} / {se['lift']['adr_usd']['abs']:+.2f}", "ADR change ($)", GREEN,
     "non-inferior to -$2.00, both brands")
stat(sl, 9.75, 1.5, 2.95, 1.5, f"${sum(v['commission_saved_total_usd'] for v in S['incremental_value'].values()) / 1000:.0f}k", "OTA commission saved", AMBER,
     "recaptured bookings, 21 days")
bullets(sl, [("Mechanism:", "score every session for bounce risk in real time; show a price-match, perk or free-cancellation message only to visitors likely to leave and whose behaviour a message can change."),
             ("Protects ADR:", "no message cuts the room rate, organic bookers are suppressed, and ADR passes a TOST non-inferiority test in both brands."),
             ("Models:", f"4 propensity models (best AUC {P['models'][P['best_by_auc']]['raw']['roc_auc']:.3f}), 10 CATE learners (best {BEST[0]}, corr {BEST[2]:.2f}), 4 bandits, Bayesian and hierarchical posteriors."),
             ("Serving:", f"calibrated XGBoost + causal uplift scores a session in about 1-2 ms (limit 12 ms); tau* = {TAU:.2f}.")],
        0.7, 3.3, 11.9, 3.4, size=15)
notes(sl, "All data is simulated and calibrated to the stated targets; results show the pipeline recovers planted effects.")

# =============================================================================================== TOC
sl = content_slide("Table of contents", "What this deck covers")
toc_rows = [["#", "Section", "Slide"]] + [[str(i + 1), n, ""] for i, n in enumerate(ALL_SEC)]
toc = table(sl, toc_rows, 0.6, 1.5, 8.2, [0.5, 6.5, 1.0], row_h=0.42, size=14, align=[CTR, L_, CTR])
bullets(sl, [("Flow-level", "metrics: stage scoreboard (section 5) and the two end-to-end flows."), ("Stage-level", "metrics and every model (section 6)."),
             ("Model comparison", "across all stages (section 7)."), ("Story", "told with Streamlit screenshots (section 8)."),
             ("Glossary", "with abbreviations and domain terms (last section).")], 9.1, 1.5, 3.7, 4.0, size=13)

# =============================================================================================== 1 business
divider(ALL_SEC[0], "The problem, the hypothesis and the intervention")
bullet_slide("Business context", "Why direct booking, and why blanket discounts fail", [
    ("The leak:", f"about {ab['control']['bounce_rate']:.0%} of Abigail's and {se['control']['bounce_rate']:.0%} of SENTIDO sessions end without a booking, and many of those guests book the same room on an OTA."),
    ("The cost:", "OTA commission is 15-18% of room revenue; a recaptured direct booking keeps it."),
    ("The usual fix:", "a site-wide promo code or rate cut. It wins bookings but erodes ADR and rewards visitors who would have booked anyway."),
    ("The opportunity:", "a predictive layer that spends incentives only where they change the outcome, and never with a room-rate discount.")],
    callout_txt="Goal: more direct bookings, higher direct share, less OTA commission, and ADR that does not fall.")
bullet_slide("Hypothesis", "Score the bounce, then message only the persuadable", [
    ("1.", "Predict P(bounce | live telemetry) for every session and calibrate it."),
    ("2.", f"Gate by an ADR-safe threshold tau* ({TAU:.2f}) so organic high-intent visitors are never messaged."),
    ("3.", "Among high-risk visitors, show a message only if causal uplift is positive (Persuadable)."),
    ("4.", "Route the message by behaviour: price-comparison, hesitation, or date-shopping."),
    ("5.", "Verify with an A/B test: lift in direct bookings, ADR non-inferior within -$2.00, net revenue up.")])
rows = [["Visitor signal", "Message (no room-rate cut)", "Cost"], ["Rate hovers, upward scroll, metasearch referrer", "OTA rate comparison + Best Price Match Guarantee", "$0"],
        ["Idle hesitation on room selection", "Complimentary direct perk (breakfast + early check-in / airport transfer + kids eat free)", f"${CFG['brand_profile'][AB]['perk_cost_usd']:.0f} / ${CFG['brand_profile'][SE]['perk_cost_usd']:.0f} if redeemed"],
        ["Many date-picker changes", "Flexible free-cancellation assurance", f"${CFG['brand_profile'][AB]['flex_cost_usd']:.0f} / ${CFG['brand_profile'][SE]['flex_cost_usd']:.0f}"],
        ["Low bounce risk or low uplift", "Suppressed (holdout)", "$0"]]
table_slide("Intervention", "Four actions, none of them a rate discount", rows, [3.2, 6.2, 2.4], size=13, row_h=0.62,
            caption="Perk cost is covered only if it stays below the OTA commission saved; that constraint sets tau*.")
rows = [["", "Abigail's Hotel", "SENTIDO Hotels & Resorts"], ["Positioning", "Boutique urban luxury", "International leisure resort group"],
        ["Sessions in test", "50,000", "70,000"], ["Base ADR", "$245", "$210"], ["Average stay", f"{CFG['brand_profile'][AB]['nights_mean']} nights", f"{CFG['brand_profile'][SE]['nights_mean']} nights"],
        ["Control direct CVR", "1.85%", "1.40%"], ["Treatment CVR target", "3.29% (+77.8%)", "3.40% (+142.9%)"],
        ["ADR target (C to T)", "$245.10 to $246.40", "$210.20 to $211.80"], ["Perk offered", "Breakfast + early check-in", "Airport transfer + kids eat free"]]
table_slide("The two brands", "Two properties, two calibrated experiments", rows, [2.4, 4.7, 5.0], size=13, row_h=0.5)

# =============================================================================================== 2 documentation
divider(ALL_SEC[1], "Architecture, pipeline stages, leakage rules and the GPU stack")
sl = content_slide("Architecture", "End-to-end flow at a glance")
flow_row(sl, [("Generate", "120k sessions on CUDA; potential outcomes under both arms"), ("Stage 1\nPropensity", "4 GPU models; Platt + isotonic; tau*"),
              ("Stage 2\nFrequentist", "SRM, z, Fieller, ADR TOST, CUPED/CUPAC, mSPRT, BH/Holm"), ("Stage 3\nBayesian", "Beta-Binomial, ADR posterior, hierarchical GPU SVI")],
         0.6, 1.6, 12.1, 2.1, size=11)
flow_row(sl, [("Stage 4\nBandits", "Thompson, LinUCB, neural over 4 actions"), ("Stage 5\nCausal ML", "S/T/X/R, DML, forest, TARNet, DragonNet, 2D policy"),
              ("Evaluate", "results_summary.json, 14 plots, 21 tests"), ("Serve", "FastAPI (4 endpoints) + Streamlit (6 tabs), under 12 ms")],
         0.6, 4.2, 12.1, 2.1, size=11)
notes(sl, "Every stage logs GPU status; serving runs on CPU.")
rows = [["Stage", "Module", "Question answered", "Key output"],
        ["Data", "data/synthetic_generator.py", "What would these two brands look like?", "120k sessions, true effects"],
        ["1", "src/propensity/", "Who is about to bounce?", "p_bounce, tau*"],
        ["2", "src/frequentist/", "Is the lift real and ADR safe?", "p-values, Fieller CI, TOST"],
        ["3", "src/bayesian/", "How sure are we, and where does it vary?", "P(T>C), P(ADR ok), shrunk cells"],
        ["4", "src/bandits/", "Which message for which visitor, online?", "Regret, policy value"],
        ["5", "src/causal_ml/", "Who does a message actually change?", "CATE, Qini, joint policy"],
        ["Serve", "api/, app/", "Decide in real time", "/score-intent in about 1-2 ms"]]
table_slide("Pipeline", "Seven building blocks, one question each", rows, [0.9, 3.2, 4.3, 3.7], size=12, row_h=0.55)
bullet_slide("Decision logic", "How one live visitor is decided", [
    ("1. Score:", "calibrated p_bounce from the XGBoost + isotonic serving model."),
    ("2. Gate:", f"p_bounce below tau* ({TAU:.2f}) means likely to book organically: suppress (protect ADR and perk margin)."),
    ("3. Uplift:", "T-learner uplift at or below the threshold means Lost Cause or Do-Not-Disturb: suppress."),
    ("4. Route:", "otherwise the strongest signal picks price-match, direct perk or free cancellation."),
    ("5. Report:", "expected ADR erosion is always $0; expected net revenue gain is returned with the decision.")])
bullet_slide("Leakage and rigor", "Rules that keep the numbers honest", [
    ("Control-only training:", "the bounce model never sees a treated session, so messages cannot contaminate the label."),
    ("Cross-fitting:", "every later stage uses out-of-fold p_bounce and CATE predictions."),
    ("Truth for grading only:", "potential outcomes (p0, p1, true CATE) are used to evaluate models, never as features."),
    ("Selection vs reporting:", "tau* is chosen on even session ids and reported on odd ones."),
    ("ITT readout:", "headline lifts count every visitor in each arm, whether or not a message was shown.")])
rows = [["Component", "GPU path"], ["Data generation, Monte Carlo posteriors, bootstrap", "torch on CUDA (CuPy / cuML probed, NumPy fallback)"],
        ["XGBoost", 'tree_method="hist", device="cuda"'], ["CatBoost", 'task_type="GPU"'], ["LightGBM", "CPU build by default"],
        ["Deep MLP, TARNet, DragonNet, hierarchical SVI, neural bandit", "PyTorch CUDA"], ["LinUCB / Thompson sampling", "batched torch.linalg on CUDA"],
        ["Hardware used", f"{S['acceleration'].get('gpu_name', 'CPU')} ({S['acceleration'].get('gpu_mem_gb', '-')} GB), torch {S['acceleration'].get('torch')}"]]
table_slide("GPU stack", "Where the GPU is used", rows, [5.2, 6.9], size=13, row_h=0.55,
            caption="FORCE_CPU=1 runs the whole stack on CPU; every module logs its acceleration status at start.")

# =============================================================================================== 3 data
divider(ALL_SEC[2], "How the simulated visitors, messages and outcomes are generated")
bullet_slide("Generator", "One coupled draw per funnel stage gives known true effects", [
    ("Population:", "50k Abigail's + 70k SENTIDO sessions; 5 referrer channels, 3 loyalty states, 3 devices."),
    ("Latent traits:", "booking intent, price-comparison tendency, hesitation, date flexibility drive the five telemetry signals."),
    ("Assignment:", "stratified 50/50 within brand x channel (SRM stays clean)."),
    ("Deployed gate:", "a noisy trigger score picks who sees a message in treatment; the message type follows the dominant signal."),
    ("Calibration:", "intercepts and one effect scale per brand are solved by bisection so realised arm means hit the targets; ADR upsell is solved in closed form.")],
    notes_txt="Each session stores outcomes under both arms so CATE models can be graded against truth.")
rows = [["Metric", "Target C / T", "Realised C / T", "Realised lift"]]
for b in BR:
    a = S["brands"][b]
    t = CFG["targets"][b]
    rows.append([f"{BL[b]} CVR", f"{t['cvr'][0]:.2%} / {t['cvr'][1]:.2%}", f"{a['control']['booking_cvr']:.3%} / {a['treatment']['booking_cvr']:.3%}", f"{a['lift']['booking_cvr']['rel']:+.1%}"])
    rows.append([f"{BL[b]} ADR", f"${t['adr'][0]:.2f} / ${t['adr'][1]:.2f}", f"${a['control']['adr_usd']:.2f} / ${a['treatment']['adr_usd']:.2f}", f"{a['lift']['adr_usd']['rel']:+.2%}"])
table_slide("Calibration", "The generator hits every target", rows, [3.0, 3.2, 3.6, 2.2], size=13, row_h=0.55,
            caption="Targets are arm-level (intention-to-treat); subgroup lifts among messaged visitors are larger.")
rows = [["Signal", "Range", "What it means", "Routed to"], ["rate_comparison_hover_count", "0-12", "Highlighting rates to paste into OTA tabs", "Price-Match"],
        ["scroll_velocity_up_spikes", "0-10", "Rapid scroll toward address bar", "Price-Match"], ["idle_hesitation_sec", "0-240", "Pause on room selection", "Direct Perk"],
        ["date_picker_changes", "0-12", "Testing many stay dates", "Flex-Cancel"], ["time_on_booking_engine_sec", "5-480", "Engagement depth", "Intent"],
        ["historical_direct_cvr, past_site_visits", "-", "Pre-experiment covariates", "CUPED / CUPAC"]]
table_slide("Features", "Real-time telemetry and pre-experiment covariates", rows, [3.6, 1.2, 4.6, 2.7], size=12, row_h=0.6)
rows = [["Channel", "Control CVR", "Treatment CVR", "Lift", "Messaged (T)"]]
for r in S["channels"]:
    rows.append([f"{BL[r['brand']]} / {r['referrer_channel'].replace('_', ' ')}", f"{r['cvr_control']:.2%}", f"{r['cvr_treatment']:.2%}", f"{r['rel_lift']:+.0%}", f"{r['shown_treatment']:.0%}"])
table_slide("Traffic mix", "Where the lift comes from: channel x brand", rows, [4.6, 1.8, 1.8, 1.8, 1.8], size=11, row_h=0.4,
            caption="Price-comparing channels gain most; organic direct and email gain little because the layer mostly holds them out.")

# =============================================================================================== 4 overall metrics
divider(ALL_SEC[3], "Whole-experiment KPIs per brand")
rows = [["Metric", "Control", "Treatment", "Change"]] + [[r["Metric"], r["Control"], r["Treatment"], r["Change"]] for r in flow.global_metrics(S)]
table_slide("Overall metrics", "Experiment scorecard", rows, [5.0, 2.2, 2.2, 2.7], size=11, row_h=0.37, highlight=[1, 8])
sl = content_slide("Overall metrics", "Direct-booking CVR and ADR by brand")
colbar(sl, [BL[b] for b in BR], [("Control", [100 * S["brands"][b]["control"]["booking_cvr"] for b in BR]),
                                 ("Treatment", [100 * S["brands"][b]["treatment"]["booking_cvr"] for b in BR])], 0.6, 1.5, 5.9, 4.6, [GREY, TEAL], fmt='0.00"%"')
colbar(sl, [BL[b] for b in BR], [("Control", [S["brands"][b]["control"]["adr_usd"] for b in BR]), ("Treatment", [S["brands"][b]["treatment"]["adr_usd"] for b in BR])],
       6.8, 1.5, 5.9, 4.6, [GREY, TEAL], fmt='"$"0.00')
callout(sl, "CVR rises +78% and +143% while ADR moves by +$1.30 and +$1.60.", 0.6, 6.2, 12.1, 0.65, size=13)
img_slide("Overall metrics", "ADR preservation: TOST non-inferiority", PLOTS / "02_adr_tost_noninferiority.png",
          f"Both 90% CIs sit entirely above the -$2.00 margin: Abigail's p={F[AB]['adr']['tost']['p_noninferiority']:.1e}, SENTIDO p={F[SE]['adr']['tost']['p_noninferiority']:.1e}.", h=4.5)
img_slide("Overall metrics", "OTA shift and commission recaptured", PLOTS / "14_ota_shift.png",
          f"Direct share rises {100 * ab['lift']['direct_share']['abs']:+.1f} pp / {100 * se['lift']['direct_share']['abs']:+.1f} pp; ${sum(v['commission_saved_total_usd'] for v in S['incremental_value'].values()) / 1000:.0f}k of commission avoided.", h=4.5)
sl = content_slide("Overall metrics", "Value per visitor")
rows = [["Per visitor", "Abigail's C to T", "SENTIDO C to T"],
        ["Net revenue", *[f"${S['brands'][b]['control']['net_revenue_per_visitor']:.2f} to ${S['brands'][b]['treatment']['net_revenue_per_visitor']:.2f}" for b in BR]],
        ["Net margin", *[f"${S['brands'][b]['control']['net_margin_per_visitor']:.2f} to ${S['brands'][b]['treatment']['net_margin_per_visitor']:.2f}" for b in BR]],
        ["OTA bookings", *[f"{S['brands'][b]['control']['ota_booking_rate']:.1%} to {S['brands'][b]['treatment']['ota_booking_rate']:.1%}" for b in BR]],
        ["Incremental net revenue", *[f"${S['incremental_value'][b]['incremental_net_revenue_per_visitor']:+.2f}" for b in BR]],
        ["Commission saved / treated visitor", *[f"${S['incremental_value'][b]['commission_saved_per_treated_visitor']:.2f}" for b in BR]]]
table(sl, rows, 0.6, 1.6, 12.1, [4.5, 3.8, 3.8], row_h=0.6, size=14)
img_slide("Overall metrics", "Headline lift with Fieller intervals", PLOTS / "01_brand_lift.png", "Fieller intervals are asymmetric, correct for lifts this large.", h=4.5)

# =============================================================================================== 5 flow-level
divider(ALL_SEC[4], "One headline metric per analysis stage, then the two flows")
rows = [["Stage", "Key metric (whole experiment)", "Verdict"]] + [[r["Stage"], r["Key metric"], r["Verdict"]] for r in flow.stage_metrics(S)]
table_slide("Flow-level metrics", "Stage scoreboard", rows, [2.3, 7.8, 2.3], size=10, row_h=0.43, align=[L_, L_, L_])
sl = content_slide("Flow-level metrics", "Time cost of each stage")
names = {"propensity": "Propensity (4 models)", "frequentist_tests": "Frequentist", "variance_reduction": "CUPED / CUPAC", "sequential": "Sequential + A/A",
         "multiple_testing": "Multiple testing", "bayesian": "Bayesian MC", "bayesian_hierarchical": "Hierarchical SVI", "bandits": "Bandits (4)",
         "meta_learners": "Meta-learners (6)", "dml_forests": "DML + forests (CVR, ADR)", "deep_uplift": "TARNet + DragonNet", "adr_policy": "Policy", "serving_uplift": "Serving bundle"}
ks = sorted(names, key=lambda k: -TM[k])
hbar(sl, [names[k] for k in ks], [TM[k] for k in ks], 0.6, 1.5, 8.0, 5.3, [TEAL] * len(ks), fmt='0.0" s"', size=11)
bullets(sl, [f"Whole benchmark: {sum(TM.values()):.0f} s on {S['acceleration'].get('gpu_name', 'CPU')}.", "Causal forests and meta-learners dominate: many cross-fitted fits.",
             "Serving needs none of this: it loads two small bundles."], 8.9, 1.7, 3.9, 4.0, size=14)
sl = content_slide("Flow-level metrics", "Two end-to-end flows")
flow_row(sl, [("Flow A", "Visitor journeys: 6 real sessions traced through 9 funnel stages"), ("Flow B", "Analysis pipeline: 4 brand x channel scenarios through 9 analysis stages")],
         0.6, 1.6, 12.1, 1.5, size=13)
rows = [["Flow A stage", "Flow B stage"], ["Visitor context", "1 Data & SRM"], ["Behavioral telemetry", "2 Frequentist"], ["Bounce propensity", "3 ADR guardrail"],
        ["Causal uplift", "4 Variance reduction"], ["Message decision", "5 Bayesian"], ["Session continues (bounce)", "6 Sequential"], ["Booking channel", "7 Bounce propensity"],
        ["ADR & net revenue", "8 Bandit & causal ML"], ["Ground truth (simulation)", "9 Decision"]]
table(sl, rows, 0.6, 3.4, 12.1, [1, 1], row_h=0.33, size=12, align=[L_, L_])
img_slide("Flow-level metrics", "The flow tab in the dashboard", ASSETS / "story_flow_overview.png", "Overall metrics and per-stage metrics together on one page.", h=4.55)

# =============================================================================================== 6 stage-level
divider(ALL_SEC[5], "Stage 1 to Stage 5: every model and its metrics")
# ---- Stage 1
rows = [["Model", "ROC-AUC", "PR-AUC", "Log-loss", "Brier", "ECE raw", "ECE Platt", "ECE isotonic"]]
for k, lab in MODELS:
    m = P["models"][k]
    rows.append([lab, f"{m['raw']['roc_auc']:.4f}", f"{m['raw']['pr_auc']:.4f}", f"{m['raw']['log_loss']:.4f}", f"{m['raw']['brier']:.4f}",
                 f"{m['raw']['ece']:.4f}", f"{m['platt']['ece']:.4f}", f"{m['isotonic']['ece']:.4f}"])
table_slide("Stage 1: propensity", "Four bounce models on a held-out control fold", rows, [3.6, 1.1, 1.1, 1.1, 1.0, 1.1, 1.1, 1.3], size=12, row_h=0.6,
            caption=f"Best AUC: {P['best_by_auc']} ({P['models'][P['best_by_auc']]['raw']['roc_auc']:.3f}); the four are within 0.01. Served: XGBoost + isotonic (fast CPU inference). Test bounce rate {P['test_base_bounce_rate']:.1%}.")
img_slide("Stage 1: propensity", "ROC and precision-recall", PLOTS / "03_propensity_roc_pr.png", "All four models separate bouncers from bookers with ROC-AUC near 0.85.", h=4.5)
img_slide("Stage 1: propensity", "Calibration reliability", PLOTS / "04_calibration_reliability.png", "Raw tree scores are already well calibrated; the MLP gains most from Platt/isotonic.", h=4.5)
h = P["threshold"]["holdout_at_tau_star"]
sl = content_slide("Stage 1: propensity", f"ADR-safe threshold tau* = {TAU:.2f}")
picture(sl, PLOTS / "05_threshold_optimizer.png", 0.6, 1.45, 7.0, 4.6)
rows = [["Held-out at tau*", "Value"], ["Traffic gated", f"{h['share']:.0%}"], ["Incremental bookings / 1,000", f"{h['inc_bookings_per_1000_visitors']:.1f}"],
        ["dADR (brand-adjusted)", f"{h['d_adr']:+.2f} USD"], ["Perk cost / treated", f"${h['perk_cost_per_treated']:.2f}"], ["Commission saved / treated", f"${h['commission_saved_per_treated']:.2f}"],
        ["Net margin + commission / visitor", f"${h['net_value_per_visitor']:.2f}"]]
table(sl, rows, 7.9, 1.6, 4.8, [2.8, 1.6], row_h=0.5, size=12)
callout(sl, "Lowest feasible threshold: most incremental bookings with perk cost below commission saved.", 7.9, 5.3, 4.8, 1.1, size=12)
# ---- Stage 2
rows = [["Brand", "SRM p", "z-test p", "Fieller 95% CI (lift)", "Delta-log CI", "Bootstrap CI", "Fisher p"]]
for b in BR:
    f = F[b]["booking"]
    rows.append([BL[b], f"{F[b]['srm']['p_value']:.2f}", pval(f["z_test"]["p_value"]), f"{f['fieller_ci']['low']:+.0%} to {f['fieller_ci']['high']:+.0%}",
                 f"{f['delta_ci']['delta_log_low']:+.0%} to {f['delta_ci']['delta_log_high']:+.0%}", f"{f['bootstrap']['rel_lift_ci'][0]:+.0%} to {f['bootstrap']['rel_lift_ci'][1]:+.0%}", pval(f["fisher"]["p_value"])])
table_slide("Stage 2: frequentist", "Direct-booking lift tests", rows, [2.0, 0.9, 1.3, 2.4, 2.2, 2.2, 1.2], size=12, row_h=0.7,
            caption="No sample-ratio mismatch; three interval methods agree; the lift is decisively significant in both brands.")
rows = [["Brand", "ADR C to T", "dADR", "Welch p", "90% CI", "NI p (-$2)", "Equivalent (TOST)?"]]
for b in BR:
    t, w = F[b]["adr"]["tost"], F[b]["adr"]["welch"]
    rows.append([BL[b], f"${w['mean_control']:.2f} to ${w['mean_treatment']:.2f}", f"{t['diff']:+.2f}", f"{w['p_value']:.2f}", f"[{t['ci90_low']:+.2f}, {t['ci90_high']:+.2f}]",
                 f"{t['p_noninferiority']:.1e}", "yes" if t["equivalent"] else "no (upside up to +$3)"])
table_slide("Stage 2: frequentist", "ADR guardrail: Welch and TOST non-inferiority", rows, [2.0, 2.6, 1.0, 1.2, 2.2, 1.4, 2.2], size=12, row_h=0.7,
            caption="Non-inferior in both brands. ADR is not significantly different (Welch), and we only need to rule out erosion beyond $2.00.")
rows = [["Brand", "Method", "ATE (pp)", "CI width (pp)", "Variance reduction", "CI narrowing", "corr(Y, X)"]]
for b in BR:
    v = VR[b]["booked"]
    for k, lab in [("naive", "Naive"), ("cuped", "CUPED (historical CVR)"), ("cupac_xgboost", "CUPAC (XGBoost GPU)"), ("cupac_lightgbm", "CUPAC (LightGBM)")]:
        rows.append([BL[b] if k == "naive" else "", lab, f"{100 * v[k]['ate']:.3f}", f"{100 * v[k]['ci_width']:.3f}", f"{v[k].get('variance_reduction_pct', 0):.1f}%",
                     f"{v[k].get('ci_width_reduction_pct', 0):.1f}%", f"{v[k].get('corr_with_y', float('nan')):.3f}" if k != "naive" else "-"])
table_slide("Stage 2: variance reduction", "CUPED vs CUPAC (model comparison)", rows, [1.8, 2.8, 1.2, 1.4, 1.8, 1.5, 1.3], size=11, row_h=0.5,
            caption="ML-based CUPAC beats linear CUPED on both brands; gains are modest because bounce, not booking, is the strongly predictable outcome.")
img_slide("Stage 2: variance reduction", "CI width by method", PLOTS / "06_variance_reduction.png", "CUPAC with either GPU XGBoost or LightGBM shrinks the interval most.", h=4.5)
sl = content_slide("Stage 2: sequential testing", "Peeking safely: mSPRT and O'Brien-Fleming")
looks = SEQ[AB]["booked"]["looks"]
linechart(sl, [str(lk["day"]) for lk in looks], [("Abigail's |z|", [abs(lk["z"]) for lk in SEQ[AB]["booked"]["looks"]]), ("SENTIDO |z|", [abs(lk["z"]) for lk in SEQ[SE]["booked"]["looks"]]),
                                                ("OBF boundary", [lk["obf_boundary"] for lk in looks])], 0.6, 1.5, 7.6, 5.1, [TEAL, AMBER, RED], fmt="0")
aa = SEQ["aa_type1"]
rows = [["Method", "A/A false positives"], ["Naive daily peeking", f"{aa['naive_peeking']:.1%}"], ["mSPRT (always valid)", f"{aa['msprt']:.1%}"], ["O'Brien-Fleming", f"{aa['obf']:.1%}"]]
table(sl, rows, 8.5, 1.7, 4.2, [2.6, 1.6], row_h=0.5, size=13)
bullets(sl, [f"Abigail's: mSPRT stops on day {SEQ[AB]['booked']['msprt_stop_day']}, OBF day {SEQ[AB]['booked']['obf_stop_day']}.", f"SENTIDO: mSPRT day {SEQ[SE]['booked']['msprt_stop_day']}, OBF day {SEQ[SE]['booked']['obf_stop_day']}.",
             "Naive peeking inflates 5% alpha to about 30%."], 8.5, 4.0, 4.2, 2.5, size=13)
rows = [["Slice family", "Tests", "Raw rejections", "BH-FDR", "Holm"]]
fam = pd.DataFrame(MT["table"])
for f_, g in fam.groupby("family", sort=False):
    rows.append([f_, str(len(g)), str(int((g.p_value < 0.05).sum())), str(int(g.reject_bh.sum())), str(int(g.reject_holm.sum()))])
rows.append(["All", str(MT["n_tests"]), str(MT["n_reject_raw"]), str(MT["n_reject_bh"]), str(MT["n_reject_holm"])])
table_slide("Stage 2: multiple testing", "Benjamini-Hochberg and Holm across slices", rows, [3.4, 1.4, 2.0, 1.6, 1.6], size=13, row_h=0.55, highlight=[len(rows) - 1],
            caption="Slices without lift (organic direct, email, loyal members) stay non-significant after correction: the layer targets who it should.")
# ---- Stage 3
rows = [["Brand", "P(T>C)", "Lift mean", "95% HDI", "Expected loss (ship)", "P(ADR preserved)", "dADR 95% HDI"]]
for b in BR:
    k, a = BAY[b]["booking"], BAY[b]["adr"]
    rows.append([BL[b], f"{k['prob_treatment_better']:.4f}", f"{k['rel_lift_mean']:+.1%}", f"{k['rel_lift_hdi95'][0]:+.0%} to {k['rel_lift_hdi95'][1]:+.0%}",
                 f"{k['expected_loss_choose_treatment']:.1e}", f"{a['prob_adr_preserved']:.3f}", f"[{a['delta_hdi95'][0]:+.2f}, {a['delta_hdi95'][1]:+.2f}]"])
table_slide("Stage 3: Bayesian", "GPU Monte Carlo: Beta-Binomial and Normal-Normal ADR", rows, [1.9, 1.1, 1.3, 2.2, 2.0, 1.8, 2.2], size=12, row_h=0.7,
            caption="Certain the treatment is better (P=1.0000, zero expected loss); ADR preservation is 92% / 98% likely against the strict -$2 margin.")
img_slide("Stage 3: Bayesian", "Posterior distributions", PLOTS / "08_bayesian_posteriors.png", "Control and treatment posteriors barely overlap in either brand.", h=4.5)
g = HB["global_logit_effect"]
rows = [["Hierarchical model quantity", "Value"], ["Cells (brand x channel x bounce-risk decile)", str(HB["n_cells"])], ["Global treatment logit effect", f"{g['mean']:+.3f} (sd {g['sd']:.3f})"],
        ["Implied odds ratio", f"{g['implied_odds_ratio']:.2f}"], ["Hyper-sd: baseline / effect / cell", f"{HB['hyper_sd']['baseline']:.2f} / {HB['hyper_sd']['effect']:.2f} / {HB['hyper_sd']['cell']:.2f}"],
        ["Pooled lift Abigail's / SENTIDO", f"{HB['pooled_rel_lift_by_brand'][AB]:+.0%} / {HB['pooled_rel_lift_by_brand'][SE]:+.0%}"],
        ["Mean shrinkage (thin cells / all)", f"{HB['mean_shrinkage_thin_cells']:.2f} / {HB['mean_shrinkage_all_cells']:.2f}"], ["SVI steps", str(HB["svi_steps"])]]
table_slide("Stage 3: hierarchical Bayes", "Partial pooling across brand x channel x decile (GPU SVI)", rows, [5.5, 4.5], size=13, row_h=0.55,
            caption="Thin cells borrow strength from their brand: noisy raw lifts are pulled toward the pooled effect.")
# ---- Stage 4
rows = [["Policy / bandit", "Margin per visitor ($)", "Cumulative regret ($)", "Last-20% regret / round"]]
labels = {"thompson": "Thompson sampling (GPU)", "linucb": "LinUCB (GPU, batched)", "epsilon_greedy": "Epsilon-greedy ridge", "neural": "Neural contextual bandit (MLP)"}
for k, a in BD["algorithms"].items():
    rows.append([labels.get(k, k), f"{a['policy_value_ev_per_visitor']:.2f}", f"{a['final_cumulative_regret']:,.0f}", f"{a['mean_regret_last_20pct']:.2f}"])
for k, v in BD["baselines_ev_per_visitor"].items():
    rows.append([k.replace("_", " ").title() + " (static)", f"{v:.2f}", "-", "-"])
table_slide("Stage 4: bandits", "Four online learners vs static rules", rows, [4.6, 2.6, 2.6, 2.3], size=12, row_h=0.45, highlight=[1, 2],
            caption="Every learner beats the deployed trigger rule and approaches the oracle; Thompson and LinUCB regret least.")
img_slide("Stage 4: bandits", "Cumulative regret", PLOTS / "09_bandit_regret.png", "Linear bandits converge fastest; the neural bandit explores longer.", h=4.5)
rows = [["Action", "Abigail's mix (LinUCB)", "SENTIDO mix (LinUCB)"]]
for a_ in BD["actions"]:
    rows.append([a_, f"{BD['algorithms']['linucb']['action_mix_by_brand'][AB][a_]:.0%}", f"{BD['algorithms']['linucb']['action_mix_by_brand'][SE][a_]:.0%}"])
table_slide("Stage 4: bandits", "What LinUCB learned: perk-heavy at SENTIDO, price-match at Abigail's", rows, [5.0, 3.5, 3.5], size=14, row_h=0.7)
# ---- Stage 5
pols = POL["policies"]
rows = [["Model", "Family", "Corr with true CATE", "PEHE", "Top-decile uplift", "Mean predicted ATE"]]
for lab, fam_, c, p_, td, mt in sorted(CATE, key=lambda r: -r[2]):
    rows.append([lab, fam_, f"{c:.3f}", f"{p_:.4f}", pp(td, 1), pp(mt)])
rows.append(["Ground truth", "-", "-", "-", "-", pp(TRUE_ATE)])
table_slide("Stage 5: causal ML", "All ten CVR CATE learners ranked by recovery of the true effect", rows, [3.6, 1.7, 2.1, 1.4, 1.8, 2.0], size=11, row_h=0.4,
            highlight=[1], caption=f"Best: {BEST[0]} (corr {BEST[2]:.2f}). Deep and tree learners are close; every model underestimates the mean ATE slightly.")
sl = content_slide("Stage 5: causal ML", "CATE recovery at a glance")
srt = sorted(CATE, key=lambda r: -r[2])
hbar(sl, [r[0] for r in srt], [r[2] for r in srt], 0.6, 1.5, 7.4, 5.3, [TEAL if r[0] == BEST[0] else GREY for r in srt], fmt="0.000", size=11)
img = PLOTS / "10_qini.png"
picture(sl, img, 8.2, 1.7, 4.6, 3.6)
text(sl, "Qini curves of the meta-learners", 8.2, 5.4, 4.6, 0.4, 11, False, MUTED, CTR)
am = S["dml_forests"]["adr_metrics"]
rows = [["ADR CATE model", "Mean ($/booking)", "Corr with truth (bookers)"]] + [[k.replace("_", " "), f"{m['mean_pred_adr_cate_bookers']:+.2f}", f"{m['corr_true_adr_cate_bookers']:.2f}"] for k, m in am.items() if isinstance(m, dict)]
table_slide("Stage 5: causal ML (ADR)", "ADR CATE: weakly identified, bookers only", rows, [5, 3.5, 3.6], size=13, row_h=0.6,
            caption="Fitted on a few thousand bookers: indicative only. The decisive ADR evidence is the brand-level TOST, not the CATE.")
img_slide("Stage 5: causal ML", "The 2D propensity x uplift matrix", PLOTS / "12_propensity_uplift_matrix.png", "True uplift concentrates where bounce risk and predicted uplift are both high: the Persuadables.", h=4.5)
pols = POL["policies"]
names_p = {"control_no_messages": "Control (no messages)", "show_to_all": "Show to everyone", "deployed_trigger_rule": "Deployed trigger rule", "propensity_only": "Propensity only (p >= tau*)",
           "uplift_only": "Uplift only", "joint_propensity_uplift": "Joint propensity x uplift", "oracle": "Oracle (true effects)"}
rows = [["Targeting policy", "Messaged", "Margin / visitor ($)", "dADR vs control", "Incr. bookings / 1,000"]] + [
    [names_p[k], f"{pols[k]['show_rate']:.0%}", f"{pols[k]['margin_per_visitor']:.2f}", f"{pols[k]['delta_adr_vs_control']:+.2f}", f"{pols[k]['incremental_bookings_per_1000']:.1f}"] for k in names_p]
table_slide("Stage 5: policy", f"Joint policy ({POL['learner']}) vs alternatives", rows, [3.8, 1.5, 2.2, 2.0, 2.5], size=12, row_h=0.52, highlight=[6],
            caption=f"The joint policy suppresses {POL['sure_things_suppressed_joint']:.0%} of Sure Things and messages {pols['joint_propensity_uplift']['show_rate']:.0%} of visitors, versus {pols['deployed_trigger_rule']['show_rate']:.0%} for the deployed rule.")
img_slide("Stage 5: policy", "Policy comparison", PLOTS / "13_policy_comparison.png", "Propensity x uplift targeting keeps most of the oracle margin with fewer messages.", h=4.5)
cf = POL["confusion"]
rows = [["True quadrant", "Recall", "Precision", "Share (truth)", "Share (predicted)"]] + [
    [q.replace("_", " "), f"{cf['recall'][q]:.0%}", f"{cf['precision'][q]:.0%}", f"{POL['true_share'].get(q, 0):.1%}", f"{POL['predicted_share'].get(q, 0):.1%}"] for q in D.QUADRANTS]
table_slide("Stage 5: quadrants", f"Persuasion quadrants (accuracy {cf['accuracy']:.0%})", rows, [3.0, 1.8, 1.8, 2.5, 2.8], size=13, row_h=0.6,
            caption="Persuadables are found reliably; the rarer Do-Not-Disturb group is hardest, which is why the policy errs toward suppression.")

# =============================================================================================== 7 model comparison
divider(ALL_SEC[6], "Every model, at every stage, side by side")
rows = [["Stage", "Model", "Role", "Key metric", "Compute", "Served?"],
        ["1", "XGBoost GPU", "bounce propensity", f"AUC {P['models']['xgboost_gpu']['raw']['roc_auc']:.3f}, ECE {P['models']['xgboost_gpu']['isotonic']['ece']:.4f}", f"{TM['propensity']:.0f} s (all 4)", "yes (+isotonic)"],
        ["1", "CatBoost GPU", "bounce propensity", f"AUC {P['models']['catboost_gpu']['raw']['roc_auc']:.3f}", "GPU", "no"],
        ["1", "LightGBM", "bounce propensity", f"AUC {P['models']['lightgbm']['raw']['roc_auc']:.3f}", "CPU", "no"],
        ["1", "Deep tabular MLP", "bounce propensity", f"AUC {P['models']['deep_tabular_mlp']['raw']['roc_auc']:.3f}", "CUDA", "no"],
        ["2", "CUPED / CUPAC XGB / LGBM", "variance reduction", f"CI -{VR[AB]['booked']['cuped']['ci_width_reduction_pct']:.1f}% / -{VR[AB]['booked']['cupac_xgboost']['ci_width_reduction_pct']:.1f}% / -{VR[AB]['booked']['cupac_lightgbm']['ci_width_reduction_pct']:.1f}% (Abigail's)", f"{TM['variance_reduction']:.0f} s", "no"],
        ["3", "Beta-Binomial / Normal-Normal", "posterior", f"P(T>C) {BAY[AB]['booking']['prob_treatment_better']:.2f}, P(ADR ok) {BAY[AB]['adr']['prob_adr_preserved']:.2f}", f"{TM['bayesian']:.1f} s", "API (analytic)"],
        ["3", "Hierarchical logit (SVI)", "partial pooling", f"OR {HB['global_logit_effect']['implied_odds_ratio']:.2f}, {HB['n_cells']} cells", f"{TM['bayesian_hierarchical']:.0f} s", "no"],
        ["4", "Thompson / LinUCB / eps-greedy / neural", "action routing", " / ".join(f"${a['policy_value_ev_per_visitor']:.1f}" for a in BD["algorithms"].values()) + " per visitor", f"{TM['bandits']:.0f} s", "no"],
        ["5", "S / T / X / R learners", "CVR uplift", "corr " + " / ".join(f"{r[2]:.2f}" for r in CATE[:6][:1] + CATE[1:2] + CATE[4:6]), f"{TM['meta_learners']:.0f} s", "T-learner yes"],
        ["5", "LinearDML / CausalForestDML", "CVR + ADR uplift", f"corr {CATE[6][2]:.2f} / {CATE[7][2]:.2f}", f"{TM['dml_forests']:.0f} s", "forest in /predict-uplift"],
        ["5", "TARNet / DragonNet", "CVR uplift", f"corr {CATE[8][2]:.2f} / {CATE[9][2]:.2f}", f"{TM['deep_uplift']:.0f} s", "DragonNet in API"]]
table_slide("Model scoreboard", "Where every model sits in the flow", rows, [0.6, 3.0, 1.6, 4.0, 1.3, 1.7], size=9.5, row_h=0.42, align=[CTR, L_, L_, L_, L_, L_])
rows = [["Stage", "Winner", "Why", "Runner-up"],
        ["1 Bounce propensity", P["best_by_auc"].replace("_", " "), "highest ROC-AUC; all four within 0.01", "XGBoost (served for speed)"],
        ["2 Variance reduction", "CUPAC (XGBoost)", "largest CI shrinkage on both brands", "CUPAC LightGBM"],
        ["3 Posterior", "Beta-Binomial + Normal-Normal", "exact, fast, answers P(T>C) and P(ADR ok)", "Hierarchical for thin cells"],
        ["4 Routing", min(BD["algorithms"], key=lambda k: BD["algorithms"][k]["final_cumulative_regret"]), "lowest cumulative regret", sorted(BD["algorithms"], key=lambda k: BD["algorithms"][k]["final_cumulative_regret"])[1]],
        ["5 CATE", BEST[0], "highest correlation with true uplift", sorted(CATE, key=lambda r: -r[2])[1][0]],
        ["5 Policy", "Joint propensity x uplift", "keeps ADR >= control with a precise message budget", "Propensity only"]]
table_slide("Model comparison", "Winner per stage", rows, [2.3, 3.4, 4.0, 2.4], size=12, row_h=0.62, align=[L_, L_, L_, L_])
rows = [["Axis", "Propensity", "CATE", "Bandit", "Policy"],
        ["Answers", "Who will leave?", "Who is changed by a message?", "Which action, learned online?", "Whom to message?"],
        ["Needs randomised data", "No (control only)", "Yes", "Rewards (logged)", "Both"],
        ["Best metric", f"AUC {P['models'][P['best_by_auc']]['raw']['roc_auc']:.3f}", f"corr {BEST[2]:.2f}", f"regret {min(a['final_cumulative_regret'] for a in BD['algorithms'].values()):,.0f}", f"margin ${pols['joint_propensity_uplift']['margin_per_visitor']:.2f}"],
        ["Risk if used alone", "messages Sure Things", "ignores baseline risk", "exploration cost", "needs both inputs"]]
table_slide("Model comparison", "Different questions, complementary answers", rows, [2.2, 2.6, 2.8, 2.6, 2.6], size=12, row_h=0.8, align=[L_, L_, L_, L_, L_],
            caption="The joint policy uses all: propensity to find the leavers, uplift to find the persuadable subset.")
img_slide("Model comparison", "CATE learners compared", PLOTS / "11_cate_comparison.png", "Correlation and PEHE side by side across every uplift learner.", h=4.5)
sl = content_slide("Model comparison", "Margin per visitor: policy and bandit view")
cats = [names_p[k] for k in ["control_no_messages", "show_to_all", "deployed_trigger_rule", "propensity_only", "uplift_only", "joint_propensity_uplift", "oracle"]]
hbar(sl, cats, [pols[k]["margin_per_visitor"] for k in names_p], 0.6, 1.5, 6.2, 5.0, [GREY, GREY, AMBER, AMBER, AMBER, TEAL, DEEP], fmt='"$"0.00')
bn = dict(BD["algorithms"])
hbar(sl, [labels[k] for k in bn], [v["policy_value_ev_per_visitor"] for v in bn.values()], 7.0, 1.5, 5.7, 3.0, [TEAL] * 4, fmt='"$"0.00')
text(sl, f"Oracle ${BD['baselines_ev_per_visitor']['oracle']:.2f}; deployed rule ${BD['baselines_ev_per_visitor']['deployed_trigger_rule']:.2f}", 7.0, 4.7, 5.7, 0.4, 12, False, MUTED)

# =============================================================================================== 8 story
divider(ALL_SEC[7], "Following the dashboard from the executive view to individual visitors")
img_slide("Story: the readout", "Chapter 1: the executive readout", ASSETS / "story_exec.png",
          "Both brands ship: significant lift, no SRM, ADR non-inferior, commission recaptured.", h=4.55)
bullet_slide("Story: the readout", "What the executive sees first", [
    ("Abigail's:", f"{ab['lift']['booking_cvr']['rel']:+.1%} direct bookings, ADR {ab['lift']['adr_usd']['abs']:+.2f} USD, direct share {100 * ab['lift']['direct_share']['abs']:+.1f} pp."),
    ("SENTIDO:", f"{se['lift']['booking_cvr']['rel']:+.1%} direct bookings, ADR {se['lift']['adr_usd']['abs']:+.2f} USD, direct share {100 * se['lift']['direct_share']['abs']:+.1f} pp."),
    ("Trust:", "SRM clean, Fieller CIs, CUPED/CUPAC narrower, Bayesian P(T>C)=1 and P(ADR preserved) above 92%."),
    ("Question:", "but who gets messaged, and why? The simulator answers visitor by visitor.")])
for i, (nm, k) in enumerate([("Price-comparing metasearch visitor", "sim1"), ("Hesitating family vacationer", "sim2"), ("Loyal corporate guest", "sim3"), ("Early-stage window shopper", "sim4")], 1):
    pr = list(__import__("src.presets", fromlist=["PRESETS"]).PRESETS.values())[i - 1]
    from src.presets import PRESETS  # noqa: E402
    import api.main as A  # noqa: E402
    sc = flow.score(pd.DataFrame([pr]))
    img_slide("Story: live simulator", f"Chapter 2.{i}: {nm}", ASSETS / f"story_{k}.png",
              f"p_bounce {sc.p_bounce_hat.iloc[0]:.0%} vs tau* {TAU:.0%}; uplift {100 * sc.tau_hat.iloc[0]:+.2f} pp; the layer decides in about 1-2 ms.", h=4.55)
img_slide("Story: the API", "Chapter 2.5: the same decision over the API", ASSETS / "story_swagger.png", "Swagger UI with a live /score-intent response (action, uplift, latency).", h=4.55)
sl = content_slide("Story: Flow A", "Chapter 3: six real visitors, nine stages each")
bullets(sl, ["Green = healthy; red = no conversion, OTA leakage or a wasted message.", "Each stage shows the session next to the arm's population rate.",
             "Three stories: messaged and won, held out and protected, lost to an OTA in control."], 0.7, 1.6, 11.9, 1.6, size=15)
picture(sl, ASSETS / "story_flow_overview.png", 0.6, 3.1, 12.1, 3.8)
jt = pd.DataFrame([{"lbl": l, "r": r} for l, r in flow.pick_journeys(DF)])
for i in range(1, 7):
    lbl = jt.lbl[i - 1]
    sl = content_slide("Story: Flow A", f"Journey {i}: " + lbl.split(":")[0])
    text(sl, lbl.split(":", 1)[1].strip(), 0.6, 1.4, 12.1, 0.5, 13, False, MUTED)
    picture(sl, ASSETS / f"story_journey_{i}.png", 0.6, 1.95, 12.1, 4.9)
sl = content_slide("Story: Flow B", "Chapter 4: four scenarios through the analysis pipeline")
bullets(sl, ["Each brand x channel slice runs SRM, frequentist, ADR TOST, CUPED, Bayesian, sequential, propensity, bandit/causal and decision stages.",
             "The organic-direct scenario is the control case: no lift, so HOLD. The layer should stay out of the way there."], 0.7, 1.6, 11.9, 1.4, size=15)
picture(sl, ASSETS / "story_scorecard.png", 0.6, 3.0, 12.1, 3.9)
for i, tr in enumerate(TR, 1):
    groups = [(0, 3), (3, 6), (6, 9)]
    for gi, (lo, hi) in enumerate(groups):
        sl = content_slide("Story: Flow B", f"Scenario {i}: {tr['name']} ({gi + 1}/3: stages {lo + 1}-{hi})")
        y0 = 1.45
        if gi == 0:
            picture(sl, ASSETS / f"story_scenario_{i}.png", 0.6, 1.4, 12.1, 1.45)
            y0 = 2.95
        rows = [["Stage", "Metric", "Value"]] + [[s_["stage"], k, v] for s_ in tr["stages"][lo:hi] for k, v in s_["metrics"].items()]
        rh = min(0.3, (6.8 - y0) / len(rows))
        table(sl, rows, 0.6, y0, 12.1, [2.4, 4.0, 5.7], row_h=rh, size=9.5 if rh < 0.27 else 10.5, align=[L_, L_, L_])
        sc = tr["scorecard"]
        notes(sl, f"Decision {sc['Decision']}; CVR {sc['CVR C']} to {sc['CVR T']}, lift {sc['Lift']}.")
img_slide("Story: calibration", "Chapter 5: calibration and ADR guardrail tab", ASSETS / "story_calib.png", "ROC/PR, reliability, tau* and TOST bounds in one view.", h=4.55)
img_slide("Story: causal ML", "Chapter 6: causal ML, the 2D matrix and bandits", ASSETS / "story_causal.png", "Policy comparison, Qini, CATE recovery and bandit regret.", h=4.55)
img_slide("Story: statistics", "Chapter 7: statistics deep-dive", ASSETS / "story_stats.png", "CUPED vs CUPAC, sequential monitoring and multiple testing.", h=4.55)

# =============================================================================================== 9 decision
divider(ALL_SEC[8], "What to ship, what could go wrong and what comes next")
bullet_slide("Decision", "Recommendation: ship the predictive intent layer", [
    ("Evidence:", f"significant lift in both brands (+{100 * ab['lift']['booking_cvr']['rel']:.0f}% / +{100 * se['lift']['booking_cvr']['rel']:.0f}%), ADR non-inferior, net revenue per visitor up {ab['lift']['net_revenue_per_visitor']['rel']:+.0%} / {se['lift']['net_revenue_per_visitor']['rel']:+.0%}."),
    ("Targeting:", "use the joint propensity x uplift policy; hold out organic direct, email and loyal members where there is no measurable lift."),
    ("Operating limits:", f"tau* = {TAU:.2f}; perk cost kept below OTA commission saved; ADR monitored with the TOST guardrail."),
    ("Rollout:", "ramp by channel starting with metasearch and paid brand search; keep a persistent 5-10% holdout to keep measuring.")],
    callout_txt="Ship to price-comparing and hesitating traffic first; keep organic and loyal visitors in holdout.")
bullet_slide("Risks", "Caveats and what to watch", [
    ("Simulated data:", "effects are planted; real hotels will differ."),
    ("ADR is conditional on booking:", "incremental bookers can differ in room mix; track mix by channel."),
    ("ADR dispersion assumption:", "booker ADR CV is about 10%; a wider spread would make the -$2 TOST harder to pass."),
    ("Weak ADR CATE:", "individual ADR effects are only indicative."),
    ("Message fatigue / OTA response:", "OTAs may react to a visible price-match guarantee; keep monitoring.")])
bullet_slide("Next steps", "From simulation to production", [
    ("Real telemetry:", "retrain Stage 1 on live sessions, keep control-only training."),
    ("Always-on holdout:", "preserve causal measurement as the model evolves."),
    ("Online bandit:", "let LinUCB / Thompson allocate between perk and price-match with margin reward."),
    ("Guardrail dashboard:", "TOST ADR, SRM, direct share and perk-cost-to-commission ratio, daily."),
    ("Extend:", "more brands in the hierarchical model; room-type and length-of-stay uplift.")])

# =============================================================================================== 10 appendix
divider(ALL_SEC[9], "Supporting tables, configuration and reproducibility")
rows = [["Parameter", "Abigail's", "SENTIDO"]]
for k in ("base_adr", "nights_mean", "margin_rate", "perk_cost_usd", "flex_cost_usd", "ota_commission"):
    rows.append([k, str(CFG["brand_profile"][AB][k]), str(CFG["brand_profile"][SE][k])])
rows += [["TOST margin ($)", str(CFG["adr"]["tost_margin_usd"]), str(CFG["adr"]["tost_margin_usd"])]]
table_slide("Appendix A", "Brand configuration", rows, [4, 4, 4], size=13, row_h=0.5)
rows = [["Brand / loyalty", "Control CVR", "Treatment CVR", "Lift", "ADR C to T"]]
for r in S["loyalty"]:
    rows.append([f"{BL[r['brand']]} / {r['user_loyalty_status'].replace('_', ' ')}", f"{r['cvr_control']:.2%}", f"{r['cvr_treatment']:.2%}", f"{r['rel_lift']:+.0%}", f"${r['adr_control']:.0f} to ${r['adr_treatment']:.0f}"])
table_slide("Appendix B", "Lift by loyalty status", rows, [4.4, 1.9, 1.9, 1.7, 2.2], size=12, row_h=0.55)
rows = [["Brand / device", "Control CVR", "Treatment CVR", "Lift", "Net rev C to T"]]
for r in S["devices"]:
    rows.append([f"{BL[r['brand']]} / {r['device_type'].replace('_', ' ')}", f"{r['cvr_control']:.2%}", f"{r['cvr_treatment']:.2%}", f"{r['rel_lift']:+.0%}", f"${r['net_rev_control']:.0f} to ${r['net_rev_treatment']:.0f}"])
table_slide("Appendix C", "Lift by device", rows, [4.4, 1.9, 1.9, 1.7, 2.2], size=12, row_h=0.55)
tab = pd.DataFrame(MT["table"])
for i in range(0, len(tab), 12):
    ch = tab.iloc[i:i + 12]
    rows = [["Family", "Level", "n", "CVR C", "CVR T", "Lift", "p raw", "p BH", "p Holm"]] + [
        [r.family, r.level.replace("_", " "), f"{r.n:,}", f"{r.cvr_control:.2%}", f"{r.cvr_treatment:.2%}", f"{r.rel_lift:+.0%}", pval(r.p_value), pval(r.p_bh), pval(r.p_holm)] for r in ch.itertuples()]
    table_slide(f"Appendix D{i // 12 + 1}", "Multiple-testing table", rows, [1.8, 3.2, 1, 1, 1, 1, 1.1, 1.1, 1.1], size=10, row_h=0.36)
cells = pd.DataFrame(HB["cells"])
cells = cells[(cells.x0 >= 15) & cells.raw_rel_lift.notna()].sort_values("n", ascending=False)
rows = [["Cell (brand / channel / decile)", "n", "Raw lift", "Shrunk lift", "Shrinkage"]] + [
    [f"{BL[r.brand]} / {r.channel.replace('_', ' ')} / {int(r.decile)}", f"{int(r.n):,}", f"{r.raw_rel_lift:+.0%}", f"{r.shrunk_rel_lift:+.0%}", f"{r.shrinkage_factor:.2f}"] for r in cells.head(12).itertuples()]
table_slide("Appendix E", "Largest hierarchical cells with at least 15 control bookings: raw vs shrunk lift", rows, [5.5, 1.5, 1.6, 1.8, 1.7], size=11, row_h=0.4)
rows = [["Endpoint", "Purpose", "Example output"], ["GET /health", "CUDA, device, loaded models", "cuda_available, gpu_device, tau_star"],
        ["POST /score-intent", "Live decision (<12 ms)", "p_bounce, tau_cvr, quadrant, action, expected net RevPAR gain, latency"],
        ["POST /predict-uplift", "CATE from every learner", "cate_cvr (S/T/X/R, forest, DragonNet), cate_adr"],
        ["POST /analyze-experiment", "Brand readout", "SRM, Fieller, ADR TOST, Bayesian, CUPED/CUPAC, decision"]]
table_slide("Appendix F", "API surface", rows, [3, 3.6, 5.5], size=12, row_h=0.7)
rows = [["Path", "Content"], ["config/experiment_config.yaml", "brands, targets, perk catalog, ADR guardrails, GPU flags"], ["data/synthetic_generator.py", "calibrated GPU generator"],
        ["src/propensity, frequentist, bayesian, bandits, causal_ml", "stages 1-5"], ["src/evaluation", "benchmark runner and 14 plots"], ["src/flow.py", "end-to-end flow traces (dashboard + README)"],
        ["api/, app/", "FastAPI and 6-tab Streamlit"], ["scripts/", "Playwright screenshots, README updater"], ["tests/test_pipeline.py", "21 tests: targets, ADR, models, API"],
        ["presentation/", "this deck and its builder"]]
table_slide("Appendix G", "Repository map", rows, [4.6, 7.5], size=12, row_h=0.5)
bullet_slide("Appendix H", "Reproducing the results", [("Install:", "pip install -r requirements.txt; playwright install chromium."), ("Run all:", "python run_all.py (data, stages, plots, tests, screenshots, README)."),
                                                       ("Deck:", "python presentation/make_crops.py then python presentation/build_presentation.py."),
                                                       ("Tests:", "pytest tests -q (21 pass)."), ("Seed:", "42; GPU RTX 3090 used for all reported timings.")])
for j in range(0, 14, 2):
    sl = content_slide(f"Appendix I{j // 2 + 1}", "Plot gallery")
    fs = sorted(PLOTS.glob("*.png"))[j:j + 2]
    for q, f in enumerate(fs):
        picture(sl, f, 0.6 + q * 6.1, 1.7, 5.9, 4.4)

# =============================================================================================== 11 glossary
divider(ALL_SEC[10], "Domain terms, ML and statistics terms, and abbreviations")
glossary_slides("Glossary: domain and hotel terms", DOMAIN, per=8)
glossary_slides("Glossary: machine-learning terms", ML_TERMS, per=8)
glossary_slides("Glossary: statistics terms", STATS_TERMS, per=8)
for i in range(0, len(ABBREVIATIONS), 20):
    ch = ABBREVIATIONS[i:i + 20]
    sl = content_slide("Glossary: abbreviations", f"Abbreviations ({i // 20 + 1}/{(len(ABBREVIATIONS) + 19) // 20})")
    half = (len(ch) + 1) // 2
    for q, part in enumerate((ch[:half], ch[half:])):
        table(sl, [["Abbr.", "Meaning"]] + [list(r) for r in part], 0.6 + q * 6.15, 1.5, 5.95, [1.3, 4.6], row_h=0.46, size=12, align=[L_, L_], bold_first_col=True)

# ---------------------------------------------------------------------------------------------- finish TOC
for i, n in enumerate(ALL_SEC, 1):
    run = toc.cell(i, 2).text_frame.paragraphs[0].runs[0]
    run.text = str(SECTIONS[n])
prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides)} slides)")
