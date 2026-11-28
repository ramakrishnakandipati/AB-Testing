"""Build the end-to-end deck (python-pptx, native charts and tables).

    python presentation/make_crops.py          # crop dashboard screenshots into story panels
    python presentation/build_presentation.py
Reads  outputs/results_summary.json, data/sessions.parquet, outputs/plots/*, presentation/assets/story_*.png
Writes presentation/Weather_Triggered_Checkout_AddOns_End_to_End.pptx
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
import torch  # noqa: E402

from deck_lib import *  # noqa: E402,F403
from deck_lib import prs, _page, SECTIONS  # noqa: E402
from glossary_data import ABBREVIATIONS, DOMAIN, ML_TERMS, STATS_TERMS  # noqa: E402
from src import domain as D  # noqa: E402
from src import flow  # noqa: E402
from src.bandits.contextual_bandits import MODEL_PATH  # noqa: E402
from src.causal_ml.meta_learners import load_model  # noqa: E402
from src.ranking import checkout_ranker as rk  # noqa: E402

OUT = HERE / "Weather_Triggered_Checkout_AddOns_End_to_End.pptx"
PLOTS, ASSETS, SHOTS = ROOT / "outputs" / "plots", HERE / "assets", ROOT / "outputs" / "screenshots"

# ---------------------------------------------------------------- data
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text())
DF = pd.read_parquet(ROOT / "data" / "sessions.parquet")
TR = {t["name"]: t for t in (flow.trace_scenario(n, c, DF, S, rk.load(), load_model(), torch.load(MODEL_PATH, map_location="cpu"))
                             for n, c in flow.SCENARIOS.items())}
A, L = S["arms"], S["arms"]["lift"]
FW, VR, SEQ, MT = S["frequentist_tests"], S["variance_reduction"]["aov"], S["sequential"], S["multiple_testing"]
BAY, HB, BD, RK = S["bayesian"], S["hierarchical_bayes"], S["bandits"], S["ranking"]
HW = S["hardware"]
LABEL = {"s": "S-Learner", "t": "T-Learner", "x": "X-Learner", "r": "R-Learner", "linear_dml": "LinearDML",
         "causal_forest": "CausalForestDML", "tarnet": "TARNet", "dragonnet": "DragonNet"}
FAMILY = {"s": "Meta-learner (XGBoost GPU)", "t": "Meta-learner (XGBoost GPU)", "x": "Meta-learner (XGBoost GPU)",
          "r": "Meta-learner (XGBoost GPU)", "linear_dml": "EconML DML", "causal_forest": "EconML DML",
          "tarnet": "PyTorch CUDA", "dragonnet": "PyTorch CUDA"}
CM = {**S["meta_learners"]["aov"]["metrics"], **S["dml_forests"]["aov"]["metrics"], **S["deep_uplift"]["aov"]["metrics"]}
TRUE_ATE = S["meta_learners"]["aov"]["true_ate"]
ORACLE_PV = S["meta_learners"]["aov"]["oracle_policy_value_usd"]
BASE_RMSE = S["meta_learners"]["aov"]["baseline_rmse_constant_ate"]
POLICY_LABEL = {"random": "Random", "static": "Static menu", "linucb": "LinUCB (GPU)", "thompson": "Thompson (GPU)",
                "neural": "Neural bandit (GPU)", "oracle": "Oracle"}
RANK_LABEL = {"random": "Random", "static_menu": "Static menu", "xgb_lambdamart": "XGBoost LambdaMART (GPU)",
              "two_tower": "Two-tower (CUDA)", "multi_objective": "Multi-objective (two-tower x refund)", "oracle": "Oracle"}
W_ORDER = D.CONDITIONS
WX = lambda s: s.replace("_", " ")  # noqa: E731

# ================================================================= 1. Title
sl = prs.slides.add_slide(BLANK)
rect(sl, 0, 0, 13.333, 7.5, NAVY)
text(sl, "OPTIMIZELY HOSPITALITY BENCHMARK  ·  CHECKOUT ADD-ONS EXPERIMENT", 0.9, 1.35, 11.5, 0.4, 14, True, AMBER)
text(sl, "Weather-Triggered Checkout Add-Ons", 0.9, 1.85, 11.8, 1.0, 46, True, WHITE)
text(sl, "End-to-end experimentation flow: statistics, Bayesian inference, bandits, ranking and causal ML, served in under 15 ms",
     0.9, 3.0, 10.8, 0.9, 22, False, PALE)
for i, (v, l) in enumerate([(f"{S['n_sessions']:,}", "checkout sessions"), ("8", "CATE models"), ("7", "pipeline stages"), (f"{L['aov']['rel']:+.1%}", "AOV lift")]):
    x = 0.9 + i * 2.9
    rect(sl, x, 4.6, 2.6, 1.25, RGBColor(0x14, 0x3A, 0x66), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, v, x + 0.2, 4.68, 2.2, 0.7, 34, True, WHITE)
    text(sl, l, x + 0.2, 5.38, 2.2, 0.3, 13, False, PALE)
text(sl, "All data is synthetic and calibrated to the benchmark targets, with ground-truth individual effects built in so every method can be scored against the truth.",
     0.9, 6.35, 11.5, 0.6, 13, False, RGBColor(0x94, 0xA3, 0xB8), italic=True)
notes(sl, "Opening. One experiment followed end to end: a GPU-simulated 100k-session test, analysed with frequentist, sequential, Bayesian, bandit, ranking and causal-ML methods, served by an API and a dashboard.")

# ================================================================= 2. TOC placeholder
toc_slide = content_slide("Contents", "Table of contents")

# ================================================================= 3. Executive summary
sl = content_slide("Executive summary", f"Weather-triggered add-ons lift AOV {L['aov']['rel']:+.1%} with no checkout friction and fewer refunds")
cards = [(f"{L['aov']['rel']:+.1%}", "AOV lift (primary KPI)", TEAL, f"${A['control']['aov']:.2f} → ${A['treatment']['aov']:.2f}"),
         (f"{A['treatment']['attach_rate']:.1%}", "Add-on attach rate", TEAL, f"{L['attach_rate']['rel']:+.1%} vs {A['control']['attach_rate']:.1%}"),
         (f"{L['checkout_completion_rate']['abs'] * 100:+.2f} pp", "Checkout completion", GREEN, "guardrail held (p = %.2f)" % FW["checkout_completion"]["p_value"]),
         (f"{A['treatment']['refund_rate_of_attached']:.1%}", "On-site refunds", GREEN, f"down from {A['control']['refund_rate_of_attached']:.1%}")]
for i, (v, l, c, s_) in enumerate(cards):
    stat(sl, 0.6 + i * 3.08, 1.55, 2.9, 1.5, v, l, c, s_)
bullets(sl, [
    ("Mechanism:", "show indoor spa, dining and late checkout when the forecast is rain or snow; excursions, cabanas and water sports when it is sunny or hot."),
    ("Evidence:", f"Welch ${FW['aov']['welch']['diff']:.2f} (p<1e-100), bootstrap CI {FW['aov']['bootstrap']['rel_lift_ci'][0]:.1%} to {FW['aov']['bootstrap']['rel_lift_ci'][1]:.1%}, "
                  f"Bayesian P(T>C) = {BAY['p_treatment_better']:.3f}, expected loss if shipped ${BAY['expected_loss_ship_treatment_usd']:.3f}."),
    ("Efficiency:", f"CUPED / CUPAC shrink the AOV confidence interval by {VR['cuped']['ci_width_reduction_pct']:.0f}% / {VR['cupac_xgboost']['ci_width_reduction_pct']:.0f}%; mSPRT is safe to peek (A/A false positives {SEQ['aa_type1']['msprt']:.1%} vs {SEQ['aa_type1']['naive_peeking']:.0%} naive)."),
    ("Personalisation:", f"LinUCB earns ${BD['linucb']['mean_expected_reward_last20pct']:.1f} per checkout vs ${BD['static']['mean_expected_reward_last20pct']:.1f} static (oracle ${BD['oracle']['mean_expected_reward_last20pct']:.1f}); the ranker serves in {RK['latency_ms']['p95']:.1f} ms p95."),
    ("Decision:", "ship the weather-triggered menu to all guests; lift is largest in rain and snow, smallest in overcast weather and for solo business travellers."),
], 0.6, 3.35, 12.1, 3.4, 15)
notes(sl, "One-slide summary: the result, the evidence across methods, the efficiency gains and the decision.")

# ================================================================= 4. Documentation at a glance
sl = content_slide("Documentation, high level", "What the project is and where everything lives")
bullets(sl, [
    ("Goal:", "prove, model and serve a weather-aware checkout add-on menu against a static default menu."),
    ("Input:", "100,000 simulated hotel checkouts (50/50 randomised) with booking context, a check-in-window forecast and an 8-item add-on catalog."),
    ("Output:", "experiment readout, 8 CATE models, 3 bandits, 3 rankers, REST API, 8-tab dashboard, README with screenshots."),
    ("Principle:", "every module logs GPU status and falls back to CPU (FORCE_CPU=1)."),
], 0.6, 1.5, 5.0, 3.6, 14)
rows = [["Layer", "Where", "What it does"],
        ["Config", "config/experiment_config.yaml", "catalog, targets, guardrails, GPU flags"],
        ["Data", "data/synthetic_generator.py", "CUDA generator, exact calibration"],
        ["Statistics", "src/frequentist, src/bayesian", "tests, CUPED/CUPAC, mSPRT, Bayes"],
        ["Models", "src/bandits, ranking, causal_ml", "bandits, LTR, meta-learners, DML, deep"],
        ["Evaluation", "src/evaluation, src/flow.py", "benchmark runner, plots, worked flows"],
        ["Serving", "api/main.py, schemas.py", "FastAPI, Pydantic v2, p95 4 ms"],
        ["UI", "app/streamlit_app.py", "8 tabs + live checkout simulator"],
        ["Verification", "tests, scripts/", "12 pytest checks, Playwright screenshots"]]
table(sl, rows, 5.9, 1.5, 6.9, [1.1, 2.6, 3.0], row_h=0.42, size=11, bold_first_col=True,
      align=[PP_ALIGN.LEFT] * 3)
callout(sl, "Run it: python run_all.py  (generate → benchmark → tests → screenshots → README).  Fast smoke test: --n 5000 --skip-screenshots.",
        0.6, 5.75, 12.1, 0.8, size=13)

# ================================================================= 5. High-level end-to-end flow
sl = content_slide("End-to-end flow, high level", "Six steps from simulated sessions to a served recommendation")
flow_row(sl, [
    ("1  Simulate", f"CUDA generator draws {S['n_sessions']:,} sessions with potential outcomes; calibrated to hit every benchmark target."),
    ("2  Analyse", "SRM, Welch / Mann-Whitney / bootstrap, CUPED + CUPAC, mSPRT, BH-Holm, Bayesian hurdle model."),
    ("3  Model", "Bandits and rankers pick the 3-item slate; 8 causal models estimate individual AOV uplift."),
    ("4  Serve", "FastAPI: /recommend-addons, /predict-uplift, /analyze-experiment, /health."),
    ("5  Explore", "Streamlit: 8 tabs, live checkout simulator, worked journeys and scenarios."),
    ("6  Verify", "12 pytest checks, Playwright screenshots, auto-generated README."),
], 0.6, 1.6, 12.1, 2.6, gap=0.26, size=13)
rows = [["Step", "Headline metric", "Value"],
        ["Simulate", "calibrated AOV control → treatment", f"${A['control']['aov']:.2f} → ${A['treatment']['aov']:.2f}"],
        ["Analyse", "Welch AOV difference (95% CI)", f"${FW['aov']['welch']['diff']:.2f} [{FW['aov']['welch']['ci_low']:.2f}, {FW['aov']['welch']['ci_high']:.2f}]"],
        ["Model", "best CATE rank correlation / LinUCB vs static",
         f"{max(m['rank_corr_vs_true_cate'] for m in CM.values()):.2f} / {BD['linucb']['lift_vs_static_pct']:+.0f}%"],
        ["Serve", "p95 latency (budget 15 ms)", f"{RK['latency_ms']['p95']:.1f} ms"],
        ["Verify", "automated checks", "12 passed"]]
table(sl, rows, 0.6, 4.5, 12.1, [1.3, 4.2, 3.0], row_h=0.36, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER])

# ================================================================= Section A: design
divider("1  Hypothesis and design", "What we test, how the data is built, and the seven-stage analysis flow")

sl = content_slide("Hypothesis and mechanism", "A guest's forecast decides which three add-ons appear at checkout")
rows = [["Forecast", "Treatment menu emphasises", "Why"],
        ["Rain / thunderstorms", "Thermal spa, in-room dining, sauna, late checkout + movie", "indoor plans; outdoor items would be refunded"],
        ["Snow / cold", "Spa, sauna, dining, late checkout", "guests stay in; warm-up demand"],
        ["Sunny / clear", "Excursion, cabana, e-bike / water sports, rooftop lounge", "high intent for outdoor experiences"],
        ["Extreme heat", "Cabana, water sports, dining, spa", "shade and cooling beat long excursions"],
        ["Overcast / mild", "Mixed (small effect)", "weather gives little signal"]]
table(sl, rows, 0.6, 1.55, 12.1, [2.0, 5.2, 4.2], row_h=0.5, size=13, bold_first_col=True, align=[PP_ALIGN.LEFT] * 3)
bullets(sl, [
    ("Control:", "static top-3 menu (Thermal Spa, Signature Dining, Poolside Cabana) for every guest, every forecast."),
    ("Treatment:", "weather-triggered engine: ranker + contextual bandit choose the 3-item slate from the guest's forecast, property, segment and cart."),
    ("Why it should work:", "forecast certainty rises as check-in nears (short lead time), so the menu matches the likely stay."),
], 0.6, 4.85, 12.1, 2.0, 14)

sl = content_slide("Add-on catalog", "Eight add-ons: four for fair weather, four for rain and cold")
rows = [["Add-on", "Price", "Type", "Margin", "In static menu"]] + [
    [it["name"], f"${it['price']}", it["kind"], f"{D.MARGIN[it['id']]:.0%}", "yes" if it["id"] in D.STATIC_MENU else "-"] for it in D.CATALOG]
table(sl, rows, 0.6, 1.55, 7.4, [4.2, 0.8, 1.0, 0.9, 1.3], row_h=0.5, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
hbar(sl, [D.ITEM_NAMES[i].split(" / ")[0].split(" & ")[0] for i in range(D.N_ITEMS)], [float(p) for p in D.PRICES], 8.3, 1.5, 4.5, 4.4,
     [TEAL if D.OUTDOOR[i] else NAVY for i in range(D.N_ITEMS)], "$0", 10)
text(sl, "Price per add-on (teal = outdoor, navy = indoor)", 8.3, 5.95, 4.5, 0.3, 11, False, MUTED)
callout(sl, "The static menu is two indoor items plus one outdoor item, so it fits rain reasonably but is a poor match for sun and heat.", 0.6, 6.2, 7.4, 0.7, size=12)

sl = content_slide("Experiment design and data", "100,000 randomised sessions, calibrated to the benchmark targets")
t = S["targets"]
rows = [["Metric", "Target (C → T)", "Achieved (C → T)"],
        ["AOV (completed orders)", f"${t['aov']['control']:.2f} → ${t['aov']['treatment']:.2f}", f"${A['control']['aov']:.2f} → ${A['treatment']['aov']:.2f}"],
        ["Ancillary revenue / order", f"${t['ancillary_revenue']['control']:.2f} → ${t['ancillary_revenue']['treatment']:.2f}", f"${A['control']['ancillary_revenue_per_order']:.2f} → ${A['treatment']['ancillary_revenue_per_order']:.2f}"],
        ["Attach rate", f"{t['attach_rate']['control']:.1%} → {t['attach_rate']['treatment']:.1%}", f"{A['control']['attach_rate']:.1%} → {A['treatment']['attach_rate']:.1%}"],
        ["Checkout completion", f"~{t['checkout_completed']:.1%} both arms", f"{A['control']['checkout_completion_rate']:.1%} → {A['treatment']['checkout_completion_rate']:.1%}"],
        ["On-site refund (of attached)", f"{t['refund_rate']['control']:.1%} → {t['refund_rate']['treatment']:.1%}", f"{A['control']['refund_rate_of_attached']:.1%} → {A['treatment']['refund_rate_of_attached']:.1%}"]]
table(sl, rows, 0.6, 1.55, 7.2, [2.6, 2.3, 2.3], row_h=0.5, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
bullets(sl, [
    ("Context:", "property type (5), guest segment (5), nights 1-10, cart $180-$2,400, lead time 0-90 days."),
    ("Forecast:", "condition (5), precipitation probability, high temperature 20-102 F, UV 1-11."),
    ("Covariates:", "historical ancillary spend and browse score feed CUPED and CUPAC."),
    ("Assignment:", f"50/50; control {S['srm']['n_control']:,} / treatment {S['srm']['n_treatment']:,}."),
], 8.1, 1.55, 4.7, 3.6, 13)
callout(sl, "Calibration is solved, not discovered: the +12.4% AOV is built in so that every method can be checked against known truth.", 0.6, 5.0, 12.1, 0.8, size=14)
text(sl, "Per-arm logistic intercepts hit attach and refund targets; spend and cart scalars make AOV exact. AOV is measured over completed checkouts; refund rate over attached, completed orders.", 0.6, 6.0, 12.1, 0.8, 12, False, MUTED)

sl = content_slide("Seven-stage analysis flow", "Each stage answers one question and produces its own metrics")
sm = {s["stage"]: s for s in next(iter(TR.values()))["stages"]}
flow_row(sl, [
    ("1 Data & SRM", f"{S['n_sessions']:,} sessions\nSRM p = {S['srm']['p_value']:.3f}"),
    ("2 Frequentist", f"Welch +${FW['aov']['welch']['diff']:.2f}\n{FW['aov']['welch']['rel_lift']:+.1%}, CI shrink {VR['cupac_xgboost']['ci_width_reduction_pct']:.0f}%"),
    ("3 Bayesian", f"P(T>C) {BAY['p_treatment_better']:.2f}\nE[gain] ${BAY['expected_aov_gain_usd']:.2f}"),
    ("4 Sequential", f"mSPRT day {SEQ['aov']['msprt_stop_day']}\nOBF day {SEQ['aov']['obf_stop_day']}"),
    ("5 Slate", f"ranker NDCG {RK['metrics']['xgb_lambdamart']['ndcg@3']:.2f}\nLinUCB +{BD['linucb']['lift_vs_static_pct']:.0f}%"),
    ("6 Causal ML", f"rank corr up to {max(m['rank_corr_vs_true_cate'] for m in CM.values()):.2f}\n8 models"),
    ("7 Decision", "SHIP\nguardrails OK"),
], 0.6, 1.5, 12.1, 1.9, gap=0.2, size=11.5, title_size=12)
rows = [["Stage", "Question", "Methods", "Output"],
        ["1", "Is the data trustworthy?", "SRM chi-square", "go / no-go"],
        ["2", "Is the AOV lift real and tight?", "Welch, Mann-Whitney, GPU bootstrap, CUPED, CUPAC, BH-Holm", "lift, CI, adjusted CI"],
        ["3", "How sure, and what is the downside?", "hurdle LogNormal MC, Pyro hierarchical", "P(T>C), expected loss, HDI"],
        ["4", "Can we stop early?", "mSPRT, O'Brien-Fleming", "always-valid p, stop day"],
        ["5", "Which 3 add-ons per guest?", "LinUCB, Thompson, neural bandit, LambdaMART, two-tower", "slate, $/checkout, NDCG"],
        ["6", "Who benefits most?", "S/T/X/R, LinearDML, Causal Forest, TARNet, DragonNet", "CATE, Qini, policy value"],
        ["7", "Ship or hold?", "guardrails + incremental revenue", "decision per segment"]]
table(sl, rows, 0.6, 3.65, 12.1, [0.6, 3.0, 5.6, 2.9], row_h=0.38, size=11, align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])

# ================================================================= Section B: overall metrics
divider("2  Overall metrics", "Primary KPI, attach, completion and refund guardrails, and where the lift comes from")

sl = content_slide("Overall metrics", f"AOV ${A['control']['aov']:.2f} → ${A['treatment']['aov']:.2f}: +12.4% with the guardrails intact")
for i, (v, l, c, s_) in enumerate([
        (f"{L['aov']['rel']:+.1%}", "AOV", TEAL, f"+${L['aov']['abs']:.2f} per order"),
        (f"{L['attach_rate']['rel']:+.1%}", "Attach rate", TEAL, f"{A['control']['attach_rate']:.1%} → {A['treatment']['attach_rate']:.1%}"),
        (f"{L['ancillary_revenue_per_order']['rel']:+.0%}", "Ancillary revenue", TEAL, f"${A['control']['ancillary_revenue_per_order']:.2f} → ${A['treatment']['ancillary_revenue_per_order']:.2f}"),
        (f"{L['net_margin_per_order']['rel']:+.0%}", "Net margin / order", GREEN, f"${A['control']['net_margin_per_order']:.2f} → ${A['treatment']['net_margin_per_order']:.2f}")]):
    stat(sl, 0.6 + i * 3.08, 1.5, 2.9, 1.4, v, l, c, s_)
rows = [["Metric", "Control", "Treatment", "Lift", "p-value"],
        ["AOV (primary)", f"${A['control']['aov']:.2f}", f"${A['treatment']['aov']:.2f}", f"{L['aov']['rel']:+.1%}", fmt_p(FW['aov']['welch']['p_value'])],
        ["Attach rate", f"{A['control']['attach_rate']:.1%}", f"{A['treatment']['attach_rate']:.1%}", f"{L['attach_rate']['rel']:+.1%}", fmt_p(FW['ancillary_attach']['p_value'])],
        ["Ancillary revenue / order", f"${A['control']['ancillary_revenue_per_order']:.2f}", f"${A['treatment']['ancillary_revenue_per_order']:.2f}", f"{L['ancillary_revenue_per_order']['rel']:+.0%}", fmt_p(FW['ancillary_revenue']['welch']['p_value'])],
        ["Revenue per session", f"${A['control']['revenue_per_session']:.2f}", f"${A['treatment']['revenue_per_session']:.2f}", f"{L['revenue_per_session']['rel']:+.1%}", "-"],
        ["Checkout completion (guardrail)", pct(A['control']['checkout_completion_rate'], 1), pct(A['treatment']['checkout_completion_rate'], 1), f"{L['checkout_completion_rate']['abs'] * 100:+.2f} pp", f"{FW['checkout_completion']['p_value']:.2f}"],
        ["On-site refunds of attached (guardrail)", pct(A['control']['refund_rate_of_attached'], 1), pct(A['treatment']['refund_rate_of_attached'], 1), f"{L['refund_rate_of_attached']['abs'] * 100:+.1f} pp", fmt_p(FW['refund_rate']['p_value'])]]
table(sl, rows, 0.6, 3.15, 12.1, [3.6, 1.6, 1.6, 1.4, 1.5], row_h=0.44, size=12.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4, highlight=[1])
text(sl, f"{A['control']['n_orders']:,} control and {A['treatment']['n_orders']:,} treatment completed orders. AOV is over completed checkouts; refund rate over attached, completed orders.", 0.6, 6.35, 12.1, 0.5, 12, False, MUTED)

sl = content_slide("Guardrails", "No checkout friction, and refunds fall by more than half")
colbar(sl, ["Checkout completion (%)", "Attach rate (%)", "On-site refunds of attached (%)"],
       [("Control (static)", [100 * A["control"]["checkout_completion_rate"], 100 * A["control"]["attach_rate"], 100 * A["control"]["refund_rate_of_attached"]]),
        ("Treatment (weather)", [100 * A["treatment"]["checkout_completion_rate"], 100 * A["treatment"]["attach_rate"], 100 * A["treatment"]["refund_rate_of_attached"]])],
       0.6, 1.5, 7.2, 4.6, [GREY, TEAL], "0.0", 12)
g = S["guardrails"]
rows = [["Guardrail", "Delta", "Threshold", "Status"],
        ["Checkout completion", f"{g['checkout_completion_rate']['delta'] * 100:+.2f} pp", f">= {g['checkout_completion_rate']['threshold'] * 100:+.1f} pp", "OK" if not g['checkout_completion_rate']['breached'] else "BREACH"],
        ["Refund rate (attached)", f"{g['refund_rate_of_attached']['delta'] * 100:+.2f} pp", "<= 0 pp", "OK" if not g['refund_rate_of_attached']['breached'] else "BREACH"]]
table(sl, rows, 8.1, 1.6, 4.7, [2.0, 1.1, 1.1, 0.9], row_h=0.5, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
bullets(sl, [f"Bayesian: P(completion drop > 0.5 pp) = {BAY['guardrails']['checkout_completion_delta']['p_drop_gt_half_pp']:.0%}; refund fall is certain (P = {BAY['guardrails']['refund_rate_delta']['p_refund_lower']:.2f}).",
             "Refunds fall because outdoor items stop being sold into thunderstorms.",
             "Completion is arm-independent by design (about 84.2%), so any real friction would show here."], 8.1, 3.4, 4.7, 3.0, 13)
callout(sl, "Both guardrails pass: treatment is safe to ship.", 0.6, 6.25, 7.2, 0.6, RGBColor(0xDC, 0xF5, 0xE4), NAVY, 14)

sl = content_slide("Where the lift comes from", "Rain and snow gain most; overcast gains least")
bw = pd.DataFrame(S["aov_by_weather"]).set_index("forecast_condition").loc[W_ORDER]
colbar(sl, [WX(c) for c in bw.index], [("Static menu", [float(v) for v in bw.aov_control]), ("Weather-triggered", [float(v) for v in bw.aov_treatment])],
       0.6, 1.5, 7.4, 4.0, [GREY, TEAL], "$0", 11)
hbar(sl, [WX(c) for c in bw.index], [float(100 * v) for v in bw.rel_lift], 8.3, 1.5, 4.5, 3.4, [TEAL] * 5, '0.0"%"', 11)
text(sl, "Relative AOV lift by forecast", 8.3, 4.95, 4.5, 0.3, 11, False, MUTED)
callout(sl, "Control AOV is flat across forecasts ($273-$281) while treatment AOV follows how well the slate fits the weather: matching the forecast is the whole effect.", 8.3, 5.35, 4.5, 1.5, size=12)

sl = content_slide("Where the lift comes from", "By property type and guest segment")
bp = pd.DataFrame(S["aov_by_property"]).set_index("property_type")
bs = pd.DataFrame(S["aov_by_segment"]).set_index("guest_segment")
text(sl, "Relative AOV lift by property type", 0.6, 1.45, 6, 0.3, 13, True, NAVY)
hbar(sl, list(bp.index), [float(100 * v) for v in bp.rel_lift], 0.6, 1.8, 6.0, 3.2, [TEAL] * 5, '0.0"%"', 11)
text(sl, "Relative AOV lift by guest segment", 6.9, 1.45, 6, 0.3, 13, True, NAVY)
hbar(sl, list(bs.index), [float(100 * v) for v in bs.rel_lift], 6.9, 1.8, 5.9, 3.2, [AMBER if i == "Solo Business Traveler" else TEAL for i in bs.index], '0.0"%"', 11)
hbw, hbs = HB["by_weather"], HB["by_segment"]
bullets(sl, [f"Hierarchical Bayes (partial pooling) agrees: weather moves the lift most (tau {HB['pooling']['tau_weather']:.0f}), segment next (tau {HB['pooling']['tau_segment']:.0f}), property least (tau {HB['pooling']['tau_property']:.0f}).",
             f"Solo business travellers gain least (pooled ${hbs['Solo Business Traveler']['mean']:.0f}); wellness seekers most (${hbs['Wellness Seeker']['mean']:.0f}).",
             "All 10 property/weather slices are significant after BH and Holm correction."], 0.6, 5.2, 12.1, 1.7, 13.5)

# ================================================================= Section C: stages
divider("3  Stage-level metrics", "What each analysis stage measured, in the order the flow runs")

sl = content_slide("Stage 1: data and SRM", "The randomisation is clean: no sample-ratio mismatch")
s = S["srm"]
for i, (v, l, c, s_) in enumerate([(f"{s['n_control']:,}", "Control sessions", NAVY, f"{s['n_control'] / S['n_sessions']:.2%}"),
                                   (f"{s['n_treatment']:,}", "Treatment sessions", TEAL, f"{s['n_treatment'] / S['n_sessions']:.2%}"),
                                   (f"{s['chi2']:.2f}", "Chi-square (1 df)", NAVY, "expected 50 / 50"),
                                   (f"p = {s['p_value']:.3f}", "SRM p-value", GREEN, "alert only if p < 0.001")]):
    stat(sl, 0.6 + i * 3.08, 1.55, 2.9, 1.5, v, l, c, s_)
bullets(sl, [("Why it matters:", "a skewed split means assignment is broken (bots, redirects, logging loss) and every downstream result is suspect."),
             ("Result:", "p = %.3f is above the 0.001 alert line, so the test is valid; the API also flags SRM in /analyze-experiment." % s["p_value"]),
             ("Segment checks:", "each worked scenario repeats the SRM check on its own cell (all p > 0.01)."),
             ("Data quality:", f"{A['treatment']['n_orders'] + A['control']['n_orders']:,} completed orders (84.2% of sessions) form the AOV population.")], 0.6, 3.4, 12.1, 3.3, 15)

sl = content_slide("Stage 2: frequentist tests", "Welch, Mann-Whitney and a GPU bootstrap agree on skewed AOV")
w, bsr, mw = FW["aov"]["welch"], FW["aov"]["bootstrap"], FW["aov"]["mann_whitney"]
rows = [["Test", "Estimate", "95% interval", "p / probability"],
        ["Welch t-test (unequal variance)", f"+${w['diff']:.2f} ({w['rel_lift']:+.1%})", f"[{w['ci_low']:.2f}, {w['ci_high']:.2f}]", fmt_p(w["p_value"])],
        [f"Percentile bootstrap ({bsr['n_resamples']:,} resamples, CUDA)", f"+${bsr['diff_mean']:.2f} ({bsr['rel_lift_mean']:+.1%})", f"[{bsr['diff_ci'][0]:.2f}, {bsr['diff_ci'][1]:.2f}]", f"P(>0) = {bsr['prob_gt_zero']:.3f}"],
        ["Mann-Whitney U (rank based)", f"P(superiority) = {mw['prob_superiority']:.3f}", f"median ${mw['median_control']:.0f} → ${mw['median_treatment']:.0f}", fmt_p(mw["p_value"])],
        ["Two-proportion z: attach", f"{FW['ancillary_attach']['abs_lift'] * 100:+.1f} pp ({FW['ancillary_attach']['rel_lift']:+.1%})", f"[{FW['ancillary_attach']['ci_low'] * 100:+.1f}, {FW['ancillary_attach']['ci_high'] * 100:+.1f}] pp", fmt_p(FW["ancillary_attach"]["p_value"])],
        ["Two-proportion z: completion", f"{FW['checkout_completion']['abs_lift'] * 100:+.2f} pp", f"[{FW['checkout_completion']['ci_low'] * 100:+.2f}, {FW['checkout_completion']['ci_high'] * 100:+.2f}] pp", f"{FW['checkout_completion']['p_value']:.2f}"],
        ["Two-proportion z: refunds", f"{FW['refund_rate']['abs_lift'] * 100:+.1f} pp", f"[{FW['refund_rate']['ci_low'] * 100:+.1f}, {FW['refund_rate']['ci_high'] * 100:+.1f}] pp", fmt_p(FW["refund_rate"]["p_value"])]]
table(sl, rows, 0.6, 1.55, 12.1, [4.4, 2.8, 2.6, 2.3], row_h=0.46, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
picture(sl, PLOTS / "aov_distribution.png", 0.6, 4.95, 4.1, 1.95)
bullets(sl, [f"AOV is right-skewed (skew {FW['aov']['skew_control']:.1f} control, {FW['aov']['skew_treatment']:.1f} treatment): long tail from suite upgrades.",
             "The mean-based and rank-based tests tell the same story, so the result does not hinge on outliers.",
             "Welch and the bootstrap give almost identical intervals at this sample size."], 4.95, 5.0, 7.8, 1.9, 13)

sl = content_slide("Stage 2: variance reduction", f"CUPED and CUPAC shrink the AOV confidence interval by about {VR['cupac_xgboost']['ci_width_reduction_pct']:.0f}%")
names = [("naive", "Naive"), ("cuped", "CUPED (cart value)"), ("cupac_xgboost", "CUPAC XGBoost (GPU)"), ("cupac_lightgbm", "CUPAC LightGBM")]
hbar(sl, [n for _, n in names], [VR[k]["ci_width"] for k, _ in names], 0.6, 1.5, 6.6, 3.6, [GREY, TEAL, DEEP, DEEP], '"$"0.00', 12)
text(sl, "95% CI width of the AOV difference ($)", 0.6, 5.1, 6.6, 0.3, 11, False, MUTED)
rows = [["Method", "Corr with Y", "Variance cut", "CI width cut"]] + [
    [n, "-" if k == "naive" else f"{VR[k]['corr_with_y']:.2f}", "-" if k == "naive" else f"{VR[k]['variance_reduction_pct']:.1f}%",
     "-" if k == "naive" else f"{VR[k]['ci_width_reduction_pct']:.1f}%"] for k, n in names]
table(sl, rows, 7.5, 1.6, 5.3, [2.3, 1.0, 1.0, 1.0], row_h=0.5, size=11.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
bullets(sl, ["CUPED removes the part of AOV explained by pre-checkout cart value: theta = Cov(Y,X) / Var(X).",
             "CUPAC replaces X by a cross-fitted ML prediction of AOV from pre-treatment features (5 folds, no leakage).",
             "The treatment effect is unchanged (all about $34); only its uncertainty shrinks."], 7.5, 4.3, 5.3, 2.6, 12.5)
callout(sl, "Same decision with about 30% fewer guests needed, because variance falls by roughly half.", 0.6, 5.6, 6.6, 0.9, size=13)

sl = content_slide("Stage 3: sequential monitoring", "mSPRT and O'Brien-Fleming let us peek daily without inflating false positives")
look = pd.DataFrame(SEQ["aov"]["looks"])
linechart(sl, [str(d) for d in look.day], [("CS lower", [float(v) for v in look.cs_low]), ("AOV difference", [float(v) for v in look["diff"]]),
                                            ("CS upper", [float(v) for v in look.cs_high])], 0.6, 1.5, 7.0, 3.9, [GREY, TEAL, GREY], 10, '"$"0')
text(sl, "Daily AOV difference with the always-valid mSPRT 95% confidence sequence (x = day)", 0.6, 5.4, 7.0, 0.3, 11, False, MUTED)
aa = SEQ["aa_type1"]
rows = [["Rule", "Stop day", "A/A false-positive rate"],
        ["Naive peeking (z at each look)", "-", f"{aa['naive_peeking']:.1%}"],
        ["mSPRT (always-valid p)", str(SEQ["aov"]["msprt_stop_day"]), f"{aa['msprt']:.1%}"],
        ["O'Brien-Fleming boundary", str(SEQ["aov"]["obf_stop_day"]), f"{aa['obf']:.1%}"]]
table(sl, rows, 7.9, 1.6, 4.9, [2.5, 0.9, 1.5], row_h=0.5, size=11.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 2)
bullets(sl, [f"Both rules stop on day {SEQ['aov']['msprt_stop_day']}: the effect is large relative to noise.",
             f"Peeking with an ordinary z-test would declare a false win in {aa['naive_peeking']:.0%} of A/A tests; mSPRT holds {aa['msprt']:.1%}.",
             "This mirrors Optimizely's Stats Engine: always-valid p-values and confidence sequences."], 7.9, 3.8, 4.9, 3.0, 12.5)

sl = content_slide("Stage 2: multiple testing", "The lift survives correction across weather conditions and property types")
mt = pd.DataFrame(MT["table"])
sub = mt[mt.family.isin(["weather", "property"])]
rows = [["Slice", "n", "AOV C → T", "Lift", "p (Holm)", "BH", "Holm"]]
for _, r in sub.iterrows():
    rows.append([f"{r.family}: {WX(r.level)}", f"{int(r.n):,}", f"${r.aov_control:.0f} → ${r.aov_treatment:.0f}", f"{r.rel_lift:+.1%}",
                 fmt_p(r.p_holm), "yes" if r.reject_bh else "no", "yes" if r.reject_holm else "no"])
table(sl, rows, 0.6, 1.5, 8.2, [3.0, 0.9, 1.7, 0.9, 1.0, 0.6, 0.7], row_h=0.4, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 6)
for i, (v, l, c, s_) in enumerate([(f"{MT['n_tests']}", "Tests (3 families)", NAVY, "weather, property, weather x property"),
                                   (f"{MT['n_reject_bh']} / {MT['n_reject_holm']}", "BH / Holm rejections", GREEN, f"raw p<0.05: {MT['n_reject_raw']}")]):
    stat(sl, 9.1, 1.5 + i * 1.6, 3.7, 1.45, v, l, c, s_)
bullets(sl, ["BH controls the false-discovery rate; Holm controls the family-wise error rate (stricter).",
             "Correction is applied within each family, so the 22 weather x property cells do not dilute the 10 headline slices."], 9.1, 4.8, 3.7, 2.0, 12.5)

sl = content_slide("Stage 3: Bayesian revenue model", "Two-part hurdle model: P(attach) x spend, simulated on the GPU")
bg = BAY["guardrails"]
for i, (v, l, c, s_) in enumerate([(f"{BAY['p_treatment_better']:.4f}", "P(Weather > Static)", GREEN, f"{BAY['n_draws']:,} posterior draws"),
                                   (f"${BAY['expected_aov_gain_usd']:.2f}", "Expected AOV gain", TEAL, f"relative {BAY['expected_rel_lift']:+.1%}"),
                                   (f"[{BAY['hdi95_gain_usd'][0]:.1f}, {BAY['hdi95_gain_usd'][1]:.1f}]", "95% HDI of gain ($)", NAVY, "shortest interval"),
                                   (f"${BAY['expected_loss_ship_treatment_usd']:.3f}", "Expected loss if shipped", GREEN, f"if kept: ${BAY['expected_loss_keep_control_usd']:.2f}")]):
    stat(sl, 0.6 + i * 3.08, 1.5, 2.9, 1.45, v, l, c, s_)
picture(sl, PLOTS / "bayesian_posteriors.png", 0.6, 3.2, 7.0, 3.5)
bullets(sl, [("Hurdle:", "attach ~ Beta; spend given attach ~ LogNormal (Normal-Inverse-Gamma posterior); base cart ~ Normal."),
             ("Decision metric:", "expected loss, the dollars given up by choosing wrongly, is $0.00 for shipping and $34 for keeping control."),
             ("Guardrails:", f"completion delta {bg['checkout_completion_delta']['mean'] * 100:+.2f} pp (HDI includes 0); refund delta {bg['refund_rate_delta']['mean'] * 100:+.1f} pp."),
             ("Agreement:", "posterior gain matches the frequentist estimate to the cent.")], 7.9, 3.2, 4.9, 3.6, 12.5)

sl = content_slide("Stage 3: hierarchical Bayes", "Partial pooling stabilises small cells: weather moves the lift most")
hw = pd.DataFrame(HB["by_weather"]).T.loc[W_ORDER]
colbar(sl, [WX(c) for c in hw.index], [("Posterior mean lift ($)", [float(v) for v in hw["mean"]])], 0.6, 1.5, 6.0, 3.3, [TEAL], '"$"0', 11, legend=False)
text(sl, f"Lift by forecast (posterior mean $, {HB['n_cells']} observed cells, Pyro SVI on {HB['device']})", 0.6, 4.8, 6.0, 0.3, 11, False, MUTED)
picture(sl, PLOTS / "hierarchical_weather_heatmap.png", 6.9, 1.5, 5.9, 3.3)
rows = [["Factor", "Pooling scale (tau)", "Reading"],
        ["Weather", f"{HB['pooling']['tau_weather']:.1f}", "largest driver"],
        ["Guest segment", f"{HB['pooling']['tau_segment']:.1f}", "moderate"],
        ["Property type", f"{HB['pooling']['tau_property']:.1f}", "nearly flat after weather"],
        ["Cell residual", f"{HB['pooling']['tau_cell']:.1f}", "noise + interactions"]]
table(sl, rows, 0.6, 5.1, 6.0, [2.0, 2.0, 2.0], row_h=0.32, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
bullets(sl, ["Small cells (for example rain x boutique spa x solo business) borrow strength from the factor means instead of overfitting.",
             "Rain and snow have the highest pooled lift; overcast is lowest, matching the frequentist split."], 6.9, 5.0, 5.9, 1.9, 12.5)

# ================================================================= Section D: models and comparison
divider("4  Models and comparison", "Every model in the flow, compared on the metrics that matter at its stage")

sl = content_slide("Model inventory", "Twenty-six methods across seven stages, almost all GPU-accelerated")
rows = [["Stage", "Model / method", "Family", "Hardware", "Purpose"],
        ["2", "Welch t, Mann-Whitney U, two-proportion z", "classical tests", "CPU", "significance of AOV, attach, refund"],
        ["2", "Percentile bootstrap (10,000)", "resampling", "CUDA (PyTorch)", "skew-robust AOV CI"],
        ["2", "CUPED; CUPAC-XGBoost; CUPAC-LightGBM", "variance reduction", "CUDA; GPU XGB; CPU", "tighter CI"],
        ["2", "Benjamini-Hochberg; Holm-Bonferroni", "multiple testing", "CPU", "slice-level claims"],
        ["3", "Hurdle LogNormal Monte Carlo; Pyro hierarchical", "Bayesian", "CUDA", "P(T>C), expected loss, pooled lift"],
        ["4", "mSPRT; O'Brien-Fleming", "sequential", "CPU", "safe early stopping"],
        ["5", "LinUCB; Thompson; neural bandit", "contextual bandits", "CUDA (batched solve)", "choose the 3-item slate"],
        ["5", "XGBoost LambdaMART; two-tower; refund classifier", "learning-to-rank", "GPU XGB; CUDA", "rank 8 add-ons, refund-aware"],
        ["6", "S, T, X, R learners", "meta-learners", "GPU XGBoost", "individual AOV uplift"],
        ["6", "LinearDML; CausalForestDML", "double ML (EconML)", "GPU XGB nuisances", "orthogonalised CATE"],
        ["6", "TARNet; DragonNet", "deep uplift", "CUDA (PyTorch)", "neural CATE heads"]]
table(sl, rows, 0.6, 1.5, 12.1, [0.6, 4.4, 2.0, 2.2, 3.4], row_h=0.42, size=10.5, align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])
text(sl, f"Hardware this run: {HW.get('gpu_name', 'CPU')} ({HW.get('gpu_mem_gb')} GB), torch {HW.get('torch')}, XGBoost, LightGBM, CatBoost available; cupy / cuml optional (not installed).", 0.6, 6.7, 12.1, 0.3, 11, False, MUTED)

sl = content_slide("Same question, many methods", "Every estimator lands near $33-$36; the spread is model error")
est = [("Welch t", FW["aov"]["welch"]["diff"], GREY), ("Bootstrap", FW["aov"]["bootstrap"]["diff_mean"], GREY),
       ("CUPED", VR["cuped"]["ate"], TEAL), ("CUPAC XGBoost", VR["cupac_xgboost"]["ate"], TEAL), ("CUPAC LightGBM", VR["cupac_lightgbm"]["ate"], TEAL),
       ("Bayesian hurdle", BAY["expected_aov_gain_usd"], DEEP)] + [(LABEL[k] + " (mean CATE)", CM[k]["mean_cate"], NAVY) for k in LABEL] + [("Simulator truth (mean CATE)", TRUE_ATE, AMBER)]
hbar(sl, [e[0] for e in est], [float(e[1]) for e in est], 0.6, 1.45, 7.6, 5.3, [e[2] for e in est], '"$"0.00', 10.5)
bullets(sl, [("Design-based estimators", "(Welch, bootstrap, CUPED, CUPAC, Bayes) estimate the realised A/B difference: $34.20 by construction."),
             ("Causal models", "average their individual predictions; they agree within about $2 of the realised effect."),
             ("Simulator truth", f"is the mean of known individual effects (${TRUE_ATE:.2f}), which differs from the realised difference by sampling noise."),
             ("Takeaway:", "the aggregate answer is robust; the models differ in how well they rank individuals (next slides).")], 8.5, 1.55, 4.3, 5.2, 13)

sl = content_slide("Causal ML comparison", "TARNet and DragonNet rank individual uplift best; DML trees lag")
order = sorted(CM, key=lambda k: -CM[k]["rank_corr_vs_true_cate"])
rows = [["Model", "Family", "Rank corr", "RMSE ($)", "Qini coef.", "Policy value ($)", "% treated"]]
for k in order:
    m = CM[k]
    rows.append([LABEL[k], FAMILY[k], f"{m['rank_corr_vs_true_cate']:.3f}", f"{m['rmse_vs_true_cate']:.1f}", f"{m['qini_coefficient'] / 1e3:,.0f}k", f"{m['policy_value_usd']:.2f}", f"{m['pct_treated']:.0%}"])
rows.append(["Oracle (true CATE)", "-", "1.000", "0.0", "-", f"{ORACLE_PV:.2f}", "-"])
rows.append(["Constant-ATE baseline", "-", "0.000", f"{BASE_RMSE:.1f}", "-", "-", "100%"])
table(sl, rows, 0.6, 1.5, 12.1, [2.2, 2.9, 1.1, 1.1, 1.3, 1.5, 1.0], row_h=0.36, size=10.5, bold_first_col=True, highlight=[1, 2],
      align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 5)
bullets(sl, [f"Best rank correlation: {LABEL[order[0]]} ({CM[order[0]]['rank_corr_vs_true_cate']:.3f}); best RMSE: {LABEL[min(CM, key=lambda k: CM[k]['rmse_vs_true_cate'])]} (${min(m['rmse_vs_true_cate'] for m in CM.values()):.1f}).",
             f"Every model beats the constant-effect baseline (RMSE ${BASE_RMSE:.1f}) only modestly: individual effects are hard to recover from noisy AOV.",
             "Rank correlation matters most for targeting; RMSE matters for dollar forecasts."], 0.6, 5.75, 12.1, 1.2, 12)

sl = content_slide("Causal ML comparison", "Predicted vs true uplift by forecast and segment (X-learner) and the Qini curves")
picture(sl, PLOTS / "cate_by_weather_segment.png", 0.6, 1.5, 6.4, 2.6)
picture(sl, PLOTS / "qini.png", 7.2, 1.45, 5.6, 3.5)
rows = [["Model", "Mean CATE ($)", "AUUC (x1e6)", "Qini (x1e3)"]] + [
    [LABEL[k], f"{CM[k]['mean_cate']:.2f}", f"{CM[k]['auuc'] / 1e6:.2f}", f"{CM[k]['qini_coefficient'] / 1e3:,.0f}"] for k in order]
table(sl, rows, 0.6, 4.3, 6.4, [2.4, 1.4, 1.3, 1.3], row_h=0.28, size=9.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
bullets(sl, ["Models separate rain / snow (high uplift) from overcast (low) correctly, which is the targeting signal that matters.",
             "Deep nets edge ahead because the effect is a smooth function of weather and segment affinities.",
             "Meta-learners are close behind and far cheaper to serve (CPU predict, joblib bundle)."], 7.2, 5.1, 5.6, 1.8, 12)

sl = content_slide("Bandit comparison", "Bandits learn the weather-to-add-on mapping and approach the oracle")
pols = ["random", "static", "neural", "linucb", "thompson", "oracle"]
hbar(sl, [POLICY_LABEL[p] for p in pols], [BD[p]["mean_expected_reward_last20pct"] for p in pols], 0.6, 1.5, 6.4, 3.6,
     [GREY, GREY, AMBER, TEAL, TEAL, NAVY], '"$"0.0', 12)
text(sl, "Expected net revenue per checkout, last 20% of 80,000 rounds ($)", 0.6, 5.1, 6.4, 0.3, 11, False, MUTED)
rows = [["Policy", "$ / checkout", "vs static", "Regret ($k)", "% of oracle"]] + [
    [POLICY_LABEL[p], f"{BD[p]['mean_expected_reward_last20pct']:.2f}", f"{BD[p]['lift_vs_static_pct']:+.0f}%", f"{BD[p]['final_cumulative_regret'] / 1e3:,.0f}",
     f"{BD[p]['mean_expected_reward_last20pct'] / BD['oracle']['mean_expected_reward_last20pct']:.0%}"] for p in pols]
table(sl, rows, 7.3, 1.55, 5.5, [2.2, 1.1, 0.9, 1.0, 1.0], row_h=0.4, size=11, bold_first_col=True, highlight=[4, 5], align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
bullets(sl, ["Reward = P(attach) x spend x (1 - P(refund)) - lambda x P(refund); lambda = $60 prices refund risk.",
             "Thompson and LinUCB are near-equal; the neural bandit needs more rounds to settle.",
             "Learned slates are weather-correct: rain → dining, sauna, spa; sun → excursion, cabana, water sports."], 7.3, 4.75, 5.5, 2.2, 12)
callout(sl, "Cumulative regret curves are on the Bandits & Ranker dashboard tab; the oracle has zero regret by definition.", 0.6, 5.6, 6.4, 0.9, size=12)

sl = content_slide("Ranker comparison", "Learned rankers lift expected slate value by 80%+ over the static menu")
rks = ["random", "static_menu", "xgb_lambdamart", "two_tower", "multi_objective", "oracle"]
rows = [["Ranker", "NDCG@3", "Slate value ($)", "vs static", "Purchases in top-3"]] + [
    [RANK_LABEL[k], f"{RK['metrics'][k]['ndcg@3']:.3f}", f"{RK['metrics'][k]['expected_slate_value_usd']:.2f}",
     f"{RK['metrics'][k]['value_lift_vs_static_pct']:+.0f}%", f"{RK['metrics'][k]['expected_purchases_in_top3']:.2f}"] for k in rks]
table(sl, rows, 0.6, 1.5, 7.6, [3.2, 0.9, 1.3, 0.9, 1.4], row_h=0.44, size=11.5, bold_first_col=True, highlight=[3, 4], align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
hbar(sl, [RANK_LABEL[k].split(" (")[0] for k in rks], [RK["metrics"][k]["ndcg@3"] for k in rks], 8.5, 1.45, 4.3, 3.2, [GREY, GREY, TEAL, TEAL, DEEP, NAVY], "0.000", 10.5)
text(sl, "NDCG@3 (higher is better)", 8.5, 4.65, 4.3, 0.3, 11, False, MUTED)
lat = RK["latency_ms"]
bullets(sl, [f"Trained on {RK['n_train_sessions']:,} simulated impression logs, tested on {RK['n_test_sessions']:,} (full-information outcomes).",
             "LambdaMART wins NDCG@3; the two-tower wins slate value; the multi-objective score trades a little revenue for lower refund risk.",
             f"Serving latency: mean {lat['mean']:.1f} ms, p95 {lat['p95']:.1f} ms, p99 {lat['p99']:.1f} ms (budget 15 ms)."], 0.6, 4.85, 7.6, 2.0, 12.5)
callout(sl, "NDCG is relative to a noisy impression log, so the oracle is close, not perfect: guests have idiosyncratic taste no model sees.", 8.5, 5.1, 4.3, 1.7, size=11.5)

sl = content_slide("Model comparison across the flow", "Which model wins at each stage, and on what metric")
bestc = max(CM, key=lambda k: CM[k]["rank_corr_vs_true_cate"])
bestr = min(CM, key=lambda k: CM[k]["rmse_vs_true_cate"])
rows = [["Stage", "Candidates", "Metric", "Winner", "Result", "Runner-up / note"],
        ["2 Effect size", "Welch, bootstrap, CUPED, CUPAC, Bayes", "estimate ($)", "all agree", f"${FW['aov']['welch']['diff']:.2f}", "differences < $0.3"],
        ["2 CI tightness", "naive, CUPED, CUPAC-XGB, CUPAC-LGBM", "CI width cut", "CUPAC-XGBoost", f"-{VR['cupac_xgboost']['ci_width_reduction_pct']:.1f}%", f"CUPED -{VR['cuped']['ci_width_reduction_pct']:.1f}%"],
        ["4 Stopping rule", "naive peek, mSPRT, OBF", "A/A false positives", "mSPRT", f"{SEQ['aa_type1']['msprt']:.1%}", f"OBF {SEQ['aa_type1']['obf']:.1%}; naive {SEQ['aa_type1']['naive_peeking']:.0%}"],
        ["5 Slate (bandit)", "LinUCB, Thompson, neural", "$ / checkout", POLICY_LABEL[max(["linucb", "thompson", "neural"], key=lambda p: BD[p]["mean_expected_reward_last20pct"])].split(" (")[0],
         f"${max(BD[p]['mean_expected_reward_last20pct'] for p in ['linucb', 'thompson', 'neural']):.2f}", f"oracle ${BD['oracle']['mean_expected_reward_last20pct']:.2f}"],
        ["5 Slate (ranker)", "LambdaMART, two-tower, multi-objective", "NDCG@3 / value", "LambdaMART / two-tower", f"{RK['metrics']['xgb_lambdamart']['ndcg@3']:.3f} / ${RK['metrics']['two_tower']['expected_slate_value_usd']:.2f}", "multi-objective: lowest refund risk"],
        ["6 CATE ranking", "S, T, X, R, LinearDML, Forest, TARNet, DragonNet", "rank correlation", LABEL[bestc], f"{CM[bestc]['rank_corr_vs_true_cate']:.3f}", f"DragonNet {CM['dragonnet']['rank_corr_vs_true_cate']:.3f}"],
        ["6 CATE accuracy", "same eight", "RMSE ($)", LABEL[bestr], f"${CM[bestr]['rmse_vs_true_cate']:.1f}", f"baseline ${BASE_RMSE:.1f}"]]
table(sl, rows, 0.6, 1.5, 12.1, [1.5, 3.2, 1.6, 1.8, 1.3, 2.7], row_h=0.58, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
callout(sl, "No single model wins everywhere: use CUPAC for the readout, mSPRT for monitoring, a bandit + ranker for serving, and deep or meta-learners for targeting.", 0.6, 6.25, 12.1, 0.7, size=12.5)

sl = content_slide("Stage-level metrics", "One row per stage: the headline number each method produced")
rows = [["Stage", "Key metric (whole experiment)", "Verdict"]] + [[r["Stage"], r["Key metric"], r["Verdict"]] for r in flow.stage_metrics(S)]
table(sl, rows, 0.6, 1.5, 12.1, [1.9, 8.2, 2.0], row_h=0.46, size=11, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT])

sl = content_slide("Flow-level metrics", "Scenario scorecard: the same seven stages on four booking scenarios")
rows = [["Scenario", "n", "AOV lift", "P(T>C)", "mSPRT day", "Ranker $", "Static $", "CATE / truth", "$ per 1k", "Decision"]]
for t in TR.values():
    c = t["scorecard"]
    rows.append([c["Scenario"], f"{c['n']:,}", c["AOV lift"], c["P(T>C)"], str(c["mSPRT day"]), c["Ranker $/checkout"], c["Static $/checkout"],
                 f"{c['CATE']} / {c['True CATE']}", c["$/1k sessions"], c["Decision"]])
table(sl, rows, 0.6, 1.5, 12.1, [3.3, 0.7, 0.8, 0.8, 0.8, 0.8, 0.8, 1.3, 0.9, 0.9], row_h=0.55, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 9)
bullets(sl, ["Snow / mountain wellness gains most (+28.5%); overcast city business gains least (+6.2%) but is still significant.",
             "Rainy beach is the smallest sample, so its sequential rule needs 12 days and its attach z-test is not significant on its own while AOV is.",
             "Ranker value beats the static menu in every scenario; the X-learner under-predicts the strongest scenarios (shrinkage)."], 0.6, 4.7, 12.1, 2.1, 13.5)

# ================================================================= Section E: story
divider("5  Scenarios as a story", "Following guests and booking scenarios through the Streamlit dashboard")

sl = content_slide("Dashboard story", "The End-to-End Flow tab opens with overall and per-stage metrics")
picture(sl, ASSETS / "story_flow_overview.png", 0.6, 1.45, 8.3, 5.4)
bullets(sl, ["Top table: the six headline metrics, control vs treatment.", "Metric tiles: AOV lift, Bayes P(T>C), CUPAC CI shrink, LinUCB vs static, p95 latency.",
             "Stage table: one row per method with its key number and verdict.", "Below it: Flow A (guest journeys) then Flow B (analysis pipeline)."], 9.2, 1.6, 3.6, 5.0, 13)

jcap = [
    ("Journey 1: a stormy-forecast guest in treatment sees an indoor slate and buys", "Treatment shows spa, dining and late checkout; the guest attaches Thermal Spa ($140), pays $446 and does not ask for a refund. Refund risk for this forecast is only 1.2%."),
    ("Journey 2: same storm in control, a static cabana is sold and refunded", "The static menu includes an outdoor cabana. The guest buys it, then asks for a refund on site; 2.9% of attached control orders in a storm do the same. This is the refund mechanism."),
    ("Journey 3: a sunny-forecast guest in control gets a weak-fit menu", "Spa, dining and cabana is mostly indoor on a sunny day; the guest completes checkout with no add-on, so ancillary revenue is $0."),
    ("Journey 4: a sunny-forecast guest in treatment attaches an outdoor add-on", "The sunny menu shows excursion, cabana and water sports; the guest buys an e-bike pass ($318) and the order reaches $553, well above the $311 average for this forecast."),
    ("Journey 5: a guardrail check, an abandoned checkout in treatment", "About 16% of sessions abandon in both arms: completion is 84.2% for treatment guests with a snow forecast, the same as control, so the new menu adds no friction."),
]
for i, (ttl, cap) in enumerate(jcap, 1):
    sl = content_slide("Flow A: guest checkout journey " + str(i) + " of 5", ttl)
    picture(sl, ASSETS / f"story_journey_{i}.png", 0.6, 1.5, 12.1, 4.55)
    callout(sl, cap, 0.6, 6.15, 12.1, 0.8, size=12)
    notes(sl, "Each box is a stage; green = reached or healthy, red = missed or a guardrail trip. The second line is the arm's population rate for the same forecast.")

sl = content_slide("Flow A: population view", "Across all guests the menu changes what is shown, bought, and refunded")
rows = [["Forecast", "Outdoor items shown C → T", "Attach C → T", "AOV C → T", "Refund of attached C → T"]]
for c in W_ORDER:
    g = DF[DF.forecast_condition == c]
    gc, gt = g[g.variant == 0], g[g.variant == 1]
    out = lambda x: float(D.OUTDOOR[x[["slate_1", "slate_2", "slate_3"]].to_numpy().astype(int)].mean())  # noqa: E731
    dc, dt = gc[gc.checkout_completed == 1], gt[gt.checkout_completed == 1]
    rc = dc[dc.ancillary_attached == 1].ancillary_refunded_onsite.mean()
    rt = dt[dt.ancillary_attached == 1].ancillary_refunded_onsite.mean()
    rows.append([WX(c), f"{out(gc):.0%} → {out(gt):.0%}", f"{gc.ancillary_attached.mean():.1%} → {gt.ancillary_attached.mean():.1%}",
                 f"${dc.total_order_value_usd.mean():.0f} → ${dt.total_order_value_usd.mean():.0f}", f"{rc:.1%} → {rt:.1%}"])
table(sl, rows, 0.6, 1.55, 12.1, [2.0, 2.6, 2.0, 2.0, 2.6], row_h=0.55, size=12.5, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
bullets(sl, ["Control always shows one outdoor item in three (33%); treatment shows almost none in rain and snow and nearly all in sun and heat.",
             "Attach and AOV rise in every forecast; refunds fall most where the static menu was a bad fit (rain).",
             "The five journeys are single draws from these populations."], 0.6, 5.0, 12.1, 1.9, 14)

scap = {
    1: ("Scenario 1: rainy beach weekend, family with kids", "Small cell (801 sessions) but a clear AOV gain; refund rate of attached halves (10.5% to 6.2%) and the ranker lifts slate value from $16 to $21."),
    2: ("Scenario 2: sunny beach getaway, leisure couple", "Big cell (3,281 sessions): significant from day 3; the ranker doubles slate value ($26 to $51) because the static menu is mostly indoor."),
    3: ("Scenario 3: snowed-in mountain lodge, wellness seeker", "The strongest scenario: AOV +28.5% and +$65k per 1,000 sessions; attach doubles (18.4% to 37.6%)."),
    4: ("Scenario 4: overcast city stay, solo business traveler", "The weakest effect (+6.2%) but still a SHIP: weather gives little signal. The ranker still beats static ($14.46 vs $9.54), while LinUCB ($10.76) trails the oracle ($18.01) in this cell."),
}
for i, t in enumerate(TR.values(), 1):
    ttl, cap = scap[i]
    sl = content_slide(f"Flow B: analysis pipeline scenario {i} of 4", ttl)
    picture(sl, ASSETS / f"story_scenario_{i}.png", 0.6, 1.4, 12.1, 1.62)
    rows = [["Stage", "Headline", "Supporting metrics"]]
    for st_ in t["stages"]:
        mets = list(st_["metrics"].items())
        if st_["stage"] == "5 Slate selection":
            md = dict(mets)
            v = lambda k: md[k].rsplit(": ", 1)[-1]  # noqa: E731
            sup = (f"Static {v('Static menu (control)')} · Ranker {v('Ranker top-3')} · LinUCB {v('LinUCB bundle')} · "
                   f"Oracle {v('Oracle bundle (segment truth)')} per checkout")
        else:
            sup = " · ".join(f"{k}: {x}" for k, x in (mets[:3] if st_["stage"] == "7 Decision" else mets[1:4]))
        rows.append([st_["stage"], st_["headline"], sup])
    table(sl, rows, 0.6, 3.1, 12.1, [1.5, 3.1, 7.5], row_h=0.44, size=9.5, bold_first_col=True, align=[PP_ALIGN.LEFT] * 3, header_h=0.3)
    notes(sl, cap)
    text(sl, cap, 0.6, 6.68, 12.1, 0.35, 10.5, False, MUTED, italic=True)

sl = content_slide("Flow B: scorecard", "Four scenarios, one decision rule")
picture(sl, ASSETS / "story_scorecard.png", 0.6, 1.5, 12.1, 3.2)
bullets(sl, ["All four scenarios SHIP: the AOV CI excludes zero and neither guardrail breaches.",
             "Effect size follows the weather signal: snow/rain > sun > overcast.",
             "CATE vs truth gaps show model shrinkage toward the mean, which is normal for held-out individual-effect models.",
             "In production the same stage table would be generated per cohort before any rollout."], 0.6, 4.95, 12.1, 1.9, 14)

sl = content_slide("Live checkout simulator", "Same guest context, two forecasts: the menu follows the weather")
picture(sl, ASSETS / "story_live_rain.png", 0.6, 1.5, 6.0, 4.3)
picture(sl, ASSETS / "story_live_sun.png", 6.8, 1.5, 6.0, 4.3)
text(sl, "Rainy beach weekend (family): indoor slate", 0.6, 5.95, 6.0, 0.3, 12, True, NAVY)
text(sl, "Sunny beach getaway (couple): outdoor slate", 6.8, 5.95, 6.0, 0.3, 12, True, NAVY)
text(sl, "Left card: static control menu. Right card: weather-triggered slate with purchase likelihood and refund risk per item, plus the predicted AOV uplift (X-learner).", 0.6, 6.4, 12.1, 0.5, 12, False, MUTED)

tour = [("story_frequentist", "Dashboard: Frequentist & CUPED", "Tests, bootstrap, CI-width reduction and the BH / Holm slice table.",
         ["Welch, bootstrap and Mann-Whitney in one table.", "CUPED / CUPAC CI shrink 31-32%.", "32 slice tests with BH and Holm flags."]),
        ("story_bayesian", "Dashboard: Bayesian", "P(T>C), expected gain, HDI and the hierarchical weather x property heatmap.",
         ["Posterior of AOV per arm and of the gain.", "Hierarchical pooling by weather, property, segment."]),
        ("story_sequential", "Dashboard: Sequential", "Always-valid monitoring with A/A false-positive rates.",
         ["mSPRT and OBF stop on day 1.", "Naive peeking 17% vs mSPRT 0.5% false positives."]),
        ("story_bandits", "Dashboard: Bandits & Ranker", "Policy comparison, regret curves, ranker NDCG and learned slates by forecast.",
         ["LinUCB / Thompson reach 92-95% of oracle.", "Ranker p95 latency about 3 ms."]),
        ("story_causal", "Dashboard: Causal CATE", "All eight models with rank correlation, RMSE, Qini and policy value.",
         ["TARNet / DragonNet lead on ranking.", "True vs predicted uplift by weather and segment."])]
for img, ttl, sub, pts in tour:
    sl = content_slide("Dashboard tour", ttl)
    picture(sl, ASSETS / f"{img}.png", 0.6, 1.45, 8.6, 5.45)
    text(sl, sub, 9.3, 1.55, 3.5, 1.2, 13, True, NAVY)
    bullets(sl, pts, 9.3, 2.9, 3.5, 3.5, 13)

sl = content_slide("Serving layer", "FastAPI returns a ranked, weather-aware slate in about 4 ms")
picture(sl, ASSETS / "story_api_rain.png", 0.6, 1.5, 4.15, 4.95)
picture(sl, ASSETS / "story_api_sun.png", 4.9, 1.5, 4.15, 4.95)
rows = [["Endpoint", "Purpose"], ["GET /health", "status, CUDA, loaded models"], ["POST /recommend-addons", "top-3 slate, bandit bundle, uplift, latency"],
        ["POST /predict-uplift", "batch AOV CATE + serve flag"], ["POST /analyze-experiment", "SRM, Welch, P(T>C), decision"]]
table(sl, rows, 9.2, 1.55, 3.6, [1.7, 1.9], row_h=0.62, size=10, bold_first_col=True, align=[PP_ALIGN.LEFT] * 2)
text(sl, "Left: stormy beach family (indoor slate). Right: sunny couple (outdoor slate). Each response also carries the bandit bundle, the static menu and a rationale.", 0.6, 6.6, 8.5, 0.4, 10.5, False, MUTED)

# ================================================================= Section F: decision
divider("6  Decision and next steps", "Recommendation, limits of the evidence and what to do next")

sl = content_slide("Recommendation", "Ship the weather-triggered menu to all guests and keep monitoring")
bullets(sl, [("Ship:", f"+${L['aov']['abs']:.2f} per order (+12.4%), +${A['treatment']['revenue_per_session'] - A['control']['revenue_per_session']:.2f} per session, net margin per order +{L['net_margin_per_order']['rel']:.0%}."),
             ("Why safe:", "checkout completion unchanged (p = 0.23) and refunds fall from 4.8% to 1.9%."),
             ("Where it pays most:", "rain and snow forecasts; wellness seekers and leisure couples; beach and boutique-spa properties."),
             ("Where it pays least:", "overcast weather and solo business travellers: keep a static-like mix there."),
             ("Serving:", "ranker + bandit under 15 ms; fall back to the static menu if the forecast feed is unavailable.")], 0.6, 1.55, 7.2, 4.6, 14.5)
rows = [["Monitor after launch", "Alert if"], ["Checkout completion", "drops > 0.5 pp"], ["On-site refund rate", "rises above control"],
        ["Attach rate by forecast", "falls vs baseline"], ["SRM", "p < 0.001"], ["Slate latency p95", "> 15 ms"]]
table(sl, rows, 8.1, 1.6, 4.7, [2.5, 2.2], row_h=0.5, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT] * 2)

sl = content_slide("Limits of the evidence", "What this simulation can and cannot tell us")
bullets(sl, [("Synthetic data:", "the +12.4% is calibrated, not observed. The pipeline is validated; the effect size is an input."),
             ("Self-scored policies:", "bandits and rankers are evaluated on the generator's response surface, so they show how well each recovers it, not real-world lift."),
             ("Forecast as truth:", "the model treats the forecast as given; real forecasts have errors, especially at long lead times."),
             ("CATE accuracy:", f"best rank correlation is {CM[bestc]['rank_corr_vs_true_cate']:.2f}; individual-level predictions are noisy and shrink toward the mean."),
             ("Scope:", "one checkout, one add-on menu; no multi-property carry-over, seasonality or price elasticity."),
             ("Definitions:", "AOV over completed checkouts; refund rate over attached, completed orders.")], 0.6, 1.55, 12.1, 5.0, 14.5)

sl = content_slide("Next steps", "From simulation to a real rollout")
rows = [["Step", "What", "Success measure"],
        ["1", "Replay real checkout logs through the same pipeline (SRM, CUPAC, mSPRT)", "data passes SRM; CUPAC CI shrink > 25%"],
        ["2", "Pilot on two properties (one beach, one mountain) with the forecast API wired in", "AOV CI excludes zero; guardrails held"],
        ["3", "Off-policy evaluation of the bandit on logged slates before turning exploration on", "positive doubly-robust value"],
        ["4", "Add price and inventory constraints to the ranker (cabana capacity, excursion slots)", "no oversell; margin per order up"],
        ["5", "Segment rollout: static-like mix for overcast and solo business travel", "no negative CATE cohorts"],
        ["6", "Quarterly retrain with drift monitoring (forecast accuracy, attach by weather)", "stable NDCG@3 and refund rate"]]
table(sl, rows, 0.6, 1.55, 12.1, [0.6, 7.2, 4.3], row_h=0.62, size=12.5, align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT])

# ================================================================= Appendix
divider("Appendix", "Reference material: structure, data, methods, detailed tables, reproduction", "APPENDIX")

sl = content_slide("Appendix A1", "Repository structure")
tree = ["config/experiment_config.yaml        experiment, catalog, targets, guardrails, GPU flags",
        "data/synthetic_generator.py          CUDA generator (potential outcomes + exact calibration)",
        "src/domain.py, src/simulator.py      affinities; calibrated reward environment",
        "src/utils/                           gpu_backend.py (CUDA detect), metrics.py (AOV, SRM, guardrails)",
        "src/frequentist/                     tests, CUPED/CUPAC, mSPRT/OBF, BH/Holm",
        "src/bayesian/                        revenue_bayesian.py, hierarchical_weather.py",
        "src/bandits/ , src/ranking/          LinUCB, Thompson, neural; LambdaMART, two-tower",
        "src/causal_ml/                       meta_learners, dml_and_forests, deep_uplift",
        "src/evaluation/                      benchmark_runner.py, visualizer.py (300 DPI)",
        "src/flow.py                          worked journeys + 7-stage scenario traces",
        "api/                                 main.py, schemas.py (Pydantic v2)",
        "app/streamlit_app.py                 8-tab dashboard",
        "scripts/                             capture_screenshots.py, update_readme.py",
        "tests/test_pipeline.py               12 checks; run_all.py orchestrates everything",
        "presentation/                        this deck + build scripts"]
rect(sl, 0.6, 1.5, 12.1, 5.3, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
tb = text(sl, tree, 0.85, 1.65, 11.7, 5.0, 12, False, INK)
for p in tb.text_frame.paragraphs:
    for r in p.runs:
        r.font.name = "Consolas"
        r.font.size = Pt(11.5)
    p.space_after = Pt(5)

sl = content_slide("Appendix A2", "Configuration and calibration parameters")
cal = json.loads((ROOT / "data" / "calibration.json").read_text())
rows = [["Parameter", "Value", "Role"],
        ["n_sessions / seed / days", "100,000 / 42 / 14", "size and reproducibility"],
        ["attach slope (beta)", f"{cal['beta']:.3f}", "weights slate quality in attach logit"],
        ["attach intercept", f"{cal['a_attach']:.3f}", "solved to hit 18.5% control attach"],
        ["refund slope (gamma)", f"{cal['refund_gamma']:.1f}", "log-odds per unit weather mismatch"],
        ["refund intercepts (C / T)", f"{cal['refund_intercept']['control']:.2f} / {cal['refund_intercept']['treatment']:.2f}", "hit 4.8% and 1.9%"],
        ["spend scalars (C / T)", f"{cal['spend_scalar']['control']:.2f} / {cal['spend_scalar']['treatment']:.2f}", "exact ancillary revenue"],
        ["cart scalars (C / T)", f"{cal['cart_scalar']['control']:.1f} / {cal['cart_scalar']['treatment']:.1f}", "base cart mean $254.40"],
        ["redemption rho", f"{cal['rho']}", "share of bundle value redeemed"],
        ["lambda (refund penalty)", "$60", "ranker / bandit reward"],
        ["bootstrap / MC draws", "10,000 / 2,000,000", "GPU resampling and posterior"],
        ["bandit rounds", "80,000 (batch 250)", "replay on logged contexts"]]
table(sl, rows, 0.6, 1.5, 12.1, [3.2, 3.2, 5.7], row_h=0.44, size=12, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

sl = content_slide("Appendix A3", "Data dictionary (sessions.parquet)")
rows = [["Column(s)", "Type", "Meaning"],
        ["variant", "0 / 1", "0 = static menu, 1 = weather-triggered"],
        ["property_type, guest_segment", "category", "5 x 5 booking context"],
        ["length_of_stay_nights, base_room_cart_usd, lead_time_days", "int / $", "nights 1-10, cart $180-2,400, lead 0-90"],
        ["historical_ancillary_spend_usd, pre_checkout_browse_score", "$ / 0-1", "pre-treatment covariates for CUPED / CUPAC"],
        ["forecast_condition, precipitation_prob, temp_high_f, uv_index", "category / num", "check-in-window forecast"],
        ["slate_1..3, primary_item", "item id", "menu shown and the add-on bought"],
        ["ancillary_attached, ancillary_revenue_usd", "0-1 / $", "attach flag and add-on spend"],
        ["total_order_value_usd", "$", "AOV numerator: room cart + ancillary (completed orders)"],
        ["checkout_completed, ancillary_refunded_onsite", "0-1", "completion and refund guardrails"],
        ["net_margin_usd", "$", "margin x spend, zero when refunded"],
        ["true_cate_aov, true_cate_attach, true_p_attach_*", "num", "simulator truth, used only for model scoring"],
        ["day", "1-14", "experiment day for sequential looks"]]
table(sl, rows, 0.6, 1.5, 12.1, [5.0, 1.5, 5.6], row_h=0.4, size=11, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

sl = content_slide("Appendix A4", "Statistical methods in one page")
rows = [["Method", "Core idea / formula", "Why here"],
        ["SRM chi-square", "chi2 = sum (O - E)^2 / E on the 50/50 split; alert p < 0.001", "validate assignment"],
        ["Welch t", "t = (mean_T - mean_C) / sqrt(s_T^2/n_T + s_C^2/n_C)", "unequal variances"],
        ["Percentile bootstrap", "resample both arms 10,000x on GPU; 2.5% / 97.5% of the difference", "skewed AOV"],
        ["CUPED", "Y_adj = Y - theta (X - mean X), theta = Cov(Y,X) / Var(X)", "variance reduction"],
        ["CUPAC", "X = cross-fitted ML prediction of Y from pre-treatment features", "stronger control variate"],
        ["mSPRT", "Lambda_n = sqrt(V/(V+tau^2)) exp(tau^2 d^2 / (2V(V+tau^2))); p = min 1/Lambda", "always-valid p"],
        ["O'Brien-Fleming", "boundary z_(alpha/2) / sqrt(t); alpha spent late", "group-sequential"],
        ["BH / Holm", "BH controls FDR; Holm step-down controls family-wise error", "slice claims"],
        ["Hurdle Bayes", "AOV = base + P(attach) x E[spend | attach]; Beta x LogNormal", "zero-inflated revenue"],
        ["Hierarchical", "theta_c = mu + a_weather + b_property + g_segment + e_c, partial pooling", "small cells"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.0, 7.3, 2.8], row_h=0.46, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT] * 3)

sl = content_slide("Appendix A5", "ML and causal methods in one page")
rows = [["Method", "Core idea / formula", "Why here"],
        ["LinUCB", "score = x^T theta + alpha sqrt(x^T A^-1 x); batched torch.linalg.solve", "optimistic exploration"],
        ["Thompson sampling", "theta ~ N(theta_hat, v^2 A^-1) per context (Cholesky on CUDA)", "probabilistic exploration"],
        ["Neural bandit", "MLP reward model + MC-dropout draws + epsilon floor", "non-linear rewards"],
        ["LambdaMART", "XGBoost rank:ndcg, GPU, top-k pairs", "rank 8 add-ons"],
        ["Two-tower", "context tower . add-on tower, BCE on purchase", "fast embedding scoring"],
        ["Multi-objective score", "P(purchase) x (price x margin - lambda x P(refund))", "revenue vs refund risk"],
        ["S / T / X / R learners", "outcome model(s); X = propensity-weighted imputed effects; R = residual-on-residual", "CATE baselines"],
        ["LinearDML / Causal Forest", "orthogonalise Y and T with cross-fitted nuisances, then fit CATE", "bias-robust CATE"],
        ["TARNet / DragonNet", "shared trunk + two outcome heads; DragonNet adds propensity + targeted regularisation", "neural CATE"],
        ["Qini / AUUC / policy value", "cumulative incremental revenue when targeting top-k% by CATE", "targeting quality"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.4, 7.0, 2.7], row_h=0.46, size=10.5, bold_first_col=True, align=[PP_ALIGN.LEFT] * 3)

sl = content_slide("Appendix A6", "Weather x property cells with the largest and smallest AOV lift")
cells = mt[mt.family == "weather x property"].sort_values("rel_lift", ascending=False)
sel = pd.concat([cells.head(6), cells.tail(6)])
rows = [["Cell (weather | property)", "n", "AOV C → T", "Lift", "Holm p", "BH", "Holm"]] + [
    [r.level.replace("_", " "), f"{int(r.n):,}", f"${r.aov_control:.0f} → ${r.aov_treatment:.0f}", f"{r.rel_lift:+.1%}", fmt_p(r.p_holm), "yes" if r.reject_bh else "no", "yes" if r.reject_holm else "no"]
    for r in sel.itertuples()]
table(sl, rows, 0.6, 1.5, 12.1, [5.2, 0.9, 1.9, 1.0, 1.1, 0.7, 0.8], row_h=0.38, size=11, bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 6)
text(sl, f"{len(cells)} cells tested (Holm within family). Top six and bottom six by relative lift.", 0.6, 6.55, 12.1, 0.3, 11, False, MUTED)

sl = content_slide("Appendix A7", "Hierarchical Bayes: posterior lift by factor level")
def hb_rows(d, order=None):
    keys = order or list(d)
    return [[k.replace("_", " "), f"${d[k]['mean']:.1f}", f"[{d[k]['low']:.1f}, {d[k]['high']:.1f}]", f"{d[k]['p_gt_0']:.2f}"] for k in keys]
for j, (ttl, d, o) in enumerate([("By weather", HB["by_weather"], W_ORDER), ("By property", HB["by_property"], None), ("By segment", HB["by_segment"], None)]):
    x = 0.6 + j * 4.1
    text(sl, ttl, x, 1.45, 3.9, 0.3, 13, True, NAVY)
    table(sl, [["Level", "Mean", "95% interval", "P(>0)"]] + hb_rows(d, o), x, 1.85, 3.9, [1.7, 0.7, 1.4, 0.7], row_h=0.42, size=9.5,
          bold_first_col=True, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
text(sl, f"Grand mean lift ${HB['grand_mean_lift_usd']['mean']:.1f} [{HB['grand_mean_lift_usd']['low']:.1f}, {HB['grand_mean_lift_usd']['high']:.1f}]; {HB['n_cells']} observed cells; ELBO loss {HB['final_elbo_loss']:.0f}.", 0.6, 5.2, 12.1, 0.4, 12, False, MUTED)

sl = content_slide("Appendix A8", "Sequential looks: day by day")
rows = [["Day", "n", "AOV diff ($)", "z", "Always-valid p", "CS lower", "CS upper", "OBF bound"]] + [
    [str(int(r.day)), f"{int(r.n):,}", f"{r['diff']:.1f}", f"{r.z:.1f}", fmt_p(r.p_always_valid), f"{r.cs_low:.1f}", f"{r.cs_high:.1f}", f"{r.obf_boundary:.2f}"] for _, r in look.iterrows()]
table(sl, rows, 0.6, 1.45, 12.1, [0.6, 1.0, 1.2, 0.8, 1.6, 1.1, 1.1, 1.1], row_h=0.34, size=10, align=[PP_ALIGN.CENTER] * 8)

sl = content_slide("Appendix A9", "API reference and example payload")
rows = [["Endpoint", "Request", "Response (key fields)"],
        ["GET /health", "-", "status, cuda, acceleration, models, latency budget"],
        ["POST /recommend-addons", "CheckoutContext (weather + booking)", "slate[3], bandit_bundle, static_menu, weather_rationale, expected_uplift_usd, latency_ms"],
        ["POST /predict-uplift", "records[1..1000]", "predicted_aov_uplift_usd[], serve_weather_engine[], mean, latency"],
        ["POST /analyze-experiment", "per-arm n, mean, sd, attach; sessions", "srm_p_value, aov_lift_usd, ci95, p_treatment_better, decision"]]
table(sl, rows, 0.6, 1.5, 12.1, [2.4, 3.2, 6.5], row_h=0.5, size=11, bold_first_col=True, align=[PP_ALIGN.LEFT] * 3)
payload = ['{ "property_type": "Beach Resort", "guest_segment": "Family with Kids",', '  "forecast_condition": "Rain_Thunderstorms", "length_of_stay_nights": 4,',
           '  "base_room_cart_usd": 310.0, "lead_time_days": 5, "precipitation_prob": 0.88,', '  "temp_high_f": 68.0, "uv_index": 3 }']
rect(sl, 0.6, 4.4, 12.1, 1.5, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
tb = text(sl, payload, 0.85, 4.55, 11.6, 1.3, 12, False, INK)
for p in tb.text_frame.paragraphs:
    for r in p.runs:
        r.font.name = "Consolas"
text(sl, "Example /recommend-addons request. Models load once at startup and are warmed up so the first live call meets the 15 ms budget.", 0.6, 6.1, 12.1, 0.4, 12, False, MUTED)

sl = content_slide("Appendix A10", "Reproduce, runtime and hardware")
tm = S["timings_sec"]
rows = [["Stage", "Seconds"]] + [[k.replace("_", " "), f"{v:.1f}"] for k, v in tm.items()]
table(sl, rows, 0.6, 1.5, 5.2, [3.2, 1.2], row_h=0.38, size=11, bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER])
bullets(sl, [("Hardware:", f"{HW.get('gpu_name', 'CPU')} ({HW.get('gpu_mem_gb')} GB), torch {HW.get('torch')}; XGBoost device=cuda, CatBoost task_type=GPU, LightGBM CPU."),
             ("Commands:", "pip install -r requirements.txt; playwright install chromium; python run_all.py."),
             ("Smoke test:", "python run_all.py --n 5000 --skip-screenshots; CPU fallback: FORCE_CPU=1."),
             ("Deck:", "python presentation/make_crops.py; python presentation/build_presentation.py."),
             ("Tests:", "12 pytest checks: schema, SRM, +12.4% calibration, guardrails, CUPED/CUPAC, bootstrap, sequential, Bayes, CATE, bandit, API, flows.")], 6.1, 1.5, 6.7, 5.0, 13)

# ================================================================= Glossary
divider("Glossary and abbreviations", "Domain, statistical and ML terms used in this deck, with plain-language definitions", "REFERENCE")


def glossary(kicker, title, items, per=10):
    for k in range(0, len(items), per):
        part = items[k:k + per]
        sl = content_slide(kicker, title + (f" ({k // per + 1} of {-(-len(items) // per)})" if len(items) > per else ""))
        rows = [["Term", "Abbrev.", "Meaning", "Plain-language definition"]] + [list(r) for r in part]
        table(sl, rows, 0.6, 1.45, 12.1, [2.2, 0.9, 3.0, 6.0], row_h=0.5, size=10.5, bold_first_col=True,
              align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT], header_h=0.32)


glossary("Glossary: domain terms", "Hospitality and experiment terms", DOMAIN, 9)
glossary("Glossary: statistics", "Statistical terms", STATS_TERMS, 10)
glossary("Glossary: ML and engineering", "Modelling and engineering terms", ML_TERMS, 10)

sl = content_slide("Abbreviations", "Abbreviations used in this deck")
per = -(-len(ABBREVIATIONS) // 3)
for j in range(3):
    part = ABBREVIATIONS[j * per:(j + 1) * per]
    table(sl, [["Abbrev.", "Stands for"]] + [list(r) for r in part], 0.6 + j * 4.1, 1.45, 3.9, [1.0, 2.9], row_h=0.42, size=10.5,
          bold_first_col=True, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], header_h=0.32)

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
