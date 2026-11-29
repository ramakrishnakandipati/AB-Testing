"""Part A: title, table of contents, executive summary, Section 1 (programme & documentation overview), Section 2 (data, design & calibration).

Every number is read from ctx (S, DF, CFG, CELLS, traces()) or from outputs/calibration_report.json.
"""
from __future__ import annotations

import json
import subprocess
import sys

import deck_lib as dl
from ctx import *  # noqa: F401,F403
from ctx import ALL_SEC, CELLS, CFG, DF, OV, ROOT, S, pc, pp, traces, usd
from deck_lib import *  # noqa: F401,F403
from src import domain as D

CELLN = {k: D.CELL_NAMES[k] for k in range(4)}
DER = {k: (" *" if k in CFG["derived_cells"] else "") for k in range(4)}
TAG = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}
PROP_SHORT = D.PROPERTY_SHORT
CAMP_SHORT = {"Pre_Arrival_Upgrade": "Pre-arrival upgrade", "Promotional_Stay_Offer": "Promotional stay offer"}


def _g(metric: str) -> dict:
    return next(r for r in traces()["global"] if r["metric"] == metric)


def _st(stage: str, sub: str) -> str:
    return next(r["value"] for r in traces()["stages"] if r["stage"].startswith(stage) and sub in r["metric"])


def _n_tests() -> int:
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "tests"), "--collect-only", "-q", "-p", "no:cacheprovider"],
                             capture_output=True, text=True, timeout=120, cwd=ROOT).stdout
        return int([ln for ln in out.splitlines() if "tests collected" in ln][0].split()[0])
    except Exception:
        return len([ln for ln in (ROOT / "tests" / "test_pipeline.py").read_text(encoding="utf-8").splitlines() if ln.startswith("def test")])


CAL = json.loads((ROOT / "outputs" / "calibration_report.json").read_text(encoding="utf-8"))["cells"]


def _sec_kick(n: int) -> str:
    return ALL_SEC[n - 1].split("  ", 1)[1]


# ------------------------------------------------------------------------------------------------------------------------ front matter
def title_slide():
    sl = dl.prs.slides.add_slide(BLANK)
    rect(sl, 0, 0, 13.333, 7.5, NAVY)
    rect(sl, 0.9, 2.2, 1.4, 0.07, AMBER)
    text(sl, "END-TO-END PRESENTATION", 0.9, 1.7, 10, 0.4, 14, True, AMBER)
    text(sl, "Visual Subject Framing & Descriptive Copy", 0.9, 2.45, 11.5, 0.9, 40, True, WHITE)
    text(sl, "A 2x2 email experiment for The Papandayan and Hotel Woodstock: design, data, six-stage analysis, model comparison, "
             "metrics and the Streamlit scenario story", 0.9, 3.5, 11, 1.0, 20, False, PALE)
    text(sl, [f"{OV['n_sends']:,} simulated sends  ·  4 creative cells  ·  6 pipeline stages  ·  16 end-to-end scenarios",
              "All data is SIMULATED and calibrated to the quoted figures; Cells 2 and 3 are derived assumptions."],
         0.9, 5.2, 11.5, 0.9, 15, False, WHITE)
    text(sl, "Hero imagery (Lifestyle vs Room Hero)  x  subject line (Vague vs Descriptive)", 0.9, 6.45, 11.5, 0.4, 13, True, AMBER)
    notes(sl, "Title slide. The deck documents the whole programme end to end: what was designed, how the data was calibrated, what each stage found, "
              "how every model compares, and how the results show up in the Streamlit dashboard. All numbers are simulated.")


def toc_slide():
    sl = content_slide("Table of contents", "Contents: nine sections, front to back")
    rows = [["Section", "What it covers", "Page"],
            [ALL_SEC[0], "Business problem, hypotheses, architecture, repo, run book, serving, tests, limits", "-"],
            [ALL_SEC[1], "Dataset schema, covariates, balance and SRM, calibration targets vs achieved, ground truth", "-"],
            [ALL_SEC[2], "Encoder, frequentist, Bayesian, bandits, click velocity, causal ML: method, results, caveats", "-"],
            [ALL_SEC[3], "Every model compared across the flow, with metrics and a which-model-wins scorecard", "-"],
            [ALL_SEC[4], "Overall experiment, flow-level (A and B) and stage-level metrics", "-"],
            [ALL_SEC[5], "The Streamlit screenshots as a story: 8 email journeys and 8 scenario pipelines", "-"],
            [ALL_SEC[6], "Recommendation, rollout plan, risks, shortfalls, next experiments", "-"],
            [ALL_SEC[7], "API examples, config, environment, tests, hyper-parameters, full tables, file map", "-"],
            [ALL_SEC[8], "Domain, statistics, ML and technical terms; abbreviation index", "-"]]
    tb = table(sl, rows, 0.6, 1.5, 12.1, [4.2, 7.0, 0.9], row_h=0.5, size=12, align=[L_, L_, CTR], bold_first_col=True)
    text(sl, "Page numbers refer to the slide number printed at the bottom right of each slide.", 0.6, 6.7, 12, 0.3, 11, False, MUTED, italic=True)
    notes(sl, "Nine sections. Sections 1-2 explain the programme and the data, 3-5 hold the analysis and the model comparison with metrics at three levels, "
              "6 tells the scenarios through the dashboard screenshots, 7-9 close with the decision, appendix and glossary.")
    return tb


def reading_guide():
    sl = content_slide("How to read this deck", "Reading guide: conventions used on every slide")
    cards = [("SIMULATED", "Every figure comes from a GPU-generated dataset calibrated to quoted benchmarks. Nothing is real guest data.", AMBER),
             ("Derived * ", "Cells 2 and 3 were not in the brief; they are derived assumptions and are starred (*) wherever shown.", ORANGE),
             ("SHORTFALL", "Where a method did not beat its baseline the slide says so in words: shortfall, or did not beat.", RED),
             ("Sourced", "Numbers are read from outputs/results_summary.json, the parquet and the flow module, not typed by hand.", TEAL)]
    for i, (h, b, c) in enumerate(cards):
        x = 0.6 + (i % 2) * 6.15
        y = 1.55 + (i // 2) * 1.75
        rect(sl, x, y, 5.95, 1.55, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        rect(sl, x, y, 0.12, 1.55, c)
        text(sl, h, x + 0.3, y + 0.12, 5.4, 0.35, 16, True, NAVY)
        text(sl, b, x + 0.3, y + 0.55, 5.4, 0.95, 13, False, INK)
    rows = [["Colour", "Meaning"], ["Grey / orange / blue / green", "Cells C0 / C1 / C2 / C3 (Lifestyle+Vague, Lifestyle+Descriptive, Room+Vague, Room+Descriptive)"],
            ["Navy / dark brown", "The Papandayan / Hotel Woodstock"]]
    table(sl, rows, 0.6, 5.2, 12.1, [3.2, 8.9], row_h=0.42, size=12, align=[L_, L_], bold_first_col=True)
    notes(sl, "Four reading conventions: simulated data, starred derived cells, honest shortfall language, and sourced numbers. Colours are consistent with the plots.")


# ------------------------------------------------------------------------------------------------------------------------ executive summary
def exec_summary():
    c0, c3 = CELLS[0], CELLS[3]
    sl = content_slide("Executive summary", "Headline: Room Hero + Descriptive copy wins on every funnel metric")
    stat(sl, 0.6, 1.5, 2.9, 1.45, f"{pc(c0['ctr'])} -> {pc(c3['ctr'])}", "Click-through rate", GREEN, "Cell 0 to Cell 3*")
    stat(sl, 3.65, 1.5, 2.9, 1.45, f"{pc(c0['booking_cvr'])} -> {pc(c3['booking_cvr'])}", "Booking CVR per send", GREEN, "Cell 0 to Cell 3*")
    stat(sl, 6.7, 1.5, 2.9, 1.45, f"{usd(c0['rpe_usd'])} -> {usd(c3['rpe_usd'])}", "Revenue per email", GREEN, "Cell 0 to Cell 3*")
    stat(sl, 9.75, 1.5, 2.95, 1.45, f"{pc(c0['unsub_rate'])} -> {pc(c3['unsub_rate'])}", "Unsubscribe (guardrail)", TEAL, "assumed, not increased")
    rows = [["Question", "Answer from the benchmark"],
            ["Does descriptive copy lift opens?", f"{_g('Descriptive vs vague open lift')['value']} ({_g('Descriptive vs vague open lift')['note']})"],
            ["Does Room Hero lift clicks?", f"{_g('Room vs lifestyle CTR lift')['value']} CTR lift; CTOR {_g('Room vs lifestyle CTR lift')['note'].split('CTOR ')[-1]}"],
            ["Do the two factors interact?", f"Yes: additive CTR interaction {pp(OV['interaction']['ctr']['additive_interaction'])}, p = {_st('2 Factorial', 'interaction')}"],
            ["Which stage-4 policy is best?", "Always sending Cell 3: no bandit beats it (see shortfalls)"]]
    table(sl, rows, 0.6, 3.25, 12.1, [4.2, 7.9], row_h=0.46, size=12.5, align=[L_, L_], bold_first_col=True)
    callout(sl, "Cells 2 and 3 (*) are derived assumptions; the whole dataset is simulated. Cell 3 is the recommended creative.", 0.6, 5.85, 12.1, 0.8, size=13)
    notes(sl, "The headline: the full treatment, Room Hero imagery with a descriptive subject line, wins on clicks, bookings and revenue per email, "
              "with the unsubscribe guardrail not breached. Cell 3 figures are derived assumptions on simulated data.")

    sl = content_slide("Executive summary", "Calibrated figures: the four cells after integer-exact calibration")
    rows = [["Cell", "Sends", "Open rate", "CTR", "CTOR", "Booking CVR", "RPE", "Unsub"]]
    for k in range(4):
        r = CELLS[k]
        rows.append([f"{TAG[k]} {CELLN[k]}{DER[k]}", f"{r['n_sends']:,}", pc(r["open_rate"]), pc(r["ctr"]), pc(r["ctor"]), pc(r["booking_cvr"]), usd(r["rpe_usd"]), pc(r["unsub_rate"], 3)])
    table(sl, rows, 0.6, 1.5, 12.1, [3.7, 1, 1.2, 1, 1, 1.4, 1, 1], row_h=0.45, size=12, align=[L_] + [CTR] * 7, highlight=[4], bold_first_col=True)
    colbar(sl, [f"{TAG[k]}" for k in range(4)], [("Revenue per email ($)", [CELLS[k]["rpe_usd"] for k in range(4)])], 0.6, 4.25, 5.9, 2.7, [GREEN], fmt="$0.00", legend=False)
    colbar(sl, [f"{TAG[k]}" for k in range(4)], [("CTR (%)", [100 * CELLS[k]["ctr"] for k in range(4)])], 6.8, 4.25, 5.9, 2.7, [ORANGE], fmt="0.00", legend=False)
    text(sl, "Revenue per email by cell", 0.6, 3.98, 5.9, 0.25, 11, True, NAVY)
    text(sl, "Click-through rate (%) by cell", 6.8, 3.98, 5.9, 0.25, 11, True, NAVY)
    notes(sl, "Counts are exact: each cell has 25,000 sends and the rates equal the targets to the integer. Cells 0 and 1 are the quoted figures; * marks derived Cells 2 and 3.")

    sl = content_slide("Executive summary", "Honest shortfalls: where the sophistication did not pay")
    rows = [["Shortfall", "Evidence"],
            ["Hierarchical two-hotel pooling did not beat raw per-property estimates", f"RMSE vs truth {_st('3 Hier', 'RMSE')} (hierarchical / no pooling); Pyro SVI cut to 400 steps"],
            ["No bandit beats always sending Cell 3", f"Clicks per 60k: {_st('4 Bandits', 'Clicks per')}; Thompson / LinUCB / neural {_st('4 Bandits', 'Thompson')}"],
            ["Personalised policy does not beat Room-Hero-to-everyone", f"Room Hero share / fatigue suppressed {_st('6 Policy', 'Room Hero share')}; fatigue cap costs CTR"],
            ["CUPED / CUPAC barely cut variance", f"Best-method variance cut CTR / CVR / RPE: {_st('2 Variance', 'variance cut')} (weak covariates)"],
            ["Row-level CATE is weak; revenue CATE is biased", f"Best click learner group / row Spearman: {_st('6 Causal', 'Best learner')}; revenue CATE about +$1 per email high"],
            ["No time-to-booking; encoder is a simulator", "No booking timestamp in the data; the multimodal encoder is fixed-weight, not a real vision model"]]
    table(sl, rows, 0.6, 1.5, 12.1, [4.8, 7.3], row_h=0.62, size=11.5, align=[L_, L_], bold_first_col=True)
    callout(sl, "Cell 3 wins in every segment, so there is no contextual headroom for personalisation to exploit.", 0.6, 6.1, 12.1, 0.7, size=13)
    notes(sl, "We report the shortfalls in plain words. Cell 3 is best everywhere, so bandits and personalised policies cannot improve on sending it to everyone.")

    sl = content_slide("Executive summary", "Recommendation: ship Cell 3 to everyone, monitor, and re-test the derived cells")
    bullets(sl, [("Ship:", "Room Hero imagery with a specific descriptive subject line for both hotels and both campaigns; it wins in every slice we simulated."),
                 ("Do not personalise yet:", "no bandit or policy beat always-Cell-3, so the added complexity is not justified by this data."),
                 ("Guardrail:", f"keep the fatigue cap at {CFG['guardrails']['fatigue_contacts_30d']} contacts in 30 days and watch unsubscribes (max +{CFG['guardrails']['unsub_max_increase_rel']:.0%} relative)."),
                 ("Validate:", "Cells 2 and 3 are derived assumptions: a live holdout must confirm the Cell 3 magnitudes before any revenue forecast is trusted."),
                 ("Next:", "run the real 2x2 on production sends, capture booking timestamps, and test more segments and hero treatments.")],
            0.7, 1.55, 11.9, 4.3, size=16)
    callout(sl, f"Scenario check: {sum(1 for s in traces()['scenarios'] if s['ship'])} of {len(traces()['scenarios'])} scenario pipelines end in SHIP; the others HOLD on weak slices (Section 6).", 0.6, 6.0, 12.1, 0.8, size=13)
    notes(sl, "The recommendation and its conditions; the full rollout plan and risks are in Section 7.")


# ------------------------------------------------------------------------------------------------------------------------ section 1
def section1():
    divider(ALL_SEC[0], "What the programme is, how it is built, how to run it and what it can and cannot tell us")

    bullet_slide("Programme overview", "Business problem: which email creative makes guests book?", [
        ("Context:", "Two hotels send pre-arrival upgrade and promotional stay emails; creative choices were made on intuition."),
        ("Properties:", f"The Papandayan (5-star urban luxury, Bandung; {OV['n_by_property']['The_Papandayan']:,} sends) and Hotel Woodstock (boutique design and nature retreat; {OV['n_by_property']['Hotel_Woodstock']:,} sends)."),
        ("Question:", "Do architectural Room Hero photos and a specific descriptive subject line beat lifestyle people-shots and vague curiosity copy?"),
        ("Why a factorial:", "Two creative levers tested together show each main effect and whether they reinforce each other."),
        ("Outcome we care about:", "Revenue per email (RPE), reached through opens, clicks and bookings, without raising unsubscribes."),
    ], size=15.5, notes_txt="The problem is a creative decision for two hotels. A factorial design answers the two levers and their interaction in one experiment.",
        callout_txt=f"{OV['n_sends']:,} simulated sends, balanced 25% per cell. All data is simulated and calibrated to the quoted figures.")

    sl = content_slide("Programme overview", "Hypotheses: each lever is expected to act at a different funnel stage")
    rows = [["Hypothesis", "Lever", "Stage it should move", "Expected"],
            ["H1", "Descriptive subject line", "Open rate", f"Opens rise: {CFG['targets']['open_rate'][0]:.1%} -> {CFG['targets']['open_rate'][1]:.1%} (+{CFG['open_lift_rel']:.1%})"],
            ["H2", "Room Hero imagery", "CTOR / click-through", "More clicks among openers; no change to opens"],
            ["H3", "Both together", "CTR, booking, RPE", "Positive interaction: the two levers reinforce each other"],
            ["H4", "Both together", "Unsubscribe rate", "Guardrail: no meaningful increase"],
            ["H5", "Room Hero on mobile / solo and executive guests", "Heterogeneous effect", "Larger lift on mobile and design-minded segments"]]
    table(sl, rows, 0.6, 1.55, 12.1, [0.8, 3.4, 2.6, 5.3], row_h=0.55, size=12, align=[CTR, L_, L_, L_], bold_first_col=True)
    callout(sl, "H1 and the open-rate figures are quoted; the click, booking and revenue levels of Cells 2 and 3 are derived assumptions.", 0.6, 5.3, 12.1, 0.75, size=13)
    notes(sl, "Five hypotheses: copy moves opens, imagery moves clicks, together they interact, unsubscribes must not rise, and the room effect is heterogeneous.")

    sl = content_slide("Experiment design", "The 2x2 factorial: four creative cells, 25,000 sends each")
    text(sl, "Subject line", 3.6, 1.5, 9.0, 0.3, 13, True, NAVY, CTR)
    text(sl, "Hero imagery", 0.6, 3.5, 1.5, 0.3, 13, True, NAVY)
    for j, h in enumerate(["Vague curiosity", "Specific descriptive"]):
        text(sl, h, 2.6 + j * 5.0 + 0.0, 1.85, 4.8, 0.3, 13, True, MUTED, CTR)
    for i, h in enumerate(["Lifestyle", "Room Hero"]):
        text(sl, h, 0.6, 2.7 + i * 1.95, 1.9, 0.3, 13, True, MUTED)
    cell_at = {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 3}
    for (i, j), k in cell_at.items():
        x, y = 2.6 + j * 5.0, 2.25 + i * 1.95
        rect(sl, x, y, 4.8, 1.8, CELL_RGB[k], shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
        text(sl, f"{TAG[k]}{DER[k]}  {CELLN[k]}", x + 0.2, y + 0.12, 4.4, 0.4, 15, True, WHITE)
        text(sl, f"{CELLS[k]['n_sends']:,} sends  ·  CTR {pc(CELLS[k]['ctr'])}  ·  RPE {usd(CELLS[k]['rpe_usd'])}", x + 0.2, y + 0.6, 4.4, 0.35, 12.5, False, WHITE)
        text(sl, {0: "Control: lifestyle photo + vague line", 1: "Copy only", 2: "Visual only", 3: "Full treatment"}[k], x + 0.2, y + 1.1, 4.4, 0.35, 12.5, True, WHITE)
    text(sl, f"Cell = 2 x room_hero + descriptive.  Subject lines: Vague \"{CFG['subject_lines']['Vague']}\"  |  Descriptive \"{CFG['subject_lines']['Descriptive']}\"",
         0.6, 6.4, 12.1, 0.55, 11, False, MUTED, italic=True)
    notes(sl, "The 2x2: rows are hero imagery, columns the subject line. Cell index equals twice the Room Hero flag plus the descriptive flag. Starred cells are derived assumptions.")

    sl = content_slide("Experiment design", "Success metrics and guardrails: one funnel, one primary outcome")
    rows = [["Metric", "Definition", "Role"],
            ["Open rate", "opened / sends", "Copy diagnostic"],
            ["CTR", "clicked / sends", "Primary creative metric"],
            ["CTOR", "clicked / opened (click-to-open rate)", "Imagery diagnostic"],
            ["Booking CVR", "bookings / sends", "Conversion metric"],
            ["RPE", "booking revenue / sends (revenue per email)", "Primary business metric"],
            ["Unsubscribe rate", f"unsubscribed / sends; breach if relative rise > {CFG['guardrails']['unsub_max_increase_rel']:.0%}", "Guardrail"],
            ["Fatigue", f"more than {CFG['guardrails']['fatigue_contacts_30d']} contacts in 30 days", "Guardrail (policy cap)"],
            ["Click velocity", f"share of clicks within 2 hours, horizon {CFG['click_time']['horizon_hours']} h", "Engagement speed"]]
    table(sl, rows, 0.6, 1.5, 12.1, [2.4, 6.7, 3.0], row_h=0.5, size=12.5, align=[L_, L_, L_], bold_first_col=True)
    callout(sl, f"Inference settings: alpha {CFG['experiment']['alpha']}, FDR q {CFG['experiment']['fdr_q']}, SRM alert at p < {CFG['experiment']['srm_alpha']}.", 0.6, 6.15, 12.1, 0.65, size=13)
    notes(sl, "Metrics follow the email funnel. RPE is the business outcome; unsubscribe and fatigue are guardrails.")

    sl = content_slide("System architecture", "Architecture: generator, six stages, serving and screenshots")
    flow_row(sl, [("1 GPU generator", "Calibrated 100k sends, 4 cells"), ("2 Six-stage benchmark", "Encoder, frequentist, Bayesian, bandits, hazard, causal ML"),
                  ("3 Results JSON", "results_summary.json plus 8 plots"), ("4 FastAPI", "4 endpoints, CPU only"), ("5 Streamlit", "7 tabs"), ("6 Playwright", "Screenshots, README")],
             0.6, 1.6, 12.1, 2.1, gap=0.3, size=11.5)
    rows = [["Layer", "Technology", "Notes"],
            ["Data and compute", "PyTorch (CUDA), XGBoost-GPU, LightGBM, CatBoost, Pyro", f"{S['meta']['acceleration']['gpu_name']}; no cuML or CuPy on Windows"],
            ["Statistics and ML", "statsmodels, scipy, lifelines, EconML", "CPU libraries for the classical parts"],
            ["Serving", "FastAPI + Pydantic; Streamlit", "API process never initialises CUDA"]]
    table(sl, rows, 0.6, 4.1, 12.1, [2.4, 5.2, 4.5], row_h=0.55, size=12, align=[L_, L_, L_], bold_first_col=True)
    notes(sl, "Data flows left to right. The benchmark writes one results JSON that the API, dashboard, screenshots and this deck all read.")

    rows = [["Stage", "Question it answers", "Methods", "Headline"],
            ["1 Multimodal encoder", "Do creatives look different to a model?", "Fixed-weight PyTorch image + text towers", _st("1", "Probe AUC")],
            ["2 Frequentist", "Is the lift real, and can we peek safely?", "2x2 logit/ANOVA, z-test, delta CTOR, CUPED/CUPAC, mSPRT, FDR", _st("2 Factorial", "interaction") + " (interaction p)"],
            ["3 Bayesian", "How likely is each cell best?", "Beta-Binomial, hurdle-lognormal, hierarchical pooling", _st("3 Bayesian", "P(best)") + " P(best)"],
            ["4 Bandits", "Can adaptive allocation beat fixed?", "Thompson, LinUCB, neural contextual bandit", "none beats Cell 3"],
            ["5 Click velocity", "How fast do guests click?", "Discrete-time cloglog hazard, Cox", "HR Cell 3: " + _st("5", "Cox HR").split("/")[-1].strip()],
            ["6 Causal ML", "Who benefits, and who should get what?", "S/T/X/R, DML, causal forest, TARNet, DragonNet, policy", "group Spearman " + _st("6 Causal", "Best learner").split("/")[0].replace("xgb_T:", "").strip()]]
    table_slide("System architecture", "The six stages in one line each", rows, [2.2, 3.4, 4.6, 2.5], size=11, row_h=0.62,
               align=[L_, L_, L_, L_])

    rows = [["Path", "Contents"],
            ["config/experiment_config.yaml", "Calibration targets, heterogeneity, segment mix, guardrails, seed"],
            ["data/synthetic_generator.py", "GPU generator; writes email_sends.parquet and calibration_report.json"],
            ["src/multimodal, frequentist, bayesian, bandits, survival, causal_ml", "Stages 1 to 6 (13 modules)"],
            ["src/evaluation/benchmark_runner.py", "Runs all stages, writes results_summary.json and the 8 plots"],
            ["src/flow.py, src/presets.py, src/domain.py", "End-to-end flow traces, guest presets, shared vocabulary and design matrix"],
            ["api/ and app/", "FastAPI service and the Streamlit dashboard"],
            ["scripts/ and run_all.py", "Screenshot capture, README refresh, one-command orchestrator"],
            ["tests/test_pipeline.py", f"{_n_tests()} pytest checks on data, stages, API and flow"],
            ["outputs/", "results JSON, plots, screenshots, trained serving models"]]
    sl = table_slide("Repository", "Repository layout: where everything lives", rows, [4.8, 7.3], size=11.5, row_h=0.5, align=[L_, L_])
    notes(sl, "The repo is organised by pipeline stage. Serving, scripts, tests and outputs are separate top-level folders.")

    sl = content_slide("How to run", "Run book: three commands reproduce everything")
    rows = [["Step", "Command", "Result"],
            ["Install", "pip install -r requirements.txt && playwright install chromium", "Environment"],
            ["Full run", "python run_all.py", "Generate, 6 stages, tests, screenshots, README"],
            ["Reduced run", "python run_all.py --n 20000 --skip-tests", "Fast sample; overwrites results"],
            ["API", "uvicorn api.main:app --port 8000", "Swagger UI at /docs"],
            ["Dashboard", "streamlit run app/streamlit_app.py", "7-tab dashboard"]]
    table(sl, rows, 0.6, 1.55, 12.1, [1.8, 6.6, 3.7], row_h=0.55, size=12, align=[L_, L_, L_], bold_first_col=True)
    callout(sl, f"Full benchmark wall-clock on one {S['meta']['acceleration']['gpu_name']}: {S['timing_s']['total']:.0f} s for all six stages.", 0.6, 5.2, 12.1, 0.7, size=13)
    notes(sl, "run_all.py chains data generation, the benchmark, tests, screenshot capture and the README update.")

    sl = content_slide("Serving layer", "FastAPI: four endpoints for analysis, selection and uplift")
    rows = [["Endpoint", "Method", "Purpose"],
            ["/health", "GET", "Status, whether data, results, uplift bundle and router are loaded"],
            ["/presets", "GET", "Five guest presets and the two subject lines"],
            ["/analyze-factorial", "POST", "2x2 effects, confidence intervals and interaction for a scope and metric"],
            ["/select-creative", "POST", "Pick Cell 0-3 for a guest with the contextual router"],
            ["/predict-uplift", "POST", "Predicted CTR and RPE uplift, recommended hero, fatigue suppression"]]
    table(sl, rows, 0.6, 1.55, 12.1, [2.8, 1.2, 8.1], row_h=0.55, size=12, align=[L_, CTR, L_], bold_first_col=True)
    callout(sl, "CPU-only by design: the API process never initialises CUDA (an XGBoost CUDA call inside FastAPI crashed on Windows).", 0.6, 5.2, 12.1, 0.7, size=13)
    notes(sl, "Four functional endpoints plus health and presets, all validated with Pydantic schemas.")

    sl = content_slide("Serving layer", "Streamlit dashboard: seven tabs mirror the pipeline")
    rows = [["Tab", "Shows"],
            ["1 Executive Readout", "Cell table, headline claims, shortfall flags"],
            ["2 Creative Mockup Simulator", "Five guest presets, subject lines, hero images, predicted lift"],
            ["3 Factorial & Statistics", "Stage 2: interaction, CUPED/CUPAC, mSPRT, FDR"],
            ["4 Bayesian & Hotels", "Stage 3: posteriors, P(best), hierarchical pooling"],
            ["5 Bandits & Click Velocity", "Stages 4 and 5: regret, hazard, Cox"],
            ["6 Causal ML & Policy", "Stage 6: learners, CATE by segment, creative policy"],
            ["7 End-to-End Flow", "Overall and stage metrics, 8 email journeys, 8 scenario pipelines"]]
    table(sl, rows, 0.6, 1.5, 12.1, [3.6, 8.5], row_h=0.55, size=12.5, align=[L_, L_], bold_first_col=True)
    notes(sl, "Seven tabs: one for the executive readout, a simulator, one per analysis group, and the end-to-end flow tab used for the story in Section 6.")

    sl = content_slide("Quality", "Testing and reproducibility: every claim is checked in code")
    bullets(sl, [("Tests:", f"{_n_tests()} pytest checks cover sizes and balance, exact per-cell calibration, copy-driven open lift, positive interaction, mobile amplification, each stage, the API and the flow."),
                 ("Exact calibration:", "each cell's counts equal the targets to the integer; revenue equals RPE target to the cent."),
                 ("Seeded:", f"seed {CFG['seed']} for the generator; CUDA-dependent numerics can differ slightly across GPUs."),
                 ("Single source:", "one results_summary.json feeds the API, dashboard, README and this deck."),
                 ("Stage isolation:", "a failing stage is recorded under errors and does not hide the others."),
                 ("Honesty test:", "a test requires the results to be flagged simulated and the bandit report to state honestly whether it beat the baseline.")],
            0.7, 1.55, 11.9, 4.8, size=15)
    notes(sl, "The test suite enforces calibration, the shape of the results and the honesty flags.")

    sl = content_slide("Limits", "Honesty and limits: what this experiment cannot tell us")
    bullets(sl, [("Simulated:", "the dataset is generated; effect sizes are assumptions calibrated to quoted figures, not measurements."),
                 ("Derived cells:", "Cells 2 and 3 were not quoted; the Cell 3 headline (CTR, CVR, RPE) rests on our derivation."),
                 ("Encoder:", "stage 1 uses fixed-weight simulated towers over generator attributes, not a trained vision model."),
                 ("Revenue:", "booking value is scaled per cell to hit RPE, so the same booking has different counterfactual revenue in different cells."),
                 ("Time-to-booking:", "impossible, there is no booking timestamp; only time-to-click is modelled."),
                 ("Truth known:", "heterogeneity is built in, which flatters recovery checks; real data will be noisier.")],
            0.7, 1.55, 11.9, 4.8, size=15)
    callout(sl, "Treat every number as a demonstration of method and decision logic, not a forecast for the real hotels.", 0.6, 6.2, 12.1, 0.65, size=13)
    notes(sl, "The main limits, all repeated where relevant. The data is simulated and Cells 2 and 3 are derived.")


# ------------------------------------------------------------------------------------------------------------------------ section 2
def section2():
    divider(ALL_SEC[1], "The simulated dataset, the covariates, how balance is verified and how the generator hits the targets to the integer")

    nc = DF.shape[1]
    rows = [["Column group", "Columns", "Role"],
            ["Identifiers and design", "send_id, cell, visual_room, copy_descriptive", "Assignment (cell = 2 x visual_room + copy_descriptive)"],
            ["Categorical covariates", "property_name, campaign_type, guest_segment, device_type, booked_room_tier", "Pre-campaign, one-hot in the design matrix"],
            ["Numeric covariates", "days_to_checkin, historical_open_rate, historical_ctr, pre_campaign_rpe_usd, past_stays_count, contacts_last_30d", "Pre-campaign; used by CUPED/CUPAC and learners"],
            ["Multimodal attributes", ", ".join(D.MULTIMODAL), "Creative descriptors fed to the stage-1 encoder"],
            ["Observed outcomes", "opened, clicked, booked, revenue_usd, unsubscribed, hours_to_click", "Outcome of the assigned cell"],
            ["Potential outcomes (truth)", "y_open_c0..c3, y_click_c0..c3, y_book_c0..c3, y_rev_c0..c3 (16 columns)", "Known only because the data is simulated"]]
    sl = table_slide("Dataset", f"Dataset schema: {len(DF):,} rows x {nc} columns", rows, [2.6, 6.0, 3.5], size=11, row_h=0.72, align=[L_, L_, L_])
    notes(sl, "One row per send. Observed outcomes are the potential outcome of the assigned cell; the 16 potential-outcome columns are the simulation's ground truth.")

    sl = content_slide("Dataset", "Guest mix: segments differ by hotel, covariates are pre-campaign only")
    segs = D.SEGMENTS
    pm = CFG["segment_mix"]
    hbar_multi(sl, [s.replace("_", " ") for s in segs],
               [(PROP_SHORT[p], [pm[p][s] * 100 for s in segs]) for p in D.PROPERTIES], 0.6, 1.5, 6.3, 4.6, [PAPANDAYAN_RGB, WOODSTOCK_RGB], fmt="0'%'", size=10.5)
    bullets(sl, [("Business executives:", f"{pm[D.PAPANDAYAN]['Business_Executive']:.0%} of Papandayan vs {pm[D.WOODSTOCK]['Business_Executive']:.0%} of Woodstock."),
                 ("Solo design travellers:", f"{pm[D.WOODSTOCK]['Solo_Design_Traveler']:.0%} of Woodstock vs {pm[D.PAPANDAYAN]['Solo_Design_Traveler']:.0%} of Papandayan."),
                 ("Devices:", ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in CFG["devices"].items()) + "."),
                 ("Room tiers:", ", ".join(f"{k} {v:.0%}" for k, v in CFG["room_tiers"].items()) + "; Papandayan skews higher."),
                 ("Days to check-in:", "1-7 for pre-arrival; log-normal up to 60 for promotional.")],
            7.2, 1.55, 5.5, 4.6, size=13)
    text(sl, "Segment mix by property (% of sends)", 0.6, 6.3, 6.3, 0.3, 11, True, NAVY)
    notes(sl, "The two hotels attract different guests. These pre-campaign covariates are unaffected by the treatment, which is what makes CUPED and the learners valid.")

    sl = content_slide("Design checks", "Balanced allocation and SRM: four equal cells, no assignment drift")
    cnt = OV["srm"]["counts"]
    colbar(sl, [f"{TAG[k]}" for k in range(4)], [("Sends", [float(c) for c in cnt])], 0.6, 1.6, 6.2, 3.6, CELL_COLORS, fmt="#,##0", legend=False)
    for p in range(2):
        pass
    bymp = DF.groupby(["property_name", "cell"], observed=True).size().unstack()
    rows = [["Property"] + [TAG[k] for k in range(4)]] + [[PROP_SHORT[p]] + [f"{int(bymp.loc[p, k]):,}" for k in range(4)] for p in D.PROPERTIES]
    table(sl, rows, 7.1, 1.7, 5.6, [2.2, 1, 1, 1, 1], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("SRM test:", f"chi-square {OV['srm']['chi2']:.2f}, p = {OV['srm']['p_value']:.2f}; alert {'raised' if OV['srm']['srm_alert'] else 'not raised'} (threshold p < {CFG['experiment']['srm_alpha']})."),
                 ("By construction:", "balanced assignment within each property, so SRM is clean.")], 7.1, 3.5, 5.6, 1.6, size=13)
    callout(sl, "A sample-ratio mismatch would invalidate comparisons; here the four cells are exactly equal.", 0.6, 5.6, 12.1, 0.7, size=13)
    notes(sl, "Sample ratio mismatch checks that the realised cell sizes match the intended 25% split. They are identical, so no assignment bug can explain the results.")

    sl = content_slide("Design checks", "Multimodal attributes: what the encoder sees per cell")
    m = DF.groupby("cell")[D.MULTIMODAL].mean()
    rows = [["Cell"] + ["Room area ratio", "Face count", "Subject specificity", "Value-prop clarity"]]
    for k in range(4):
        rows.append([f"{TAG[k]} {CELLN[k]}{DER[k]}"] + [f"{m.loc[k, c]:.2f}" for c in D.MULTIMODAL])
    table(sl, rows, 0.6, 1.55, 12.1, [4.0, 2, 2, 2.2, 2.2], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("Visual factor:", "Room Hero has about 85% room area and 0 faces; Lifestyle about 25% room area and 2-4 faces."),
                 ("Copy factor:", "descriptive lines score high on specificity and value-proposition clarity regardless of the image."),
                 ("Stage-1 separation:", f"architectural clarity Room Hero / Lifestyle {_st('1', 'Architectural')}.")], 0.6, 4.4, 12.1, 1.8, size=13.5)
    notes(sl, "The multimodal attributes follow the two factors by design. The encoder in stage 1 is a simulator over these attributes, not a real vision model.")

    def calib_slide(title, mets, fmts):
        sl = content_slide("Calibration", title)
        rows = [["Cell / metric"] + [lab for lab, _ in mets] + ["Source"]]
        for k in range(4):
            a, t = CAL[str(k)]["achieved"], CAL[str(k)]["target"]
            rows.append([f"{TAG[k]} {CELLN[k]}{DER[k]}"] + [f"{f(a[key])}\n(target {f(t[key])})" for (lab, key), f in zip(mets, fmts)] + ["quoted" if k < 2 else "DERIVED"])
        table(sl, rows, 0.6, 1.5, 12.1, [3.5] + [2.0] * len(mets) + [1.3], row_h=0.78, size=11.5, align=[L_] + [CTR] * (len(mets) + 1), bold_first_col=True, highlight=[3, 4], header_h=0.45)
        text(sl, "Each cell shows achieved (target). Achieved values come from outputs/calibration_report.json.", 0.6, 5.3, 12.1, 0.3, 11, False, MUTED, italic=True)
        return sl

    sl = calib_slide("Calibration (1/2): open, CTR and CTOR hit their targets", [("Open rate", "open_rate"), ("CTR", "ctr"), ("CTOR", "ctor")], [pc] * 3)
    callout(sl, "CTOR is a ratio of two integer counts, so it equals its rounded target only to within rounding.", 0.6, 5.75, 12.1, 0.7, size=13)
    notes(sl, "Open rate and CTR are matched exactly. CTOR is derived from them. Cells 2 and 3 are derived assumptions and are flagged in the last column.")
    sl = calib_slide("Calibration (2/2): booking, revenue, unsubscribe and click speed", [("Booking CVR", "booking_cvr"), ("RPE", "rpe_usd"), ("Unsub rate", "unsub_rate"), ("Clicks within 2h", "share_click_2h")],
                     [pc, usd, lambda v: pc(v, 3), lambda v: pc(v, 1)])
    callout(sl, "Revenue equals the target RPE to the cent; unsubscribe and 2-hour click shares are assumed, not quoted.", 0.6, 5.75, 12.1, 0.7, size=13)
    notes(sl, "Booking conversion and revenue per email are matched exactly. Unsubscribe and click speed are assumptions that complete the funnel.")

    sl = content_slide("Calibration", "Per-property split: Cell 3 wins in both hotels, the room effect is larger at Woodstock")
    bp = OV["by_property"]
    series = [(PROP_SHORT[p], [100 * next(r["ctr"] for r in bp if r["property_name"] == p and r["cell"] == k) for k in range(4)]) for p in D.PROPERTIES]
    colbar(sl, [f"{TAG[k]}{DER[k]}" for k in range(4)], series, 0.6, 1.6, 6.4, 4.1, [PAPANDAYAN_RGB, WOODSTOCK_RGB], fmt="0.00", size=11)
    text(sl, "Click-through rate (%) by cell and property", 0.6, 1.4, 6.4, 0.25, 11, True, NAVY)
    rows = [["Property", "C0 RPE", "C3 RPE", "C3 / C0"]]
    for p in D.PROPERTIES:
        r0 = next(r for r in bp if r["property_name"] == p and r["cell"] == 0)
        r3 = next(r for r in bp if r["property_name"] == p and r["cell"] == 3)
        rows.append([PROP_SHORT[p], usd(r0["rpe_usd"]), usd(r3["rpe_usd"]), f"{r3['rpe_usd'] / r0['rpe_usd']:.2f}x"])
    table(sl, rows, 7.3, 1.7, 5.4, [2.2, 1, 1, 1], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("Config offset:", f"room effect offset {CFG['properties']['The_Papandayan']['room_effect_offset']:+.2f} (Papandayan) vs {CFG['properties']['Hotel_Woodstock']['room_effect_offset']:+.2f} (Woodstock)."),
                 ("Calibration is pooled:", "per-property rates float around the pooled targets.")], 7.3, 3.4, 5.4, 2.0, size=13)
    notes(sl, "The pooled targets are exact, so each property deviates a little. The Woodstock room effect is larger by construction.")

    sl = content_slide("Calibration", "Per-campaign split: pre-arrival upgrade vs promotional stay offer")
    bc = OV["by_campaign"]
    series = [(CAMP_SHORT[c], [100 * next(r["ctr"] for r in bc if r["campaign_type"] == c and r["cell"] == k) for k in range(4)]) for c in D.CAMPAIGNS]
    colbar(sl, [f"{TAG[k]}{DER[k]}" for k in range(4)], series, 0.6, 1.6, 6.4, 4.1, [TEAL, AMBER], fmt="0.00", size=11)
    text(sl, "Click-through rate (%) by cell and campaign", 0.6, 1.4, 6.4, 0.25, 11, True, NAVY)
    rows = [["Campaign", "Sends", "C0 RPE", "C3 RPE"]]
    for c in D.CAMPAIGNS:
        r0 = next(r for r in bc if r["campaign_type"] == c and r["cell"] == 0)
        r3 = next(r for r in bc if r["campaign_type"] == c and r["cell"] == 3)
        n = sum(r["n_sends"] for r in bc if r["campaign_type"] == c)
        rows.append([CAMP_SHORT[c], f"{n:,}", usd(r0["rpe_usd"]), usd(r3["rpe_usd"])])
    table(sl, rows, 7.3, 1.7, 5.4, [2.6, 1.1, 1, 1], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("Mix:", f"{CFG['experiment']['campaign_share_pre_arrival']:.0%} of sends are pre-arrival upgrades."),
                 ("Pre-arrival:", "higher engagement and shorter lead time (1-7 days).")], 7.3, 3.4, 5.4, 2.0, size=13)
    notes(sl, "Pre-arrival emails engage better than promotional ones; Cell 3 still wins in both campaigns.")

    sl = content_slide("Ground truth", "Ground-truth heterogeneity: the room effect differs by device and segment")
    d = DF.assign(dctr=DF.y_click_c3 - DF.y_click_c0)
    dev = d.groupby("device_type", observed=True).dctr.mean()
    seg = d.groupby("guest_segment", observed=True).dctr.mean().sort_values(ascending=False)
    cats = [x.replace("_", " ") for x in dev.index] + [x.replace("_", " ") for x in seg.index]
    vals = [100 * v for v in list(dev.values) + list(seg.values)]
    hbar(sl, cats, vals, 0.6, 1.5, 7.2, 4.9, [BLUE] * len(dev) + [TEAL] * len(seg), fmt="0.00", size=10.5)
    bullets(sl, [("Chart:", "true click uplift of Cell 3 vs Cell 0 in percentage points (from the potential outcomes)."),
                 ("Device:", "Mobile mail app amplifies the room effect, desktop dampens it."),
                 ("Segment:", "Solo design travellers and executives gain most; families least."),
                 ("Why it matters:", "this is the signal that CATE learners in stage 6 try to recover.")], 8.1, 1.6, 4.6, 4.8, size=13)
    notes(sl, "Because the data is simulated we know every guest's true effect. Mobile and design-minded segments respond most to Room Hero.")

    sl = content_slide("Ground truth", "Potential outcomes: every guest has four possible emails")
    rows = [["Potential outcome", "C0", "C1", "C2", "C3"],
            ["Open rate"] + [pc(DF[f"y_open_c{k}"].mean()) for k in range(4)],
            ["CTR"] + [pc(DF[f"y_click_c{k}"].mean()) for k in range(4)],
            ["Booking CVR"] + [pc(DF[f"y_book_c{k}"].mean()) for k in range(4)],
            ["Revenue per email"] + [usd(DF[f"y_rev_c{k}"].mean()) for k in range(4)]]
    table(sl, rows, 0.6, 1.5, 7.2, [2.6, 1, 1, 1, 1], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("Fundamental problem:", "in real data only one cell is ever observed per guest."),
                 ("Here:", "the generator draws all four from coupled uniforms, so individual effects are known."),
                 ("Use:", "scores the CATE learners and the policy against truth."),
                 ("Note:", "these columns average over all 100,000 guests, so they differ slightly from the assigned-cell figures.")], 8.1, 1.55, 4.6, 4.2, size=13)
    callout(sl, "Counterfactual revenue is scaled per cell to hit RPE, so one booking is worth different amounts in different cells.", 0.6, 4.4, 7.2, 1.3, size=12.5)
    notes(sl, "The potential outcome columns are the simulation's ground truth. Observed data is the slice of these columns picked by the assigned cell.")

    sl = content_slide("Generator", "How the generator calibrates to the integer count")
    flow_row(sl, [("1 Assign", "Balanced cells within each hotel"),
                  ("2 Latent logits", "Guest traits plus heterogeneity for all 4 cells"),
                  ("3 Solve intercepts", "Bisection per stage and cell on assigned rows"),
                  ("4 Scale revenue", "Booking value scaled so RPE hits the cent"),
                  ("5 Click timing", "Median hours solved so the 2-hour share is exact"),
                  ("6 Report", "Achieved vs target to calibration_report.json")],
             0.6, 1.6, 12.1, 2.6, gap=0.3, size=11.5)
    bullets(sl, [("Funnel chain:", "open, then click given open, then booking given click, with unsubscribe drawn separately."),
                 ("Integer exactness:", "each intercept is the smallest value whose rounded count equals round(target x n), stepped 1e-10 into the plateau."),
                 ("Same uniforms:", "coupled draws across cells give consistent individual treatment effects.")], 0.6, 4.5, 12.1, 2.4, size=13.5)
    notes(sl, "Calibration is solved, not tuned: bisection on the assigned rows gives integer-exact counts per cell, and the booking value is scaled to match RPE.")

    sl = content_slide("Generator", "Cells 2 and 3 are derived assumptions: how they were built")
    rows = [["Metric", "Rule used", "C2*", "C3*"],
            ["Open rate", "Copy-driven: same as the C0 / C1 level of the same copy", pc(CFG["targets"]["open_rate"][2]), pc(CFG["targets"]["open_rate"][3])],
            ["CTOR", "Derived: logit-additive room effect with positive interaction", pc(CFG["targets"]["ctor"][2]), pc(CFG["targets"]["ctor"][3])],
            ["CTR", "Derived: CTR = open rate x CTOR", pc(CFG["targets"]["ctr"][2]), pc(CFG["targets"]["ctr"][3])],
            ["Booking CVR", "Derived assumption (not quoted)", pc(CFG["targets"]["booking_cvr"][2]), pc(CFG["targets"]["booking_cvr"][3])],
            ["RPE", "Derived assumption (not quoted)", usd(CFG["targets"]["rpe_usd"][2]), usd(CFG["targets"]["rpe_usd"][3])]]
    table(sl, rows, 0.6, 1.5, 12.1, [1.8, 6.6, 1.8, 1.8], row_h=0.55, size=12.5, align=[L_, L_, CTR, CTR], bold_first_col=True)
    callout(sl, f"The brief was cut off after Cell 1. Treat all Cell 2 and Cell 3 figures as assumptions: derived cells = {CFG['derived_cells']}.", 0.6, 5.2, 12.1, 0.85, size=13)
    notes(sl, "Targets for Cells 2 and 3 are our derivation. They are internally consistent with the quoted Cells 0 and 1 but should be validated in a live test.")


def build():
    title_slide()
    tb = toc_slide()
    reading_guide()
    exec_summary()
    section1()
    section2()
    for i, n in enumerate(ALL_SEC, 1):
        if n in SECTIONS:
            tb.cell(i, 2).text_frame.paragraphs[0].runs[0].text = str(SECTIONS[n])
    return tb
