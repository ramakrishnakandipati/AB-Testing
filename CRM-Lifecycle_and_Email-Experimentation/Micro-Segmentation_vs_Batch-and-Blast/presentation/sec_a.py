"""Title, executive summary, TOC and sections 1-5 (context, documentation, data, overall metrics, flow-level metrics)."""
from __future__ import annotations

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from deck_lib import prs  # noqa: F401

rv, wl = ARMS[R], ARMS[W]
FR, FW = F[R]["metrics"], F[W]["metrics"]
ratio_r, ci_r = FR["conversion_rate"]["ratio"], FR["conversion_rate"]["ratio_ci_fieller"]
ratio_w, ci_w = FW["repeat_rate"]["ratio"], FW["repeat_rate"]["ratio_ci_fieller"]
ubl_ci = F[R]["claims"]["unsub_reduction_ci"]
INC = S["incremental_value"]
TOTAL_INC = sum(v["total_incremental_net_revenue_usd"] for v in INC.values())


def build_front() -> object:
    """Title, executive summary and the table of contents (slide numbers are filled in at the end). Returns the TOC table."""
    sl = prs.slides.add_slide(BLANK)
    rect(sl, 0, 0, 13.333, 7.5, NAVY)
    rect(sl, 0.9, 2.3, 0.12, 2.5, AMBER)
    text(sl, "CRM MICRO-SEGMENTATION vs BATCH-AND-BLAST", 1.25, 1.95, 11, 0.4, 14, True, AMBER)
    text(sl, "Smaller, behaviour-based audiences beat the 50,000-recipient blast", 1.25, 2.4, 11.5, 1.4, 36, True, WHITE)
    text(sl, "End-to-end flow, models, metrics and scenarios for the Revinate benchmark and Hotel Wailea", 1.25, 3.95, 11, 0.9, 19, False, PALE)
    text(sl, ["120,000 simulated CRM records  ·  six-stage GPU-accelerated pipeline  ·  FastAPI + 7-tab Streamlit dashboard",
              "Simulated data: every figure is calibrated to the stated benchmark targets, not real Revinate or Hotel Wailea data"], 1.25, 5.4, 11.3, 0.9, 14, False, PALE)

    sl = content_slide("Executive summary", "Same list, smaller audiences, far better results")
    stat(sl, 0.6, 1.5, 2.9, 1.55, f"x{ratio_r:.2f}", "Revinate email conversion", BLUE, f"{pc(rv['control']['conversion_rate'])} to {pc(rv['treatment']['conversion_rate'])}; 95% CI {ci_r[0]:.1f}-{ci_r[1]:.1f}x")
    stat(sl, 3.65, 1.5, 2.9, 1.55, f"-{100 * rv['unsub_reduction']:.0f}%", "Revinate unsubscribes", GREEN, f"{pc(rv['control']['unsub_rate'])} to {pc(rv['treatment']['unsub_rate'])}; CI lower bound {100 * ubl_ci[0]:.0f}%")
    stat(sl, 6.7, 1.5, 2.9, 1.55, f"{100 * (ratio_w - 1):+.1f}%", "Hotel Wailea repeat guests", BLUE, f"{pc(wl['control']['repeat_rate'])} to {pc(wl['treatment']['repeat_rate'])}; ADR ${wl['treatment']['adr_usd']:.2f}")
    stat(sl, 9.75, 1.5, 2.95, 1.55, f"{CAP['max_micro_audience']:,}", "Largest micro-audience", AMBER, f"cap {CAP['micro_cap']:,}; smallest blast {CAP['min_blast_audience']:,}")
    bullets(sl, [("Mechanism:", "group contacts by behaviour (RFM, ancillary spend, lead time, engagement) into segments under 5,000, send each the offer and timing that fits, and monitor fatigue."),
                 ("Guardrails hold:", f"unsubscribes fall {100 * rv['unsub_reduction']:.0f}% / {100 * wl['unsub_reduction']:.0f}% (needed > 65%), ADR is non-inferior in both tiers, net revenue per contact rises."),
                 ("Models, end to end:", "4 GPU segmenters, frequentist + Bayesian inference, 5 bandit policies over 36 arms, 3 survival models, 11 uplift learners, a fatigue-aware policy."),
                 ("Honest reading:", f"the 10x is a point estimate (P(ratio >= 10x) is only {BAY[R]['metrics']['primary_rate']['p_ratio_ge']['10.0']:.0%}); sending the micro-campaign to everyone is already near-optimal, so the fatigue guardrail monitors rather than suppresses.")],
            0.7, 3.35, 11.9, 3.5, size=15)
    notes(sl, "All data is simulated and calibrated to stated targets; results show the pipeline recovers planted effects.")

    sl = content_slide("Table of contents", "What this deck covers")
    rows = [["#", "Section", "Slide"]] + [[str(i + 1), n, ""] for i, n in enumerate(ALL_SEC)]
    toc = table(sl, rows, 0.6, 1.5, 8.2, [0.5, 6.5, 1.0], row_h=0.42, size=14, align=[CTR, L_, CTR])
    bullets(sl, [("Documentation:", "high-level end-to-end flow (section 2)."), ("Metrics:", "overall (4), flow-level (5) and stage-level (6)."),
                 ("Models:", "every model at every stage (6) and compared across the flow (7)."), ("Scenarios:", "told with the Streamlit dashboard screenshots (8)."),
                 ("Reference:", "appendix (10) and glossary with abbreviations (11).")], 9.1, 1.5, 3.7, 4.0, size=13)
    return toc


def build_s1() -> None:
    divider(ALL_SEC[0], "The problem, the hypothesis, the benchmark figures and how far to trust them")
    bullet_slide("Business context", "Why one email to 50,000+ contacts underperforms", [
        ("The blast:", "a generic '10% Off Your Next Stay' goes to the whole list. It ignores who loves the spa, who plans 90 days ahead, who stayed last month."),
        ("The cost:", f"low engagement (open {pc(rv['control']['open_rate'], 1)}, CTR {pc(rv['control']['ctr'])}), tiny conversion ({pc(rv['control']['conversion_rate'])}) and list fatigue (unsubscribes {pc(rv['control']['unsub_rate'])})."),
        ("The opportunity:", "behavioural micro-segments of fewer than 5,000 contacts, each with an offer, subject style and send day that match the segment."),
        ("The risk:", "personalisation can raise contact pressure or be bought with discounts; unsubscribes and ADR must be protected, not traded away.")],
        callout_txt="Goal: more opens, clicks, conversions and repeat stays, fewer unsubscribes, and an ADR that does not erode.")
    bullet_slide("Hypothesis", "Replace the blast with named, explainable micro-segments", [
        ("1.", "Build segments from RFM, stay history, ancillary spend and booking lead time; every segment must contain fewer than 5,000 contacts."),
        ("2.", "Name each segment from its behaviour (e.g. Anniversary Fine-Dining Repeaters) and attach the best offer, subject style and send slot."),
        ("3.", "Randomise within every cohort (50/50) so each micro-segment has a same-size blast control."),
        ("4.", "Verify uplift with frequentist, Bayesian and causal-ML methods; check timing with survival analysis; learn offers with bandits."),
        ("5.", "Guard against fatigue: model unsubscribe uplift, flag Sleeping Dogs, and require unsubscribes to fall by more than 65%.")])
    rows = [["Tier", "Population", "Claim reproduced"],
            ["Revinate global hospitality benchmark", "100,000 email sends: 50,000 blast (audiences 50,000+) vs 50,000 micro-segment (26 campaigns, each < 5,000)",
             "open 18.2% to 43.3%, CTR 0.85% to 4.20%, conversion 0.22% to 2.21% (10x), unsubscribes 0.68% to 0.19% (-72%)"],
            ["Hotel Wailea (Relais & Chateaux, adults-only, Maui)", "20,000 CRM guests: 10,000 blast vs 10,000 micro-segment (6 campaigns of 760-2,640)",
             "repeat-guest rate 6.40% to 12.82% (+100.3%) with ADR at or above $850"]]
    table_slide("The benchmark", "Two calibrated tiers", rows, [3.0, 4.6, 4.6], size=13, row_h=1.15, align=[L_, L_, L_],
                caption="Revinate and Hotel Wailea name the source of the figures. Nothing here is real guest, email or revenue data from either organisation.")
    bullet_slide("Honesty first", "What 'simulated and calibrated' means for every number in this deck", [
        ("Simulated:", "all 120,000 records are generated by data/synthetic_generator.py on the GPU."),
        ("Calibrated:", "intercepts and effect scales are solved so realised counts equal the targets to the integer (e.g. 110 and 1,105 conversions)."),
        ("Verified means:", "the simulator reproduces the stated numbers and each statistical or ML stage recovers and qualifies them correctly."),
        ("Not shown:", "that micro-segmentation produces these lifts in the real world. Assumed inputs (Wailea email funnel, ADRs, economics, lifetime values) are marked in the config."),
        ("Weak spots are reported:", "interval around the 10x, the fatigue policy, pooling that does not help where counts are large, a non-significant audience-size trend.")],
        callout_txt="Ground truth (potential outcomes, true uplift, archetypes) is used only to grade models, never as a feature.")
    cc = S["claims_check"]
    rows = [["", "Claim", "Target", "Observed"]] + [["PASS" if c["passed"] else "FAIL", c["claim"], str(c["target"]) if not isinstance(c["target"], list) else ", ".join(map(str, c["target"])),
                                                    (f"{c['observed']:.4f}" if isinstance(c["observed"], float) else (", ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in c["observed"]) if isinstance(c["observed"], list) else str(c["observed"])))] for c in cc]
    table_slide("Headline claims", f"{sum(c['passed'] for c in cc)} of {len(cc)} claims pass", rows, [0.7, 6.2, 2.6, 2.7], size=10, row_h=0.305, align=[CTR, L_, CTR, CTR], bold_first=False)
    sl = content_slide("The 10x claim", "A point estimate with an interval")
    stat(sl, 0.6, 1.5, 2.9, 1.4, f"{ratio_r:.2f}x", "Observed multiplier", BLUE, "2.21% / 0.22%, 110 vs 1,105 conversions")
    stat(sl, 3.65, 1.5, 2.9, 1.4, f"{ci_r[0]:.1f} - {ci_r[1]:.1f}x", "Fieller 95% CI", TEAL, "asymmetric; contains 10x")
    cl = F[R]["claims"]
    stat(sl, 6.7, 1.5, 2.9, 1.4, f"{1 - cl['p_ratio_le_8x']:.1%}", "P(ratio >= 8x)", GREEN, "Beta-Binomial posterior")
    stat(sl, 9.75, 1.5, 2.95, 1.4, f"{1 - cl['p_ratio_le_10x']:.1%}", "P(ratio >= 10x)", AMBER, "a coin flip, by construction")
    picture(sl, PLOTS / "03_ratio_intervals.png", 0.6, 3.1, 12.1, 3.75)
    bullet_slide("Where it is weaker", "Results that are weaker than the headline", [
        ("Ratio:", f"the 10x is the centre of an 8.4-12.4x interval; P(ratio >= 10x) is {BAY[R]['metrics']['primary_rate']['p_ratio_ge']['10.0']:.0%}."),
        ("Fatigue policy:", f"fatigue-aware net value is {FP[R]['policies']['fatigue_aware_net_value']['value_capture_vs_oracle']:.1%} of oracle vs {FP[R]['policies']['micro_segment_for_all']['value_capture_vs_oracle']:.1%} for send-all: suppression does not beat sending to everyone at the assumed economics."),
        ("Unsubscribe uplift:", "estimated from only 95-340 unsubscribe events per arm, so it is too noisy to drive suppression; its value here is monitoring."),
        ("Hierarchical pooling:", "helps small rare-event Revinate cohorts (RMSE 0.57 vs 1.04) and does not help Hotel Wailea where counts are large."),
        ("Audience size:", f"within the micro range the trend is in the expected direction but not significant (p = {F[R]['size_trend_ctr']['p_value']:.2f}); the clean contrast is under 5,000 vs 50,000+."),
        ("Survival timing:", "judged by alignment of re-bookings with the send window, not a randomised timing experiment.")])


def build_s2() -> None:
    divider(ALL_SEC[1], "Architecture, pipeline, artifacts, decision logic, serving and how to run it")
    sl = content_slide("Architecture", "End-to-end flow at a glance")
    flow_row(sl, [("Generate", "120,000 CRM records on CUDA; potential outcomes; integer-count calibration"), ("Stage 1\nSegment", "GPU K-Means, GMM, HDBSCAN, DEC; hard cap < 5,000"),
                  ("Stage 2\nFrequentist", "z, Fisher, Fieller; CUPED / CUPAC; mSPRT + OBF; BH / Holm / e-BH"), ("Stage 3\nBayesian", "Beta-Binomial (2M draws); hierarchical SVI + Pyro check")],
             0.6, 1.55, 12.1, 2.35, size=11)
    flow_row(sl, [("Stage 4\nBandits", "LinUCB, linear Thompson, neural; offer x slot x subject = 36 arms"), ("Stage 5\nSurvival", "GPU Cox, discrete-time hazard, lifelines check; send day"),
                  ("Stage 6\nCausal ML", "S/T/X/R, DML, forest, TARNet, DragonNet; quadrants; fatigue policy"), ("Serve & present", "FastAPI (3 POST endpoints) + 7-tab Streamlit; screenshots; README; this deck")],
             0.6, 4.25, 12.1, 2.35, size=11)
    notes(sl, "Every stage logs GPU status; serving runs on CPU.")
    rows = [["Stage", "Module", "Question answered", "Key output"],
            ["Data", "data/synthetic_generator.py", "What would these two audiences look like?", "120k records, true effects, 10 calibration lines"],
            ["1", "src/segmentation/", "Which behavioural segments, all under 5,000?", "named segments, centroids, serving artifact"],
            ["2", "src/frequentist/", "Is the lift real, and how big with what interval?", "p-values, Fieller CI, CUPED/CUPAC, mSPRT, BH"],
            ["3", "src/bayesian/", "How sure, and how do small cohorts pool?", "P(micro > blast), HDI, shrunk cohort ratios"],
            ["4", "src/bandits/", "Which offer, slot and subject per guest?", "regret, holdout value vs blast and oracle"],
            ["5", "src/survival/", "When will a guest re-book, when to send?", "hazard ratio, C-index, optimal send day"],
            ["6", "src/causal_ml/", "Whom does the email actually change?", "CATE, Qini, quadrants, fatigue policy"],
            ["Serve", "api/, app/", "Decide and explain in real time", "/analyze-campaign, /assign-microsegment, /predict-uplift"]]
    table_slide("Pipeline", "Eight building blocks, one question each", rows, [0.9, 3.0, 4.6, 3.8], size=12, row_h=0.55, align=[CTR, L_, L_, L_])
    sl = content_slide("Artifacts", "How data, results and presentation layers connect")
    flow_row(sl, [("config/*.yaml", "targets, cohort sizes, cap, economics, assumed list, stage knobs"), ("crm_sends.parquet", "120,000 rows, 65 columns incl. ground truth (git-ignored)"),
                  ("benchmark_runner", "runs 14 stages; a failing stage records an error and the run continues"), ("results_summary.json", "every number in the README, dashboard and this deck")],
             0.6, 1.55, 12.1, 2.35, size=11)
    flow_row(sl, [("outputs/models/", "segmenter + uplift serving bundles, CPU-only (git-ignored)"), ("outputs/plots/", "18 plots at 300 DPI"), ("FastAPI + Streamlit", "same functions: assign segment, predict uplift, analyze campaign, flows"),
                  ("README + deck", "tables, Mermaid, screenshots, 40 tests, this presentation")],
             0.6, 4.25, 12.1, 2.35, size=11)
    bullet_slide("Decision logic", "How one contact is decided in real time", [
        ("1. Segment:", "nearest centroid of the selected segmenter names the micro-segment and gives its rule, offer and action (all segments under 5,000)."),
        ("2. Predict:", "p(act) if blasted, p(act) if micro-segmented, uplift and unsubscribe uplift from the serving bundle."),
        ("3. Value:", "net value = uplift x value per booking - redeem rate x offer cost - send cost - unsubscribe uplift x LTV."),
        ("4. Quadrant and action:", "Persuadable / Sure Thing / Lost Cause / Sleeping Dog; send the micro-campaign when net value is positive, otherwise hold."),
        ("5. Time (Hotel Wailea):", "the hazard network's booking-window peak minus a 14-day nurture lead gives the optimal send day.")])
    bullet_slide("Leakage and rigor", "Rules that keep the numbers honest", [
        ("Truth for grading only:", "p0, p1, true CATE, archetypes and quadrants are never features; naming accuracy vs archetypes is an audit."),
        ("Stratified randomisation:", "50/50 within each cohort; SRM p = 1.00 in both tiers; micro audiences asserted < 5,000, blasts >= 50,000."),
        ("Cross-fitting:", "uplift and variance-reduction models predict only out-of-fold rows."),
        ("Unsupervised selection:", "the segmenter is chosen by silhouette and Davies-Bouldin, never by agreement with the hidden archetypes."),
        ("Sequential discipline:", "always-valid mSPRT and OBF for any peeking; A/A runs quantify the false-positive rate."),
        ("Reported honestly:", "selection effects (the unsubscribe-uplift estimator was chosen after seeing truth) are disclosed in the README.")])
    rows = [["Component", "GPU path"], ["Data generation, Monte-Carlo posteriors, bootstrap, CUPED", "PyTorch on CUDA (CuPy / cuML not installable on Windows)"],
            ["Segmentation", "torch-GPU K-Means and diagonal GMM (EM); DEC autoencoder; HDBSCAN on a subsample (cuML if RAPIDS is importable)"],
            ["XGBoost / CatBoost", 'device="cuda" / task_type="GPU"'], ["LightGBM", "CPU build"],
            ["Survival, hierarchical SVI, TARNet, DragonNet, neural bandit", "PyTorch CUDA"], ["LinUCB / Thompson", "batched torch.linalg on CUDA"],
            ["Serving", "CPU only: boosters are set to device=cpu after training (CUDA boosters inside FastAPI threads crash at shutdown on Windows)"],
            ["Hardware used", f"{S['acceleration'].get('gpu_name')} ({S['acceleration'].get('gpu_mem_gb')} GB), torch {S['acceleration'].get('torch')}"]]
    table_slide("GPU stack", "Where the GPU is used", rows, [4.6, 7.5], size=12, row_h=0.55, align=[L_, L_],
                caption="cuML and CuPy were not available on this Windows machine; that code path is optional and untested here.")
    rows = [["Endpoint", "Purpose", "Returns"], ["GET /health", "liveness, loaded artifacts, micro cap", "GPU status, models loaded, cap"],
            ["POST /analyze-campaign", "read out a campaign from counts", "SRM, audience-cap check, z / Fieller / Bayes per metric, unsubscribe guardrail, verdict"],
            ["POST /assign-microsegment", "which segment a guest belongs to", "segment id, name, size, rule, offer, action, nearest alternatives"],
            ["POST /predict-uplift", "per-guest causal decision", "p(blast), p(micro), uplift, unsubscribe uplift, quadrant, send-or-hold, optimal send day"],
            ["GET /presets, /benchmark", "demo inputs; headline claims", "guest and campaign presets; claims with observed numbers"]]
    table_slide("Serving", "FastAPI surface (Pydantic v2)", rows, [3.0, 3.6, 5.5], size=12, row_h=0.7, align=[L_, L_, L_],
                caption="The Streamlit app calls the same plain functions (analyze_campaign, assign_microsegment, predict_uplift), so API and dashboard cannot drift apart.")
    rows = [["Tab", "What it shows", "Stage"], ["1 Executive Readout", "KPI cards, 16 claim checks, funnel, audience size vs CTR, calibration table", "all"],
            ["2 CRM Campaign Builder", "6 guest presets, segment + uplift + email preview, campaign preview and read-out", "1, 6, 2"],
            ["3 Segmentation Explorer", "4 methods compared, segment sizes vs cap, profiles, naming", "1"],
            ["4 Statistics Deep-Dive", "ratio intervals, CUPED/CUPAC, sequential, multiplicity, Bayesian, hierarchical", "2, 3"],
            ["5 Bandits & Survival", "policy table, regret, Cox / hazard, timing hit rate", "4, 5"],
            ["6 Causal ML & Fatigue Policy", "11 uplift models, Qini, quadrants, policies, LTV sensitivity", "6"],
            ["7 End-to-End Flow", "overall and stage metrics; 6 contact journeys; 6 cohort pipelines", "all"]]
    table_slide("Dashboard", "Seven tabs, one story", rows, [3.3, 7.2, 1.6], size=12, row_h=0.62, align=[L_, L_, CTR])
    rows = [["Path", "Content"], ["config/experiment_config.yaml", "targets, cohort sizes, cap, assumptions, economics, per-stage knobs"],
            ["data/synthetic_generator.py", "GPU generator with integer-count calibration"], ["src/segmentation/ ... src/causal_ml/", "the six stages"],
            ["src/evaluation/", "benchmark runner and 18 plots"], ["src/flow.py", "end-to-end flows shared by the dashboard tab, README and this deck"],
            ["api/, app/", "FastAPI and 7-tab Streamlit"], ["scripts/", "Playwright screenshots, README updater"], ["tests/test_pipeline.py", "40 tests: calibration, cap, claims, every stage, API, flows"],
            ["presentation/", "this deck, its builder, crops and glossary"]]
    table_slide("Repository", "Repository map", rows, [4.4, 7.7], size=12, row_h=0.5, align=[L_, L_])
    bullet_slide("Run it", "From a clean checkout to results, screenshots, README and deck", [
        ("Install:", "pip install -r requirements.txt (CUDA build of torch first); python -m playwright install chromium."),
        ("Everything:", f"python run_all.py -> generate -> six stages -> pytest -> screenshots -> README (about {sum(TM.values()) / 60:.0f} min of stages on an RTX 3090)."),
        ("Quick run:", "python run_all.py --n 20000 --skip-tests."),
        ("Serve:", "uvicorn api.main:app --port 8000 (Swagger at /docs); streamlit run app/streamlit_app.py."),
        ("Deck:", "python presentation/capture_panels.py; python presentation/make_crops.py; python presentation/build_presentation.py."),
        ("Tests:", "pytest tests -q (40 pass).")])
    rows = [["Document", "What it is for"], ["README.md (11 sections)", "question, headline results, architecture, data, six stages, plots, end-to-end flow, API and dashboard, setup, layout, caveats"],
            ["config/experiment_config.yaml", "single source of truth for targets, sizes and the assumed list; commented"], ["This deck", "end-to-end narrative: documentation, metrics, models, scenarios, glossary"],
            ["outputs/results_summary.json", "machine-readable results; every table is generated from it"], ["Swagger UI (/docs)", "live, executable API documentation"],
            ["tests/test_pipeline.py", "executable specification of the claims"]]
    table_slide("Documentation map", "Where each kind of documentation lives", rows, [3.6, 8.5], size=12, row_h=0.6, align=[L_, L_])


def build_s3() -> None:
    divider(ALL_SEC[2], "How the simulated guests, cohorts, outcomes and ground truth are generated")
    bullet_slide("Generator", "One coupled draw per funnel stage gives known true effects", [
        ("Population:", "20,000 Hotel Wailea guests and 100,000 Revinate sends; 8 latent archetypes drive correlated CRM features."),
        ("Cohorts:", "Hotel Wailea 6 cohorts (760 to 2,640); Revinate 26 cohorts (450 to 4,900), archetype x hotel tier. Treatment audience = cohort size, always < 5,000."),
        ("Assignment:", "stratified 50/50 within cohort, so control and treatment counts match per cohort; Revinate control rows come from 4 blasts (52,400 to 118,000), Hotel Wailea from one blast of 52,800."),
        ("Outcomes:", "opened > clicked > converted nested through coupled uniforms; unsubscribe requires an open; Wailea adds days-to-repeat, ADR, nights, commission."),
        ("Calibration:", "bisection on the realised sample hits integer counts; a fixed (unscaled) sleeping-dog harm keeps the search monotone."),
        ("Ground truth:", "p0, p1, true CATE, true unsubscribe CATE, quadrant, best offer, booking window and per-offer response probabilities for the bandit.")])
    sl = content_slide("Cohorts", "32 micro-campaigns, every one below the 5,000 cap")
    ch = S["cohorts"]
    colbar(sl, [c["cohort_id"].replace("WAI-C", "W").replace("REV-C", "R") for c in ch], [("Audience", [c["audience_size"] for c in ch])], 0.6, 1.45, 12.1, 4.5, [BLUE], fmt="#,##0", size=8, legend=False)
    callout(sl, f"Smallest {CAP['min_micro_audience']:,}, largest {CAP['max_micro_audience']:,}; blasts: {CAP['min_blast_audience']:,} to 118,000 (all at least {CAP['batch_min']:,}). W = Hotel Wailea cohort, R = Revinate cohort.", 0.6, 6.05, 12.1, 0.7, size=12.5)
    rows = [["Feature (pre-campaign)", "Range", "Role"], ["past_stays_count (frequency)", "1-12", "RFM; segmentation, uplift, CUPED"], ["days_since_last_stay (recency)", "15-730", "RFM; anniversary gap"],
            ["historical_room_spend_usd (monetary)", "300-18,000", "RFM; value"], ["spa / fine-dining / cabana spend", "$0-20,000", "ancillary shares drive the offer"],
            ["historical_booking_lead_time_days", "3-240", "Early-Bird offer; send timing"], ["preferred_season_quarter, last_suite_category", "4 / 4 levels", "season and suite loyalty"],
            ["email_engagement_score, pre_campaign_repeat_rate", "0-1", "CUPED / CUPAC covariates"], ["contacts_last_30d", "0-26", "fatigue / Sleeping Dog signal"], ["rfm_score", "3-15", "summary index"]]
    table_slide("Features", "Guest CRM profile: pre-campaign, never touched by treatment", rows, [4.4, 1.7, 6.0], size=12, row_h=0.5, align=[L_, CTR, L_])
    sl = content_slide("Outcomes", "Nested funnel and the Hotel Wailea extras")
    flow_row(sl, [("Opened", "p_open0 vs p_open1; coupled uniforms"), ("Clicked", "requires an open; click-to-open 4.6% vs 9.7% (Revinate)"), ("Converted / repeat", "email conversion (Revinate) or repeat stay in 365 days (Wailea)"),
                  ("Unsubscribed", "requires an open; fatigue raises harm for over-mailed contacts")], 0.6, 1.6, 12.1, 2.1, size=11)
    bullets(sl, [("Wailea only:", "days_to_repeat (booking day set by the guest's window), nights, ADR, OTA booking and commission."),
                 ("Revinate only:", "email-attributed conversion with ADR and nights for converters."),
                 ("Always:", "offer sent, offer cost, net revenue, opens, clicks, unsubscribes, send day (1-21).")], 0.7, 4.1, 11.9, 2.4, size=15)
    cal = S["calibration"]
    rows = [["Tier", "Metric", "Control", "Target", "Events", "Treatment", "Target", "Events", "Rel. lift"]] + [
        [BL[r["tier"]], r["metric"], f"{r['control']:.4f}", f"{r['target_control']:.4f}", f"{r['n_control_events']:,}", f"{r['treatment']:.4f}", f"{r['target_treatment']:.4f}", f"{r['n_treatment_events']:,}", f"{r['rel_lift_realised']:+.4f}"] for r in cal]
    table_slide("Calibration", "The generator hits every target to the integer count", rows, [2.2, 1.0, 1.2, 1.2, 1.1, 1.3, 1.2, 1.1, 1.2], size=11, row_h=0.4, align=[L_] + [CTR] * 8,
                caption="Targets marked 'assumed' (Wailea open, CTR, unsubscribe, ADRs, economics) were not part of the brief; the Revinate figures and the Wailea repeat rate were.")
    sl = content_slide("Ground truth", "Persuasion quadrants: who is worth mailing")
    q = {t: FP[t]["quadrant_share_true"] for t in TIERS}
    colbar(sl, D.QUADRANTS, [(BL[t], [100 * q[t].get(k, 0) for k in D.QUADRANTS]) for t in TIERS], 0.6, 1.5, 7.3, 4.6, [TEAL, PURPLE], fmt='0.0"%"', size=11)
    bullets(sl, [("Persuadable:", "positive uplift; the target of every offer."), ("Sure Thing:", "high baseline; offer partly wasted."), ("Lost Cause:", "near-zero uplift (Revinate low-engagement archetypes)."),
                 ("Sleeping Dog:", "negative net value after unsubscribe cost; small and fatigue-linked.")], 8.2, 1.7, 4.5, 4.2, size=14)
    callout(sl, "Quadrants come from the TRUE individual probabilities and exist only to grade the models.", 0.6, 6.25, 12.1, 0.6, size=12.5)
    rows = [["Assumed input", "Value", "Why it matters"], ["Wailea open / CTR / unsubscribe targets", "24.0% to 52.0% / 1.10% to 5.60% / 0.55% to 0.15%", "email funnel for the repeat-guest tier"],
            ["ADR targets", "Wailea $850.00 to $861.40; Revinate $214.00 to $217.30", "ADR guardrail"],
            ["Economics", f"margin {CFG['economics'][W]['margin_rate']:.0%}, offer ${CFG['economics'][W]['offer_cost_usd']:.0f}, LTV loss ${CFG['economics'][W]['unsub_ltv_loss_usd']:.0f} (Wailea); LTV $85 (Revinate)", "policy and net-value results"],
            ["OTA commission", "15% to 18%; 35% of repeat stays would otherwise go OTA", "net revenue"],
            ["generator.size_precision_gamma, cohort_effect_sd", "audience-size effect and cohort heterogeneity", "size trend, pooling results"]]
    table_slide("Assumptions", "What the brief did not specify", rows, [3.7, 5.3, 3.1], size=12, row_h=0.7, align=[L_, L_, L_])


def build_s4() -> None:
    divider(ALL_SEC[3], "Whole-experiment KPIs for both tiers: control vs micro-segment")
    gm = FL.global_metrics(S)
    rows = [["Metric", "Blast (control)", "Micro-segment", "Change"]] + [[r["Metric"], r["Blast (control)"], r["Micro-segment"], r["Change"]] for r in gm]
    table_slide("Overall metrics", "Experiment scorecard", rows, [5.2, 2.2, 2.3, 2.9], size=9.5, row_h=0.27, align=[L_, CTR, CTR, CTR], highlight=[4, 12], bold_first=False)
    sl = content_slide("Overall metrics", "Multiplier by funnel metric (micro-segment / blast)")
    cats = ["Open rate", "Click-through rate", "Primary (conversion / repeat)", "Unsubscribe rate"]
    keys = {R: ["open_rate", "ctr", "conversion_rate", "unsub_rate"], W: ["open_rate", "ctr", "repeat_rate", "unsub_rate"]}
    hbar_multi(sl, cats, [(BL[t], [F[t]["metrics"][k]["ratio"] for k in keys[t]]) for t in TIERS], 0.6, 1.5, 8.2, 4.9, [TEAL, PURPLE], fmt='0.00"x"', size=12)
    bullets(sl, [("Engagement:", "opens roughly double (2.4x / 2.2x), clicks go up about 5x in both tiers."), ("Primary:", f"x{ratio_r:.1f} on Revinate conversion, x{ratio_w:.1f} on Wailea repeat stays."),
                 ("Fatigue:", f"unsubscribes drop to {FR['unsub_rate']['ratio']:.2f}x / {FW['unsub_rate']['ratio']:.2f}x, i.e. -72% / -73%.")], 9.1, 1.7, 3.7, 4.3, size=14)
    callout(sl, "Both tiers show the same pattern: bigger gains deeper in the funnel, and fewer unsubscribes.", 0.6, 6.45, 12.1, 0.5, size=12.5)
    sl = content_slide("Overall metrics", "Primary KPIs, control vs micro-segment")
    colbar(sl, ["Revinate email conversion"], [("Blast", [100 * rv["control"]["conversion_rate"]]), ("Micro-segment", [100 * rv["treatment"]["conversion_rate"]])], 0.6, 1.5, 5.9, 4.6, [ORANGE, BLUE], fmt='0.00"%"', size=13)
    colbar(sl, ["Hotel Wailea repeat guests"], [("Blast", [100 * wl["control"]["repeat_rate"]]), ("Micro-segment", [100 * wl["treatment"]["repeat_rate"]])], 6.8, 1.5, 5.9, 4.6, [ORANGE, BLUE], fmt='0.00"%"', size=13)
    callout(sl, f"x{ratio_r:.2f} (CI {ci_r[0]:.1f}-{ci_r[1]:.1f}x) and +{100 * (ratio_w - 1):.1f}% (CI {100 * (ci_w[0] - 1):+.0f}% to {100 * (ci_w[1] - 1):+.0f}%).", 0.6, 6.2, 12.1, 0.65, size=13)
    sl = content_slide("Overall metrics", "Guardrails: unsubscribes, ADR and net revenue")
    colbar(sl, ["Revinate", "Hotel Wailea"], [("Blast", [100 * rv["control"]["unsub_rate"], 100 * wl["control"]["unsub_rate"]]), ("Micro-segment", [100 * rv["treatment"]["unsub_rate"], 100 * wl["treatment"]["unsub_rate"]])],
           0.6, 1.5, 4.0, 4.5, [ORANGE, BLUE], fmt='0.00"%"', size=11)
    colbar(sl, ["Revinate", "Hotel Wailea"], [("Blast", [rv["control"]["adr_usd"], wl["control"]["adr_usd"]]), ("Micro-segment", [rv["treatment"]["adr_usd"], wl["treatment"]["adr_usd"]])],
           4.7, 1.5, 4.0, 4.5, [ORANGE, BLUE], fmt='"$"0', size=11)
    colbar(sl, ["Revinate", "Hotel Wailea"], [("Blast", [rv["control"]["net_revenue_per_contact"], wl["control"]["net_revenue_per_contact"]]), ("Micro-segment", [rv["treatment"]["net_revenue_per_contact"], wl["treatment"]["net_revenue_per_contact"]])],
           8.8, 1.5, 3.9, 4.5, [ORANGE, BLUE], fmt='"$"0.00', size=11)
    for x, t in ((0.6, "Unsubscribe rate"), (4.7, "ADR of bookers ($)"), (8.8, "Net revenue per contact ($)")):
        text(sl, t, x, 6.05, 4, 0.3, 12, True, NAVY)
    callout(sl, "Unsubscribes fall, ADR rises (never a discount) and net revenue per contact grows 10x (Revinate) and 2x (Wailea).", 0.6, 6.4, 12.1, 0.55, size=12.5)
    img_slide("Overall metrics", "Engagement funnel", PLOTS / "01_engagement_funnel.png", "Blast (orange) vs micro-segment (blue) for every funnel stage in both tiers.", h=4.6)
    sb = S["size_bands"]
    rows = [["Tier", "Audience band", "Sends", "Mean audience", "Open", "CTR", "Primary", "Unsub"]] + [
        [BL[r["property_cohort"]], r["size_band"], f"{r['n_sends']:,}", f"{r['mean_audience_size']:,.0f}", pc(r["open_rate"], 1), pc(r["ctr"]), pc(r["primary_rate"]), pc(r["unsub_rate"])] for r in sb]
    table_slide("Audience size", "Under 5,000 vs 50,000+: the audience-size contrast", rows, [2.3, 1.8, 1.2, 1.7, 1.2, 1.2, 1.3, 1.2], size=11, row_h=0.42, align=[L_, CTR, CTR, CTR, CTR, CTR, CTR, CTR],
                caption=f"Within the micro range the trend of CTR lift with audience size is not significant (p = {F[R]['size_trend_ctr']['p_value']:.2f}, {F[R]['size_trend_ctr']['n_cohorts']} cohorts): the clean contrast is under 5,000 vs 50,000+.")
    img_slide("Audience size", "Within every cohort the personalised send out-clicks its own blast look-alikes", PLOTS / "02_audience_size_vs_ctr.png",
              "Bottom dots are Lapsed Value Seekers / Deal Hunters: personalisation helps them but they stay poor click targets.", h=4.6)
    rows = [["Per 1,000 contacts", "Revinate", "Hotel Wailea"], ["Incremental conversions / repeat stays", f"{INC[R]['incremental_bookings_per_1000']:.1f}", f"{INC[W]['incremental_bookings_per_1000']:.1f}"],
            ["Unsubscribes avoided", f"{INC[R]['unsubscribes_avoided_per_1000']:.1f}", f"{INC[W]['unsubscribes_avoided_per_1000']:.1f}"],
            ["Incremental net revenue ($)", f"{INC[R]['incremental_net_revenue_per_1000_usd']:,.0f}", f"{INC[W]['incremental_net_revenue_per_1000_usd']:,.0f}"],
            ["Treated contacts", f"{INC[R]['n_treated']:,}", f"{INC[W]['n_treated']:,}"], ["Total incremental net revenue ($)", f"{INC[R]['total_incremental_net_revenue_usd']:,.0f}", f"{INC[W]['total_incremental_net_revenue_usd']:,.0f}"]]
    table_slide("Overall metrics", "Value created per 1,000 contacts", rows, [5.0, 3.5, 3.6], size=14, row_h=0.65, align=[L_, CTR, CTR],
                caption="Net of offer cost and OTA commission. Offer cost is a real cost of personalisation and is included, not ignored.")
    gr = S["guardrails"]
    rows = [["Guardrail", "Rule", "Revinate", "Hotel Wailea"], ["Unsubscribe reduction", "must exceed 65%", f"{100 * gr[R]['unsub_reduction']:.1f}%  ({'met' if gr[R]['unsub_guardrail_met'] else 'NOT met'})", f"{100 * gr[W]['unsub_reduction']:.1f}%  ({'met' if gr[W]['unsub_guardrail_met'] else 'NOT met'})"],
            ["ADR vs control", "non-inferior (TOST)", f"{gr[R]['delta_adr']:+.2f} USD  ({'breach' if gr[R]['adr_breached'] else 'OK'}; TOST p {F[R]['adr_tost']['p_value']:.0e})", f"{gr[W]['delta_adr']:+.2f} USD  ({'breach' if gr[W]['adr_breached'] else 'OK'}; TOST p {F[W]['adr_tost']['p_value']:.0e})"],
            ["Net revenue per contact", "must not fall", f"{gr[R]['delta_net_revenue_per_contact']:+.2f} USD  ({'breach' if gr[R]['net_revenue_breached'] else 'OK'})", f"{gr[W]['delta_net_revenue_per_contact']:+.2f} USD  ({'breach' if gr[W]['net_revenue_breached'] else 'OK'})"],
            ["Sample ratio", "no mismatch", f"p = {rv['srm']['p_value']:.2f}", f"p = {wl['srm']['p_value']:.2f}"], ["Audience caps", "micro < 5,000; blast >= 50,000", f"largest {CAP['max_micro_audience']:,}; smallest blast {CAP['min_blast_audience']:,}", "same cap table (32 campaigns)"]]
    table_slide("Overall metrics", "Every guardrail passes", rows, [2.8, 2.7, 3.4, 3.2], size=12, row_h=0.75, align=[L_, L_, CTR, CTR])


def build_s5() -> None:
    divider(ALL_SEC[4], "One headline metric per analysis stage, then the two end-to-end flows")
    sm = FL.stage_metrics(S)
    rows = [["Stage", "Revinate benchmark", "Hotel Wailea", "Verdict"]] + [[r["Stage"], r["Revinate benchmark"], r["Hotel Wailea"], r["Verdict"]] for r in sm]
    table_slide("Flow-level metrics", "Stage scoreboard: what each stage concluded", rows, [1.8, 3.9, 3.9, 3.6], size=9, row_h=0.4, align=[L_, L_, L_, L_])
    sl = content_slide("Flow-level metrics", "Time cost of each stage")
    names = {"segmentation": "Segmentation (4 methods)", "frequentist_tests": "Frequentist tests", "variance_reduction": "CUPED / CUPAC", "sequential": "Sequential + A/A", "multiple_testing": "Multiple testing",
             "bayesian": "Beta-Binomial MC", "bayesian_hierarchical": "Hierarchical SVI", "bandits": "Bandits (5 policies)", "survival": "Survival (3 models)", "meta_learners": "Meta-learners (7)",
             "dml_forests": "DML + forest", "deep_uplift": "TARNet + DragonNet", "fatigue_policy": "Fatigue policy", "serving": "Serving bundles"}
    ks = sorted(names, key=lambda k: -TM[k])
    hbar(sl, [names[k] for k in ks], [TM[k] for k in ks], 0.6, 1.5, 8.0, 5.3, [TEAL] * len(ks), fmt='0.0" s"', size=11)
    bullets(sl, [f"Whole benchmark: {sum(TM.values()):.0f} s on {S['acceleration'].get('gpu_name')}.", "Cross-fitted meta-learners and hierarchical SVI dominate.",
                 "Segmentation takes 14 s for four methods on 120,000 rows.", "Serving needs none of this: it loads two small CPU bundles."], 8.9, 1.7, 3.9, 4.0, size=14)
    sl = content_slide("Two flows", "Two end-to-end flows, six examples each")
    flow_row(sl, [("Flow A: contact journeys", "Six real simulated contacts (three per tier, both arms) traced through 12 steps beside the cohort-arm population rate"),
                  ("Flow B: analysis pipeline", "Six micro-segment cohorts (three per tier) through 11 analysis stages to a ship / hold decision")], 0.6, 1.55, 12.1, 1.6, size=13)
    rows = [["Flow A step", "Flow B stage"]] + [list(r) for r in zip(
        ["Contact & campaign", "CRM profile", "Micro-segment (Stage 1)", "Offer (Stage 4)", "Send timing (Stage 5)", "Opened", "Clicked", "Primary outcome", "Unsubscribe guardrail", "Causal uplift (Stage 6)", "Revenue & margin", "Ground truth (simulation)"],
        [p[0] for p in FL.PIPELINE] + [""])]
    table(sl, rows, 0.6, 3.35, 12.1, [1, 1], row_h=0.265, size=11, align=[L_, L_])
    scs = [t["scorecard"] for t in TR]
    keys = ["Scenario", "Contacts (both arms)", "Primary C", "Primary T", "Ratio", "P(T>C)", "CUPED CI shrink", "mSPRT day", "BH q", "Hier. ratio", "Pred uplift pts", "True pts", "Net rev / 1k", "Decision"]
    rows = [keys] + [[s_[k] if k != "Scenario" else s_[k].replace("Hotel Wailea - ", "W: ").replace("Revinate - ", "R: ") for k in keys] for s_ in scs]
    table_slide("Flow-level metrics", "Flow B scorecard: six cohorts side by side", rows, [3.6, 0.8, 0.8, 0.8, 0.8, 0.7, 0.8, 0.7, 0.9, 0.8, 0.8, 0.7, 1.0, 0.8], size=9, row_h=0.62, align=[L_] + [CTR] * 13,
                caption="Five cohorts ship; the One-Time Deal Hunters cohort has no conversions in either arm and is held. Raw ratios of 86x or 'n/a' come from 0-2 control events: read the hierarchical estimate.")
    sl = content_slide("Flow-level metrics", "Ship or hold: net revenue per 1,000 contacts by cohort")
    vals = [float(t["scorecard"]["Net rev / 1k"].replace("$", "").replace(",", "")) for t in TR]
    hbar(sl, [t["scorecard"]["Scenario"].replace("Hotel Wailea - ", "W: ").replace("Revinate - ", "R: ") for t in TR], vals, 0.6, 1.5, 8.3, 5.0,
         [TEAL if t["scorecard"]["Decision"] == "SHIP" else GREY for t in TR], fmt='"$"#,##0', size=11)
    bullets(sl, [("SHIP (teal):", "significant lift, no unsubscribe increase, net revenue up, audience under the cap."), ("HOLD (grey):", "no signal in either arm; keep the cohort in the pooled campaign and re-test."),
                 ("Wailea per-guest value is high:", "a persuadable repeat stay is worth about $2,243, so each cohort ships comfortably.")], 9.2, 1.7, 3.6, 4.5, size=13)
