# Partner Hub - Mobile Sticky CTA Bar Experiment

GPU-accelerated simulation and analysis of a Booking.com Partner Hub A/B test (run via AB Tasty): a persistent bottom
**"List your property"** sticky CTA bar on long (7.5k-10.5k px) mobile onboarding landing pages.

* **Hypothesis** - a sticky CTA removes scroll-back friction at 50-85% scroll depth and lifts partner acquisition.
* **Funnel** - landing view, scroll depth, CTA click, registration start, property details, onboarding completed,
  with guardrails (mis-tap rate, bounce, CLS, latency).
* **HTE** - who benefits (segment, OS, viewport, scroll behaviour) and where the bar crowds small screens (<= 680 px).
* **Arms for adaptive routing** - 0 static CTA / 1 immediate sticky bar / 2 smart scroll-triggered bar.

## Architecture
<!-- MERMAID_START -->
```mermaid
flowchart LR
  G[synthetic_generator.py<br/>95k sessions, GPU] --> F[Frequentist<br/>Z / Welch / delta-method<br/>CUPED + CUPAC / mSPRT / OBF / BH-Holm]
  G --> B[Bayesian<br/>Beta-Binomial + Pyro hierarchical]
  G --> S[Survival<br/>discrete-time hazard + Cox]
  G --> C[Causal ML<br/>S/T/X/R, DML, Forest, TARNet, DragonNet]
  G --> K[Contextual bandits<br/>Thompson / LinUCB / Neural]
  F --> R[(results_summary.json + plots)]
  B --> R
  S --> R
  C --> R
  K --> R
  R --> A[FastAPI<br/>/analyze-funnel /predict-uplift /bandit-policy]
  R --> D[Streamlit dashboard]
```

```mermaid
flowchart LR
  v[Landing page view] --> s25[Scroll 25%] --> s50[Scroll 50%] --> s75[Scroll 75%] --> s100[Scroll 100%]
  v --> cta[CTA click] --> reg[Registration start] --> det[Property details] --> done[Onboarding completed]
```
<!-- MERMAID_END -->

## Quick start
```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                                # data -> all algorithms -> plots -> tests -> screenshots -> README
python run_all.py --n 20000 --skip-screenshots   # fast smoke run
uvicorn api.main:app --port 8000                 # Swagger UI at /docs
streamlit run app/streamlit_app.py               # dashboard
pytest tests -q
```
CUDA is auto-detected (PyTorch, XGBoost `device="cuda"`, CatBoost GPU; CuPy/cuML optional). Everything falls back to CPU
(`FORCE_CPU=1` forces it). Each module logs its acceleration status.

## End-to-end flow
<!-- FLOW_START -->
Two flows, each with worked examples (same logic as the dashboard's **End-to-End Flow** tab).

**Overall experiment metrics**

| Metric | Control | Treatment | Lift |
|---|---|---|---|
| CTA click rate | 6.80% | 9.45% | +39.0% |
| Registration start | 4.10% | 5.42% | +32.2% |
| Onboarding completed | 1.45% | 1.89% | +30.4% |
| Mis-tap rate (guardrail) | 1.48% | 2.17% | +0.69 pp |
| Bounce rate (guardrail) | 26.49% | 26.21% | -0.28 pp |

### Flow A - visitor journey (4 real sessions)

**Treatment: scrolled to the mid-page, tapped the sticky bar and finished onboarding** (session #64691, treatment)

```mermaid
flowchart LR
  a0["Landing page view<br/>100%"]:::ok --> a1
  a1["Scroll depth<br/>79% reach 25%"]:::ok --> a2
  a2["CTA click<br/>9.45%"]:::ok --> a3
  a3["Registration start<br/>5.42%"]:::ok --> a4
  a4["Property details step<br/>4.45%"]:::ok --> a5
  a5["Onboarding completed<br/>1.89%"]:::ok --> a6
  a6["Guardrail: mis-tap<br/>2.17% of treatment"]:::ok
  classDef ok fill:#c7f0d2,stroke:#2f9e44
  classDef no fill:#f8c9c9,stroke:#c92a2a
```

| Stage | Reached | This session | Arm population rate |
|---|---|---|---|
| Landing page view | yes | Individual Vacation Rental Host, iOS, 932px, 8,193px page | 100% |
| Scroll depth | yes | reached 92% (needs >=25% for the bar) | 79% reach 25% / 63% reach 50% |
| CTA click | yes | clicked at 74% scroll after 6s | 9.45% |
| Registration start | yes | started registration | 5.42% |
| Property details step | yes | reached details | 4.45% |
| Onboarding completed | yes | listing live, projected GMV $11,479/yr | 1.89% |
| Guardrail: mis-tap | yes | no mis-tap | 2.17% of treatment |

**Control: high-intent partner scrolls past 55% and the CTA is out of view - never clicks** (session #7804, control)

```mermaid
flowchart LR
  a0["Landing page view<br/>100%"]:::ok --> a1
  a1["Scroll depth<br/>79% reach 25%"]:::ok --> a2
  a2["CTA click<br/>6.80%"]:::no --> a3
  a3["Registration start<br/>4.10%"]:::no --> a4
  a4["Property details step<br/>3.44%"]:::no --> a5
  a5["Onboarding completed<br/>1.45%"]:::no --> a6
  a6["Guardrail: mis-tap<br/>1.48% of control"]:::ok
  classDef ok fill:#c7f0d2,stroke:#2f9e44
  classDef no fill:#f8c9c9,stroke:#c92a2a
```

| Stage | Reached | This session | Arm population rate |
|---|---|---|---|
| Landing page view | yes | Individual Vacation Rental Host, iOS, 932px, 8,696px page | 100% |
| Scroll depth | yes | reached 84% (needs >=25% for the bar) | 79% reach 25% / 63% reach 50% |
| CTA click | no | no click (left at 84%) | 6.80% |
| Registration start | no | did not register | 4.10% |
| Property details step | no | not reached | 3.44% |
| Onboarding completed | no | not completed | 1.45% |
| Guardrail: mis-tap | yes | no mis-tap | 1.48% of control |

**Treatment on a compact phone: bar crowds the screen, mis-tap, no registration** (session #60910, treatment)

```mermaid
flowchart LR
  a0["Landing page view<br/>100%"]:::ok --> a1
  a1["Scroll depth<br/>79% reach 25%"]:::no --> a2
  a2["CTA click<br/>9.45%"]:::no --> a3
  a3["Registration start<br/>5.42%"]:::no --> a4
  a4["Property details step<br/>4.45%"]:::no --> a5
  a5["Onboarding completed<br/>1.89%"]:::no --> a6
  a6["Guardrail: mis-tap<br/>2.17% of treatment"]:::no
  classDef ok fill:#c7f0d2,stroke:#2f9e44
  classDef no fill:#f8c9c9,stroke:#c92a2a
```

| Stage | Reached | This session | Arm population rate |
|---|---|---|---|
| Landing page view | yes | B&B / Guesthouse Owner, iOS, 667px, 7,541px page | 100% |
| Scroll depth | no | reached 22% (needs >=25% for the bar) | 79% reach 25% / 63% reach 50% |
| CTA click | no | no click (left at 22%) | 9.45% |
| Registration start | no | did not register | 5.42% |
| Property details step | no | not reached | 4.45% |
| Onboarding completed | no | not completed | 1.89% |
| Guardrail: mis-tap | no | accidental mis-tap recorded | 2.17% of treatment |

**Control: the baseline path - top CTA tapped early, onboarding completed** (session #39674, control)

```mermaid
flowchart LR
  a0["Landing page view<br/>100%"]:::ok --> a1
  a1["Scroll depth<br/>79% reach 25%"]:::no --> a2
  a2["CTA click<br/>6.80%"]:::ok --> a3
  a3["Registration start<br/>4.10%"]:::ok --> a4
  a4["Property details step<br/>3.44%"]:::ok --> a5
  a5["Onboarding completed<br/>1.45%"]:::ok --> a6
  a6["Guardrail: mis-tap<br/>1.48% of control"]:::ok
  classDef ok fill:#c7f0d2,stroke:#2f9e44
  classDef no fill:#f8c9c9,stroke:#c92a2a
```

| Stage | Reached | This session | Arm population rate |
|---|---|---|---|
| Landing page view | yes | Multi-Property Manager, Android, 844px, 8,038px page | 100% |
| Scroll depth | no | reached 13% (needs >=25% for the bar) | 79% reach 25% / 63% reach 50% |
| CTA click | yes | clicked at 0% scroll after 200s | 6.80% |
| Registration start | yes | started registration | 4.10% |
| Property details step | yes | reached details | 3.44% |
| Onboarding completed | yes | listing live, projected GMV $25,002/yr | 1.45% |
| Guardrail: mis-tap | yes | no mis-tap | 1.48% of control |

### Flow B - analysis pipeline (3 scenarios x 7 stages)

```mermaid
flowchart LR
  p0["1 Data & SRM<br/>Segment sample sizes, sample-ratio check"] --> p1
  p1["2 Frequentist<br/>Segment z-test on registration start"] --> p2
  p2["3 Bayesian<br/>P(sticky > control), expected loss, hierarchical bucket"] --> p3
  p3["4 Survival<br/>Click hazard at 50-85% scroll depth"] --> p4
  p4["5 Causal ML<br/>Predicted CATE vs ground truth"] --> p5
  p5["6 Bandit routing<br/>Arm chosen by the contextual bandit"] --> p6
  p6["7 Decision<br/>Expected impact and guardrails"]
```

**Compact iPhone SE, Vacation Rental Host**

| Stage | Headline | Metrics |
|---|---|---|
| 1 Data & SRM | n = 3,366 sessions (C 1,648 / T 1,718) | Segment sessions: 3,366; Control / Treatment: 1,648 / 1,718; Segment SRM p: 0.23; Global SRM p: 0.59 |
| 2 Frequentist | reg. lift -1.40 pp (p = 0.029) | CTA click C -> T: 7.22% -> 7.45% (+3%); Registration C -> T: 4.31% -> 2.91% (-32%); Abs. lift 95% CI: [-2.66, -0.14] pp; z-test p: 0.029; Global CUPAC CI shrink: 5.0% |
| 3 Bayesian | P(T>C) = 1%; pooled 68% | P(sticky > control), segment: 0.015; Expected loss if shipped: 1.401 pp; Hierarchical lift (pooled): +0.17 pp; Hierarchical P(lift>0): 0.675 |
| 4 Survival | late hazard ratio 1.7x | Control hazard 50-85%: 0.0021; Treatment hazard 50-85%: 0.0035; Segment hazard ratio: 1.66; Global Cox HR: 1.49; Share reaching 50% scroll: 62% |
| 5 Causal ML | CATE -0.13 pp (truth -0.61) | Predicted CATE (X-learner): -0.13 pp; Ground-truth segment CATE: -0.61 pp; Global X-learner rank corr: 0.69; Recommendation: suppress / delay |
| 6 Bandit routing | arm 0: Static CTA (no sticky bar) | Chosen arm: 0 - Static CTA (no sticky bar); Oracle arm (segment truth): 2 - Smart scroll-triggered bar; Arm scores: 0: +0.0259, 1: -0.0042, 2: +0.0220; Bandit regret vs uniform (global): 120 vs 336 |
| 7 Decision | +0.0 registrations / 1k sessions | Chosen policy: Static CTA (no sticky bar); Extra registrations per 1k sessions (truth): +0.0; Immediate-bar gain per 1k (truth): -6.1; Mis-tap delta (chosen vs static): +0.00 pp; Mis-tap guardrail: OK; Bandit matches oracle: no |

**Standard Android, First-Time Host (paid)**

| Stage | Headline | Metrics |
|---|---|---|
| 1 Data & SRM | n = 5,084 sessions (C 2,589 / T 2,495) | Segment sessions: 5,084; Control / Treatment: 2,589 / 2,495; Segment SRM p: 0.19; Global SRM p: 0.59 |
| 2 Frequentist | reg. lift +1.13 pp (p = 0.041) | CTA click C -> T: 4.83% -> 7.98% (+65%); Registration C -> T: 3.51% -> 4.65% (+32%); Abs. lift 95% CI: [+0.05, +2.22] pp; z-test p: 0.041; Global CUPAC CI shrink: 5.0% |
| 3 Bayesian | P(T>C) = 98%; pooled 100% | P(sticky > control), segment: 0.979; Expected loss if shipped: 0.004 pp; Hierarchical lift (pooled): +0.92 pp; Hierarchical P(lift>0): 1.000 |
| 4 Survival | late hazard ratio 2.3x | Control hazard 50-85%: 0.0025; Treatment hazard 50-85%: 0.0058; Segment hazard ratio: 2.35; Global Cox HR: 1.49; Share reaching 50% scroll: 62% |
| 5 Causal ML | CATE +4.37 pp (truth +1.75) | Predicted CATE (X-learner): +4.37 pp; Ground-truth segment CATE: +1.75 pp; Global X-learner rank corr: 0.69; Recommendation: show sticky bar |
| 6 Bandit routing | arm 2: Smart scroll-triggered bar | Chosen arm: 2 - Smart scroll-triggered bar; Oracle arm (segment truth): 1 - Immediate sticky bar; Arm scores: 0: +0.0673, 1: +0.0938, 2: +0.1022; Bandit regret vs uniform (global): 120 vs 336 |
| 7 Decision | +16.0 registrations / 1k sessions | Chosen policy: Smart scroll-triggered bar; Extra registrations per 1k sessions (truth): +16.0; Immediate-bar gain per 1k (truth): +17.5; Mis-tap delta (chosen vs static): +0.00 pp; Mis-tap guardrail: OK; Bandit matches oracle: no |

**Pro Max iOS, Boutique Hotelier (retargeting)**

| Stage | Headline | Metrics |
|---|---|---|
| 1 Data & SRM | n = 1,878 sessions (C 900 / T 978) | Segment sessions: 1,878; Control / Treatment: 900 / 978; Segment SRM p: 0.07; Global SRM p: 0.59 |
| 2 Frequentist | reg. lift +1.52 pp (p = 0.171) | CTA click C -> T: 8.11% -> 12.07% (+49%); Registration C -> T: 5.33% -> 6.85% (+28%); Abs. lift 95% CI: [-0.64, +3.68] pp; z-test p: 0.171; Global CUPAC CI shrink: 5.0% |
| 3 Bayesian | P(T>C) = 91%; pooled 100% | P(sticky > control), segment: 0.914; Expected loss if shipped: 0.045 pp; Hierarchical lift (pooled): +1.72 pp; Hierarchical P(lift>0): 0.995 |
| 4 Survival | late hazard ratio 2.1x | Control hazard 50-85%: 0.0027; Treatment hazard 50-85%: 0.0057; Segment hazard ratio: 2.11; Global Cox HR: 1.49; Share reaching 50% scroll: 62% |
| 5 Causal ML | CATE +6.79 pp (truth +2.37) | Predicted CATE (X-learner): +6.79 pp; Ground-truth segment CATE: +2.37 pp; Global X-learner rank corr: 0.69; Recommendation: show sticky bar |
| 6 Bandit routing | arm 2: Smart scroll-triggered bar | Chosen arm: 2 - Smart scroll-triggered bar; Oracle arm (segment truth): 1 - Immediate sticky bar; Arm scores: 0: +0.1581, 1: +0.1890, 2: +0.2115; Bandit regret vs uniform (global): 120 vs 336 |
| 7 Decision | +22.1 registrations / 1k sessions | Chosen policy: Smart scroll-triggered bar; Extra registrations per 1k sessions (truth): +22.1; Immediate-bar gain per 1k (truth): +23.7; Mis-tap delta (chosen vs static): +0.00 pp; Mis-tap guardrail: OK; Bandit matches oracle: no |

**Overall scorecard across examples**

| Scenario | n | Reg lift (pp) | z p | P(T>C) | Hazard x | CATE (pp) | True CATE (pp) | Chosen arm | Oracle arm | Gain /1k | Mis-tap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Compact iPhone SE, Vacation Rental Host | 3366 | -1.40 | 0.029 | 0.01 | 1.7 | -0.13 | -0.61 | 0 | 2 | +0.0 | OK |
| Standard Android, First-Time Host (paid) | 5084 | +1.13 | 0.041 | 0.98 | 2.3 | +4.37 | +1.75 | 2 | 1 | +16.0 | OK |
| Pro Max iOS, Boutique Hotelier (retargeting) | 1878 | +1.52 | 0.171 | 0.91 | 2.1 | +6.79 | +2.37 | 2 | 1 | +22.1 | OK |

_Reading it:_ segment-level tests are noisy (1.9k-5k sessions), so decisions should rest on the pooled Bayesian, CATE and bandit stages. Per-segment CATE predictions can overshoot ground truth, and the bandit does not always match the oracle arm.
<!-- FLOW_END -->

## Results
<!-- METRICS_START -->
**95,000 sessions** · SRM p = 0.590 (pass) · hardware: NVIDIA GeForce RTX 3090

| KPI | Control | Treatment | Rel. lift | 95% CI (abs) | z-test p | P(T>C) Bayes |
|---|---|---|---|---|---|---|
| CTA click | 6.80% | 9.45% | +39.0% | [+2.30, +3.00] pp | 1.7e-50 | - |
| Registration start | 4.10% | 5.42% | +32.2% | [+1.05, +1.59] pp | 1.4e-21 | 1.0000 |
| Property details step | 3.44% | 4.45% | +29.6% | [+0.77, +1.26] pp | 8.9e-16 | - |
| Onboarding completed | 1.45% | 1.89% | +30.4% | [+0.28, +0.60] pp | 1.2e-07 | 1.0000 |

Delta-method registration to completion ratio: control 0.353 vs treatment 0.349 (p = 0.74) - the lift comes from *more* registrations, not better step quality.

**Variance reduction (CI width reduction)**

| KPI | CUPED | CUPED + leads | CUPAC (GPU XGBoost, 5-fold OOF) |
|---|---|---|---|
| registration_started | 2.4% | 2.8% | 5.0% |
| lower_funnel_completed | 1.2% | 1.5% | 2.7% |

**Sequential monitoring** (first significant day)

| KPI | mSPRT | O'Brien-Fleming |
|---|---|---|
| cta_clicked | 1 | 2 |
| registration_started | 3 | 4 |
| lower_funnel_completed | 5 | 5 |

A/A false-positive rate with daily peeking: naive 24.7% · mSPRT 1.3% · OBF 5.3%

**Multiple testing**: 45 tests (stages x device/segment slices) -> raw 41, BH 41, Holm 38 rejections.

**Survival**: control click hazard falls from 0.0069 (0-50% scroll) to 0.0022 (50-85%); the sticky bar keeps 2.4x the control hazard there. Cox HR = 1.49.

**CATE model comparison (registration start, out-of-fold)**

| Model | RMSE vs true CATE | Rank corr | Compact-viewport sign acc. | Qini |
|---|---|---|---|---|
| s | 0.0179 | 0.67 | 0.14 | 408 |
| t | 0.0271 | 0.55 | 0.48 | 333 |
| x | 0.0216 | 0.69 | 0.69 | 373 |
| r | 0.0236 | 0.63 | 0.70 | 364 |
| linear_dml | 0.0207 | 0.59 | 0.55 | 376 |
| causal_forest | 0.0221 | 0.37 | 0.05 | 302 |
| tarnet | 0.0215 | 0.68 | 0.50 | 393 |
| dragonnet | 0.0217 | 0.67 | 0.44 | 373 |

**Contextual bandits (40k replay rounds)**

| Policy | Total regret | Mean reward | Arm share on compact (0/1/2) |
|---|---|---|---|
| thompson | 120 | 0.0475 | [0.51, 0.08, 0.41] |
| linucb | 149 | 0.0465 | [0.28, 0.14, 0.58] |
| neural | 145 | 0.0468 | [0.18, 0.1, 0.72] |
| uniform | 336 | 0.0421 | [0.33, 0.34, 0.33] |
| always_sticky | 317 | 0.0419 | [0.0, 1.0, 0.0] |
<!-- METRICS_END -->

## Plots
<!-- PLOTS_START -->
**Bandit Regret**

![bandit_regret](outputs/plots/bandit_regret.png)

**Bayesian Posteriors**

![bayesian_posteriors](outputs/plots/bayesian_posteriors.png)

**Cate Heatmap Viewport Segment**

![cate_heatmap_viewport_segment](outputs/plots/cate_heatmap_viewport_segment.png)

**Cta Click Depth**

![cta_click_depth](outputs/plots/cta_click_depth.png)

**Funnel**

![funnel](outputs/plots/funnel.png)

**Guardrail Misclick**

![guardrail_misclick](outputs/plots/guardrail_misclick.png)

**Qini**

![qini](outputs/plots/qini.png)

**Scroll Dropoff**

![scroll_dropoff](outputs/plots/scroll_dropoff.png)

**Sequential Monitoring**

![sequential_monitoring](outputs/plots/sequential_monitoring.png)

**Survival Hazard**

![survival_hazard](outputs/plots/survival_hazard.png)

**Variance Reduction**

![variance_reduction](outputs/plots/variance_reduction.png)
<!-- PLOTS_END -->

## Live API and UI screenshots
<!-- SCREENSHOTS_START -->
**Api Analyze Funnel**

![api_analyze_funnel](outputs/screenshots/api_analyze_funnel.png)

**Api Bandit Policy**

![api_bandit_policy](outputs/screenshots/api_bandit_policy.png)

**Api Health**

![api_health](outputs/screenshots/api_health.png)

**Api Predict Uplift**

![api_predict_uplift](outputs/screenshots/api_predict_uplift.png)

**Api Swagger Docs**

![api_swagger_docs](outputs/screenshots/api_swagger_docs.png)

**Streamlit Bandit**

![streamlit_bandit](outputs/screenshots/streamlit_bandit.png)

**Streamlit Bayes Survival**

![streamlit_bayes_survival](outputs/screenshots/streamlit_bayes_survival.png)

**Streamlit Causal**

![streamlit_causal](outputs/screenshots/streamlit_causal.png)

**Streamlit Flow**

![streamlit_flow](outputs/screenshots/streamlit_flow.png)

**Streamlit Frequentist**

![streamlit_frequentist](outputs/screenshots/streamlit_frequentist.png)

**Streamlit Live**

![streamlit_live](outputs/screenshots/streamlit_live.png)

**Streamlit Overview**

![streamlit_overview](outputs/screenshots/streamlit_overview.png)
<!-- SCREENSHOTS_END -->

## Presentation
`presentation/PartnerHub_Sticky_CTA_End_to_End.pptx` (PDF copy alongside): 45 slides covering the end-to-end flow, high-level
documentation, every model compared across the flow, flow/stage/overall metrics, the Streamlit scenario story, an appendix,
and a glossary (abbreviations, domain terms, statistics/ML terms). Rebuild with
`python presentation/make_crops.py && python presentation/build_presentation.py`.

## Repository layout
`config/` experiment setup; `data/synthetic_generator.py` GPU generator (calibrated by bisection on realised draws,
with per-session counterfactual outcomes for all 3 arms); `src/frequentist|bayesian|survival|bandits|causal_ml` algorithms;
`src/evaluation` benchmark and plots; `api/` FastAPI; `app/` Streamlit; `scripts/` Playwright and README automation; `tests/`.

## Notes and honest caveats
* Data are synthetic; the calibrated lifts (+39.0% CTA, +32.2% registration, +30.4% completion) are *designed*, so the value
  of this repo is the method stack, not the numbers.
* Scroll depth is generated as treatment-invariant, which makes it a valid HTE slice but ignores any real effect of the bar on reading depth.
* Arm 2 (smart trigger) is not part of the 50/50 A/B; its outcomes are simulated counterfactuals used for bandit replay only.
* Variance reduction on rare binary outcomes is modest (single-digit % CI shrinkage).
