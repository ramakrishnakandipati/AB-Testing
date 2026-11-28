# Audience-Segmented Experience Popups: Optimizely Hospitality Benchmark

A GPU-accelerated simulation, analysis and serving stack for one A/B test: **the same hotel offer
(15% off + complimentary breakfast on 2+ night stays) shown through audience-specific triggers instead of a
site-wide blanket modal.** The target is a **+213% booking-conversion lift (3.13x)** at the same discount budget,
with lower dismissal and bounce and higher net margin per visitor.

| | Control (variant 0) | Treatment (variant 1) |
|---|---|---|
| Popup | Full-screen blanket modal, 3 s after landing, for everyone | First-time browsers: bottom-left discovery badge after 35 s or 50% scroll. Loyalty members: personalised banner on login/search. Cart abandoners: urgency overlay only on exit intent at checkout |
| Offer | 15% off + free breakfast | identical |

> **Synthetic data.** Everything here is simulated. The generator is *calibrated* to the benchmark numbers (it solves
> logistic intercepts by bisection so the realised arm means hit the targets), so the headline lift reproduces by
> construction. The interesting results are the methods' behaviour on that data: interval coverage, variance
> reduction, error control, and how well the causal models recover the known individual effects.

## Results

<!-- METRICS_START -->
**110,000 sessions** · SRM p = 0.995 (pass) · hardware: NVIDIA GeForce RTX 3090

| KPI | Control (blanket modal) | Treatment (segmented) | Change | p-value |
|---|---|---|---|---|
| **Booking CVR (primary)** | 1.60% | 5.02% | +213.9% (3.14x) | 1.0e-220 |
| Modal shown | 96.0% | 54.5% | -41.5 pp | 0.0e+00 |
| Dismissed immediately (of shown) - guardrail | 78.4% | 24.1% | -54.3 pp | 0.0e+00 |
| Immediate bounce - guardrail | 34.2% | 14.8% | -19.4 pp | 0.0e+00 |
| Net margin / visitor | $4.56 | $14.61 | +220% | 0.0e+00 |

| Segment | CVR control | CVR treatment | Relative lift | Shown (T) | Margin/visitor C → T |
|---|---|---|---|---|---|
| Cart_Abandoner | 1.91% | 7.72% | +303% | 28% | $5.88 → $22.96 |
| First_Time_Browser | 0.95% | 2.65% | +178% | 60% | $2.61 → $7.57 |
| Loyalty_Member | 2.40% | 6.79% | +184% | 66% | $6.69 → $19.62 |

| Method | Result |
|---|---|
| Fieller 95% CI for relative lift | +191.6% to +238.8% |
| Delta-method (log ratio) CI | +191.2% to +238.3% |
| Naive normal CI on the ratio (symmetric) | +190.3% to +237.4% |
| GPU bootstrap CI | +191.6% to +238.2% |
| Fisher exact p | 4.7e-231 |
| CI shrink: CUPED / CUPAC-XGB / CUPAC-LGBM | 7.3% / 8.7% / 8.6% |
| mSPRT / OBF stop day | 1 / 2 |
| A/A false positives (naive peek / mSPRT / OBF) | 26.0% / 1.3% / 5.0% |
| Bayes P(segmented > blanket), expected loss | 1.0000, 0.00e+00 |
| Bayes lift 95% CrI | +191.2% to +238.3% |
| Hierarchical odds ratio (30 cells, GPU SVI) | 3.16 |
| Multiple testing (BH / Holm rejections) | 15 / 15 of 15 |
| Net incremental margin / visitor | $10.05 |

**Persona classifier**: accuracy 97.8%, macro-F1 0.980, 2.1 ms / prediction.

| Segment | Recommended trigger delay (s) | Trigger value | 3 s blanket | 35 s rule |
|---|---|---|---|---|
| First_Time_Browser | 30 | 0.659 | 0.262 | 0.643 |
| Loyalty_Member | 40 | 0.644 | 0.190 | 0.643 |
| Cart_Abandoner | 45 | 0.627 | 0.158 | 0.609 |

**Bandits** (simulated expected net margin per visitor)

| Policy | Margin / visitor ($) | Cumulative regret |
|---|---|---|
| thompson | 16.79 | 161,373 |
| linucb | 16.87 | 146,856 |
| epsilon_greedy | 16.89 | 144,664 |
| neural | 15.57 | 235,759 |
| oracle | 18.23 | - |
| shipped_segment_rules | 14.78 | - |
| blanket_modal | 4.65 | - |
| no_popup | 15.31 | - |
| uniform_random | 8.99 | - |

**Causal ML** (CATE vs known truth; probability scale)

| Model | Corr with true CATE | PEHE |
|---|---|---|
| dragonnet | 0.759 | 0.0353 |
| tarnet | 0.748 | 0.0364 |
| t_lightgbm | 0.738 | 0.0367 |
| x_xgboost | 0.734 | 0.0363 |
| t_xgboost | 0.728 | 0.0373 |
| r_xgboost | 0.728 | 0.0368 |
| s_xgboost | 0.725 | 0.0369 |
| t_catboost | 0.697 | 0.0401 |
| causal_forest | 0.692 | 0.0386 |
| linear_dml | 0.632 | 0.0416 |

**Persuasion quadrants** (learner `t_lightgbm`): accuracy 72.6%; recall Persuadable 94%, Sure_Thing 59%, Lost_Cause 41%, Do_Not_Disturb 14%

| Targeting policy | Expected net margin / visitor ($) |
|---|---|
| Blanket modal | 4.71 |
| Segmented rules (as shipped) | 14.80 |
| Model-targeted (uplift) | 14.73 |
| Oracle (true effects) | 15.33 |
<!-- METRICS_END -->

Definitions: *dismissed* is conditional on the modal being shown; *bounce*, *shown* and *booked* are per visitor; a
booked visitor never counts as bounced. Discount (15%) and breakfast cost ($14) are charged whenever a visitor who
books was shown a popup, so organic bookers who still receive the offer burn margin.

## Architecture

<!-- MERMAID_START -->
```mermaid
flowchart LR
  G["synthetic_generator.py<br/>110k sessions, CUDA, potential outcomes"] --> F["Frequentist<br/>z / Fisher / Fieller, CUPED + CUPAC,<br/>mSPRT + OBF, BH-Holm"]
  G --> B["Bayesian<br/>Beta-Binomial MC + hierarchical SVI"]
  G --> S["Persona classifier<br/>+ discrete-time hazard timing"]
  G --> K["Contextual bandits<br/>TS / LinUCB / neural"]
  G --> C["Causal ML<br/>S/T/X/R, DML, forest, TARNet, DragonNet"]
  F --> R[("results_summary.json + plots")]
  B --> R
  S --> R
  K --> R
  C --> R
  R --> A["FastAPI<br/>/trigger-decision /predict-uplift /analyze-experiment"]
  R --> D["Streamlit dashboard + popup simulator"]
```

```mermaid
flowchart LR
  v["Visitor lands"] --> a{"Arm"}
  a -->|"control"| m["Blanket modal at 3 s<br/>(everyone, full-screen)"]
  a -->|"treatment"| p{"Audience + trigger"}
  p -->|"first-time browser<br/>35 s or 50% scroll"| b["Discovery badge"]
  p -->|"loyalty member<br/>login / search"| n["Member banner"]
  p -->|"cart abandoner<br/>exit intent at checkout"| x["Urgency overlay"]
  p -->|"trigger not met"| q["No popup"]
  m --> o["Dismiss / bounce / book"]
  b --> o
  n --> o
  x --> o
  q --> o
```
<!-- MERMAID_END -->

```text
config/experiment_config.yaml   offer, segment mix, trigger rules, calibration targets, economics, GPU flags
data/synthetic_generator.py     CUDA generator with potential outcomes (true CATE, true quadrant)
src/utils                       gpu_backend (CUDA detection, XGB/CatBoost/LightGBM params), metrics (SRM, guardrails)
src/frequentist                 z / Fisher / Welch / Fieller, CUPED+CUPAC, mSPRT+OBF, BH/Holm
src/bayesian                    Beta-Binomial (GPU MC), hierarchical audience x device x stage (GPU SVI)
src/segmentation                persona classifier (XGBoost GPU) + GPU KMeans intent clusters
src/survival                    discrete-time hazard for trigger timing
src/bandits                     Thompson, LinUCB, neural, epsilon-greedy contextual bandits
src/causal_ml                   S/T/X/R learners, LinearDML, CausalForestDML, TARNet, DragonNet, quadrants
src/evaluation                  benchmark_runner (-> results_summary.json) and 300 DPI visualizer
api/                            FastAPI + Pydantic v2
app/streamlit_app.py            10-tab dashboard with live popup simulator
scripts/                        Playwright screenshots, README injection
tests/test_pipeline.py          calibration, SRM, Fieller, CUPAC, sequential, uplift, API
```

## Quick start

```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                       # generate -> benchmark -> pytest -> screenshots -> README
python data/synthetic_generator.py      # just the data (prints calibration table)
uvicorn api.main:app --port 8000        # Swagger at /docs
streamlit run app/streamlit_app.py
pytest tests -q
```

Every module logs its acceleration status. Measured here on an RTX 3090: the full benchmark takes about 2.5 minutes.
cuML and CuPy are optional and auto-detected; without them the classifier and clustering use XGBoost-GPU and torch.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | CUDA / library status, models loaded |
| `POST /trigger-decision` | For one live session: is the segment's trigger met, expected P(book) under blanket vs segmented, uplift, quadrant, margin under each option, show/suppress with a reason |
| `POST /predict-uplift` | Batch CATE, quadrant and suppress flag |
| `POST /analyze-experiment` | From raw arm counts: SRM, z, Fisher, Fieller CI, Bayesian P(T>C), guardrails, ship decision |

## Method notes and caveats

- **Calibration.** Each segment x arm CVR, the shown rate, dismissal and bounce are hit on the realised sample.
  Randomisation is stratified by audience segment so both arms have the same mix; the pooled lift is then +213.9%
  (the segment targets themselves imply +213.5%; the brief's rounded 1.60% / 5.01% give +213.1%).
- **Fieller vs naive CI.** At a 3x ratio the sampling distribution of p1/p0 is right-skewed. Fieller's interval is
  asymmetric around the estimate; the naive normal interval is forced symmetric.
- **CUPED / CUPAC.** Only pre-experiment covariates are used (historical CVR, 90-day sessions, segment, device,
  tier). Gains on a ~3% binary outcome are modest by nature (single-digit percent CI narrowing).
- **Ground-truth quadrants** are defined against the *blanket-modal control*: Do-Not-Disturb has a negative true
  effect; Sure Thing has baseline booking probability >= 3% and organic bookings >= 40% of treated bookings;
  Persuadable has a positive effect above 1 pp; the rest are Lost Causes. They are therefore "relative to the blanket
  baseline", not relative to showing no popup at all.
- **Do-Not-Disturb is hard.** The uplift models recover the overall effect structure well (corr ~0.7-0.76) but find
  only a minority of true Do-Not-Disturb visitors; model-targeted suppression does not beat the shipped segment rules
  in this simulation.
- **Bandit simulator.** Rewards are expected margin from the generator's true probabilities; in that simulator
  "no popup" is competitive with the shipped rules because treatment visitors who are not shown a popup are modelled as
  escaping the blanket modal's friction and organic bookers avoid the discount. Read the bandit table as a method
  comparison, not a product recommendation.
- **Timing model.** The hazard model is fit on observed session length; the readiness term in the trigger value is a
  modelling assumption, so recommended delays are a heuristic.
- **Hierarchical Bayes** is a hand-written torch mean-field SVI on aggregated cell counts (not Pyro).

## Plots

<!-- PLOTS_START -->
<img src="outputs/plots/01_lift_breakdown.png" width="480" alt="01_lift_breakdown"/>
<img src="outputs/plots/02_funnel_guardrails.png" width="480" alt="02_funnel_guardrails"/>
<img src="outputs/plots/03_fieller_vs_naive_ci.png" width="480" alt="03_fieller_vs_naive_ci"/>
<img src="outputs/plots/04_variance_reduction.png" width="480" alt="04_variance_reduction"/>
<img src="outputs/plots/05_sequential.png" width="480" alt="05_sequential"/>
<img src="outputs/plots/06_quadrants_truth.png" width="480" alt="06_quadrants_truth"/>
<img src="outputs/plots/07_segment_device_heatmap.png" width="480" alt="07_segment_device_heatmap"/>
<img src="outputs/plots/08_bayesian_posteriors.png" width="480" alt="08_bayesian_posteriors"/>
<img src="outputs/plots/09_survival_trigger_timing.png" width="480" alt="09_survival_trigger_timing"/>
<img src="outputs/plots/10_bandit_regret.png" width="480" alt="10_bandit_regret"/>
<img src="outputs/plots/11_qini.png" width="480" alt="11_qini"/>
<img src="outputs/plots/12_cate_comparison.png" width="480" alt="12_cate_comparison"/>
<img src="outputs/plots/13_quadrant_confusion.png" width="480" alt="13_quadrant_confusion"/>
<!-- PLOTS_END -->

## Screenshots

<!-- SCREENSHOTS_START -->
#### api analyze experiment

![api_analyze_experiment](outputs/screenshots/api_analyze_experiment.png)

#### api health

![api_health](outputs/screenshots/api_health.png)

#### api predict uplift

![api_predict_uplift](outputs/screenshots/api_predict_uplift.png)

#### api swagger docs

![api_swagger_docs](outputs/screenshots/api_swagger_docs.png)

#### api trigger abandoner

![api_trigger_abandoner](outputs/screenshots/api_trigger_abandoner.png)

#### api trigger browser

![api_trigger_browser](outputs/screenshots/api_trigger_browser.png)

#### api trigger gold member

![api_trigger_gold_member](outputs/screenshots/api_trigger_gold_member.png)

#### streamlit audience

![streamlit_audience](outputs/screenshots/streamlit_audience.png)

#### streamlit bandits

![streamlit_bandits](outputs/screenshots/streamlit_bandits.png)

#### streamlit bayesian

![streamlit_bayesian](outputs/screenshots/streamlit_bayesian.png)

#### streamlit causal

![streamlit_causal](outputs/screenshots/streamlit_causal.png)

#### streamlit frequentist

![streamlit_frequentist](outputs/screenshots/streamlit_frequentist.png)

#### streamlit funnel

![streamlit_funnel](outputs/screenshots/streamlit_funnel.png)

#### streamlit overview

![streamlit_overview](outputs/screenshots/streamlit_overview.png)

#### streamlit sequential

![streamlit_sequential](outputs/screenshots/streamlit_sequential.png)

#### streamlit simulator

![streamlit_simulator](outputs/screenshots/streamlit_simulator.png)

#### streamlit simulator abandoner

![streamlit_simulator_abandoner](outputs/screenshots/streamlit_simulator_abandoner.png)

#### streamlit simulator member

![streamlit_simulator_member](outputs/screenshots/streamlit_simulator_member.png)

#### streamlit simulator surething

![streamlit_simulator_surething](outputs/screenshots/streamlit_simulator_surething.png)

#### streamlit variance

![streamlit_variance](outputs/screenshots/streamlit_variance.png)

<!-- SCREENSHOTS_END -->
