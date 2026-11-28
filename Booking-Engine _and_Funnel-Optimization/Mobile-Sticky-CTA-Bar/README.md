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
