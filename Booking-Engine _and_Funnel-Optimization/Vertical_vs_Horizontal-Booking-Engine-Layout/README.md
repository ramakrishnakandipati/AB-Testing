# Arenaturist Booking-Engine Layout A/B — Horizontal Bar vs Vertical Step-by-Step

GPU-accelerated statistical, Bayesian and causal-ML analysis of a 75,000-session booking-widget experiment
(Control: single-row **Horizontal Bar**, Treatment: progressive **Vertical Step-by-Step** layout), with a FastAPI decision service and a Streamlit dashboard.

> **Data note.** All sessions are *synthetic*, produced by a data-generating process calibrated to the empirical priors
> (control ≈ 0.23 % CVR, treatment ≈ 0.32–0.35 %) with an embedded ground-truth CATE, so every estimator can be benchmarked
> against the truth (PEHE, bias). Nothing here is real customer data.

## Architecture

<!-- MERMAID_START -->
```mermaid
flowchart LR
  G[generator.py<br/>75k sessions + true CATE] --> F[Frequentist<br/>Z / CUPED / mSPRT]
  G --> B[Bayesian<br/>Beta-Binomial + GPU hierarchical SVI]
  G --> M[Meta-learners S/T/X/R/DR<br/>XGB-GPU / LGBM / CatBoost-GPU]
  G --> C[CausalForestDML + AIPW]
  G --> D[TARNet / DragonNet<br/>PyTorch CUDA]
  M --> E[Consensus CATE]
  C --> E
  D --> E
  E --> P[Policy evaluator<br/>PEHE / Qini / OPE]
  F --> O[(output/metrics + models)]
  B --> O
  P --> O
  O --> A[FastAPI /recommend-layout]
  O --> S[Streamlit dashboard]
```

```mermaid
flowchart LR
  s0[session_start] --> s1[date_selected] --> s2[room_viewed] --> s3[checkout_initiated] --> s4[booking_confirmed]
  s1 -.abandon.-> x[cognitive_abandonment_step]
  s2 -.abandon.-> x
  s3 -.abandon.-> x
```
<!-- MERMAID_END -->

## Results (auto-generated)

<!-- METRICS_START -->
**75,000 sessions** · control CVR **0.234%** · treatment CVR **0.340%** · relative lift **+45.2%** · true (DGP) ATE 0.100 pp

| Test | Estimate | 95 % interval | p / probability |
|---|---|---|---|
| Z-test | 0.106 pp | [0.029, 0.182] | p = 0.0068 |
| CUPED | 0.106 pp | [0.029, 0.182] | variance -0.0% |
| Beta-Binomial | 0.105 pp | [0.029, 0.181] | P(V>H) = 99.69% |
| mSPRT | first significant at n = 12000 | — | final p = 0.0331 |

### Model benchmark (`output/metrics/model_comparison.csv`)

| Model | Family | ATE | Rel. lift % | Bias | PEHE | corr(tau_hat, tau) | Qini | AUUC | Uplift@20% (true) | Uplift@30% (true) |
|---|---|---|---|---|---|---|---|---|---|---|
| S-Learner [XGB] | Meta-Learner | 0.00089 | 38.2 | -0.00011 | 0.00118 | 0.107 | 0.00012 | 0.00038 | 0.00109 | 0.00109 |
| T-Learner [XGB] | Meta-Learner | 0.00105 | 44.9 | 0.00005 | 0.00332 | 0.144 | 0.00016 | 0.00042 | 0.00116 | 0.00114 |
| X-Learner [XGB] | Meta-Learner | 0.00106 | 45.2 | 0.00006 | 0.00091 | 0.115 | 0.00001 | 0.00027 | 0.00110 | 0.00110 |
| R-Learner [XGB] | Meta-Learner | 0.00105 | 44.8 | 0.00005 | 0.00099 | 0.098 | 0.00000 | 0.00027 | 0.00111 | 0.00107 |
| DR-Learner [XGB] | Meta-Learner | 0.00106 | 45.1 | 0.00006 | 0.00122 | 0.049 | 0.00004 | 0.00030 | 0.00113 | 0.00108 |
| S-Learner [LGBM] | Meta-Learner | 0.00086 | 36.6 | -0.00014 | 0.00115 | 0.104 | 0.00013 | 0.00039 | 0.00109 | 0.00109 |
| T-Learner [LGBM] | Meta-Learner | 0.00100 | 42.9 | 0.00000 | 0.00366 | 0.123 | 0.00008 | 0.00035 | 0.00113 | 0.00112 |
| X-Learner [LGBM] | Meta-Learner | 0.00104 | 44.4 | 0.00004 | 0.00088 | 0.131 | 0.00003 | 0.00029 | 0.00111 | 0.00110 |
| R-Learner [LGBM] | Meta-Learner | 0.00105 | 44.9 | 0.00005 | 0.00101 | 0.080 | 0.00003 | 0.00029 | 0.00111 | 0.00107 |
| DR-Learner [LGBM] | Meta-Learner | 0.00106 | 45.1 | 0.00006 | 0.00106 | 0.065 | 0.00005 | 0.00031 | 0.00111 | 0.00108 |
| S-Learner [CatBoost] | Meta-Learner | 0.00049 | 20.8 | -0.00051 | 0.00093 | 0.114 | 0.00005 | 0.00031 | 0.00113 | 0.00114 |
| T-Learner [CatBoost] | Meta-Learner | 0.00105 | 44.8 | 0.00005 | 0.00459 | 0.052 | 0.00002 | 0.00028 | 0.00110 | 0.00110 |
| X-Learner [CatBoost] | Meta-Learner | 0.00107 | 45.8 | 0.00007 | 0.00096 | 0.053 | 0.00005 | 0.00032 | 0.00118 | 0.00119 |
| R-Learner [CatBoost] | Meta-Learner | 0.00107 | 45.6 | 0.00007 | 0.00069 | 0.129 | 0.00003 | 0.00029 | 0.00120 | 0.00118 |
| DR-Learner [CatBoost] | Meta-Learner | 0.00106 | 45.5 | 0.00006 | 0.00080 | 0.103 | 0.00004 | 0.00031 | 0.00121 | 0.00121 |
| CausalForestDML | Causal Forest | 0.00100 | 42.7 | -0.00000 | 0.00078 | 0.134 | 0.00009 | 0.00035 | 0.00108 | 0.00108 |
| TARNet | Deep Uplift | 0.00084 | 36.0 | -0.00016 | 0.00087 | 0.075 | 0.00002 | 0.00028 | 0.00105 | 0.00104 |
| DragonNet | Deep Uplift | 0.00069 | 29.3 | -0.00031 | 0.00088 | -0.026 | 0.00000 | 0.00027 | 0.00096 | 0.00099 |
| Consensus (mean) | Ensemble | 0.00097 | 41.3 | -0.00003 | 0.00098 | 0.141 | 0.00010 | 0.00036 | 0.00114 | 0.00113 |
| Two-sample Z-test | Frequentist | 0.00106 | 45.2 | 0.00006 | — | — | — | — | — | — |
| CUPED (conversion) | Frequentist | 0.00106 | 45.2 | 0.00006 | — | — | — | — | — | — |
| Beta-Binomial (post. mean) | Bayesian | 0.00105 | 44.8 | 0.00005 | — | — | — | — | — | — |
| IPW ATE | Causal | 0.00104 | 44.5 | 0.00004 | — | — | — | — | — | — |
| AIPW ATE | Causal | 0.00107 | 45.8 | 0.00007 | — | — | — | — | — | — |

### Policy comparison (consensus CATE, per 1,000 sessions vs 100 % Horizontal)

| Policy | % Vertical | Revenue delta, DR-OPE ($) | Revenue delta, ground truth ($) | Bookings delta, DR-OPE |
|---|---|---|---|---|
| 100 % Horizontal | 0% | 0 | 0 | 0.00 |
| 100 % Vertical | 100% | 1163 | 848 | 1.07 |
| Personalised routing | 96% | 1141 | 830 | 1.04 |
<!-- METRICS_END -->

## End-to-end flow (worked examples)

<!-- FLOW_START -->
Each example below is pushed through the same six stages (the **End-to-End Flow** tab in the Streamlit app). Segment = same device × traveler type; *truth* comes from the data-generating process.

```mermaid
flowchart LR
  n1["1 · Data<br/>Sessions that look like this visitor"] --> n2
  n2["2 · Frequentist<br/>Z-test + CUPED inside the segment"] --> n3
  n3["3 · Bayesian<br/>Hierarchical partial pooling (Device × Traveler)"] --> n4
  n4["4 · Causal CATE<br/>19 learners → consensus uplift vs ground truth"] --> n5
  n5["5 · Decision<br/>Layout recommendation + expected conversion"] --> n6
  n6["6 · Policy value<br/>Business impact of acting on the decision"]
```

| Stage | Metric | Mobile family, peak season | International group on tablet | Couple weekend, organic desktop | Returning desktop corporate booker | Experiment-wide |
|---|---|---|---|---|---|---|
| 1 · Data | Segment sessions | 12,311 | 968 | 8,707 | 5,450 | 75,000 |
| 1 · Data | CVR Horizontal → Vertical | 0.162% → 0.406% | 0.412% → 0.828% | 0.296% → 0.394% | 0.328% → 0.369% | 0.234% → 0.340% |
| 2 · Frequentist | Z-test Δ CVR (p) | +0.244 pp (p=0.01) | +0.416 pp (p=0.41) | +0.097 pp (p=0.44) | +0.041 pp (p=0.80) | 0.106 pp (p=0.0068) |
| 2 · Frequentist | CUPED variance reduction | 0.1% | 0.2% | 0.1% | 0.1% | 0.0% |
| 3 · Bayesian | P(Vertical > Horizontal) | 97.5% | 99.0% | 94.5% | 97.2% | 99.69% |
| 3 · Bayesian | Pooled Δ CVR | +0.120 pp | +0.161 pp | +0.101 pp | +0.127 pp | 0.106 pp |
| 4 · Causal CATE | Consensus uplift | +0.064 pp | +0.153 pp | +0.062 pp | +0.174 pp | +0.097 pp |
| 4 · Causal CATE | True segment uplift (DGP) | +0.168 pp | +0.105 pp | +0.046 pp | +0.003 pp | — |
| 4 · Causal CATE | /error/ vs truth | 0.104 pp | 0.048 pp | 0.016 pp | 0.171 pp | PEHE 0.00098 |
| 5 · Decision | Recommended layout | vertical step by step | vertical step by step | vertical step by step | vertical step by step | 96% → Vertical |
| 5 · Decision | Matches ground truth? | ✅ matches ground truth | ✅ matches ground truth | ✅ matches ground truth | ⚠️ gain overstated (true effect ≈ 0) | — |
| 6 · Policy value | Δ revenue / 1k sessions (est) | $964 | $1,362 | $216 | $469 | $1,141 |
| 6 · Policy value | Δ revenue / 1k sessions (truth) | $1,910 | $1,043 | $266 | $14 | $830 |

_Reading the scorecard:_ the segment-level z-tests (stage 2) are mostly not significant on their own; hierarchical Bayes (stage 3) pools them and is directionally right; stage-4 per-segment uplift errors are of the same size as the effect itself, so the decision/policy values (stages 5–6) are indicative, not precise.
<!-- FLOW_END -->

## Plots

<!-- PLOTS_START -->
**Bayesian Posteriors**

![bayesian_posteriors](output/plots/bayesian_posteriors.png)

**Cate By Segment**

![cate_by_segment](output/plots/cate_by_segment.png)

**Cuped Ci**

![cuped_ci](output/plots/cuped_ci.png)

**Funnel Dropoff**

![funnel_dropoff](output/plots/funnel_dropoff.png)

**Model Pehe**

![model_pehe](output/plots/model_pehe.png)

**Msprt Sequential**

![msprt_sequential](output/plots/msprt_sequential.png)

**Qini Curves**

![qini_curves](output/plots/qini_curves.png)

**Shap Cate**

![shap_cate](output/plots/shap_cate.png)
<!-- PLOTS_END -->

## Screenshots

<!-- SCREENSHOTS_START -->
**Api Docs**

![api_docs](output/screenshots/api_docs.png)

**Api Health**

![api_health](output/screenshots/api_health.png)

**Api Predict Uplift**

![api_predict_uplift](output/screenshots/api_predict_uplift.png)

**Api Recommend Layout**

![api_recommend_layout](output/screenshots/api_recommend_layout.png)

**Streamlit Causal**

![streamlit_causal](output/screenshots/streamlit_causal.png)

**Streamlit Flow**

![streamlit_flow](output/screenshots/streamlit_flow.png)

**Streamlit Live**

![streamlit_live](output/screenshots/streamlit_live.png)

**Streamlit Overview**

![streamlit_overview](output/screenshots/streamlit_overview.png)

**Streamlit Stats**

![streamlit_stats](output/screenshots/streamlit_stats.png)
<!-- SCREENSHOTS_END -->

## Quick start

```bash
pip install -r requirements.txt            # install a CUDA build of torch for your driver
python scripts/run_pipeline.py             # full run  (--fast = smoke test, --cpu = force CPU, --n 200000 = larger N)
pytest -q                                  # unit + API tests
uvicorn src.api.main:app --port 8000       # http://localhost:8000/docs
streamlit run app/streamlit_app.py         # dashboard (tabs: Overview, End-to-End Flow, Stats, Causal ML, Live Inference)
python scripts/capture_screenshots.py      # Playwright (playwright install chromium)
python scripts/update_readme.py            # inject tables / diagrams / screenshots here
```

## What is implemented

| Area | Methods | File |
|---|---|---|
| Frequentist | two-proportion Z, chi-square, Welch-t, **CUPED**, **mSPRT** always-valid p-values and confidence sequence | `src/models/frequentist_cuped.py` |
| Bayesian | Beta-Binomial (P(T>C), expected loss), **GPU hierarchical logistic regression** (Device x Traveler, SVI) | `src/models/bayesian_ab.py` |
| Causal | IPW, **AIPW** (ATE/ATT), **S/T/X/R/DR learners** x XGBoost(GPU)/LightGBM/CatBoost(GPU), **CausalForestDML** | `meta_learners.py`, `causal_forest.py` |
| Deep | **TARNet**, **DragonNet** (PyTorch, CUDA) | `src/models/deep_uplift.py` |
| Policy | PEHE, AUUC, Qini, Uplift@20/30 %, **OPE: IPS / SNIPS / DM / DR** | `src/models/policy_evaluator.py` |

GPU: auto-detected (`torch.cuda.is_available()`), XGBoost `device="cuda"`, CatBoost `task_type="GPU"`, PyTorch models on CUDA; LightGBM uses
fast histogram CPU (GPU builds are rarely installed). `cudf`/`cuml` are optional — pandas/scikit-learn are used otherwise. Everything falls back to CPU cleanly.

## Honest caveats

* At a ~0.23 % base rate there are only ~90 vs ~125 conversions, so the headline z-test is only moderately significant and
  **individual-level CATE is very noisy**. Models are cross-fitted, heavily regularised, and evaluated on all sessions out-of-fold; expect
  a correlation with the true CATE of roughly 0.2–0.4, not near 1. The *consensus* and segment-level CATEs are far more reliable than per-model individual predictions.
* **Reality check from the full run:** a constant-ATE predictor has PEHE ≈ 0.00065, and *no* learner beats it (best ≈ 0.00069–0.00078); correlations with the true CATE are only ≈ 0.05–0.14. With ~215 conversions, ATE estimators recover the truth well (bias ≈ 0.00005) but individual uplift is essentially not learnable, and personalised routing (96 % Vertical) is ≈ no better than 100 % Vertical. Use a larger `--n` to see heterogeneity recovered.
* CUPED variance reduction is ≈ 0 here: `pre_session_pageviews` barely predicts a 0.2 % binary outcome (it helps on continuous outcomes).
* "Best model by Qini" changes from run to run by noise; prefer the consensus / ensemble.
* Offline policy values are estimated on randomised (50/50) logged data; OPE intervals are wide at this event rate.
