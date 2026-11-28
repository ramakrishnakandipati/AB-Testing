# THN Predictive Intent Messaging Platform

A GPU-accelerated simulation, modeling and verification suite for a **predictive intent layer** on hotel direct-booking
websites, in the style of The Hotels Network, across two flagship brands:

* **Abigail's Hotel** - boutique urban luxury, base ADR ~$245
* **SENTIDO Hotels & Resorts** - international leisure resort group, base ADR ~$210

> All data is simulated. Targets are calibrated: Abigail's **1.85% -> 3.29% direct-booking CVR (+77.8%)** at ADR
> **$245.10 -> $246.40**, and SENTIDO **1.40% -> 3.40% (+142.9%)** at ADR **$210.20 -> $211.80**.

## 1. Business problem

Most hotel-website visitors leave without booking, and many of them go on to book the same room on an OTA, which costs
the hotel a 15-18% commission. The usual fix, a site-wide promo code or rate discount, is expensive in two ways: it
**erodes ADR** and it **gives money away to people who would have booked direct anyway**.

The hypothesis tested here: score every session in real time for **bounce propensity**, and show **non-rate-eroding**
incentives (a best-price-match guarantee, a complimentary perk, flexible free cancellation) **only to visitors who are
about to leave and whose outcome a message can actually change**. Organic direct bookers are held out. The result should
be more direct bookings, a higher direct-channel share, less OTA commission, and **no ADR erosion**.

| Visitor signal | Message (no room-rate cut) |
|---|---|
| Price comparison (rate hovers, upward scroll toward another tab, metasearch referrer) | Live OTA rate comparison + **Best Price Match Guarantee** |
| Hesitation (idle on the room step) | **Complimentary direct perk** (breakfast + early check-in; airport transfer + kids eat free at SENTIDO) |
| Date shopping (many date-picker changes) | **Flexible free cancellation** assurance |
| Low bounce risk / low uplift | **Suppressed** - protects ADR and perk margin |

## 2. Architecture

<!-- MERMAID_START -->
```mermaid
flowchart LR
  G["synthetic_generator.py<br/>120k sessions, CUDA, potential outcomes"] --> P["Stage 1: bounce propensity<br/>GPU XGBoost / CatBoost / LightGBM / Deep MLP<br/>Platt + isotonic, ADR-safe tau*"]
  P --> F["Stage 2: Frequentist<br/>SRM, z / Fieller, ADR TOST,<br/>CUPED + CUPAC, mSPRT + OBF, BH-Holm"]
  P --> B["Stage 3: Bayesian<br/>Beta-Binomial + Normal-Normal ADR,<br/>hierarchical brand x channel x decile"]
  P --> K["Stage 4: Contextual bandits<br/>TS / LinUCB / neural, 4 actions"]
  P --> C["Stage 5: Causal ML<br/>S/T/X/R, DML, forest, TARNet, DragonNet<br/>2D propensity x uplift policy"]
  F --> R[("results_summary.json + plots")]
  B --> R
  K --> R
  C --> R
  R --> A["FastAPI<br/>/score-intent /predict-uplift /analyze-experiment /health"]
  R --> D["Streamlit dashboard + intent simulator"]
```

```mermaid
flowchart LR
  v["Visitor session telemetry<br/>hovers, date changes, idle, up-scroll"] --> s["p_bounce (calibrated XGBoost)"]
  s --> t{"p_bounce >= tau* ?"}
  t -->|"no: likely books organically"| h["Holdout: no message<br/>protects ADR and perk margin"]
  t -->|"yes"| u{"Causal uplift tau_CVR > threshold?"}
  u -->|"no: Lost Cause / Do-Not-Disturb"| h
  u -->|"yes: Persuadable"| m{"Signal router"}
  m -->|"price comparison"| pm["OTA Price-Match widget"]
  m -->|"hesitation"| pk["Complimentary direct perk"]
  m -->|"date shopping"| fx["Free-cancellation assurance"]
```
<!-- MERMAID_END -->

### Pipeline stages

| Stage | Module | What it does |
|---|---|---|
| Data | `data/synthetic_generator.py` | 120k sessions (50k Abigail's / 70k SENTIDO), CUDA tensors, potential outcomes under both arms; per-brand intercepts, an effect scale and the ADR upsell are solved by bisection / closed form so the realised arm means hit the targets |
| 1 | `src/propensity/` | Bounce propensity with GPU XGBoost, GPU CatBoost, LightGBM and a PyTorch residual MLP with entity embeddings; Platt + isotonic calibration; ADR-safe, cost-sensitive threshold tau* |
| 2 | `src/frequentist/` | SRM chi-square, two-proportion z, Fieller lift CI, **TOST ADR non-inferiority (-$2.00)**, CUPED + CUPAC (cross-fitted GPU XGBoost), mSPRT + O'Brien-Fleming, BH / Holm |
| 3 | `src/bayesian/` | GPU Monte Carlo Beta-Binomial and Normal-Normal ADR posteriors (P(T>C), P(ADR preserved), expected loss, 95% HDI); hierarchical Bayesian logit over brand x channel x bounce-risk decile (GPU SVI) |
| 4 | `src/bandits/` | GPU Thompson Sampling, LinUCB and a neural bandit choosing among 4 actions (holdout / price-match / perk / flex-cancel) on net margin |
| 5 | `src/causal_ml/` | S/T/X/R meta-learners, LinearDML + CausalForestDML (CVR and ADR CATE), TARNet + DragonNet, and the joint **propensity x uplift** ADR-protection policy |
| Serve | `api/`, `app/` | FastAPI (`/health`, `/analyze-experiment`, `/score-intent`, `/predict-uplift`) and a 5-tab Streamlit dashboard with a live simulator |

**Leakage rules.** Bounce propensity trains on **control sessions only** (no message ever shown), with cross-fitted
scores for every later stage. Truth columns (`p0`, `p1`, `true_cate`, ...) are used for evaluation only, never as features.

## 3. GPU acceleration stack

| Component | GPU path |
|---|---|
| Data generation, Monte Carlo posteriors, bootstrap | `torch` on CUDA (CuPy / cuML are probed and used if present, with a NumPy / sklearn fallback) |
| XGBoost | `tree_method="hist", device="cuda"` |
| CatBoost | `task_type="GPU"` |
| LightGBM | CPU build by default (`lightgbm_device` in `config/experiment_config.yaml`) |
| Deep tabular MLP, TARNet, DragonNet, hierarchical SVI, neural bandit | PyTorch CUDA |
| LinUCB / Thompson Sampling | batched `torch.linalg` on CUDA |

Every module logs its acceleration status on start (`GPU acceleration ON: NVIDIA GeForce RTX 3090 ...`). Set
`FORCE_CPU=1` to run the whole stack on CPU. Serving always runs on CPU: scoring takes about 1-2 ms, well inside 12 ms.

## 4. Results

Numbers below are injected from `outputs/results_summary.json` by `scripts/update_readme.py`.

<!-- METRICS_START -->
**120,000 sessions** · hardware: NVIDIA GeForce RTX 3090 · SRM (pooled) p = 1.000

| Brand | KPI | Control | Treatment | Change | p-value |
|---|---|---|---|---|---|
| **Abigail's Hotel** | Direct booking CVR | 1.85% | 3.29% | **+77.9%** | 2.5e-24 |
|  | Realised ADR | $245.10 | $246.40 | +1.30 USD | NI p=1.0e-02 |
|  | Bounce rate | 62.0% | 55.9% | -6.1 pp | 4.9e-44 |
|  | Direct share of bookings | 6.4% | 11.2% | +4.8 pp |  |
|  | Net revenue / visitor | $143.99 | $148.83 | +3% | 4.2e-02 |
|  | Messages shown | 0% | 58.2% |  |  |
| **SENTIDO Resorts** | Direct booking CVR | 1.40% | 3.40% | **+142.9%** | 5.9e-67 |
|  | Realised ADR | $210.20 | $211.80 | +1.60 USD | NI p=6.9e-04 |
|  | Bounce rate | 66.0% | 59.8% | -6.2 pp | 9.1e-65 |
|  | Direct share of bookings | 4.0% | 9.5% | +5.5 pp |  |
|  | Net revenue / visitor | $289.32 | $295.82 | +2% | 5.4e-02 |
|  | Messages shown | 0% | 57.9% |  |  |

| Brand | SRM p | Fieller 95% CI (lift) | Naive CI | ADR dADR 90% CI | ADR non-inferior (-$2) | CI shrink CUPED / CUPAC | P(T>C) | Lift 95% HDI | P(ADR preserved) | mSPRT / OBF stop day |
|---|---|---|---|---|---|---|---|---|---|---|
| Abigail's Hotel | 1.000 | +59.2% to +99.6% | +57.9% to +98.0% | [-1.05, +3.65] | yes | -3.2% / -3.6% | 1.0000 | +58% to +99% | 0.990 | 3 / 5 |
| SENTIDO Resorts | 1.000 | +119.3% to +170.2% | +117.6% to +168.2% | [-0.25, +3.45] | yes | -2.5% / -2.9% | 1.0000 | +118% to +169% | 0.999 | 2 / 3 |

Multiple testing across 23 brand/channel/loyalty/device slices: raw 19 rejections, BH-FDR 19, Holm 19. A/A false-positive rate: naive daily peeking 29.7%, mSPRT 1.3%, O'Brien-Fleming 4.7%. Hierarchical model (100 brand x channel x decile cells, GPU SVI): treatment odds ratio 2.99.

**Stage 1 - bounce propensity** (control sessions, held-out test fold)

| Model | ROC-AUC | PR-AUC | Log-loss | ECE raw | ECE Platt | ECE isotonic |
|---|---|---|---|---|---|---|
| xgboost_gpu | 0.8547 | 0.9089 | 0.4464 | 0.0047 | 0.0072 | 0.0124 |
| catboost_gpu | 0.8574 | 0.9106 | 0.4426 | 0.0063 | 0.0077 | 0.0144 |
| lightgbm | 0.8533 | 0.9078 | 0.4480 | 0.0081 | 0.0069 | 0.0144 |
| deep_tabular_mlp | 0.8486 | 0.9034 | 0.4530 | 0.0079 | 0.0110 | 0.0104 |

ADR-safe threshold **tau\* = 0.349**: gates 80% of traffic, +20.4 incremental direct bookings per 1,000 visitors on the held-out half, dADR +1.59 USD, perk cost $0.25 vs OTA commission saved $1.69 per treated visitor.

**Stage 4 - contextual bandits** (expected net margin per visitor, 4 actions)

| Policy | Margin / visitor ($) | Cumulative regret |
|---|---|---|
| thompson | 25.67 | 188,531 |
| linucb | 25.88 | 210,080 |
| epsilon_greedy | 25.75 | 222,854 |
| neural | 24.51 | 381,538 |
| oracle | 28.14 | - |
| deployed_trigger_rule | 16.92 | - |
| price_match_to_all | 10.61 | - |
| holdout_all | 7.46 | - |
| uniform_random | 10.21 | - |

**Stage 5 - causal ML** (CVR CATE vs known truth)

| Model | Corr with true CATE | PEHE |
|---|---|---|
| s_xgboost | 0.574 | 0.0319 |
| t_lightgbm | 0.566 | 0.0327 |
| x_xgboost | 0.565 | 0.0320 |
| causal_forest | 0.564 | 0.0321 |
| r_xgboost | 0.553 | 0.0324 |
| t_xgboost | 0.549 | 0.0332 |
| tarnet | 0.540 | 0.0329 |
| t_catboost | 0.519 | 0.0348 |
| dragonnet | 0.459 | 0.0351 |
| linear_dml | 0.426 | 0.0352 |

ADR CATE (dollars per booking; fitted on bookers): `linear_dml_adr` mean +1.68, corr with truth 0.27, `causal_forest_adr` mean +1.14, corr with truth 0.46; observed pooled dADR among bookers -1.20.

**2D propensity x uplift policy** (learner `t_xgboost`)

| Policy | Messaged | Margin / visitor ($) | dADR vs control | Incremental bookings / 1,000 |
|---|---|---|---|---|
| Control (no messages) | 0% | 7.35 | +0.00 | 0.0 |
| Show to everyone | 100% | 16.55 | +2.78 | 18.0 |
| Deployed trigger rule | 58% | 16.72 | +1.66 | 19.0 |
| Propensity only (p >= tau*) | 80% | 21.08 | +1.85 | 27.7 |
| Uplift only | 65% | 18.85 | +1.85 | 23.0 |
| Joint propensity x uplift (ADR-protected) | 63% | 19.80 | +1.69 | 25.0 |
| Oracle (true effects) | 85% | 21.82 | +1.96 | 29.2 |

<!-- METRICS_END -->

### Plots

<!-- PLOTS_START -->
<img src="outputs/plots/01_brand_lift.png" width="480" alt="01_brand_lift"/>
<img src="outputs/plots/02_adr_tost_noninferiority.png" width="480" alt="02_adr_tost_noninferiority"/>
<img src="outputs/plots/03_propensity_roc_pr.png" width="480" alt="03_propensity_roc_pr"/>
<img src="outputs/plots/04_calibration_reliability.png" width="480" alt="04_calibration_reliability"/>
<img src="outputs/plots/05_threshold_optimizer.png" width="480" alt="05_threshold_optimizer"/>
<img src="outputs/plots/06_variance_reduction.png" width="480" alt="06_variance_reduction"/>
<img src="outputs/plots/07_sequential.png" width="480" alt="07_sequential"/>
<img src="outputs/plots/08_bayesian_posteriors.png" width="480" alt="08_bayesian_posteriors"/>
<img src="outputs/plots/09_bandit_regret.png" width="480" alt="09_bandit_regret"/>
<img src="outputs/plots/10_qini.png" width="480" alt="10_qini"/>
<img src="outputs/plots/11_cate_comparison.png" width="480" alt="11_cate_comparison"/>
<img src="outputs/plots/12_propensity_uplift_matrix.png" width="480" alt="12_propensity_uplift_matrix"/>
<img src="outputs/plots/13_policy_comparison.png" width="480" alt="13_policy_comparison"/>
<img src="outputs/plots/14_ota_shift.png" width="480" alt="14_ota_shift"/>
<!-- PLOTS_END -->

## 5. Live API and dashboard

<!-- SCREENSHOTS_START -->
#### 01 fastapi swagger docs

![01_fastapi_swagger_docs](outputs/screenshots/01_fastapi_swagger_docs.png)

#### 02 streamlit dual brand executive readout

![02_streamlit_dual_brand_executive_readout](outputs/screenshots/02_streamlit_dual_brand_executive_readout.png)

#### 03 streamlit predictive intent simulator

![03_streamlit_predictive_intent_simulator](outputs/screenshots/03_streamlit_predictive_intent_simulator.png)

#### 03b simulator preset 2

![03b_simulator_preset_2](outputs/screenshots/03b_simulator_preset_2.png)

#### 03c simulator preset 3

![03c_simulator_preset_3](outputs/screenshots/03c_simulator_preset_3.png)

#### 03d simulator preset 4

![03d_simulator_preset_4](outputs/screenshots/03d_simulator_preset_4.png)

#### 04 streamlit propensity calibration adr

![04_streamlit_propensity_calibration_adr](outputs/screenshots/04_streamlit_propensity_calibration_adr.png)

#### 05 streamlit causal qini bandit benchmarks

![05_streamlit_causal_qini_bandit_benchmarks](outputs/screenshots/05_streamlit_causal_qini_bandit_benchmarks.png)

#### 06 streamlit statistics deep dive

![06_streamlit_statistics_deep_dive](outputs/screenshots/06_streamlit_statistics_deep_dive.png)

<!-- SCREENSHOTS_END -->

## 6. Setup and run

```bash
pip install -r requirements.txt
playwright install chromium

python run_all.py                  # data -> propensity -> stats -> plots -> pytest -> screenshots -> README
python run_all.py --n 20000 --skip-tests --skip-screenshots   # quick smoke run (no parquet written)

uvicorn api.main:app --port 8000   # Swagger at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
pytest tests -q                    # after a full run
```

Example call:

```bash
curl -X POST http://127.0.0.1:8000/score-intent -H "Content-Type: application/json" -d '{
  "brand": "Abigails_Hotel", "referrer_channel": "OTA_Metasearch_Compare",
  "rate_comparison_hover_count": 3, "scroll_velocity_up_spikes": 4, "idle_hesitation_sec": 6}'
```

## 7. Caveats

* **Simulated data.** Lifts and ADR deltas are calibrated to the stated targets; they say the pipeline recovers the
  planted effects, not that any real hotel will see them.
* **Intention-to-treat.** The +78% / +143% lifts are arm-level (all visitors in each arm), the standard A/B readout.
  Lifts among only the gated visitors are larger.
* **ADR dispersion is assumed.** Booker-level ADR has a coefficient of variation of about 10%. With ~1-2k bookers per
  arm this is what makes a -$2.00 non-inferiority margin testable; with a wider spread the same +$1.30 delta would
  not reach significance, and the readout would say so.
* **ADR is conditional on booking.** It is measured on bookers, and incremental bookers can differ from organic ones.
  The generator keeps ADR independent of channel so the readout is clean; a real test should also check mix by channel.
* **ADR CATE is weakly identified.** It is fitted on bookers only (a few thousand rows), so its correlation with the
  true effect is much lower than for CVR CATE.
* **Threshold selection.** tau* is picked on half of the sessions and reported on the other half; region-level ADR
  bounds are too noisy where bookers are scarce, so the formal ADR test is the whole-experiment TOST.
