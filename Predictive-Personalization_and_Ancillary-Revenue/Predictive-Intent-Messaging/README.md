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
| Serve | `api/`, `app/` | FastAPI (`/health`, `/analyze-experiment`, `/score-intent`, `/predict-uplift`) and a 6-tab Streamlit dashboard with a live simulator |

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

## 5. End-to-end flow

The dashboard's **End-to-End Flow** tab (tab 6) and this section are generated from the same code (`src/flow.py`). Flow A
traces six real sessions through the funnel; Flow B pushes four brand x channel scenarios through nine analysis stages.

<!-- FLOW_START -->
### Overall experiment metrics

| Metric | Control | Treatment | Change |
|---|---|---|---|
| Abigail's Hotel: direct booking CVR (primary) | 1.85% | 3.29% | +77.9% (1.78x) |
| Abigail's Hotel: realised ADR | $245.10 | $246.40 | +1.30 USD |
| Abigail's Hotel: bounce rate | 62.0% | 55.9% | -6.1 pp |
| Abigail's Hotel: messages shown | 0% | 58.2% |  |
| Abigail's Hotel: direct share of bookings | 6.4% | 11.2% | +4.8 pp |
| Abigail's Hotel: net revenue / visitor | $143.99 | $148.83 | +3% |
| Abigail's Hotel: OTA commission saved | - | $23,473 |  |
| SENTIDO Resorts: direct booking CVR (primary) | 1.40% | 3.40% | +142.9% (2.43x) |
| SENTIDO Resorts: realised ADR | $210.20 | $211.80 | +1.60 USD |
| SENTIDO Resorts: bounce rate | 66.0% | 59.8% | -6.2 pp |
| SENTIDO Resorts: messages shown | 0% | 57.9% |  |
| SENTIDO Resorts: direct share of bookings | 4.0% | 9.5% | +5.5 pp |
| SENTIDO Resorts: net revenue / visitor | $289.32 | $295.82 | +2% |
| SENTIDO Resorts: OTA commission saved | - | $51,523 |  |

### Metrics produced at each analysis stage (whole experiment)

| Stage | Key metric | Verdict |
|---|---|---|
| Data & SRM | 120,000 sessions, SRM p = 1.00 / 1.00 | no mismatch in either brand |
| Bounce propensity | best catboost_gpu AUC 0.857; tau* = 0.35; ECE 0.0124 | calibrated, ADR-safe threshold |
| Frequentist | Abigail's Hotel +78%, Fieller +59%..+100% | SENTIDO Resorts +143%, Fieller +119%..+170% | significant, skew-aware |
| ADR non-inferiority | Abigail's Hotel dADR +1.30, p=1.0e-02 | SENTIDO Resorts dADR +1.60, p=6.9e-04 | no rate erosion |
| Variance reduction | Abigail's Hotel CUPED -3.2%, CUPAC -3.6% | SENTIDO Resorts CUPED -2.5%, CUPAC -2.9% | tighter CI |
| Multiple testing | 19 BH / 19 Holm rejections of 23 slices | lift holds across slices |
| Sequential | mSPRT day 3 / 2; A/A FP 30% naive vs 1.3% mSPRT | safe to peek |
| Bayesian | Abigail's Hotel P(T>C) 1.000, P(ADR ok) 0.990 | SENTIDO Resorts P(T>C) 1.000, P(ADR ok) 0.999; hier. OR 2.99 | ship |
| Bandits | LinUCB $25.88 vs deployed rule $16.92 vs oracle $28.14 / visitor | learns perk vs price-match |
| Causal ML | best s_xgboost: corr 0.57, PEHE 0.0319 | heterogeneity recovered |
| Policy value | margin/visitor deployed $16.72 / joint $19.80 / oracle $21.82; 99% of Sure Things suppressed | ship joint propensity x uplift |

![overall flow](outputs/screenshots/07a_streamlit_flow_overview.png)

### Flow A: visitor journeys (6 real simulated sessions)

Each stage shows the session's outcome (green = healthy / reached, red = no conversion, OTA leakage or a message wasted on a non-persuadable visitor) beside the population rate for the same brand x channel and arm.

**Abigail's treatment, metasearch price-comparer: 3 rate hovers + upward scroll, Price-Match widget shown, books direct** (session #36546, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>9% of treatment traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 2 hovers, 81s on engine, 9s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>71% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +3.75 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>86.2% of treatment sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>70.8% bounce"]:::ok
  n4 --> n5
  n6["Booking channel<br/>direct 4.72% / OTA 63.02%"]:::ok
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $247.20, net revenue $341.84 / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +3.75 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | Abigail's Hotel, OTA Metasearch Compare, New Visitor, Desktop | 9% of treatment traffic is this brand x channel |
| Behavioral telemetry | yes | 3 rate hovers, 0 date changes, 86s on engine, 3 up-scrolls, 5s idle | median 2 hovers, 81s on engine, 9s idle |
| Bounce propensity | yes | p_bounce 90% vs tau* 35%: high risk, eligible | 71% of this slice bounce |
| Causal uplift | yes | tau_CVR +6.69 pp, P(book | no message) 0.09% -> Persuadable | mean true uplift +3.75 pp |
| Message decision | yes | Price Match: Book Direct & Save: Guaranteed Lowest Rate vs. Expedia & Booking.com | 86.2% of treatment sessions get a message |
| Session continues (bounce guardrail) | yes | stayed and started checkout | 70.8% bounce |
| Booking channel | yes | direct booking | direct 4.72% / OTA 63.02% |
| ADR & net revenue | yes | 1 night at $216.51 ADR = $217 room revenue; net margin $134; OTA commission saved $34 | ADR $247.20, net revenue $341.84 / visitor |
| Ground truth (simulation) | yes | P(book) no message 0.02% vs message 12.86% -> true uplift +12.84 pp, Persuadable | mean true uplift +3.75 pp |

**SENTIDO treatment, hesitating visitor on mobile: long idle on the suite, complimentary perk shown, books direct** (session #11353, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>9% of treatment traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 1 hovers, 88s on engine, 11s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>64% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +1.99 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>61.0% of treatment sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>64.1% bounce"]:::ok
  n4 --> n5
  n6["Booking channel<br/>direct 2.73% / OTA 29.84%"]:::ok
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $210.82, net revenue $265.58 / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +1.99 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | SENTIDO Resorts, Social Retargeting, New Visitor, Mobile Web | 9% of treatment traffic is this brand x channel |
| Behavioral telemetry | yes | 1 rate hovers, 0 date changes, 35s on engine, 0 up-scrolls, 32s idle | median 1 hovers, 88s on engine, 11s idle |
| Bounce propensity | yes | p_bounce 98% vs tau* 35%: high risk, eligible | 64% of this slice bounce |
| Causal uplift | yes | tau_CVR +5.90 pp, P(book | no message) 0.06% -> Persuadable | mean true uplift +1.99 pp |
| Message decision | yes | Direct Perk: Exclusive Direct Perk: Complimentary Breakfast + Early Check-In Included | 61.0% of treatment sessions get a message |
| Session continues (bounce guardrail) | yes | stayed and started checkout | 64.1% bounce |
| Booking channel | yes | direct booking | direct 2.73% / OTA 29.84% |
| ADR & net revenue | yes | 5 nights at $206.09 ADR = $1,030 room revenue; net margin $567; perk cost $31 | ADR $210.82, net revenue $265.58 / visitor |
| Ground truth (simulation) | yes | P(book) no message 0.04% vs message 13.11% -> true uplift +13.07 pp, Persuadable | mean true uplift +1.99 pp |

**Abigail's treatment, loyal club member booking organically: low bounce risk, message suppressed, ADR and perk margin protected** (session #108348, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>13% of treatment traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 0 hovers, 118s on engine, 7s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>47% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +0.65 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>43.2% of treatment sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>47.1% bounce"]:::ok
  n4 --> n5
  n6["Booking channel<br/>direct 2.98% / OTA 8.77%"]:::ok
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $248.16, net revenue $60.36 / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +0.65 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | Abigail's Hotel, Organic Direct, Direct Club Member, Desktop | 13% of treatment traffic is this brand x channel |
| Behavioral telemetry | yes | 0 rate hovers, 1 date changes, 271s on engine, 0 up-scrolls, 2s idle | median 0 hovers, 118s on engine, 7s idle |
| Bounce propensity | yes | p_bounce 18% vs tau* 35%: low risk, books organically | 47% of this slice bounce |
| Causal uplift | yes | tau_CVR -1.96 pp, P(book | no message) 4.34% -> Sure Thing | mean true uplift +0.65 pp |
| Message decision | yes | suppressed - clean booking page, no perk or price concession given | 43.2% of treatment sessions get a message |
| Session continues (bounce guardrail) | yes | stayed and started checkout | 47.1% bounce |
| Booking channel | yes | direct booking | direct 2.98% / OTA 8.77% |
| ADR & net revenue | yes | 3 nights at $264.56 ADR = $794 room revenue; net margin $492 | ADR $248.16, net revenue $60.36 / visitor |
| Ground truth (simulation) | yes | P(book) no message 3.29% vs message 3.29% -> true uplift +0.00 pp, Sure Thing | mean true uplift +0.65 pp |

**SENTIDO treatment, early-stage window shopper: 6-30 s on the engine, no message shown, leaves (clean browsing)** (session #55031, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>13% of treatment traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 0 hovers, 110s on engine, 9s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>46% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +1.71 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>35.6% of treatment sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>46.5% bounce"]:::bad
  n4 --> n5
  n6["Booking channel<br/>direct 3.99% / OTA 9.60%"]:::bad
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $210.66, net revenue $116.66 / visitor"]:::bad
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +1.71 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | SENTIDO Resorts, Organic Direct, New Visitor, Mobile Web | 13% of treatment traffic is this brand x channel |
| Behavioral telemetry | yes | 0 rate hovers, 1 date changes, 29s on engine, 0 up-scrolls, 6s idle | median 0 hovers, 110s on engine, 9s idle |
| Bounce propensity | yes | p_bounce 87% vs tau* 35%: high risk, eligible | 46% of this slice bounce |
| Causal uplift | yes | tau_CVR +0.81 pp, P(book | no message) 0.30% -> Lost Cause | mean true uplift +1.71 pp |
| Message decision | yes | suppressed - clean booking page, no perk or price concession given | 35.6% of treatment sessions get a message |
| Session continues (bounce guardrail) | no | bounced without starting checkout | 46.5% bounce |
| Booking channel | no | no booking | direct 3.99% / OTA 9.60% |
| ADR & net revenue | no | no order | ADR $210.66, net revenue $116.66 / visitor |
| Ground truth (simulation) | yes | P(book) no message 0.06% vs message 0.06% -> true uplift +0.00 pp, Lost Cause | mean true uplift +1.71 pp |

**Abigail's control, metasearch price-comparer: no intent layer, leaves and books the same room on an OTA (commission paid)** (session #29834, control)

```mermaid
flowchart LR
  n0["Visitor context<br/>9% of control traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 2 hovers, 80s on engine, 9s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>83% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +3.87 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>0.0% of control sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>83.5% bounce"]:::bad
  n4 --> n5
  n6["Booking channel<br/>direct 0.33% / OTA 66.66%"]:::bad
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $250.90, net revenue $326.76 / visitor"]:::bad
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +3.87 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | Abigail's Hotel, OTA Metasearch Compare, Returning Non Member, Desktop | 9% of control traffic is this brand x channel |
| Behavioral telemetry | yes | 1 rate hovers, 5 date changes, 56s on engine, 2 up-scrolls, 9s idle | median 2 hovers, 80s on engine, 9s idle |
| Bounce propensity | yes | p_bounce 90% vs tau* 35%: high risk, eligible | 83% of this slice bounce |
| Causal uplift | yes | tau_CVR +3.58 pp, P(book | no message) 0.06% -> Persuadable | mean true uplift +3.87 pp |
| Message decision | yes | no intent layer in control (standard booking engine) | 0.0% of control sessions get a message |
| Session continues (bounce guardrail) | no | bounced without starting checkout | 83.5% bounce |
| Booking channel | no | booked on an OTA (leakage) | direct 0.33% / OTA 66.66% |
| ADR & net revenue | no | booked on an OTA instead: commission $171 lost to the OTA | ADR $250.90, net revenue $326.76 / visitor |
| Ground truth (simulation) | yes | P(book) no message 0.01% vs message 0.21% -> true uplift +0.20 pp, Lost Cause | mean true uplift +3.87 pp |

**SENTIDO treatment, recaptured booking: message shown to a would-be OTA booker, books direct, OTA commission saved** (session #39142, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>17% of treatment traffic is this brand x channel"]:::ok
  n1["Behavioral telemetry<br/>median 2 hovers, 75s on engine, 12s idle"]:::ok
  n0 --> n1
  n2["Bounce propensity<br/>75% of this slice bounce"]:::ok
  n1 --> n2
  n3["Causal uplift<br/>mean true uplift +2.99 pp"]:::ok
  n2 --> n3
  n4["Message decision<br/>84.6% of treatment sessions get a message"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>74.9% bounce"]:::ok
  n4 --> n5
  n6["Booking channel<br/>direct 3.11% / OTA 65.27%"]:::ok
  n5 --> n6
  n7["ADR & net revenue<br/>ADR $213.07, net revenue $555.38 / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +2.99 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Population rate (same slice) |
|---|---|---|---|
| Visitor context | yes | SENTIDO Resorts, OTA Metasearch Compare, New Visitor, Desktop | 17% of treatment traffic is this brand x channel |
| Behavioral telemetry | yes | 6 rate hovers, 0 date changes, 126s on engine, 2 up-scrolls, 15s idle | median 2 hovers, 75s on engine, 12s idle |
| Bounce propensity | yes | p_bounce 62% vs tau* 35%: high risk, eligible | 75% of this slice bounce |
| Causal uplift | yes | tau_CVR +6.22 pp, P(book | no message) 0.18% -> Persuadable | mean true uplift +2.99 pp |
| Message decision | yes | Price Match: Book Direct & Save: Guaranteed Lowest Rate vs. Expedia & Booking.com | 84.6% of treatment sessions get a message |
| Session continues (bounce guardrail) | yes | stayed and started checkout | 74.9% bounce |
| Booking channel | yes | direct booking | direct 3.11% / OTA 65.27% |
| ADR & net revenue | yes | 4 nights at $213.98 ADR = $856 room revenue; net margin $496; OTA commission saved $135 | ADR $213.07, net revenue $555.38 / visitor |
| Ground truth (simulation) | yes | P(book) no message 0.13% vs message 4.58% -> true uplift +4.45 pp, Persuadable | mean true uplift +2.99 pp |

![flow A](outputs/screenshots/07b_streamlit_flow_a_journeys.png)

### Flow B: analysis pipeline (4 brand x channel scenarios)

A brand x channel slice goes through nine analysis stages; every stage box carries the headline metric its method produced.

**Abigail's - OTA metasearch price-comparers** (Abigail's Hotel · OTA Metasearch Compare)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 10,847 (C 5,423 / T 5,424)"]:::ok
  n1["2 Frequentist<br/>CVR 0.33% -> 4.72% (+1322%)"]:::ok
  n0 --> n1
  n2["3 ADR guardrail<br/>too few bookers for a slice test"]:::ok
  n1 --> n2
  n3["4 Variance reduction<br/>slice CUPED CI -0.0%"]:::ok
  n2 --> n3
  n4["5 Bayesian<br/>P(T>C) = 100.0%"]:::ok
  n3 --> n4
  n5["6 Sequential<br/>mSPRT day 1 / OBF day 3"]:::ok
  n4 --> n5
  n6["7 Bounce propensity<br/>mean p_bounce 83%, 95% >= tau*"]:::ok
  n5 --> n6
  n7["8 Bandit & causal ML<br/>uplift +3.76 pp (truth +3.81); LinUCB -> OTA Price-Match Widget"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$15,080 net revenue per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 10,847 (9.0% of all) |
| 1 Data & SRM | Control / Treatment | 5,423 / 5,424 |
| 1 Data & SRM | Direct bookings C / T | 18 / 256 |
| 1 Data & SRM | Slice SRM p | 0.99 |
| 1 Data & SRM | Global SRM p | 1.000 |
| 2 Frequentist | CVR C -> T | 0.33% -> 4.72% (14.22x) |
| 2 Frequentist | Abs lift 95% CI | [+3.80, +4.97] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+851%, +2561%] |
| 2 Frequentist | z-test p / Fisher p | 4.9e-48 / 3.3e-56 |
| 2 Frequentist | Brand-level lift | +77.9% |
| 3 ADR guardrail | Bookers C / T | 18 / 256 |
| 3 ADR guardrail | Slice ADR C -> T | n/a (underpowered) |
| 3 ADR guardrail | Brand-level TOST p | 1.0e-02 |
| 4 Variance reduction | Slice CUPED theta | 0.085 |
| 4 Variance reduction | Slice CI half-width naive -> CUPED | 0.58 -> 0.58 pp |
| 4 Variance reduction | Slice CI shrink | 0.0% |
| 4 Variance reduction | Brand CUPED / CUPAC-XGB / CUPAC-LGBM | 3.2% / 3.6% / 3.5% |
| 5 Bayesian | P(Treatment > Control) | 1.0000 |
| 5 Bayesian | Relative lift 95% CrI | [+788%, +2170%] |
| 5 Bayesian | Expected loss if shipped | 0.00e+00 |
| 5 Bayesian | Brand P(ADR preserved) | 0.990 |
| 5 Bayesian | Hierarchical cells (brand x channel x decile) | 10 cells, median shrunk lift +1460% |
| 5 Bayesian | Brand P(T>C) / global odds ratio | 1.000 / 2.99 |
| 6 Sequential | Slice mSPRT stop day | 1 |
| 6 Sequential | Slice OBF stop day | 3 |
| 6 Sequential | Day-21 always-valid p | 2.5e-45 |
| 6 Sequential | Day-21 confidence sequence | [+3.46, +5.32] pp |
| 6 Sequential | Brand mSPRT / OBF stop day | 3 / 5 |
| 6 Sequential | A/A false positives (naive / mSPRT / OBF) | 30% / 1.3% / 4.7% |
| 7 Bounce propensity | Mean calibrated p_bounce (control) | 83.3% (observed 83.5%) |
| 7 Bounce propensity | Share above tau* | 95.4% (tau* = 0.35) |
| 7 Bounce propensity | Slice ROC-AUC (control) | 0.854 |
| 7 Bounce propensity | Best model (catboost_gpu) AUC | 0.857 |
| 7 Bounce propensity | Deployed gate share (treatment) | 86.2% |
| 8 Bandit & causal ML | LinUCB action mix (brand) | OTA Price-Match Widget 37%, Complimentary Direct Perk 33%, Flexible Free-Cancellation 18% |
| 8 Bandit & causal ML | Policy value LinUCB / deployed rule / oracle | $25.88 / $16.92 / $28.14 |
| 8 Bandit & causal ML | Predicted mean uplift (T-learner XGB) | +3.76 pp |
| 8 Bandit & causal ML | Ground-truth mean CATE / observed lift | +3.81 pp / +4.39 pp |
| 8 Bandit & causal ML | True quadrant mix | Persuadable 69%, Lost Cause 27%, Do Not Disturb 3%, Sure Thing 1% |
| 8 Bandit & causal ML | Corr(pred, true CATE) in slice | 0.58 |
| 9 Decision | Net revenue / visitor C -> T | $326.76 -> $341.84 |
| 9 Decision | Incremental net revenue per 1k visitors | $15,080 |
| 9 Decision | OTA bookings C -> T | 66.66% -> 63.02% (-3.64 pp) |
| 9 Decision | OTA commission saved (slice, total) | $18,051 |
| 9 Decision | Perk cost per treated visitor | $0.01 |
| 9 Decision | ADR guardrail | slice underpowered (18 / 256 bookers); brand-level TOST governs |
| 9 Decision | Decision | SHIP predictive intent layer |

**SENTIDO - paid brand-search families** (SENTIDO Resorts · Paid Brand Search)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 15,363 (C 7,681 / T 7,682)"]:::ok
  n1["2 Frequentist<br/>CVR 1.26% -> 3.11% (+146%)"]:::ok
  n0 --> n1
  n2["3 ADR guardrail<br/>dADR +5.24 USD, NI p=0.0015"]:::ok
  n1 --> n2
  n3["4 Variance reduction<br/>slice CUPED CI -1.6%"]:::ok
  n2 --> n3
  n4["5 Bayesian<br/>P(T>C) = 100.0%"]:::ok
  n3 --> n4
  n5["6 Sequential<br/>mSPRT day 4 / OBF day 7"]:::ok
  n4 --> n5
  n6["7 Bounce propensity<br/>mean p_bounce 64%, 84% >= tau*"]:::ok
  n5 --> n6
  n7["8 Bandit & causal ML<br/>uplift +1.77 pp (truth +1.89); LinUCB -> Complimentary Direct Perk"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$11,420 net revenue per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 15,363 (12.8% of all) |
| 1 Data & SRM | Control / Treatment | 7,681 / 7,682 |
| 1 Data & SRM | Direct bookings C / T | 97 / 239 |
| 1 Data & SRM | Slice SRM p | 0.99 |
| 1 Data & SRM | Global SRM p | 1.000 |
| 2 Frequentist | CVR C -> T | 1.26% -> 3.11% (2.46x) |
| 2 Frequentist | Abs lift 95% CI | [+1.39, +2.31] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+97%, +216%] |
| 2 Frequentist | z-test p / Fisher p | 4.8e-15 / 2.9e-15 |
| 2 Frequentist | Brand-level lift | +142.9% |
| 3 ADR guardrail | ADR C -> T | $206.98 -> $212.22 |
| 3 ADR guardrail | dADR 90% CI | [+1.25, +9.23] USD |
| 3 ADR guardrail | Non-inferiority p (margin -$2.00) | 0.0015 (non-inferior) |
| 3 ADR guardrail | Bookers C / T | 97 / 239 |
| 3 ADR guardrail | Brand-level TOST p | 6.9e-04 |
| 4 Variance reduction | Slice CUPED theta | 0.490 |
| 4 Variance reduction | Slice CI half-width naive -> CUPED | 0.46 -> 0.45 pp |
| 4 Variance reduction | Slice CI shrink | 1.6% |
| 4 Variance reduction | Brand CUPED / CUPAC-XGB / CUPAC-LGBM | 2.5% / 2.9% / 2.9% |
| 5 Bayesian | P(Treatment > Control) | 1.0000 |
| 5 Bayesian | Relative lift 95% CrI | [+95%, +211%] |
| 5 Bayesian | Expected loss if shipped | 0.00e+00 |
| 5 Bayesian | Brand P(ADR preserved) | 0.999 |
| 5 Bayesian | Hierarchical cells (brand x channel x decile) | 10 cells, median shrunk lift +715% |
| 5 Bayesian | Brand P(T>C) / global odds ratio | 1.000 / 2.99 |
| 6 Sequential | Slice mSPRT stop day | 4 |
| 6 Sequential | Slice OBF stop day | 7 |
| 6 Sequential | Day-21 always-valid p | 5.8e-13 |
| 6 Sequential | Day-21 confidence sequence | [+1.11, +2.59] pp |
| 6 Sequential | Brand mSPRT / OBF stop day | 2 / 3 |
| 6 Sequential | A/A false positives (naive / mSPRT / OBF) | 30% / 1.3% / 4.7% |
| 7 Bounce propensity | Mean calibrated p_bounce (control) | 64.5% (observed 64.5%) |
| 7 Bounce propensity | Share above tau* | 83.6% (tau* = 0.35) |
| 7 Bounce propensity | Slice ROC-AUC (control) | 0.832 |
| 7 Bounce propensity | Best model (catboost_gpu) AUC | 0.857 |
| 7 Bounce propensity | Deployed gate share (treatment) | 54.4% |
| 8 Bandit & causal ML | LinUCB action mix (brand) | Complimentary Direct Perk 66%, OTA Price-Match Widget 23%, Holdout 11% |
| 8 Bandit & causal ML | Policy value LinUCB / deployed rule / oracle | $25.88 / $16.92 / $28.14 |
| 8 Bandit & causal ML | Predicted mean uplift (T-learner XGB) | +1.77 pp |
| 8 Bandit & causal ML | Ground-truth mean CATE / observed lift | +1.89 pp / +1.85 pp |
| 8 Bandit & causal ML | True quadrant mix | Lost Cause 53%, Persuadable 36%, Sure Thing 8%, Do Not Disturb 3% |
| 8 Bandit & causal ML | Corr(pred, true CATE) in slice | 0.59 |
| 9 Decision | Net revenue / visitor C -> T | $224.89 -> $236.31 |
| 9 Decision | Incremental net revenue per 1k visitors | $11,420 |
| 9 Decision | OTA bookings C -> T | 26.52% -> 25.27% (-1.25 pp) |
| 9 Decision | OTA commission saved (slice, total) | $7,655 |
| 9 Decision | Perk cost per treated visitor | $0.40 |
| 9 Decision | ADR guardrail | dADR +5.24 USD (OK) |
| 9 Decision | Decision | SHIP predictive intent layer |

**Abigail's - organic direct bookers** (Abigail's Hotel · Organic Direct)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 15,081 (C 7,541 / T 7,540)"]:::ok
  n1["2 Frequentist<br/>CVR 2.84% -> 2.98% (+5%)"]:::bad
  n0 --> n1
  n2["3 ADR guardrail<br/>dADR +1.80 USD, NI p=0.051"]:::bad
  n1 --> n2
  n3["4 Variance reduction<br/>slice CUPED CI -4.6%"]:::ok
  n2 --> n3
  n4["5 Bayesian<br/>P(T>C) = 70.5%"]:::bad
  n3 --> n4
  n5["6 Sequential<br/>mSPRT day none / OBF day none"]:::bad
  n4 --> n5
  n6["7 Bounce propensity<br/>mean p_bounce 50%, 65% >= tau*"]:::ok
  n5 --> n6
  n7["8 Bandit & causal ML<br/>uplift +0.45 pp (truth +0.65); LinUCB -> OTA Price-Match Widget"]:::ok
  n6 --> n7
  n8["9 Decision<br/>HOLD: +$2,515 net revenue per 1k visitors"]:::bad
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 15,081 (12.6% of all) |
| 1 Data & SRM | Control / Treatment | 7,541 / 7,540 |
| 1 Data & SRM | Direct bookings C / T | 214 / 225 |
| 1 Data & SRM | Slice SRM p | 0.99 |
| 1 Data & SRM | Global SRM p | 1.000 |
| 2 Frequentist | CVR C -> T | 2.84% -> 2.98% (1.05x) |
| 2 Frequentist | Abs lift 95% CI | [-0.39, +0.68] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [-13%, +27%] |
| 2 Frequentist | z-test p / Fisher p | 5.9e-01 / 5.9e-01 |
| 2 Frequentist | Brand-level lift | +77.9% |
| 3 ADR guardrail | ADR C -> T | $246.35 -> $248.16 |
| 3 ADR guardrail | dADR 90% CI | [-2.02, +5.62] USD |
| 3 ADR guardrail | Non-inferiority p (margin -$2.00) | 0.051 (NOT shown at slice level) |
| 3 ADR guardrail | Bookers C / T | 214 / 225 |
| 3 ADR guardrail | Brand-level TOST p | 1.0e-02 |
| 4 Variance reduction | Slice CUPED theta | 0.648 |
| 4 Variance reduction | Slice CI half-width naive -> CUPED | 0.54 -> 0.51 pp |
| 4 Variance reduction | Slice CI shrink | 4.6% |
| 4 Variance reduction | Brand CUPED / CUPAC-XGB / CUPAC-LGBM | 3.2% / 3.6% / 3.5% |
| 5 Bayesian | P(Treatment > Control) | 0.7047 |
| 5 Bayesian | Relative lift 95% CrI | [-13%, +26%] |
| 5 Bayesian | Expected loss if shipped | 5.13e-04 |
| 5 Bayesian | Brand P(ADR preserved) | 0.990 |
| 5 Bayesian | Hierarchical cells (brand x channel x decile) | 10 cells, median shrunk lift +472% |
| 5 Bayesian | Brand P(T>C) / global odds ratio | 1.000 / 2.99 |
| 6 Sequential | Slice mSPRT stop day | not reached in 21 days |
| 6 Sequential | Slice OBF stop day | not reached in 21 days |
| 6 Sequential | Day-21 always-valid p | 9.6e-01 |
| 6 Sequential | Day-21 confidence sequence | [-0.72, +1.01] pp |
| 6 Sequential | Brand mSPRT / OBF stop day | 3 / 5 |
| 6 Sequential | A/A false positives (naive / mSPRT / OBF) | 30% / 1.3% / 4.7% |
| 7 Bounce propensity | Mean calibrated p_bounce (control) | 49.6% (observed 49.4%) |
| 7 Bounce propensity | Share above tau* | 64.9% (tau* = 0.35) |
| 7 Bounce propensity | Slice ROC-AUC (control) | 0.841 |
| 7 Bounce propensity | Best model (catboost_gpu) AUC | 0.857 |
| 7 Bounce propensity | Deployed gate share (treatment) | 43.2% |
| 8 Bandit & causal ML | LinUCB action mix (brand) | OTA Price-Match Widget 37%, Complimentary Direct Perk 33%, Flexible Free-Cancellation 18% |
| 8 Bandit & causal ML | Policy value LinUCB / deployed rule / oracle | $25.88 / $16.92 / $28.14 |
| 8 Bandit & causal ML | Predicted mean uplift (T-learner XGB) | +0.45 pp |
| 8 Bandit & causal ML | Ground-truth mean CATE / observed lift | +0.65 pp / +0.15 pp |
| 8 Bandit & causal ML | True quadrant mix | Lost Cause 60%, Persuadable 19%, Sure Thing 17%, Do Not Disturb 4% |
| 8 Bandit & causal ML | Corr(pred, true CATE) in slice | 0.43 |
| 9 Decision | Net revenue / visitor C -> T | $57.84 -> $60.36 |
| 9 Decision | Incremental net revenue per 1k visitors | $2,515 |
| 9 Decision | OTA bookings C -> T | 8.59% -> 8.77% (+0.17 pp) |
| 9 Decision | OTA commission saved (slice, total) | $798 |
| 9 Decision | Perk cost per treated visitor | $0.14 |
| 9 Decision | ADR guardrail | dADR +1.80 USD (OK) |
| 9 Decision | Decision | HOLD: not significant or a guardrail regressed |

**SENTIDO - social retargeting window shoppers** (SENTIDO Resorts · Social Retargeting)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 11,152 (C 5,576 / T 5,576)"]:::ok
  n1["2 Frequentist<br/>CVR 0.81% -> 2.73% (+238%)"]:::ok
  n0 --> n1
  n2["3 ADR guardrail<br/>dADR -1.98 USD, NI p=0.5"]:::bad
  n1 --> n2
  n3["4 Variance reduction<br/>slice CUPED CI -1.2%"]:::ok
  n2 --> n3
  n4["5 Bayesian<br/>P(T>C) = 100.0%"]:::ok
  n3 --> n4
  n5["6 Sequential<br/>mSPRT day 3 / OBF day 6"]:::ok
  n4 --> n5
  n6["7 Bounce propensity<br/>mean p_bounce 71%, 88% >= tau*"]:::ok
  n5 --> n6
  n7["8 Bandit & causal ML<br/>uplift +1.92 pp (truth +2.06); LinUCB -> Complimentary Direct Perk"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$10,237 net revenue per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 11,152 (9.3% of all) |
| 1 Data & SRM | Control / Treatment | 5,576 / 5,576 |
| 1 Data & SRM | Direct bookings C / T | 45 / 152 |
| 1 Data & SRM | Slice SRM p | 1.00 |
| 1 Data & SRM | Global SRM p | 1.000 |
| 2 Frequentist | CVR C -> T | 0.81% -> 2.73% (3.38x) |
| 2 Frequentist | Abs lift 95% CI | [+1.43, +2.41] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+148%, +390%] |
| 2 Frequentist | z-test p / Fisher p | 1.5e-14 / 5.3e-15 |
| 2 Frequentist | Brand-level lift | +142.9% |
| 3 ADR guardrail | ADR C -> T | $212.80 -> $210.82 |
| 3 ADR guardrail | dADR 90% CI | [-7.29, +3.33] USD |
| 3 ADR guardrail | Non-inferiority p (margin -$2.00) | 0.5 (NOT shown at slice level) |
| 3 ADR guardrail | Bookers C / T | 45 / 152 |
| 3 ADR guardrail | Brand-level TOST p | 6.9e-04 |
| 4 Variance reduction | Slice CUPED theta | 0.430 |
| 4 Variance reduction | Slice CI half-width naive -> CUPED | 0.49 -> 0.48 pp |
| 4 Variance reduction | Slice CI shrink | 1.2% |
| 4 Variance reduction | Brand CUPED / CUPAC-XGB / CUPAC-LGBM | 2.5% / 2.9% / 2.9% |
| 5 Bayesian | P(Treatment > Control) | 1.0000 |
| 5 Bayesian | Relative lift 95% CrI | [+143%, +369%] |
| 5 Bayesian | Expected loss if shipped | 0.00e+00 |
| 5 Bayesian | Brand P(ADR preserved) | 0.999 |
| 5 Bayesian | Hierarchical cells (brand x channel x decile) | 10 cells, median shrunk lift +819% |
| 5 Bayesian | Brand P(T>C) / global odds ratio | 1.000 / 2.99 |
| 6 Sequential | Slice mSPRT stop day | 3 |
| 6 Sequential | Slice OBF stop day | 6 |
| 6 Sequential | Day-21 always-valid p | 1.8e-12 |
| 6 Sequential | Day-21 confidence sequence | [+1.14, +2.69] pp |
| 6 Sequential | Brand mSPRT / OBF stop day | 2 / 3 |
| 6 Sequential | A/A false positives (naive / mSPRT / OBF) | 30% / 1.3% / 4.7% |
| 7 Bounce propensity | Mean calibrated p_bounce (control) | 70.5% (observed 70.4%) |
| 7 Bounce propensity | Share above tau* | 88.2% (tau* = 0.35) |
| 7 Bounce propensity | Slice ROC-AUC (control) | 0.831 |
| 7 Bounce propensity | Best model (catboost_gpu) AUC | 0.857 |
| 7 Bounce propensity | Deployed gate share (treatment) | 61.0% |
| 8 Bandit & causal ML | LinUCB action mix (brand) | Complimentary Direct Perk 66%, OTA Price-Match Widget 23%, Holdout 11% |
| 8 Bandit & causal ML | Policy value LinUCB / deployed rule / oracle | $25.88 / $16.92 / $28.14 |
| 8 Bandit & causal ML | Predicted mean uplift (T-learner XGB) | +1.92 pp |
| 8 Bandit & causal ML | Ground-truth mean CATE / observed lift | +2.06 pp / +1.92 pp |
| 8 Bandit & causal ML | True quadrant mix | Lost Cause 52%, Persuadable 39%, Sure Thing 6%, Do Not Disturb 3% |
| 8 Bandit & causal ML | Corr(pred, true CATE) in slice | 0.59 |
| 9 Decision | Net revenue / visitor C -> T | $255.34 -> $265.58 |
| 9 Decision | Incremental net revenue per 1k visitors | $10,237 |
| 9 Decision | OTA bookings C -> T | 30.40% -> 29.84% (-0.56 pp) |
| 9 Decision | OTA commission saved (slice, total) | $6,263 |
| 9 Decision | Perk cost per treated visitor | $0.31 |
| 9 Decision | ADR guardrail | dADR -1.98 USD (OK) |
| 9 Decision | Decision | SHIP predictive intent layer |

**Scenario scorecard**

| Scenario | n | CVR C | CVR T | Lift | z p | P(T>C) | dADR $ | mSPRT day | Pred uplift pp | True pp | Net rev/1k | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Abigail's - OTA metasearch price-comparers | 10847 | 0.33% | 4.72% | +1322% | 5e-48 | 1.00 | n/a | 1 | +3.76 | +3.81 | $15,080 | SHIP |
| SENTIDO - paid brand-search families | 15363 | 1.26% | 3.11% | +146% | 5e-15 | 1.00 | +5.24 | 4 | +1.77 | +1.89 | $11,420 | SHIP |
| Abigail's - organic direct bookers | 15081 | 2.84% | 2.98% | +5% | 6e-01 | 0.70 | +1.80 | - | +0.45 | +0.65 | $2,515 | HOLD |
| SENTIDO - social retargeting window shoppers | 11152 | 0.81% | 2.73% | +238% | 1e-14 | 1.00 | -1.98 | 3 | +1.92 | +2.06 | $10,237 | SHIP |

Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual effect. Organic direct bookers show no significant lift, so the layer correctly leaves them alone.

![flow B](outputs/screenshots/07c_streamlit_flow_b_pipeline.png)
<!-- FLOW_END -->

## 6. Live API and dashboard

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

#### 07a streamlit flow overview

![07a_streamlit_flow_overview](outputs/screenshots/07a_streamlit_flow_overview.png)

#### 07b streamlit flow a journeys

![07b_streamlit_flow_a_journeys](outputs/screenshots/07b_streamlit_flow_a_journeys.png)

#### 07c streamlit flow b pipeline

![07c_streamlit_flow_b_pipeline](outputs/screenshots/07c_streamlit_flow_b_pipeline.png)

<!-- SCREENSHOTS_END -->

## 7. Presentation

`presentation/THN_Predictive_Intent_Messaging_End_to_End.pptx` (and a PDF export) is a 128-slide deck: executive summary,
table of contents, high-level end-to-end documentation, overall / flow-level / stage-level metrics, a comparison of every
model across the flow, the Streamlit scenarios told as a story, an appendix and a glossary with abbreviations. Rebuild it with:

```bash
python presentation/make_crops.py
python presentation/build_presentation.py
```

## 8. Setup and run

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

## 9. Caveats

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
