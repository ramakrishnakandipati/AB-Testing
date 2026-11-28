# Weather-Triggered Checkout Add-Ons (Optimizely Hospitality Benchmark)

**Hypothesis.** Tailoring hotel-checkout upsells to the destination weather forecast for the guest's check-in window
(indoor spa / dining / sauna / late checkout in rain and snow; excursions / cabanas / water sports in sun and heat)
beats a static default add-on menu on **Average Order Value (+12.4%)**, without adding checkout friction or post-stay refunds.

The repo simulates a 100,000-session 50/50 randomized experiment on the GPU, analyses it with frequentist, sequential, Bayesian,
bandit, ranking and causal-ML methods, and serves the result through FastAPI and a Streamlit dashboard.

> **Synthetic data.** All numbers come from a calibrated generator (`data/synthetic_generator.py`), not real guests.
> Realised arm means are solved to hit the benchmark targets exactly, so the +12.4% is a calibration, not a finding.
> `base_room_cart_usd` is the amount in the cart at checkout (range $180-$2,400, mean about $254), which is what makes
> AOV $275.80 -> $310.00 consistent with ancillary revenue $21.40 -> $55.60.

## Results

<!-- METRICS_START -->
**100,000 sessions** · SRM p = 0.034 (pass) · hardware: NVIDIA GeForce RTX 3090

| KPI | Control (static) | Treatment (weather) | Lift | p-value |
|---|---|---|---|---|
| **AOV (primary)** | $275.80 | $310.00 | +12.4% | 0.0e+00 |
| Ancillary attach rate | 18.5% | 27.8% | +50.3% | 4.4e-266 |
| Ancillary revenue / order | $21.40 | $55.60 | +160% | 0.0e+00 |
| Checkout completion (guardrail) | 84.3% | 84.1% | -0.28 pp | 0.23 |
| On-site refund rate of attached (guardrail) | 4.8% | 1.9% | -2.9 pp | 4.9e-31 |

| Method | Result |
|---|---|
| Welch t AOV diff | $34.20 (95% CI 32.43 to 35.97) |
| GPU bootstrap (10,000) rel. lift CI | 11.7% to 13.1% |
| CUPED / CUPAC-XGB / CUPAC-LGBM CI shrink | 31.0% / 32.1% / 32.0% |
| mSPRT / OBF stop day | 1 / 1 |
| Bayes P(T>C), E[gain], HDI95 | 1.0000, $34.20, [32.5, 35.9] |
| Expected loss if shipped | $0.0000 |
| Multiple testing (BH / Holm rejections) | 30 / 30 of 32 |

**Bandits** (expected net revenue per checkout, last 20% of rounds)

| Policy | Reward ($) | Lift vs static |
|---|---|---|
| random | 13.84 | -26% |
| static | 18.79 | +0% |
| linucb | 33.77 | +80% |
| thompson | 34.17 | +82% |
| neural | 27.38 | +46% |
| oracle | 36.10 | +92% |

**Ranker** (serving p95 = 3.0 ms)

| Model | NDCG@3 | Slate value ($) |
|---|---|---|
| static_menu | 0.379 | 18.58 |
| random | 0.312 | 13.74 |
| xgb_lambdamart | 0.496 | 34.09 |
| two_tower | 0.477 | 34.45 |
| multi_objective | 0.482 | 33.63 |
| oracle | 0.511 | 33.39 |

**Causal ML** (AOV CATE vs known truth)

| Model | Rank corr | RMSE ($) | Qini coef. |
|---|---|---|---|
| s | 0.727 | 25.0 | 592,787 |
| t | 0.748 | 26.8 | 588,391 |
| x | 0.727 | 25.2 | 586,794 |
| r | 0.731 | 25.0 | 592,209 |
| linear_dml | 0.710 | 27.5 | 582,110 |
| causal_forest | 0.651 | 27.8 | 555,342 |
| tarnet | 0.784 | 22.3 | 635,974 |
| dragonnet | 0.783 | 22.3 | 637,313 |
<!-- METRICS_END -->

## Architecture

<!-- MERMAID_START -->
```mermaid
flowchart LR
  G[synthetic_generator.py<br/>100k sessions, CUDA] --> F[Frequentist<br/>Welch / MWU / GPU bootstrap<br/>CUPED + CUPAC / mSPRT + OBF / BH-Holm]
  G --> B[Bayesian<br/>hurdle LogNormal MC + Pyro hierarchical]
  G --> K[Bandits + Ranker<br/>TS / LinUCB / Neural, LambdaMART, Two-Tower]
  G --> C[Causal ML<br/>S/T/X/R, DML, Forest, TARNet, DragonNet]
  F --> R[(results_summary.json + plots)]
  B --> R
  K --> R
  C --> R
  R --> A[FastAPI<br/>/recommend-addons /predict-uplift /analyze-experiment]
  R --> D[Streamlit dashboard + live checkout simulator]
```

```mermaid
flowchart LR
  v[Guest reaches checkout] --> w[Fetch check-in window forecast] --> r{Arm}
  r -->|control| s[Static top-3: Spa, Dining, Cabana]
  r -->|treatment| t[Weather-triggered top-3<br/>ranker + bandit, under 15 ms]
  s --> o[Attach / pay / complete / refund]
  t --> o
```
<!-- MERMAID_END -->

```text
config/experiment_config.yaml      experiment, catalog, targets, guardrails, GPU flags
data/synthetic_generator.py        CUDA generator with potential outcomes + exact calibration
src/domain.py, src/simulator.py    catalog/affinities; calibrated reward environment for bandits and ranker
src/frequentist/                   hypothesis tests + GPU bootstrap, CUPED/CUPAC, mSPRT/OBF, BH/Holm
src/bayesian/                      hurdle LogNormal Monte Carlo, Pyro hierarchical weather x property x segment
src/bandits/                       GPU Thompson, LinUCB (batched torch.linalg.solve), neural bandit over 56 slates
src/ranking/                       XGBoost rank:ndcg, two-tower ranker, refund-aware multi-objective score
src/causal_ml/                     S/T/X/R learners, LinearDML, CausalForestDML, TARNet, DragonNet
src/evaluation/                    benchmark runner and 300 DPI plots
api/                               FastAPI + Pydantic v2
app/streamlit_app.py               8-tab dashboard with a live checkout simulator
scripts/                           Playwright screenshots, README updater
```

## Quick start

```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                       # generate -> benchmark -> pytest -> screenshots -> README
python run_all.py --n 5000 --skip-screenshots   # fast smoke run
FORCE_CPU=1 python run_all.py --n 5000          # CPU fallback

uvicorn api.main:app --port 8000        # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

GPU use: PyTorch CUDA (generator, bootstrap, CUPED, Bayesian MC, bandits, deep uplift, Pyro SVI), XGBoost `device="cuda"`,
CatBoost `task_type="GPU"`. LightGBM runs on CPU (GPU wheels are rarely available). `cupy`/`cuml` are detected and logged but not required.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, CUDA/library detection, loaded models |
| `POST /recommend-addons` | weather + booking payload -> ranked top-3 slate, bandit bundle, static menu, predicted AOV uplift, latency (about 4 ms) |
| `POST /predict-uplift` | batch AOV CATE (X-learner) and a serve/don't-serve flag |
| `POST /analyze-experiment` | readout from per-arm summary stats: SRM, Welch, Bayesian P(T>C), expected loss, decision |

## End-to-end flow

The dashboard's **End-to-End Flow** tab and this section are generated from the same code (`src/flow.py`): the overall metrics, a metric for every analysis stage, five guest checkout journeys (Flow A) and four booking scenarios pushed through the seven analysis stages (Flow B).

<!-- FLOW_START -->
### Overall experiment metrics

| Metric | Control | Treatment | Lift |
|---|---|---|---|
| AOV (primary KPI) | $275.80 | $310.00 | +12.4% |
| Ancillary attach rate | 18.5% | 27.8% | +50.3% |
| Ancillary revenue / order | $21.40 | $55.60 | +160% |
| Net margin / order | $8.95 | $26.71 | +198% |
| Checkout completion (guardrail) | 84.3% | 84.1% | -0.28 pp |
| On-site refunds of attached (guardrail) | 4.8% | 1.9% | -2.9 pp |

### Metrics produced at each analysis stage (whole experiment)

| Stage | Key metric | Verdict |
|---|---|---|
| Data & SRM | 100,000 sessions, SRM p = 0.034 | no mismatch |
| Frequentist | Welch $34.20 (+12.4%); bootstrap CI 11.7% to 13.1% | significant |
| Variance reduction | CUPED -31.0%, CUPAC -32.1% CI width | tighter CI |
| Multiple testing | 30 BH / 30 Holm rejections of 32 | lift holds across slices |
| Sequential | mSPRT stop day 1, OBF day 1; A/A FP 17% naive vs 0.5% mSPRT | safe to peek |
| Bayesian | P(T>C) 1.000, E[gain] $34.20, HDI [32.5, 35.9] | ship |
| Hierarchical Bayes | lift by weather: Sunny $30, Rain $44, Snow $46, Overcast $14, Extreme $17 | rain/snow strongest |
| Bandits | LinUCB $33.8 vs static $18.8 vs oracle $36.1 / checkout | learns weather fit |
| Ranker | NDCG@3 0.496 vs static 0.379; p95 3.0 ms | under 15 ms |
| Causal ML | best tarnet: rank corr 0.78, RMSE $22.3 | heterogeneity recovered |

![overall flow](outputs/screenshots/streamlit_flow_overview.png)

### Flow A: guest checkout journeys (5 real simulated sessions)

Each stage shows the session's outcome (green = reached / healthy, red = missed or guardrail trip) beside the arm's population rate for the same forecast.

**Treatment, stormy forecast: indoor spa/dining/late-checkout slate, add-on bought, order completed, no refund** (session #64220, treatment)

```mermaid
flowchart LR
  n0["Booking context<br/>mean cart $253"]:::ok
  n1["Destination forecast<br/>21% of treatment sessions see this forecast"]:::ok
  n0 --> n1
  n2["Add-on menu shown<br/>44% of treatment sessions with this forecast see this exact slate"]:::ok
  n1 --> n2
  n3["Add-on attach<br/>29.8% attach for this forecast"]:::ok
  n2 --> n3
  n4["Checkout completion<br/>84.2%"]:::ok
  n3 --> n4
  n5["Order value (AOV)<br/>AOV $324.72 for this forecast"]:::ok
  n4 --> n5
  n6["On-site refund guardrail<br/>1.2% of attached orders"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Booking context | yes | Urban Luxury Hotel, Weekend Getaway, 5 nights, cart $306, booked 1d ahead | mean cart $253 |
| Destination forecast | yes | Rain Thunderstorms: 83% precip, 66F, UV 3 | 21% of treatment sessions see this forecast |
| Add-on menu shown | yes | 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie + Thermal Spa (3 indoor / 0 outdoor) | 44% of treatment sessions with this forecast see this exact slate |
| Add-on attach | yes | attached Thermal Spa & Massage Credit ($140 paid) | 29.8% attach for this forecast |
| Checkout completion | yes | order completed | 84.2% |
| Order value (AOV) | yes | $446.07 = room $306 + ancillary $140.33 | AOV $324.72 for this forecast |
| On-site refund guardrail | yes | no refund | 1.2% of attached orders |

**Control, stormy forecast: the static menu still includes an outdoor cabana, guest buys it, then asks for a refund on site** (session #32982, control)

```mermaid
flowchart LR
  n0["Booking context<br/>mean cart $253"]:::ok
  n1["Destination forecast<br/>21% of control sessions see this forecast"]:::ok
  n0 --> n1
  n2["Add-on menu shown<br/>100% of control sessions with this forecast see this exact slate"]:::ok
  n1 --> n2
  n3["Add-on attach<br/>18.3% attach for this forecast"]:::ok
  n2 --> n3
  n4["Checkout completion<br/>84.6%"]:::ok
  n3 --> n4
  n5["Order value (AOV)<br/>AOV $275.64 for this forecast"]:::ok
  n4 --> n5
  n6["On-site refund guardrail<br/>2.9% of attached orders"]:::bad
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Booking context | yes | Beach Resort, Weekend Getaway, 4 nights, cart $256, booked 79d ahead | mean cart $253 |
| Destination forecast | yes | Rain Thunderstorms: 92% precip, 73F, UV 3 | 21% of control sessions see this forecast |
| Add-on menu shown | yes | Thermal Spa + 3-Course In-Room + Poolside Cabana (2 indoor / 1 outdoor) | 100% of control sessions with this forecast see this exact slate |
| Add-on attach | yes | attached Poolside Cabana & Daybed Rental ($153 paid) | 18.3% attach for this forecast |
| Checkout completion | yes | order completed | 84.6% |
| Order value (AOV) | yes | $409.54 = room $256 + ancillary $153.30 | AOV $275.64 for this forecast |
| On-site refund guardrail | no | refund requested on site | 2.9% of attached orders |

**Control, sunny forecast: static menu is mostly indoor spa and dining, weak fit, no add-on attached** (session #45330, control)

```mermaid
flowchart LR
  n0["Booking context<br/>mean cart $253"]:::ok
  n1["Destination forecast<br/>35% of control sessions see this forecast"]:::ok
  n0 --> n1
  n2["Add-on menu shown<br/>100% of control sessions with this forecast see this exact slate"]:::ok
  n1 --> n2
  n3["Add-on attach<br/>19.0% attach for this forecast"]:::bad
  n2 --> n3
  n4["Checkout completion<br/>84.6%"]:::ok
  n3 --> n4
  n5["Order value (AOV)<br/>AOV $276.56 for this forecast"]:::ok
  n4 --> n5
  n6["On-site refund guardrail<br/>6.1% of attached orders"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Booking context | yes | Beach Resort, Leisure Couple, 4 nights, cart $810, booked 7d ahead | mean cart $253 |
| Destination forecast | yes | Sunny Clear: 6% precip, 81F, UV 8 | 35% of control sessions see this forecast |
| Add-on menu shown | yes | Thermal Spa + 3-Course In-Room + Poolside Cabana (2 indoor / 1 outdoor) | 100% of control sessions with this forecast see this exact slate |
| Add-on attach | no | no add-on attached | 19.0% attach for this forecast |
| Checkout completion | yes | order completed | 84.6% |
| Order value (AOV) | yes | $810.36 = room $810 + ancillary $0.00 | AOV $276.56 for this forecast |
| On-site refund guardrail | yes | n/a (no ancillary order) | 6.1% of attached orders |

**Treatment, sunny forecast: excursions, cabana and water sports shown, guest attaches an outdoor add-on** (session #7698, treatment)

```mermaid
flowchart LR
  n0["Booking context<br/>mean cart $253"]:::ok
  n1["Destination forecast<br/>34% of treatment sessions see this forecast"]:::ok
  n0 --> n1
  n2["Add-on menu shown<br/>11% of treatment sessions with this forecast see this exact slate"]:::ok
  n1 --> n2
  n3["Add-on attach<br/>29.2% attach for this forecast"]:::ok
  n2 --> n3
  n4["Checkout completion<br/>84.2%"]:::ok
  n3 --> n4
  n5["Order value (AOV)<br/>AOV $311.08 for this forecast"]:::ok
  n4 --> n5
  n6["On-site refund guardrail<br/>1.7% of attached orders"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Booking context | yes | Beach Resort, Weekend Getaway, 2 nights, cart $235, booked 45d ahead | mean cart $253 |
| Destination forecast | yes | Sunny Clear: 28% precip, 90F, UV 9 | 34% of treatment sessions see this forecast |
| Add-on menu shown | yes | E-Bike + Poolside Cabana + Sunset Rooftop Lounge Package (0 indoor / 3 outdoor) | 11% of treatment sessions with this forecast see this exact slate |
| Add-on attach | yes | attached E-Bike / Water-Sports Gear Pass ($318 paid) | 29.2% attach for this forecast |
| Checkout completion | yes | order completed | 84.2% |
| Order value (AOV) | yes | $552.98 = room $235 + ancillary $317.70 | AOV $311.08 for this forecast |
| On-site refund guardrail | yes | no refund | 1.7% of attached orders |

**Treatment guardrail check: guest abandons checkout (completion is arm-independent, about 84%)** (session #61543, treatment)

```mermaid
flowchart LR
  n0["Booking context<br/>mean cart $253"]:::ok
  n1["Destination forecast<br/>10% of treatment sessions see this forecast"]:::ok
  n0 --> n1
  n2["Add-on menu shown<br/>65% of treatment sessions with this forecast see this exact slate"]:::ok
  n1 --> n2
  n3["Add-on attach<br/>30.8% attach for this forecast"]:::bad
  n2 --> n3
  n4["Checkout completion<br/>84.2%"]:::bad
  n3 --> n4
  n5["Order value (AOV)<br/>AOV $323.58 for this forecast"]:::bad
  n4 --> n5
  n6["On-site refund guardrail<br/>0.8% of attached orders"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Booking context | yes | Boutique Spa Hotel, Wellness Seeker, 5 nights, cart $253, booked 37d ahead | mean cart $253 |
| Destination forecast | yes | Snow Cold: 43% precip, 42F, UV 4 | 10% of treatment sessions see this forecast |
| Add-on menu shown | yes | Thermal Spa + Indoor Wellness + 3-Course In-Room (3 indoor / 0 outdoor) | 65% of treatment sessions with this forecast see this exact slate |
| Add-on attach | no | no add-on attached | 30.8% attach for this forecast |
| Checkout completion | no | checkout abandoned | 84.2% |
| Order value (AOV) | no | no order | AOV $323.58 for this forecast |
| On-site refund guardrail | yes | n/a (no ancillary order) | 0.8% of attached orders |

![flow A](outputs/screenshots/streamlit_flow_a_journeys.png)

### Flow B: analysis pipeline (4 booking scenarios)

A booking scenario (forecast × property × guest segment) goes through seven stages; every stage box carries the headline metric its method produced.

**Rainy beach weekend, family with kids** (Rain Thunderstorms · Beach Resort · Family with Kids)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 801 (C 381 / T 420)"]:::ok
  n1["2 Frequentist<br/>AOV +29.07 USD (+10.1%), p = 4.7e-03"]:::ok
  n0 --> n1
  n2["3 Bayesian<br/>P(T>C) = 99.8%; E[gain] $29.1"]:::ok
  n1 --> n2
  n3["4 Sequential<br/>mSPRT stop day 12 / OBF day 9"]:::ok
  n2 --> n3
  n4["5 Slate selection<br/>ranker $21.4 vs static $16.2 / checkout"]:::ok
  n3 --> n4
  n5["6 Causal ML<br/>CATE +28.8 USD (truth +15.6)"]:::ok
  n4 --> n5
  n6["7 Decision<br/>SHIP: +$24,132 per 1k sessions"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Segment sessions | 801 (0.8% of all) |
| 1 Data & SRM | Control / Treatment | 381 / 420 |
| 1 Data & SRM | Completed orders | 665 |
| 1 Data & SRM | Segment SRM p | 0.17 |
| 1 Data & SRM | Global SRM p | 0.034 |
| 2 Frequentist | AOV C -> T | $288.87 -> $317.94 (+10.1%) |
| 2 Frequentist | AOV diff 95% CI | [+9.00, +49.14] USD |
| 2 Frequentist | Attach C -> T | 18.1% -> 23.1% (+28%) |
| 2 Frequentist | Welch p / attach z p | 4.7e-03 / 8.2e-02 |
| 2 Frequentist | Global CUPED / CUPAC CI shrink | 31.0% / 32.1% |
| 3 Bayesian | P(weather > static) | 0.9984 |
| 3 Bayesian | Expected AOV gain | $29.11 |
| 3 Bayesian | 95% interval | [9.6, 48.6] USD |
| 3 Bayesian | Expected loss if shipped | $0.005 |
| 3 Bayesian | Hierarchical pooled lift (weather x property) | $44.6 |
| 3 Bayesian | Global P(T>C) / E[gain] | 1.000 / $34.20 |
| 4 Sequential | Segment mSPRT stop day | 12 |
| 4 Sequential | Segment OBF stop day | 9 |
| 4 Sequential | Day-14 always-valid p | 3.07e-02 |
| 4 Sequential | Day-14 confidence sequence | [-5.0, +63.2] USD |
| 4 Sequential | Global mSPRT / OBF stop day | 1 / 1 |
| 4 Sequential | A/A false positives (naive vs mSPRT) | 17% vs 0.5% |
| 5 Slate selection | Static menu (control) | Poolside Cabana + Thermal Spa + 3-Course In-Room: $16.16 |
| 5 Slate selection | Ranker top-3 | Thermal Spa + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $21.40 |
| 5 Slate selection | LinUCB bundle | Thermal Spa + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $21.40 |
| 5 Slate selection | Oracle bundle (segment truth) | Thermal Spa + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $21.40 |
| 5 Slate selection | Global NDCG@3 ranker vs static | 0.496 vs 0.379 |
| 5 Slate selection | Serving latency p95 | 3.0 ms (budget 15) |
| 6 Causal ML | Predicted AOV uplift (X-learner) | +28.81 USD |
| 6 Causal ML | Ground-truth segment CATE | +15.62 USD |
| 6 Causal ML | Observed segment lift | +29.07 USD |
| 6 Causal ML | Global X-learner rank corr / RMSE | 0.73 / $25.2 |
| 6 Causal ML | Recommendation | serve weather-triggered menu |
| 7 Decision | Incremental revenue per 1k sessions | $24,132 |
| 7 Decision | Net margin per order C -> T | $5.77 -> $15.59 |
| 7 Decision | Checkout completion delta | -1.35 pp (OK) |
| 7 Decision | Refund rate of attached C -> T | 10.5% -> 6.2% (OK) |
| 7 Decision | Global AOV lift | +12.4% |
| 7 Decision | Decision | SHIP weather-triggered menu |

**Sunny beach getaway, leisure couple** (Sunny Clear · Beach Resort · Leisure Couple)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 3,281 (C 1,601 / T 1,680)"]:::ok
  n1["2 Frequentist<br/>AOV +36.56 USD (+13.1%), p = 8.0e-15"]:::ok
  n0 --> n1
  n2["3 Bayesian<br/>P(T>C) = 100.0%; E[gain] $36.6"]:::ok
  n1 --> n2
  n3["4 Sequential<br/>mSPRT stop day 3 / OBF day 3"]:::ok
  n2 --> n3
  n4["5 Slate selection<br/>ranker $50.7 vs static $26.4 / checkout"]:::ok
  n3 --> n4
  n5["6 Causal ML<br/>CATE +21.1 USD (truth +45.3)"]:::ok
  n4 --> n5
  n6["7 Decision<br/>SHIP: +$31,276 per 1k sessions"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Segment sessions | 3,281 (3.3% of all) |
| 1 Data & SRM | Control / Treatment | 1,601 / 1,680 |
| 1 Data & SRM | Completed orders | 2,807 |
| 1 Data & SRM | Segment SRM p | 0.17 |
| 1 Data & SRM | Global SRM p | 0.034 |
| 2 Frequentist | AOV C -> T | $278.24 -> $314.80 (+13.1%) |
| 2 Frequentist | AOV diff 95% CI | [+27.39, +45.72] USD |
| 2 Frequentist | Attach C -> T | 23.0% -> 30.8% (+34%) |
| 2 Frequentist | Welch p / attach z p | 8.0e-15 / 5.2e-07 |
| 2 Frequentist | Global CUPED / CUPAC CI shrink | 31.0% / 32.1% |
| 3 Bayesian | P(weather > static) | 1.0000 |
| 3 Bayesian | Expected AOV gain | $36.57 |
| 3 Bayesian | 95% interval | [28.0, 45.4] USD |
| 3 Bayesian | Expected loss if shipped | $0.000 |
| 3 Bayesian | Hierarchical pooled lift (weather x property) | $30.8 |
| 3 Bayesian | Global P(T>C) / E[gain] | 1.000 / $34.20 |
| 4 Sequential | Segment mSPRT stop day | 3 |
| 4 Sequential | Segment OBF stop day | 3 |
| 4 Sequential | Day-14 always-valid p | 6.34e-12 |
| 4 Sequential | Day-14 confidence sequence | [+22.4, +50.8] USD |
| 4 Sequential | Global mSPRT / OBF stop day | 1 / 1 |
| 4 Sequential | A/A false positives (naive vs mSPRT) | 17% vs 0.5% |
| 5 Slate selection | Static menu (control) | Poolside Cabana + Thermal Spa + 3-Course In-Room: $26.40 |
| 5 Slate selection | Ranker top-3 | Guided Coastal/Mountain Excursion + Poolside Cabana + Sunset Rooftop Lounge Package: $50.65 |
| 5 Slate selection | LinUCB bundle | Guided Coastal/Mountain Excursion + Poolside Cabana + Sunset Rooftop Lounge Package: $50.65 |
| 5 Slate selection | Oracle bundle (segment truth) | Guided Coastal/Mountain Excursion + Poolside Cabana + Sunset Rooftop Lounge Package: $50.65 |
| 5 Slate selection | Global NDCG@3 ranker vs static | 0.496 vs 0.379 |
| 5 Slate selection | Serving latency p95 | 3.0 ms (budget 15) |
| 6 Causal ML | Predicted AOV uplift (X-learner) | +21.13 USD |
| 6 Causal ML | Ground-truth segment CATE | +45.25 USD |
| 6 Causal ML | Observed segment lift | +36.56 USD |
| 6 Causal ML | Global X-learner rank corr / RMSE | 0.73 / $25.2 |
| 6 Causal ML | Recommendation | serve weather-triggered menu |
| 7 Decision | Incremental revenue per 1k sessions | $31,276 |
| 7 Decision | Net margin per order C -> T | $14.46 -> $36.06 |
| 7 Decision | Checkout completion delta | -1.62 pp (OK) |
| 7 Decision | Refund rate of attached C -> T | 5.3% -> 1.8% (OK) |
| 7 Decision | Global AOV lift | +12.4% |
| 7 Decision | Decision | SHIP weather-triggered menu |

**Snowed-in mountain lodge, wellness seeker** (Snow Cold · Mountain Lodge · Wellness Seeker)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 957 (C 483 / T 474)"]:::ok
  n1["2 Frequentist<br/>AOV +76.91 USD (+28.5%), p = 2.2e-11"]:::ok
  n0 --> n1
  n2["3 Bayesian<br/>P(T>C) = 100.0%; E[gain] $76.9"]:::ok
  n1 --> n2
  n3["4 Sequential<br/>mSPRT stop day 7 / OBF day 5"]:::ok
  n2 --> n3
  n4["5 Slate selection<br/>ranker $53.3 vs static $18.3 / checkout"]:::ok
  n3 --> n4
  n5["6 Causal ML<br/>CATE +28.4 USD (truth +60.6)"]:::ok
  n4 --> n5
  n6["7 Decision<br/>SHIP: +$64,616 per 1k sessions"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Segment sessions | 957 (1.0% of all) |
| 1 Data & SRM | Control / Treatment | 483 / 474 |
| 1 Data & SRM | Completed orders | 804 |
| 1 Data & SRM | Segment SRM p | 0.77 |
| 1 Data & SRM | Global SRM p | 0.034 |
| 2 Frequentist | AOV C -> T | $270.31 -> $347.23 (+28.5%) |
| 2 Frequentist | AOV diff 95% CI | [+54.84, +98.99] USD |
| 2 Frequentist | Attach C -> T | 18.4% -> 37.6% (+104%) |
| 2 Frequentist | Welch p / attach z p | 2.2e-11 / 4.2e-11 |
| 2 Frequentist | Global CUPED / CUPAC CI shrink | 31.0% / 32.1% |
| 3 Bayesian | P(weather > static) | 1.0000 |
| 3 Bayesian | Expected AOV gain | $76.89 |
| 3 Bayesian | 95% interval | [56.9, 97.5] USD |
| 3 Bayesian | Expected loss if shipped | $0.000 |
| 3 Bayesian | Hierarchical pooled lift (weather x property) | $45.2 |
| 3 Bayesian | Global P(T>C) / E[gain] | 1.000 / $34.20 |
| 4 Sequential | Segment mSPRT stop day | 7 |
| 4 Sequential | Segment OBF stop day | 5 |
| 4 Sequential | Day-14 always-valid p | 2.23e-07 |
| 4 Sequential | Day-14 confidence sequence | [+40.5, +113.4] USD |
| 4 Sequential | Global mSPRT / OBF stop day | 1 / 1 |
| 4 Sequential | A/A false positives (naive vs mSPRT) | 17% vs 0.5% |
| 5 Slate selection | Static menu (control) | Poolside Cabana + Thermal Spa + 3-Course In-Room: $18.34 |
| 5 Slate selection | Ranker top-3 | Thermal Spa + 3-Course In-Room + Indoor Wellness: $53.25 |
| 5 Slate selection | LinUCB bundle | Thermal Spa + 3-Course In-Room + Indoor Wellness: $53.25 |
| 5 Slate selection | Oracle bundle (segment truth) | Thermal Spa + 3-Course In-Room + Indoor Wellness: $53.25 |
| 5 Slate selection | Global NDCG@3 ranker vs static | 0.496 vs 0.379 |
| 5 Slate selection | Serving latency p95 | 3.0 ms (budget 15) |
| 6 Causal ML | Predicted AOV uplift (X-learner) | +28.40 USD |
| 6 Causal ML | Ground-truth segment CATE | +60.60 USD |
| 6 Causal ML | Observed segment lift | +76.91 USD |
| 6 Causal ML | Global X-learner rank corr / RMSE | 0.73 / $25.2 |
| 6 Causal ML | Recommendation | serve weather-triggered menu |
| 7 Decision | Incremental revenue per 1k sessions | $64,616 |
| 7 Decision | Net margin per order C -> T | $7.56 -> $41.54 |
| 7 Decision | Checkout completion delta | +2.42 pp (OK) |
| 7 Decision | Refund rate of attached C -> T | 4.1% -> 0.7% (OK) |
| 7 Decision | Global AOV lift | +12.4% |
| 7 Decision | Decision | SHIP weather-triggered menu |

**Overcast city stay, solo business traveler** (Overcast Mild · Urban Luxury Hotel · Solo Business Traveler)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 2,739 (C 1,429 / T 1,310)"]:::ok
  n1["2 Frequentist<br/>AOV +16.16 USD (+6.2%), p = 8.6e-05"]:::ok
  n0 --> n1
  n2["3 Bayesian<br/>P(T>C) = 100.0%; E[gain] $16.2"]:::ok
  n1 --> n2
  n3["4 Sequential<br/>mSPRT stop day 11 / OBF day 8"]:::ok
  n2 --> n3
  n4["5 Slate selection<br/>ranker $14.5 vs static $9.5 / checkout"]:::ok
  n3 --> n4
  n5["6 Causal ML<br/>CATE +8.7 USD (truth +19.0)"]:::ok
  n4 --> n5
  n6["7 Decision<br/>SHIP: +$13,449 per 1k sessions"]:::ok
  n5 --> n6
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Segment sessions | 2,739 (2.7% of all) |
| 1 Data & SRM | Control / Treatment | 1,429 / 1,310 |
| 1 Data & SRM | Completed orders | 2,279 |
| 1 Data & SRM | Segment SRM p | 0.02 |
| 1 Data & SRM | Global SRM p | 0.034 |
| 2 Frequentist | AOV C -> T | $261.37 -> $277.54 (+6.2%) |
| 2 Frequentist | AOV diff 95% CI | [+8.11, +24.22] USD |
| 2 Frequentist | Attach C -> T | 14.1% -> 24.1% (+71%) |
| 2 Frequentist | Welch p / attach z p | 8.6e-05 / 1.8e-11 |
| 2 Frequentist | Global CUPED / CUPAC CI shrink | 31.0% / 32.1% |
| 3 Bayesian | P(weather > static) | 1.0000 |
| 3 Bayesian | Expected AOV gain | $16.17 |
| 3 Bayesian | 95% interval | [8.6, 23.7] USD |
| 3 Bayesian | Expected loss if shipped | $0.000 |
| 3 Bayesian | Hierarchical pooled lift (weather x property) | $12.6 |
| 3 Bayesian | Global P(T>C) / E[gain] | 1.000 / $34.20 |
| 4 Sequential | Segment mSPRT stop day | 11 |
| 4 Sequential | Segment OBF stop day | 8 |
| 4 Sequential | Day-14 always-valid p | 3.62e-03 |
| 4 Sequential | Day-14 confidence sequence | [+3.6, +28.7] USD |
| 4 Sequential | Global mSPRT / OBF stop day | 1 / 1 |
| 4 Sequential | A/A false positives (naive vs mSPRT) | 17% vs 0.5% |
| 5 Slate selection | Static menu (control) | Poolside Cabana + Thermal Spa + 3-Course In-Room: $9.54 |
| 5 Slate selection | Ranker top-3 | Thermal Spa + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $14.46 |
| 5 Slate selection | LinUCB bundle | E-Bike + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $10.76 |
| 5 Slate selection | Oracle bundle (segment truth) | Sunset Rooftop Lounge Package + 3-Course In-Room + Guaranteed 4 PM Late Checkout + Movie: $18.01 |
| 5 Slate selection | Global NDCG@3 ranker vs static | 0.496 vs 0.379 |
| 5 Slate selection | Serving latency p95 | 3.0 ms (budget 15) |
| 6 Causal ML | Predicted AOV uplift (X-learner) | +8.66 USD |
| 6 Causal ML | Ground-truth segment CATE | +19.02 USD |
| 6 Causal ML | Observed segment lift | +16.16 USD |
| 6 Causal ML | Global X-learner rank corr / RMSE | 0.73 / $25.2 |
| 6 Causal ML | Recommendation | serve weather-triggered menu |
| 7 Decision | Incremental revenue per 1k sessions | $13,449 |
| 7 Decision | Net margin per order C -> T | $4.24 -> $17.33 |
| 7 Decision | Checkout completion delta | -0.44 pp (OK) |
| 7 Decision | Refund rate of attached C -> T | 5.9% -> 4.1% (OK) |
| 7 Decision | Global AOV lift | +12.4% |
| 7 Decision | Decision | SHIP weather-triggered menu |

**Scenario scorecard**

| Scenario | n | AOV lift | Welch p | P(T>C) | mSPRT day | Ranker $/checkout | Static $/checkout | CATE | True CATE | $/1k sessions | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rainy beach weekend, family with kids | 801 | +10.1% | 4.7e-03 | 1.00 | 12 | 21.4 | 16.2 | +28.8 | +15.6 | 24,132 | SHIP |
| Sunny beach getaway, leisure couple | 3281 | +13.1% | 8.0e-15 | 1.00 | 3 | 50.7 | 26.4 | +21.1 | +45.3 | 31,276 | SHIP |
| Snowed-in mountain lodge, wellness seeker | 957 | +28.5% | 2.2e-11 | 1.00 | 7 | 53.3 | 18.3 | +28.4 | +60.6 | 64,616 | SHIP |
| Overcast city stay, solo business traveler | 2739 | +6.2% | 8.6e-05 | 1.00 | 11 | 14.5 | 9.5 | +8.7 | +19.0 | 13,449 | SHIP |

CATE is the X-learner prediction at the segment's median covariates; truth is the generator's average individual effect, so gaps show model shrinkage.

![flow B](outputs/screenshots/streamlit_flow_b_pipeline.png)
<!-- FLOW_END -->

## Plots

<!-- PLOTS_START -->
<img src="outputs/plots/aov_distribution.png" width="480" alt="aov_distribution"/>
<img src="outputs/plots/aov_lift_by_weather.png" width="480" alt="aov_lift_by_weather"/>
<img src="outputs/plots/bandit_regret.png" width="480" alt="bandit_regret"/>
<img src="outputs/plots/bayesian_posteriors.png" width="480" alt="bayesian_posteriors"/>
<img src="outputs/plots/cate_by_weather_segment.png" width="480" alt="cate_by_weather_segment"/>
<img src="outputs/plots/guardrails.png" width="480" alt="guardrails"/>
<img src="outputs/plots/hierarchical_weather_heatmap.png" width="480" alt="hierarchical_weather_heatmap"/>
<img src="outputs/plots/qini.png" width="480" alt="qini"/>
<img src="outputs/plots/ranker_ndcg.png" width="480" alt="ranker_ndcg"/>
<img src="outputs/plots/sequential_monitoring.png" width="480" alt="sequential_monitoring"/>
<img src="outputs/plots/variance_reduction.png" width="480" alt="variance_reduction"/>
<!-- PLOTS_END -->

## Screenshots

<!-- SCREENSHOTS_START -->
#### api analyze experiment

![api_analyze_experiment](outputs/screenshots/api_analyze_experiment.png)

#### api health

![api_health](outputs/screenshots/api_health.png)

#### api predict uplift

![api_predict_uplift](outputs/screenshots/api_predict_uplift.png)

#### api recommend rain

![api_recommend_rain](outputs/screenshots/api_recommend_rain.png)

#### api recommend sun

![api_recommend_sun](outputs/screenshots/api_recommend_sun.png)

#### api swagger docs

![api_swagger_docs](outputs/screenshots/api_swagger_docs.png)

#### streamlit bandits

![streamlit_bandits](outputs/screenshots/streamlit_bandits.png)

#### streamlit bayesian

![streamlit_bayesian](outputs/screenshots/streamlit_bayesian.png)

#### streamlit causal

![streamlit_causal](outputs/screenshots/streamlit_causal.png)

#### streamlit frequentist

![streamlit_frequentist](outputs/screenshots/streamlit_frequentist.png)

#### streamlit live

![streamlit_live](outputs/screenshots/streamlit_live.png)

#### streamlit live sunny

![streamlit_live_sunny](outputs/screenshots/streamlit_live_sunny.png)

#### streamlit overview

![streamlit_overview](outputs/screenshots/streamlit_overview.png)

#### streamlit sequential

![streamlit_sequential](outputs/screenshots/streamlit_sequential.png)

<!-- SCREENSHOTS_END -->

## Presentation

`presentation/Weather_Triggered_Checkout_AddOns_End_to_End.pptx` (and a PDF copy) is a 76-slide deck: high-level documentation and end-to-end flow, overall / flow-level / stage-level metrics, every model compared across the flow, the Streamlit scenarios told as a story, an appendix, a glossary of domain / statistical / ML terms and an abbreviations table. Rebuild it after a benchmark run:

```bash
python presentation/make_crops.py          # crop dashboard screenshots into story panels
python presentation/build_presentation.py  # writes the .pptx from results_summary.json + sessions.parquet
```

## Notes and limits

- Per-arm intercepts calibrate refund rates (4.8% -> 1.9%) and the slate-quality slope calibrates attach (18.5% -> 27.8%); spend and cart scalars make AOV exact.
- The bandit and ranker are evaluated in the generator's own response surface, so their lift over the static menu measures how well they recover that surface, not real-world performance.
- Refund rate is defined over attached, completed orders; AOV is defined over completed checkouts.
