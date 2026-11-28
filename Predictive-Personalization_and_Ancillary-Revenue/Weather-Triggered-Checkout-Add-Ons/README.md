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

#### streamlit flow

![streamlit_flow](outputs/screenshots/streamlit_flow.png)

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

## Notes and limits

- Per-arm intercepts calibrate refund rates (4.8% -> 1.9%) and the slate-quality slope calibrates attach (18.5% -> 27.8%); spend and cart scalars make AOV exact.
- The bandit and ranker are evaluated in the generator's own response surface, so their lift over the static menu measures how well they recover that surface, not real-world performance.
- Refund rate is defined over attached, completed orders; AOV is defined over completed checkouts.
