# Visual Subject Framing & Descriptive Copy Experiment - The Papandayan and Hotel Woodstock

> **All data is SIMULATED**, generated on GPU and calibrated to the quoted benchmark figures. Nothing here is real guest or campaign data. Cells 0 and 1
> are the quoted figures; **Cells 2 and 3 are derived assumptions** (the brief was cut off after Cell 1). Results that came out weaker than the headline are
> reported as shortfalls below.

A 2x2 factorial - **hero imagery** (Lifestyle people-shots vs Room-Hero architectural photography) x **subject-line specificity** (vague curiosity vs
specific descriptive) - across 100,000 pre-arrival upgrade and promotional emails: 55,000 for The Papandayan (5-star urban luxury, Bandung) and 45,000 for
Hotel Woodstock (boutique design and nature retreat). Balanced 25% allocation (25,000 per cell), calibrated to the integer count.

```mermaid
flowchart LR
  G[GPU generator<br/>100k sends, 4 cells] --> S1[1 Multimodal creative encoder]
  S1 --> S2[2 Factorial ANOVA / CUPED / mSPRT / FDR]
  S2 --> S3[3 Bayesian + hierarchical hotels]
  S3 --> S4[4 Bandits: TS / LinUCB / neural]
  S4 --> S5[5 Click-velocity hazard]
  S5 --> S6[6 Causal ML: S/T/X/R, DML, TARNet, DragonNet]
  S6 --> API[FastAPI] --> UI[Streamlit + Playwright screenshots]
```

## 1. Results: the four creative cells

<!-- CELLS_START -->
| Cell | Sends | Open | CTR | CTOR | Booking CVR | RPE | Unsub |
|---|---|---|---|---|---|---|---|
| Lifestyle + Vague (Control) | 25,000 | 18.40% | 1.62% | 8.80% | 0.52% | $3.40 | 0.30% |
| Lifestyle + Descriptive | 25,000 | 25.90% | 2.48% | 9.58% | 0.84% | $5.50 | 0.26% |
| Room Hero + Vague * | 25,000 | 18.40% | 2.30% | 12.50% | 0.75% | $5.00 | 0.27% |
| Room Hero + Descriptive * | 25,000 | 25.90% | 4.40% | 16.99% | 1.50% | $10.00 | 0.24% |

\* Derived assumption - the brief quoted only Cells 0 and 1 (and the 18.4% / 25.9% open rates). Cells 2 and 3 were set by a logit-additive model with a positive interaction (see `config/experiment_config.yaml`).

- Descriptive vs vague: **+40.8% open rate** (target +40.8%).
- Room Hero vs Lifestyle: **+63.4% CTR**, **+63.4% CTOR** (open rate unchanged +0.0%).
- CTR additive interaction: **+1.24 pp**; 4-cell SRM p = 1.00.

![cell funnel](outputs/plots/01_cell_funnel.png)

![interaction](outputs/plots/02_interaction.png)

![property split](outputs/plots/03_property_ctr.png)
<!-- CELLS_END -->

## 2. By property

<!-- PROPERTY_START -->
| Property | Cell | Open | CTR | CTOR | CVR | RPE |
|---|---|---|---|---|---|---|
| The Papandayan | C0 Lifestyle+Vague | 18.35% | 1.63% | 8.88% | 0.52% | $3.81 |
| The Papandayan | C1 Lifestyle+Descr | 26.39% | 2.56% | 9.70% | 0.85% | $6.13 |
| The Papandayan | C2 Room+Vague | 18.39% | 2.24% | 12.18% | 0.68% | $5.12 |
| The Papandayan | C3 Room+Descr | 26.31% | 4.23% | 16.06% | 1.38% | $10.17 |
| Hotel Woodstock | C0 Lifestyle+Vague | 18.46% | 1.61% | 8.71% | 0.52% | $2.89 |
| Hotel Woodstock | C1 Lifestyle+Descr | 25.31% | 2.38% | 9.41% | 0.83% | $4.73 |
| Hotel Woodstock | C2 Room+Vague | 18.41% | 2.37% | 12.89% | 0.84% | $4.86 |
| Hotel Woodstock | C3 Room+Descr | 25.40% | 4.61% | 18.17% | 1.64% | $9.80 |
<!-- PROPERTY_END -->

## 3. Stage 2 - frequentist factorial, variance reduction, sequential, multiple testing

<!-- STATS_START -->
- Hypotheses tested: 60; rejected raw / BH-FDR / Holm = **40 / 39 / 29**.
- mSPRT A/A false-positive rate vs naive peeking: `{"reps": 400, "n_per_rep": 20000, "looks": 40, "alpha": 0.05, "msprt_false_positive_rate": 0.02499999850988388, "naive_peeking_false_positive_rate": 0.2874999940395355, "single_look_false_positive_rate": 0.057499997317790985}`
- Variance reduction (Cell 3 vs control): `{"ctr": {"cuped": {"variance_reduction_pct": 3.4317308862682916, "ci_width_ratio": 0.9826915544245391}, "cupac": {"variance_reduction_pct": 4.231007327821379, "ci_width_ratio": 0.978616332748328}, "cupac_cuped": {"variance_reduction_pct": 4.241088812422566, "ci_width_ratio": 0.9785648225211114}, "best_method": "cupac_cuped"}, "cvr": {"cuped": {"variance_reduction_pct": 1.8235586439754203, "ci_width_ratio": 0.9908402563280551}, "cupac": {"variance_reduction_pct": 2.5394266046037117, "ci_width_ratio": 0.9872212183467102}, "cupac_cuped": {"variance_reduction_pct": 2.346078070537272, "ci_width_ratio": 0.9881999895236931}, "best_method": "cupac"}, "rpe": {"cuped": {"variance_reduction_pct": 1.36873692071946, "ci_width_ratio": 0.9931327357371751}, "cupac": {"variance_reduction_pct": 3.2849095709674425, "ci_width_ratio": 0.9834383073128308}, "cupac_cuped": {"variance_reduction_pct": 2.566261476480114, "ci_width_ratio": 0.9870852978518112}, "best_method": "cupac"}}`
- Variance reduction is small (out-of-fold R-squared 0.02-0.03): the pre-campaign covariates are only weakly predictive in this simulation.

- SIMULATED data; cells 2 and 3 are derived assumptions, not user data.
- Per-property/campaign tests are exploratory and not multiplicity-adjusted here (see multiple_testing).
- Revenue is a heavy-tailed hurdle variable; Welch/HC1 z-tests rely on the large sample.
- CTOR conditions on opening, a post-treatment variable that copy changes.
<!-- STATS_END -->

## 4. Stage 3 - Bayesian and hierarchical hotel pooling

<!-- BAYES_START -->
| Cell | RPE posterior mean | 95% CrI | P(best) |
|---|---|---|---|
| Lifestyle + Vague (Control) | $3.47 | $2.75 - $4.32 | 0.000 |
| Lifestyle + Descriptive | $5.64 | $4.69 - $6.73 | 0.000 |
| Room Hero + Vague | $5.09 | $4.18 - $6.14 | 0.000 |
| Room Hero + Descriptive | $9.97 | $8.66 - $11.42 | 1.000 |

![posteriors](outputs/plots/04_bayes_posteriors.png)

**Hierarchical pooling across the two hotels beats raw per-property estimates: NO - shortfall.** RMSE vs ground truth `{"hierarchical": 0.03557934740283628, "no_pooling": 0.014654479385704734, "complete_pooling": 0.07778266199511977}`.

- SIMULATED data; two properties only, so the between-property variance tau is weakly identified and prior-driven.
- At full data (25k+ sends per cell) raw per-property estimates are already precise; pooling is expected to be neutral there.
- Pooling can pull the true Woodstock > Papandayan room-effect gap toward zero (see woodstock_minus_papandayan_room_effect).
- Model aggregates over campaign and ignores segment/device heterogeneity; truth comparisons use population potential outcomes.
- SVI is run for a short budget (400 steps main, 150 in CV) with a mean-field guide, so pooled estimates carry extra optimisation/variational noise that no-pooling does not.
- Held-out log-likelihood uses posterior-mean parameters and only a handful of random splits.
<!-- BAYES_END -->

## 5. Stages 4 and 5 - bandits and click velocity

<!-- BANDIT_START -->
**Bandits vs always sending Cell 3: NO bandit beats the best fixed cell - shortfall.** Benchmarks (clicks in 60,000 rounds): `{"random_clicks": 1614.4375, "best_fixed_cell": 3, "best_fixed_cell_name": "Room Hero + Descriptive", "best_fixed_clicks": 2575.0, "group_oracle_clicks": 2575.0, "oracle_per_guest_clicks": 2580.5, "best_fixed_ctr": 0.042916666666666665, "random_ctr": 0.026907291666666666, "fixed_clicks_by_cell": {"0": 1018.0, "1": 1386.5, "2": 1478.25, "3": 2575.0}, "note": "oracle_per_guest is clairvoyant on realised single draws (unreachable); group_oracle = best cell per segment x device x property by population mean."}`. Cell 3 wins in every segment, so contextual routing has no headroom here.

![bandit regret](outputs/plots/06_bandit_regret.png)

| Cell | Clicks within 2 h | Median hours to click | Cox HR vs control |
|---|---|---|---|
| Lifestyle + Vague (Control) | 34.1% | 3.20 h | 1.00 |
| Lifestyle + Descriptive | 41.0% | 2.52 h | 1.52 |
| Room Hero + Vague | 45.9% | 2.27 h | 1.44 |
| Room Hero + Descriptive | 58.0% | 1.59 h | 2.82 |

![click velocity](outputs/plots/05_click_velocity.png)

- Offline replay on simulated data; rewards are single realised Bernoulli draws from the generator's potential outcomes (not probabilities).
- Cells 2 and 3 are derived assumptions; the contextual signal comes only from the simulated heterogeneity.
- Best fixed cell is chosen in hindsight on the same guests (an optimistic baseline); beats_baseline needs the whole seed-replicate interval above 0.
- oracle_per_guest exploits realised noise and is unreachable; group_oracle is the realistic ceiling.
- Bandits optimise clicks; booking and revenue are reported for the same pulls but are very sparse (<1.5% of sends).
- select_creative routes with a ridge fitted on the randomised logged data, not the replay-trained neural model.
- Click times are simulated and exist only for clickers; non-clickers are censored at 72 h with no timing information.
- All-sends hazard ratios mostly reflect click propensity (CTR), not speed; the clickers-only Cox is the speed effect.
- No booking timestamps: time-to-booking is not estimable (proxy = click time of bookers).
- Cells 2 and 3 timing and rates are derived assumptions (only cells 0 and 1 were user-quoted).
<!-- BANDIT_END -->

## 6. Stage 6 - causal ML and the creative policy

<!-- CAUSAL_START -->
| Segment | n | True effect (pp) | LinearDML (pp) | CausalForestDML (pp) |
|---|---|---|---|---|
| Business_Executive | 20,111 | +1.57 | +1.33 | +1.40 |
| Couple_Weekend_Getaway | 25,552 | +1.36 | +1.40 | +1.28 |
| Family_Vacationer | 16,575 | +0.30 | +0.26 | +1.13 |
| Solo_Design_Traveler | 19,067 | +2.31 | +2.28 | +1.47 |
| Repeat_Loyalty_Guest | 18,695 | +1.13 | +1.29 | +1.68 |

![CATE by segment](outputs/plots/07_cate_segment.png)

![learner recovery](outputs/plots/08_learner_recovery.png)

**Personalised creative policy beats Room-Hero-to-everyone: NO - shortfall** (sends Room Hero to 79.8%; fatigue guardrail suppresses 4.7%).

- SIMULATED data; truth available only because potential outcomes were generated.
- Click is ~3% rare so per-guest CATE is mostly noise; revenue is a heavy-tailed hurdle outcome and is far harder.
- Creative-encoder scores not used as features (they are functions of the assigned cell).
- Observed Qini/top-decile uplifts carry sampling error (see *_se).
- SIMULATED data; click ~3% and revenue heavy-tailed -> wide CIs, modest CATE recovery.
- Forest fits use a subsample (<= max_n rows) for runtime.
- EconML CIs treat nuisance estimates as fixed (no cross-fitting variance).
- Cells 2 and 3 of the generator are derived assumptions, so the true room effect is itself an assumption.
- SIMULATED; ground-truth value uses generated potential outcomes, IPW value is the realistic off-policy estimate.
- The average room effect is positive, so withholding Room Hero from weak-effect guests gains little; read the interval, and `beats_baseline` is False when the lower bound is <= 0.
- Suppression is assumed to forgo that email's click/revenue; its benefit (less unsubscribing) is not identified here.
- Cells 2 and 3 are derived assumptions, so the Room Hero effect itself is an assumption.
<!-- CAUSAL_END -->

## 7. Live API and dashboard screenshots

<!-- SHOTS_START -->
### 01_swagger_overview

![01_swagger_overview](outputs/screenshots/01_swagger_overview.png)

### 02_swagger_analyze_factorial

![02_swagger_analyze_factorial](outputs/screenshots/02_swagger_analyze_factorial.png)

### 03_swagger_select_creative

![03_swagger_select_creative](outputs/screenshots/03_swagger_select_creative.png)

### 03a_papandayan_executive

![03a_papandayan_executive](outputs/screenshots/03a_papandayan_executive.png)

### 03b_woodstock_solo_design

![03b_woodstock_solo_design](outputs/screenshots/03b_woodstock_solo_design.png)

### 03c_woodstock_couple

![03c_woodstock_couple](outputs/screenshots/03c_woodstock_couple.png)

### 03d_papandayan_family

![03d_papandayan_family](outputs/screenshots/03d_papandayan_family.png)

### 03e_papandayan_fatigued

![03e_papandayan_fatigued](outputs/screenshots/03e_papandayan_fatigued.png)

### 04_swagger_predict_uplift

![04_swagger_predict_uplift](outputs/screenshots/04_swagger_predict_uplift.png)

### 11_tab1

![11_tab1](outputs/screenshots/11_tab1.png)

### 13_tab3

![13_tab3](outputs/screenshots/13_tab3.png)

### 14_tab4

![14_tab4](outputs/screenshots/14_tab4.png)

### 15_tab5

![15_tab5](outputs/screenshots/15_tab5.png)

### 16_tab6

![16_tab6](outputs/screenshots/16_tab6.png)
<!-- SHOTS_END -->

## 8. Run time

<!-- TIMING_START -->
| Stage | Seconds |
|---|---|
| stage1_multimodal | 0.42 |
| stage2_factorial | 1.35 |
| stage2_variance_reduction | 4.36 |
| stage2_sequential | 2.21 |
| stage2_multiple_testing | 0.79 |
| stage3_bayesian | 0.23 |
| stage3_hierarchical | 50.94 |
| stage4_bandits | 56.69 |
| stage5_survival | 29.8 |
| stage6_meta_learners | 37.37 |
| stage6_dml | 21.35 |
| stage6_deep_uplift | 18.07 |
| stage6_policy | 8.23 |
| total | 233.61 |
<!-- TIMING_END -->

## Quick start

```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                       # generate -> 6 stages -> tests -> screenshots -> README
uvicorn api.main:app --port 8000        # Swagger UI at /docs
streamlit run app/streamlit_app.py
```

Layout: `config/` (calibration targets), `data/synthetic_generator.py`, `src/` (stages 1-6, `evaluation/`), `api/`, `app/`, `scripts/`, `tests/`, `outputs/`.
On Windows cuML and CuPy are not installable, so PyTorch is the GPU backend; the API process never initialises CUDA.
