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

## 7. End-to-end flow (two examples per property x campaign)

<!-- FLOW_START -->
Two flows, **two examples for each of the four property x campaign combinations** (8 per flow), all on SIMULATED data. In the chains green = the step succeeded / passed its gate, orange = drop-off or failed gate, grey = informational. Built from `src/flow.py`, the same module the dashboard tab *7 End-to-End Flow* uses.

### Overall experiment metrics

| Area | Metric | Value | Note |
|---|---|---|---|
| Volume | Sends | 100,000 | 55,000 Papandayan + 45,000 Woodstock, 25,000 per cell |
| Volume | 4-cell SRM | p = 1.00 | balanced |
| Open | Descriptive vs vague open lift | +40.8% | target +40.8% (18.4% -> 25.9%) |
| Click | Room vs lifestyle CTR lift | +63.4% | CTOR +63.4% |
| Click | Cell 3 vs control CTR | 1.62% -> 4.40% | 2.72x; additive interaction +1.24 pp |
| Click | Cell 3 vs control CTOR | 8.80% -> 16.99% | Cell 3 is a derived assumption |
| Booking | Cell 3 vs control booking CVR | 0.52% -> 1.50% | 2.88x |
| Revenue | Cell 3 vs control RPE | $3.40 -> $10.00 | 2.94x |
| Guardrail | Unsubscribe rate, control -> Cell 3 | 0.300% -> 0.240% | assumed, not increased |
| Inference | Hypotheses rejected raw / BH / Holm | 40 / 39 / 29 of 60 | property x campaign x cell x metric |
| Speed | Cell 3 clicks within 2 h | 58.0% | control 34.1% |
| Honesty | Hierarchical pooling beats raw | no | shortfall |
| Honesty | A bandit beats always-Cell-3 | no | shortfall: no contextual headroom |
| Honesty | Creative policy beats Room-Hero-to-all | no | shortfall |

### Metrics at each pipeline stage

| Stage | Metric | Value |
|---|---|---|
| 1 Multimodal encoder | Architectural clarity Room Hero / Lifestyle | 0.79 / 0.06 |
| 1 Multimodal encoder | Probe AUC click / open | 0.590 / 0.550 |
| 2 Factorial tests | CTR interaction (additive) p | 1.4e-09 |
| 2 Variance reduction | Best-method variance cut: CTR / CVR / RPE | 4.2% / 2.5% / 3.3% |
| 2 Sequential | A/A false positive: mSPRT / naive peeking | 2.5% / 28.7% |
| 2 Multiple testing | Rejections raw / BH / Holm | 40 / 39 / 29 |
| 3 Bayesian | P(best) Cell 3 on CTR / RPE | 1.000 / 1.000 |
| 3 Hierarchical | RMSE vs truth: hierarchical / no pooling | 0.036 / 0.015 |
| 4 Bandits | Clicks per 60k: random / best fixed (Cell 3) / oracle | 1,614 / 2,575 / 2,580 |
| 4 Bandits | Thompson / LinUCB / neural clicks | 2,536 / 2,374 / 2,308 |
| 5 Survival | Cox HR Cell 1 / 2 / 3 vs control | 1.52 / 1.44 / 2.82 |
| 5 Survival | Median hours to click, cells 0-3 | 3.20 / 2.52 / 2.27 / 1.59 |
| 6 Causal ML | Best learner, click: group Spearman / row Spearman | xgb_T: 0.89 / 0.11 |
| 6 Causal ML | True vs best-estimated click ATE | +1.37 pp vs +1.29 pp |
| 6 Policy | Room Hero share / fatigue suppressed | 79.8% / 4.7% |

### Flow A - email journeys (one real send each)

Each journey traces one send: profile, randomised cell, creative encoder, router, open, click and click speed, booking, revenue, unsubscribe guardrail, causal uplift, the ground-truth counterfactual of all four cells, and the outcome - each next to the population rate of its cell. Caveat: the booking value is scaled per cell so each cell hits its RPE target to the cent, so the same booking is worth a different amount under different cells in the counterfactual table (the 'revenue left on the table' figure partly reflects that calibration, not just the creative).

#### A1. The Papandayan - Pre-arrival upgrade: full treatment books

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#1b9e77,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#1b9e77,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Couple Weekend Getaway on Mobile Mail App | **Property / campaign**: The Papandayan / Pre-arrival upgrade<br>**Segment / device / room tier**: Couple_Weekend_Getaway / Mobile_Mail_App / Deluxe<br>**Days to check-in**: 5<br>**Historical open / CTR**: 37.75% / 7.00%<br>**Pre-campaign RPE**: $4.07<br>**Past stays / contacts in 30 days**: 1 / 3 |
| 2 Experiment assignment | [info] randomised to Room Hero + Descriptive | **Cell**: 3 - Room Hero + Descriptive (25% allocation)<br>**Hero**: Room-focused architectural hero<br>**Subject line**: Upgrade to an Ambassador Suite with Private Balcony & Breakfast — 20% Off<br>**Room-area ratio / faces**: 0.81 / 0<br>**Specificity / value clarity**: 0.93 / 0.86 |
| 3 Creative encoder | [info] architectural clarity 0.73, alignment 0.84 | **Architectural clarity**: 0.73<br>**Clutter**: 0.10<br>**Visual-copy alignment**: 0.84 |
| 4 Creative router | [OK] router recommends Room Hero + Descriptive (matches the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 2.28%<br>**Predicted CTR, C1 Lifestyle+Descr**: 3.67%<br>**Predicted CTR, C2 Room+Vague**: 4.08%<br>**Predicted CTR, C3 Room+Descr**: 7.85%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 25.90%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [OK] clicked after 0.30 h | **This email**: clicked<br>**Cell CTR / CTOR**: 4.40% / 16.99%<br>**Hours to click**: 0.30 h (cell median 1.59 h; within 2 h: yes) |
| 7 Booking | [OK] booked | **This email**: booked<br>**Cell booking CVR (per send)**: 1.50%<br>**Cell click-to-book**: 34.09% |
| 8 Revenue | [OK] $841.28 | **Revenue from this email**: $841.28<br>**Cell RPE**: $10.00<br>**Cell booking value**: $666.67 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.240% |
| 10 Causal uplift | [info] serving CATE +3.82 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +3.82 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +1.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Couple_Weekend_Getaway: average estimated room-framing CTR effect +1.44 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague**: open 1 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 0 · book 0 · $0.00<br>**C2 Room+Vague**: open 1 · click 1 · book 1 · $791.73<br>**C3 Room+Descr (sent)**: open 1 · click 1 · book 1 · $841.28 |
| 12 Outcome | [OK] revenue $841.28; no better cell existed | **Revenue**: $841.28<br>**Best cell for this guest**: Room Hero + Descriptive<br>**Revenue left on the table**: $0.00<br>**Click missed that another cell would have won**: no |

#### A2. The Papandayan - Pre-arrival upgrade: control email misses

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#d95f02,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#d95f02,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Business Executive on Tablet | **Property / campaign**: The Papandayan / Pre-arrival upgrade<br>**Segment / device / room tier**: Business_Executive / Tablet / Executive<br>**Days to check-in**: 6<br>**Historical open / CTR**: 62.03% / 18.03%<br>**Pre-campaign RPE**: $6.13<br>**Past stays / contacts in 30 days**: 4 / 4 |
| 2 Experiment assignment | [info] randomised to Lifestyle + Vague (Control) | **Cell**: 0 - Lifestyle + Vague (Control) (25% allocation)<br>**Hero**: Lifestyle photography (people)<br>**Subject line**: Something Special Awaits Your Upcoming Trip...<br>**Room-area ratio / faces**: 0.33 / 3<br>**Specificity / value clarity**: 0.14 / 0.12 |
| 3 Creative encoder | [info] architectural clarity 0.10, alignment 0.40 | **Architectural clarity**: 0.10<br>**Clutter**: 0.71<br>**Visual-copy alignment**: 0.40 |
| 4 Creative router | [STOP] router recommends Room Hero + Descriptive (differs from the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 8.62%<br>**Predicted CTR, C1 Lifestyle+Descr**: 11.08%<br>**Predicted CTR, C2 Room+Vague**: 9.23%<br>**Predicted CTR, C3 Room+Descr**: 20.64%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 18.40%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [STOP] opened, did not click | **This email**: opened, did not click<br>**Cell CTR / CTOR**: 1.62% / 8.80%<br>**Hours to click**: n/a (cell median 3.20 h) |
| 7 Booking | [STOP] no click, so no booking | **This email**: no booking<br>**Cell booking CVR (per send)**: 0.52%<br>**Cell click-to-book**: 32.10% |
| 8 Revenue | [STOP] $0.00 | **Revenue from this email**: $0.00<br>**Cell RPE**: $3.40<br>**Cell booking value**: $653.85 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.300% |
| 10 Causal uplift | [info] serving CATE +7.14 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +7.14 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +1.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Business_Executive: average estimated room-framing CTR effect +1.24 pp (overall +1.30 pp); device_type=Tablet: average estimated room-framing CTR effect +0.84 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague (sent)**: open 1 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 0 · book 0 · $0.00<br>**C2 Room+Vague**: open 1 · click 1 · book 0 · $0.00<br>**C3 Room+Descr**: open 1 · click 1 · book 0 · $0.00 |
| 12 Outcome | [STOP] revenue $0.00; Room Hero + Vague would have clicked | **Revenue**: $0.00<br>**Best cell for this guest**: Room Hero + Vague<br>**Revenue left on the table**: $0.00<br>**Click missed that another cell would have won**: yes |

#### A3. The Papandayan - Promotional offer: full treatment books

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#1b9e77,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#1b9e77,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Solo Design Traveler on Mobile Mail App | **Property / campaign**: The Papandayan / Promotional offer<br>**Segment / device / room tier**: Solo_Design_Traveler / Mobile_Mail_App / Deluxe<br>**Days to check-in**: 19<br>**Historical open / CTR**: 38.95% / 5.66%<br>**Pre-campaign RPE**: $4.80<br>**Past stays / contacts in 30 days**: 2 / 4 |
| 2 Experiment assignment | [info] randomised to Room Hero + Descriptive | **Cell**: 3 - Room Hero + Descriptive (25% allocation)<br>**Hero**: Room-focused architectural hero<br>**Subject line**: Upgrade to an Ambassador Suite with Private Balcony & Breakfast — 20% Off<br>**Room-area ratio / faces**: 0.93 / 0<br>**Specificity / value clarity**: 0.89 / 0.91 |
| 3 Creative encoder | [info] architectural clarity 0.90, alignment 0.83 | **Architectural clarity**: 0.90<br>**Clutter**: 0.04<br>**Visual-copy alignment**: 0.83 |
| 4 Creative router | [OK] router recommends Room Hero + Descriptive (matches the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 1.99%<br>**Predicted CTR, C1 Lifestyle+Descr**: 3.01%<br>**Predicted CTR, C2 Room+Vague**: 3.69%<br>**Predicted CTR, C3 Room+Descr**: 7.43%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 25.90%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [OK] clicked after 1.00 h | **This email**: clicked<br>**Cell CTR / CTOR**: 4.40% / 16.99%<br>**Hours to click**: 1.00 h (cell median 1.59 h; within 2 h: yes) |
| 7 Booking | [OK] booked | **This email**: booked<br>**Cell booking CVR (per send)**: 1.50%<br>**Cell click-to-book**: 34.09% |
| 8 Revenue | [OK] $461.16 | **Revenue from this email**: $461.16<br>**Cell RPE**: $10.00<br>**Cell booking value**: $666.67 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.240% |
| 10 Causal uplift | [info] serving CATE +5.39 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +5.39 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +0.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Solo_Design_Traveler: average estimated room-framing CTR effect +2.30 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague**: open 1 · click 1 · book 1 · $483.30<br>**C1 Lifestyle+Descr**: open 1 · click 1 · book 1 · $514.88<br>**C2 Room+Vague**: open 1 · click 1 · book 1 · $434.00<br>**C3 Room+Descr (sent)**: open 1 · click 1 · book 1 · $461.16 |
| 12 Outcome | [STOP] revenue $461.16; Lifestyle + Descriptive would have booked ($53.72 more) | **Revenue**: $461.16<br>**Best cell for this guest**: Lifestyle + Descriptive<br>**Revenue left on the table**: $53.72<br>**Click missed that another cell would have won**: no |

#### A4. The Papandayan - Promotional offer: control email misses

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#d95f02,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#d95f02,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Repeat Loyalty Guest on Mobile Mail App | **Property / campaign**: The Papandayan / Promotional offer<br>**Segment / device / room tier**: Repeat_Loyalty_Guest / Mobile_Mail_App / Classic<br>**Days to check-in**: 10<br>**Historical open / CTR**: 31.39% / 5.21%<br>**Pre-campaign RPE**: $3.69<br>**Past stays / contacts in 30 days**: 2 / 5 |
| 2 Experiment assignment | [info] randomised to Lifestyle + Vague (Control) | **Cell**: 0 - Lifestyle + Vague (Control) (25% allocation)<br>**Hero**: Lifestyle photography (people)<br>**Subject line**: Something Special Awaits Your Upcoming Trip...<br>**Room-area ratio / faces**: 0.21 / 2<br>**Specificity / value clarity**: 0.18 / 0.13 |
| 3 Creative encoder | [info] architectural clarity 0.07, alignment 0.39 | **Architectural clarity**: 0.07<br>**Clutter**: 0.65<br>**Visual-copy alignment**: 0.39 |
| 4 Creative router | [STOP] router recommends Room Hero + Descriptive (differs from the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 1.73%<br>**Predicted CTR, C1 Lifestyle+Descr**: 2.54%<br>**Predicted CTR, C2 Room+Vague**: 2.59%<br>**Predicted CTR, C3 Room+Descr**: 4.63%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 18.40%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [STOP] opened, did not click | **This email**: opened, did not click<br>**Cell CTR / CTOR**: 1.62% / 8.80%<br>**Hours to click**: n/a (cell median 3.20 h) |
| 7 Booking | [STOP] no click, so no booking | **This email**: no booking<br>**Cell booking CVR (per send)**: 0.52%<br>**Cell click-to-book**: 32.10% |
| 8 Revenue | [STOP] $0.00 | **Revenue from this email**: $0.00<br>**Cell RPE**: $3.40<br>**Cell booking value**: $653.85 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.300% |
| 10 Causal uplift | [info] serving CATE +1.90 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +1.90 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +1.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Repeat_Loyalty_Guest: average estimated room-framing CTR effect +1.12 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague (sent)**: open 1 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 0 · book 0 · $0.00<br>**C2 Room+Vague**: open 1 · click 1 · book 0 · $0.00<br>**C3 Room+Descr**: open 1 · click 1 · book 0 · $0.00 |
| 12 Outcome | [STOP] revenue $0.00; Room Hero + Vague would have clicked | **Revenue**: $0.00<br>**Best cell for this guest**: Room Hero + Vague<br>**Revenue left on the table**: $0.00<br>**Click missed that another cell would have won**: yes |

#### A5. Hotel Woodstock - Pre-arrival upgrade: full treatment books

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#1b9e77,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#1b9e77,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Couple Weekend Getaway on Desktop Webmail | **Property / campaign**: Hotel Woodstock / Pre-arrival upgrade<br>**Segment / device / room tier**: Couple_Weekend_Getaway / Desktop_Webmail / Executive<br>**Days to check-in**: 3<br>**Historical open / CTR**: 26.47% / 3.39%<br>**Pre-campaign RPE**: $5.43<br>**Past stays / contacts in 30 days**: 2 / 1 |
| 2 Experiment assignment | [info] randomised to Room Hero + Descriptive | **Cell**: 3 - Room Hero + Descriptive (25% allocation)<br>**Hero**: Room-focused architectural hero<br>**Subject line**: Upgrade to an Ambassador Suite with Private Balcony & Breakfast — 20% Off<br>**Room-area ratio / faces**: 0.79 / 0<br>**Specificity / value clarity**: 0.94 / 0.89 |
| 3 Creative encoder | [info] architectural clarity 0.70, alignment 0.84 | **Architectural clarity**: 0.70<br>**Clutter**: 0.11<br>**Visual-copy alignment**: 0.84 |
| 4 Creative router | [OK] router recommends Room Hero + Descriptive (matches the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 1.70%<br>**Predicted CTR, C1 Lifestyle+Descr**: 2.38%<br>**Predicted CTR, C2 Room+Vague**: 2.14%<br>**Predicted CTR, C3 Room+Descr**: 4.10%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 25.90%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [OK] clicked after 3.94 h | **This email**: clicked<br>**Cell CTR / CTOR**: 4.40% / 16.99%<br>**Hours to click**: 3.94 h (cell median 1.59 h; within 2 h: no) |
| 7 Booking | [OK] booked | **This email**: booked<br>**Cell booking CVR (per send)**: 1.50%<br>**Cell click-to-book**: 34.09% |
| 8 Revenue | [OK] $437.83 | **Revenue from this email**: $437.83<br>**Cell RPE**: $10.00<br>**Cell booking value**: $666.67 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.240% |
| 10 Causal uplift | [info] serving CATE +1.11 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +1.11 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +0.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Couple_Weekend_Getaway: average estimated room-framing CTR effect +1.44 pp (overall +1.30 pp); device_type=Desktop_Webmail: average estimated room-framing CTR effect +0.43 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague**: open 0 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 1 · book 1 · $488.83<br>**C2 Room+Vague**: open 0 · click 0 · book 0 · $0.00<br>**C3 Room+Descr (sent)**: open 1 · click 1 · book 1 · $437.83 |
| 12 Outcome | [STOP] revenue $437.83; Lifestyle + Descriptive would have booked ($51.00 more) | **Revenue**: $437.83<br>**Best cell for this guest**: Lifestyle + Descriptive<br>**Revenue left on the table**: $51.00<br>**Click missed that another cell would have won**: no |

#### A6. Hotel Woodstock - Pre-arrival upgrade: control email misses

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#d95f02,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#d95f02,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Family Vacationer on Mobile Mail App | **Property / campaign**: Hotel Woodstock / Pre-arrival upgrade<br>**Segment / device / room tier**: Family_Vacationer / Mobile_Mail_App / Deluxe<br>**Days to check-in**: 5<br>**Historical open / CTR**: 6.75% / 0.22%<br>**Pre-campaign RPE**: $0.20<br>**Past stays / contacts in 30 days**: 1 / 3 |
| 2 Experiment assignment | [info] randomised to Lifestyle + Vague (Control) | **Cell**: 0 - Lifestyle + Vague (Control) (25% allocation)<br>**Hero**: Lifestyle photography (people)<br>**Subject line**: Something Special Awaits Your Upcoming Trip...<br>**Room-area ratio / faces**: 0.26 / 3<br>**Specificity / value clarity**: 0.16 / 0.17 |
| 3 Creative encoder | [info] architectural clarity 0.07, alignment 0.39 | **Architectural clarity**: 0.07<br>**Clutter**: 0.74<br>**Visual-copy alignment**: 0.39 |
| 4 Creative router | [STOP] router recommends Room Hero + Descriptive (differs from the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 0.76%<br>**Predicted CTR, C1 Lifestyle+Descr**: 1.42%<br>**Predicted CTR, C2 Room+Vague**: 1.15%<br>**Predicted CTR, C3 Room+Descr**: 1.75%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 18.40%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [STOP] opened, did not click | **This email**: opened, did not click<br>**Cell CTR / CTOR**: 1.62% / 8.80%<br>**Hours to click**: n/a (cell median 3.20 h) |
| 7 Booking | [STOP] no click, so no booking | **This email**: no booking<br>**Cell booking CVR (per send)**: 0.52%<br>**Cell click-to-book**: 32.10% |
| 8 Revenue | [STOP] $0.00 | **Revenue from this email**: $0.00<br>**Cell RPE**: $3.40<br>**Cell booking value**: $653.85 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.300% |
| 10 Causal uplift | [info] serving CATE +0.06 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +0.06 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +1.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Family_Vacationer: average estimated room-framing CTR effect +0.25 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague (sent)**: open 1 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 0 · book 0 · $0.00<br>**C2 Room+Vague**: open 1 · click 1 · book 0 · $0.00<br>**C3 Room+Descr**: open 1 · click 1 · book 0 · $0.00 |
| 12 Outcome | [STOP] revenue $0.00; Room Hero + Vague would have clicked | **Revenue**: $0.00<br>**Best cell for this guest**: Room Hero + Vague<br>**Revenue left on the table**: $0.00<br>**Click missed that another cell would have won**: yes |

#### A7. Hotel Woodstock - Promotional offer: full treatment books

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#1b9e77,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#1b9e77,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Repeat Loyalty Guest on Mobile Mail App | **Property / campaign**: Hotel Woodstock / Promotional offer<br>**Segment / device / room tier**: Repeat_Loyalty_Guest / Mobile_Mail_App / Deluxe<br>**Days to check-in**: 4<br>**Historical open / CTR**: 12.10% / 0.95%<br>**Pre-campaign RPE**: $3.29<br>**Past stays / contacts in 30 days**: 2 / 2 |
| 2 Experiment assignment | [info] randomised to Room Hero + Descriptive | **Cell**: 3 - Room Hero + Descriptive (25% allocation)<br>**Hero**: Room-focused architectural hero<br>**Subject line**: Upgrade to an Ambassador Suite with Private Balcony & Breakfast — 20% Off<br>**Room-area ratio / faces**: 0.85 / 0<br>**Specificity / value clarity**: 0.95 / 0.86 |
| 3 Creative encoder | [info] architectural clarity 0.78, alignment 0.84 | **Architectural clarity**: 0.78<br>**Clutter**: 0.08<br>**Visual-copy alignment**: 0.84 |
| 4 Creative router | [OK] router recommends Room Hero + Descriptive (matches the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 0.95%<br>**Predicted CTR, C1 Lifestyle+Descr**: 1.50%<br>**Predicted CTR, C2 Room+Vague**: 1.50%<br>**Predicted CTR, C3 Room+Descr**: 2.55%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 25.90%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [OK] clicked after 1.93 h | **This email**: clicked<br>**Cell CTR / CTOR**: 4.40% / 16.99%<br>**Hours to click**: 1.93 h (cell median 1.59 h; within 2 h: yes) |
| 7 Booking | [OK] booked | **This email**: booked<br>**Cell booking CVR (per send)**: 1.50%<br>**Cell click-to-book**: 34.09% |
| 8 Revenue | [OK] $969.73 | **Revenue from this email**: $969.73<br>**Cell RPE**: $10.00<br>**Cell booking value**: $666.67 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.240% |
| 10 Causal uplift | [info] serving CATE +0.66 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +0.66 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +0.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Repeat_Loyalty_Guest: average estimated room-framing CTR effect +1.12 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague**: open 1 · click 1 · book 1 · $1,016.29<br>**C1 Lifestyle+Descr**: open 1 · click 1 · book 1 · $1,082.69<br>**C2 Room+Vague**: open 1 · click 1 · book 1 · $912.61<br>**C3 Room+Descr (sent)**: open 1 · click 1 · book 1 · $969.73 |
| 12 Outcome | [STOP] revenue $969.73; Lifestyle + Descriptive would have booked ($112.96 more) | **Revenue**: $969.73<br>**Best cell for this guest**: Lifestyle + Descriptive<br>**Revenue left on the table**: $112.96<br>**Click missed that another cell would have won**: no |

#### A8. Hotel Woodstock - Promotional offer: control email misses

```mermaid
flowchart LR
  n0["Guest & CRM profile"]
  n1["Experiment assignment"]
  n2["Creative encoder"]
  n3["Creative router"]
  n4["Open"]
  n5["Click"]
  n6["Booking"]
  n7["Revenue"]
  n8["Unsubscribe guardrail"]
  n9["Causal uplift"]
  n10["Counterfactual (ground truth)"]
  n11["Outcome"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#9aa5b1,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#9aa5b1,color:#fff,stroke:none
  style n3 fill:#d95f02,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#d95f02,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#9aa5b1,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Guest & CRM profile | [info] Solo Design Traveler on Mobile Mail App | **Property / campaign**: Hotel Woodstock / Promotional offer<br>**Segment / device / room tier**: Solo_Design_Traveler / Mobile_Mail_App / Suite<br>**Days to check-in**: 31<br>**Historical open / CTR**: 49.58% / 11.42%<br>**Pre-campaign RPE**: $2.85<br>**Past stays / contacts in 30 days**: 2 / 4 |
| 2 Experiment assignment | [info] randomised to Lifestyle + Vague (Control) | **Cell**: 0 - Lifestyle + Vague (Control) (25% allocation)<br>**Hero**: Lifestyle photography (people)<br>**Subject line**: Something Special Awaits Your Upcoming Trip...<br>**Room-area ratio / faces**: 0.33 / 3<br>**Specificity / value clarity**: 0.14 / 0.15 |
| 3 Creative encoder | [info] architectural clarity 0.09, alignment 0.41 | **Architectural clarity**: 0.09<br>**Clutter**: 0.71<br>**Visual-copy alignment**: 0.41 |
| 4 Creative router | [STOP] router recommends Room Hero + Descriptive (differs from the assignment) | **Predicted CTR, C0 Lifestyle+Vague**: 2.90%<br>**Predicted CTR, C1 Lifestyle+Descr**: 4.73%<br>**Predicted CTR, C2 Room+Vague**: 5.30%<br>**Predicted CTR, C3 Room+Descr**: 10.45%<br>**Fatigue guardrail**: send |
| 5 Open | [OK] opened | **This email**: opened<br>**Cell open rate**: 18.40%<br>**Driven by**: subject-line specificity (copy factor) |
| 6 Click | [STOP] opened, did not click | **This email**: opened, did not click<br>**Cell CTR / CTOR**: 1.62% / 8.80%<br>**Hours to click**: n/a (cell median 3.20 h) |
| 7 Booking | [STOP] no click, so no booking | **This email**: no booking<br>**Cell booking CVR (per send)**: 0.52%<br>**Cell click-to-book**: 32.10% |
| 8 Revenue | [STOP] $0.00 | **Revenue from this email**: $0.00<br>**Cell RPE**: $3.40<br>**Cell booking value**: $653.85 |
| 9 Unsubscribe guardrail | [OK] stayed subscribed | **This email**: stayed subscribed<br>**Cell unsubscribe rate**: 0.300% |
| 10 Causal uplift | [info] serving CATE +4.95 pp -> Room_Hero | **Serving-model CATE (Room Hero vs Lifestyle, CTR)**: +4.95 pp<br>**Recommended visual**: Room_Hero<br>**This guest's ground-truth click effect**: +1.0 (a single binary draw, noisy)<br>**Notes**: guest_segment=Solo_Design_Traveler: average estimated room-framing CTR effect +2.30 pp (overall +1.30 pp); device_type=Mobile_Mail_App: average estimated room-framing CTR effect +1.83 pp (overall +1.30 pp) |
| 11 Counterfactual (ground truth) | [info] what each cell would have produced for this guest | **C0 Lifestyle+Vague (sent)**: open 1 · click 0 · book 0 · $0.00<br>**C1 Lifestyle+Descr**: open 1 · click 0 · book 0 · $0.00<br>**C2 Room+Vague**: open 1 · click 1 · book 1 · $563.28<br>**C3 Room+Descr**: open 1 · click 1 · book 1 · $598.53 |
| 12 Outcome | [STOP] revenue $0.00; Room Hero + Descriptive would have booked ($598.53 more) | **Revenue**: $0.00<br>**Best cell for this guest**: Room Hero + Descriptive<br>**Revenue left on the table**: $598.53<br>**Click missed that another cell would have won**: yes |

### Flow B - analysis pipeline (one scenario each, 12 stages)

Each scenario is a cell contrast inside a property x campaign slice (sometimes a segment or device), pushed through the 12 analysis stages and ending in SHIP / HOLD. SHIP needs the CTR gain to survive BH, a positive RPE gain, and no significant unsubscribe breach (>10% worse and Fisher p < 0.05). Small slices (Family Vacationers, desktop) are expected to HOLD.

| Scenario | Treated / control sends | Decision |
|---|---|---|
| Papandayan pre-arrival - full treatment, Business Executives | 1,841 / 1,899 | SHIP |
| Papandayan pre-arrival - room hero only, Family Vacationers on desktop | 308 / 298 | HOLD - CTR not significant after BH, RPE gain not positive |
| Papandayan promotional - full treatment, all guests | 7,593 / 7,525 | SHIP |
| Papandayan promotional - room vs lifestyle under descriptive copy, desktop | 2,110 / 2,078 | HOLD - CTR not significant after BH |
| Woodstock pre-arrival - full treatment, Solo Design Travellers on mobile | 913 / 894 | SHIP |
| Woodstock pre-arrival - descriptive copy only, all guests | 5,096 / 5,011 | SHIP |
| Woodstock promotional - full treatment, Couple Weekend Getaways | 1,994 / 2,055 | SHIP |
| Woodstock promotional - room hero only, Family Vacationers | 930 / 971 | HOLD - CTR not significant after BH |

#### B1. Papandayan pre-arrival - full treatment, Business Executives - SHIP

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#1b9e77,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 1,841 treated vs 1,899 control sends | **Contrast**: Room Hero + Descriptive  vs  Lifestyle + Vague (Control)<br>**Slice**: The Papandayan, Pre-arrival upgrade, Business_Executive<br>**4-cell SRM (24,875 sends)**: p = 0.72<br>**Max standardised mean difference (3 covariates)**: 0.058 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.08 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [OK] CTR 2.47% -> 5.65% (2.28x), p = 8.2e-07 | **Open rate**: 19.85% -> 30.26%  p = 2.0e-13<br>**CTR**: 2.47% -> 5.65%  diff +3.17 pp, 95% CI [+1.91 pp, +4.44 pp]<br>**CTOR**: 12.47% -> 18.67%  diff +6.20 pp  p = 0.009<br>**Booking CVR**: 0.74% -> 1.96%  p = 0.001<br>**RPE**: $4.88 -> $15.31  diff $10.44, 95% CI [$3.34, $17.54] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 3.6% | **CTR effect raw / CUPED**: +3.17 pp / +3.08 pp<br>**CTR variance reduction**: 3.6%<br>**RPE effect raw / CUPED**: $10.44 / $10.02<br>**RPE variance reduction**: 1.0% |
| 5 Sequential | [OK] stops at look 12 of 20 (60% of traffic) | **mSPRT always-valid p (CTR)**: 3.6e-04<br>**First look below 0.05**: 12<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [OK] CTR survives BH q = 2.1e-06, Holm p = 3.3e-06 | **Open rate**: raw 2.0e-13 · BH 1.0e-12 · Holm 1.0e-12<br>**CTR**: raw 8.2e-07 · BH 2.1e-06 · Holm 3.3e-06<br>**CTOR (delta method)**: raw 0.009 · BH 0.009 · Holm 0.009<br>**Booking CVR**: raw 0.001 · BH 0.002 · Holm 0.004<br>**RPE (Welch)**: raw 0.004 · BH 0.005 · Holm 0.008 |
| 7 Bayesian | [OK] P(treated CTR > control) = 1.000 | **P(CTR treated > control)**: 1.0000<br>**Expected loss if shipped (CTR)**: +0.000 pp<br>**CTR lift 95% CrI**: [+1.93 pp, +4.47 pp]<br>**P(RPE treated > control)**: 1.000 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.30, raw 0.31 | **Room effect, hierarchical (logit)**: 0.295<br>**Room effect, no pooling (logit)**: 0.310<br>**Room effect, ground truth (logit)**: 0.310<br>**Copy effect on open, hierarchical (logit)**: 0.454<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.986) |
| 9 Creative router | [OK] router predicts CTR 1.96% -> 5.54% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.96%<br>**Router CTR, C1 Lifestyle+Descr**: 3.11%<br>**Router CTR, C2 Room+Vague**: 2.61%<br>**Router CTR, C3 Room+Descr**: 5.54%<br>**Cell the router picks most**: Room Hero + Descriptive (100% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: 86.1% Room Hero / 80.6% descriptive<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 34.0% -> 54.8% | **Clickers (t / c)**: 104 / 47<br>**Clicks within 2 h**: 34.0% -> 54.8%<br>**Median hours to click**: 2.87 -> 1.78<br>**Mann-Whitney p**: 7.7e-04<br>**Per-send clicks within 2 h**: 0.84% -> 3.10% |
| 11 Causal uplift | [info] serving CATE +1.48 pp · truth +3.52 pp · observed +3.17 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +1.48 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +3.52 pp<br>**Observed uplift (randomised cells)**: +3.17 pp<br>**Guests the model sends to Room Hero**: 88%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [OK] SHIP | **Incremental bookings per 1,000 sends**: +12.2<br>**Incremental revenue per 1,000 sends**: $10,436<br>**RPE diff bootstrap 95% CI**: [$3.03, $17.84]<br>**Revenue gain if the treated cell had all 3,709 sends**: $38,706<br>**Unsubscribe rate (t / c)**: 0.435% / 0.158%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.103)<br>**Decision**: SHIP |

#### B2. Papandayan pre-arrival - room hero only, Family Vacationers on desktop - HOLD

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#d95f02,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#d95f02,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 308 treated vs 298 control sends | **Contrast**: Room Hero + Vague  vs  Lifestyle + Vague (Control)<br>**Slice**: The Papandayan, Pre-arrival upgrade, Family_Vacationer, Desktop_Webmail<br>**4-cell SRM (24,875 sends)**: p = 0.72<br>**Max standardised mean difference (3 covariates)**: 0.068 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.07 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [STOP] CTR 1.01% -> 0.65% (0.65x), p = 0.627 | **Open rate**: 19.80% -> 15.91%  p = 0.211<br>**CTR**: 1.01% -> 0.65%  diff -0.36 pp, 95% CI [-1.80 pp, +1.09 pp]<br>**CTOR**: 5.08% -> 4.08%  diff -1.00 pp  p = 0.803<br>**Booking CVR**: 0.34% -> 0.00%  p = 0.309<br>**RPE**: $10.46 -> $0.00  diff -$10.46, 95% CI [-$30.97, $10.04] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 2.0% | **CTR effect raw / CUPED**: -0.36 pp / -0.38 pp<br>**CTR variance reduction**: 2.0%<br>**RPE effect raw / CUPED**: -$10.46 / -$10.52<br>**RPE variance reduction**: 2.7% |
| 5 Sequential | [STOP] never crosses the boundary | **mSPRT always-valid p (CTR)**: 0.852<br>**First look below 0.05**: none<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [STOP] CTR survives BH q = 0.784, Holm p = 1.000 | **Open rate**: raw 0.211 · BH 0.529 · Holm 1.000<br>**CTR**: raw 0.627 · BH 0.784 · Holm 1.000<br>**CTOR (delta method)**: raw 0.803 · BH 0.803 · Holm 1.000<br>**Booking CVR**: raw 0.309 · BH 0.529 · Holm 1.000<br>**RPE (Welch)**: raw 0.317 · BH 0.529 · Holm 1.000 |
| 7 Bayesian | [STOP] P(treated CTR > control) = 0.328 | **P(CTR treated > control)**: 0.3283<br>**Expected loss if shipped (CTR)**: +0.548 pp<br>**CTR lift 95% CrI**: [-2.16 pp, +1.31 pp]<br>**P(RPE treated > control)**: 0.000 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.30, raw 0.31 | **Room effect, hierarchical (logit)**: 0.295<br>**Room effect, no pooling (logit)**: 0.310<br>**Room effect, ground truth (logit)**: 0.310<br>**Copy effect on open, hierarchical (logit)**: 0.454<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.986) |
| 9 Creative router | [OK] router predicts CTR 1.52% -> 1.69% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.52%<br>**Router CTR, C1 Lifestyle+Descr**: 2.41%<br>**Router CTR, C2 Room+Vague**: 1.69%<br>**Router CTR, C3 Room+Descr**: 2.64%<br>**Cell the router picks most**: Room Hero + Descriptive (51% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: 27.8% Room Hero / 41.9% descriptive<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 33.3% -> 50.0% | **Clickers (t / c)**: 2 / 3<br>**Clicks within 2 h**: 33.3% -> 50.0%<br>**Median hours to click**: 10.61 -> 5.14<br>**Mann-Whitney p**: n/a<br>**Per-send clicks within 2 h**: 0.34% -> 0.32% |
| 11 Causal uplift | [info] serving CATE -0.22 pp · truth -0.08 pp · observed -0.36 pp | **Serving-model CATE of room framing (mean of 150 guests)**: -0.22 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: -0.08 pp<br>**Observed uplift (randomised cells)**: -0.36 pp<br>**Guests the model sends to Room Hero**: 15%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [STOP] HOLD: CTR not significant after BH, RPE gain not positive | **Incremental bookings per 1,000 sends**: -3.4<br>**Incremental revenue per 1,000 sends**: -$10,463<br>**RPE diff bootstrap 95% CI**: [-$31.39, $0.00]<br>**Revenue gain if the treated cell had all 609 sends**: -$6,372<br>**Unsubscribe rate (t / c)**: 0.325% / 0.000%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.508)<br>**Decision**: HOLD |

#### B3. Papandayan promotional - full treatment, all guests - SHIP

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#1b9e77,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 7,593 treated vs 7,525 control sends | **Contrast**: Room Hero + Descriptive  vs  Lifestyle + Vague (Control)<br>**Slice**: The Papandayan, Promotional offer<br>**4-cell SRM (30,125 sends)**: p = 0.77<br>**Max standardised mean difference (3 covariates)**: 0.032 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.07 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [OK] CTR 1.33% -> 3.60% (2.71x), p = 2.7e-19 | **Open rate**: 16.72% -> 23.69%  p = 1.3e-26<br>**CTR**: 1.33% -> 3.60%  diff +2.27 pp, 95% CI [+1.77 pp, +2.76 pp]<br>**CTOR**: 7.95% -> 15.18%  diff +7.23 pp  p = 2.2e-10<br>**Booking CVR**: 0.43% -> 1.13%  p = 7.7e-07<br>**RPE**: $2.64 -> $8.45  diff $5.81, 95% CI [$2.97, $8.65] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 2.7% | **CTR effect raw / CUPED**: +2.27 pp / +2.31 pp<br>**CTR variance reduction**: 2.7%<br>**RPE effect raw / CUPED**: $5.81 / $6.12<br>**RPE variance reduction**: 1.5% |
| 5 Sequential | [OK] stops at look 3 of 20 (15% of traffic) | **mSPRT always-valid p (CTR)**: 9.5e-17<br>**First look below 0.05**: 3<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [OK] CTR survives BH q = 6.6e-19, Holm p = 1.1e-18 | **Open rate**: raw 1.3e-26 · BH 6.6e-26 · Holm 6.6e-26<br>**CTR**: raw 2.7e-19 · BH 6.6e-19 · Holm 1.1e-18<br>**CTOR (delta method)**: raw 2.2e-10 · BH 3.7e-10 · Holm 6.7e-10<br>**Booking CVR**: raw 7.7e-07 · BH 9.7e-07 · Holm 1.5e-06<br>**RPE (Welch)**: raw 6.2e-05 · BH 6.2e-05 · Holm 6.2e-05 |
| 7 Bayesian | [OK] P(treated CTR > control) = 1.000 | **P(CTR treated > control)**: 1.0000<br>**Expected loss if shipped (CTR)**: +0.000 pp<br>**CTR lift 95% CrI**: [+1.78 pp, +2.76 pp]<br>**P(RPE treated > control)**: 1.000 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.30, raw 0.31 | **Room effect, hierarchical (logit)**: 0.295<br>**Room effect, no pooling (logit)**: 0.310<br>**Room effect, ground truth (logit)**: 0.310<br>**Copy effect on open, hierarchical (logit)**: 0.454<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.986) |
| 9 Creative router | [OK] router predicts CTR 1.73% -> 4.13% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.73%<br>**Router CTR, C1 Lifestyle+Descr**: 2.56%<br>**Router CTR, C2 Room+Vague**: 2.37%<br>**Router CTR, C3 Room+Descr**: 4.13%<br>**Cell the router picks most**: Room Hero + Descriptive (90% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: n/a (multi-segment slice)<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 38.0% -> 57.5% | **Clickers (t / c)**: 273 / 100<br>**Clicks within 2 h**: 38.0% -> 57.5%<br>**Median hours to click**: 2.83 -> 1.61<br>**Mann-Whitney p**: 1.3e-06<br>**Per-send clicks within 2 h**: 0.50% -> 2.07% |
| 11 Causal uplift | [info] serving CATE +1.20 pp · truth +2.03 pp · observed +2.27 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +1.20 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +2.03 pp<br>**Observed uplift (randomised cells)**: +2.27 pp<br>**Guests the model sends to Room Hero**: 77%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [OK] SHIP | **Incremental bookings per 1,000 sends**: +7.1<br>**Incremental revenue per 1,000 sends**: $5,810<br>**RPE diff bootstrap 95% CI**: [$2.97, $8.67]<br>**Revenue gain if the treated cell had all 15,062 sends**: $87,513<br>**Unsubscribe rate (t / c)**: 0.250% / 0.399%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.960)<br>**Decision**: SHIP |

#### B4. Papandayan promotional - room vs lifestyle under descriptive copy, desktop - HOLD

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#d95f02,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#d95f02,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 2,110 treated vs 2,078 control sends | **Contrast**: Room Hero + Descriptive  vs  Lifestyle + Descriptive<br>**Slice**: The Papandayan, Promotional offer, Desktop_Webmail<br>**4-cell SRM (30,125 sends)**: p = 0.77<br>**Max standardised mean difference (3 covariates)**: 0.064 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.08 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.44 |
| 3 Frequentist | [STOP] CTR 1.40% -> 1.90% (1.36x), p = 0.204 | **Open rate**: 22.52% -> 21.04%  p = 0.246<br>**CTR**: 1.40% -> 1.90%  diff +0.50 pp, 95% CI [-0.27 pp, +1.27 pp]<br>**CTOR**: 6.20% -> 9.01%  diff +2.81 pp  p = 0.110<br>**Booking CVR**: 0.24% -> 0.76%  p = 0.018<br>**RPE**: $1.20 -> $4.33  diff $3.13, 95% CI [$0.27, $5.99] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 1.7% | **CTR effect raw / CUPED**: +0.50 pp / +0.54 pp<br>**CTR variance reduction**: 1.7%<br>**RPE effect raw / CUPED**: $3.13 / $3.28<br>**RPE variance reduction**: 0.9% |
| 5 Sequential | [STOP] never crosses the boundary | **mSPRT always-valid p (CTR)**: 0.740<br>**First look below 0.05**: none<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [STOP] CTR survives BH q = 0.246, Holm p = 0.407 | **Open rate**: raw 0.246 · BH 0.246 · Holm 0.407<br>**CTR**: raw 0.204 · BH 0.246 · Holm 0.407<br>**CTOR (delta method)**: raw 0.110 · BH 0.183 · Holm 0.329<br>**Booking CVR**: raw 0.018 · BH 0.080 · Holm 0.089<br>**RPE (Welch)**: raw 0.032 · BH 0.080 · Holm 0.128 |
| 7 Bayesian | [STOP] P(treated CTR > control) = 0.897 | **P(CTR treated > control)**: 0.8973<br>**Expected loss if shipped (CTR)**: +0.020 pp<br>**CTR lift 95% CrI**: [-0.29 pp, +1.30 pp]<br>**P(RPE treated > control)**: 0.993 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.30, raw 0.31 | **Room effect, hierarchical (logit)**: 0.295<br>**Room effect, no pooling (logit)**: 0.310<br>**Room effect, ground truth (logit)**: 0.310<br>**Copy effect on open, hierarchical (logit)**: 0.454<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.986) |
| 9 Creative router | [OK] router predicts CTR 1.92% -> 2.48% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.24%<br>**Router CTR, C1 Lifestyle+Descr**: 1.92%<br>**Router CTR, C2 Room+Vague**: 1.52%<br>**Router CTR, C3 Room+Descr**: 2.48%<br>**Cell the router picks most**: Room Hero + Descriptive (86% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: n/a (multi-segment slice)<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 44.8% -> 50.0% | **Clickers (t / c)**: 40 / 29<br>**Clicks within 2 h**: 44.8% -> 50.0%<br>**Median hours to click**: 2.51 -> 1.99<br>**Mann-Whitney p**: 0.359<br>**Per-send clicks within 2 h**: 0.63% -> 0.95% |
| 11 Causal uplift | [info] serving CATE +0.16 pp · truth +0.41 pp · observed +0.50 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +0.16 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +0.41 pp<br>**Observed uplift (randomised cells)**: +0.50 pp<br>**Guests the model sends to Room Hero**: 49%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [STOP] HOLD: CTR not significant after BH | **Incremental bookings per 1,000 sends**: +5.2<br>**Incremental revenue per 1,000 sends**: $3,129<br>**RPE diff bootstrap 95% CI**: [$0.32, $5.89]<br>**Revenue gain if the treated cell had all 4,174 sends**: $13,062<br>**Unsubscribe rate (t / c)**: 0.190% / 0.433%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.957)<br>**Decision**: HOLD |

#### B5. Woodstock pre-arrival - full treatment, Solo Design Travellers on mobile - SHIP

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#1b9e77,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 913 treated vs 894 control sends | **Contrast**: Room Hero + Descriptive  vs  Lifestyle + Vague (Control)<br>**Slice**: Hotel Woodstock, Pre-arrival upgrade, Solo_Design_Traveler, Mobile_Mail_App<br>**4-cell SRM (20,238 sends)**: p = 0.52<br>**Max standardised mean difference (3 covariates)**: 0.019 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.08 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [OK] CTR 2.35% -> 9.20% (3.92x), p = 4.8e-10 | **Open rate**: 22.82% -> 30.56%  p = 2.0e-04<br>**CTR**: 2.35% -> 9.20%  diff +6.85 pp, 95% CI [+4.73 pp, +8.97 pp]<br>**CTOR**: 10.29% -> 30.11%  diff +19.81 pp  p = 1.2e-08<br>**Booking CVR**: 0.78% -> 4.16%  p = 4.1e-06<br>**RPE**: $5.06 -> $22.28  diff $17.22, 95% CI [$7.37, $27.07] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 4.8% | **CTR effect raw / CUPED**: +6.85 pp / +6.89 pp<br>**CTR variance reduction**: 4.8%<br>**RPE effect raw / CUPED**: $17.22 / $17.55<br>**RPE variance reduction**: 2.9% |
| 5 Sequential | [OK] stops at look 10 of 20 (50% of traffic) | **mSPRT always-valid p (CTR)**: 1.3e-04<br>**First look below 0.05**: 10<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [OK] CTR survives BH q = 2.4e-09, Holm p = 2.4e-09 | **Open rate**: raw 2.0e-04 · BH 2.5e-04 · Holm 4.0e-04<br>**CTR**: raw 4.8e-10 · BH 2.4e-09 · Holm 2.4e-09<br>**CTOR (delta method)**: raw 1.2e-08 · BH 3.0e-08 · Holm 4.8e-08<br>**Booking CVR**: raw 4.1e-06 · BH 6.8e-06 · Holm 1.2e-05<br>**RPE (Welch)**: raw 6.1e-04 · BH 6.1e-04 · Holm 6.1e-04 |
| 7 Bayesian | [OK] P(treated CTR > control) = 1.000 | **P(CTR treated > control)**: 1.0000<br>**Expected loss if shipped (CTR)**: +0.000 pp<br>**CTR lift 95% CrI**: [+4.77 pp, +9.02 pp]<br>**P(RPE treated > control)**: 1.000 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.42, raw 0.50 | **Room effect, hierarchical (logit)**: 0.421<br>**Room effect, no pooling (logit)**: 0.500<br>**Room effect, ground truth (logit)**: 0.482<br>**Copy effect on open, hierarchical (logit)**: 0.403<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.985) |
| 9 Creative router | [OK] router predicts CTR 2.14% -> 8.11% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 2.14%<br>**Router CTR, C1 Lifestyle+Descr**: 3.17%<br>**Router CTR, C2 Room+Vague**: 3.63%<br>**Router CTR, C3 Room+Descr**: 8.11%<br>**Cell the router picks most**: Room Hero + Descriptive (100% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: 89.7% Room Hero / 80.3% descriptive<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 38.1% -> 63.1% | **Clickers (t / c)**: 84 / 21<br>**Clicks within 2 h**: 38.1% -> 63.1%<br>**Median hours to click**: 2.32 -> 1.43<br>**Mann-Whitney p**: 9.2e-04<br>**Per-send clicks within 2 h**: 0.89% -> 5.81% |
| 11 Causal uplift | [info] serving CATE +3.54 pp · truth +5.51 pp · observed +6.85 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +3.54 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +5.51 pp<br>**Observed uplift (randomised cells)**: +6.85 pp<br>**Guests the model sends to Room Hero**: 100%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [OK] SHIP | **Incremental bookings per 1,000 sends**: +33.8<br>**Incremental revenue per 1,000 sends**: $17,221<br>**RPE diff bootstrap 95% CI**: [$7.89, $27.92]<br>**Revenue gain if the treated cell had all 1,824 sends**: $31,411<br>**Unsubscribe rate (t / c)**: 0.219% / 0.336%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.819)<br>**Decision**: SHIP |

#### B6. Woodstock pre-arrival - descriptive copy only, all guests - SHIP

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#1b9e77,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 5,096 treated vs 5,011 control sends | **Contrast**: Lifestyle + Descriptive  vs  Lifestyle + Vague (Control)<br>**Slice**: Hotel Woodstock, Pre-arrival upgrade<br>**4-cell SRM (20,238 sends)**: p = 0.52<br>**Max standardised mean difference (3 covariates)**: 0.032 |
| 2 Creative encoder | [info] architectural clarity 0.06 vs 0.06 | **Architectural clarity (t / c)**: 0.06 / 0.06<br>**Clutter (t / c)**: 0.75 / 0.75<br>**Visual-copy alignment (t / c)**: 0.44 / 0.38 |
| 3 Frequentist | [OK] CTR 1.98% -> 2.92% (1.48x), p = 0.002 | **Open rate**: 20.69% -> 27.41%  p = 2.8e-15<br>**CTR**: 1.98% -> 2.92%  diff +0.95 pp, 95% CI [+0.35 pp, +1.55 pp]<br>**CTOR**: 9.55% -> 10.67%  diff +1.12 pp  p = 0.363<br>**Booking CVR**: 0.80% -> 1.08%  p = 0.143<br>**RPE**: $4.85 -> $6.51  diff $1.66, 95% CI [-$1.32, $4.64] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 2.9% | **CTR effect raw / CUPED**: +0.95 pp / +0.86 pp<br>**CTR variance reduction**: 2.9%<br>**RPE effect raw / CUPED**: $1.66 / $1.56<br>**RPE variance reduction**: 1.3% |
| 5 Sequential | [OK] stops at look 17 of 20 (85% of traffic) | **mSPRT always-valid p (CTR)**: 0.027<br>**First look below 0.05**: 17<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [OK] CTR survives BH q = 0.005, Holm p = 0.008 | **Open rate**: raw 2.8e-15 · BH 1.4e-14 · Holm 1.4e-14<br>**CTR**: raw 0.002 · BH 0.005 · Holm 0.008<br>**CTOR (delta method)**: raw 0.363 · BH 0.363 · Holm 0.551<br>**Booking CVR**: raw 0.143 · BH 0.239 · Holm 0.430<br>**RPE (Welch)**: raw 0.276 · BH 0.345 · Holm 0.551 |
| 7 Bayesian | [OK] P(treated CTR > control) = 0.999 | **P(CTR treated > control)**: 0.9990<br>**Expected loss if shipped (CTR)**: +0.000 pp<br>**CTR lift 95% CrI**: [+0.34 pp, +1.56 pp]<br>**P(RPE treated > control)**: 0.867 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.42, raw 0.50 | **Room effect, hierarchical (logit)**: 0.421<br>**Room effect, no pooling (logit)**: 0.500<br>**Room effect, ground truth (logit)**: 0.482<br>**Copy effect on open, hierarchical (logit)**: 0.403<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.985) |
| 9 Creative router | [OK] router predicts CTR 1.88% -> 2.76% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.88%<br>**Router CTR, C1 Lifestyle+Descr**: 2.76%<br>**Router CTR, C2 Room+Vague**: 2.76%<br>**Router CTR, C3 Room+Descr**: 5.61%<br>**Cell the router picks most**: Room Hero + Descriptive (99% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: n/a (multi-segment slice)<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 42.4% -> 45.0% | **Clickers (t / c)**: 149 / 99<br>**Clicks within 2 h**: 42.4% -> 45.0%<br>**Median hours to click**: 2.41 -> 2.36<br>**Mann-Whitney p**: 0.228<br>**Per-send clicks within 2 h**: 0.84% -> 1.31% |
| 11 Causal uplift | [info] serving CATE +1.78 pp · truth +0.66 pp · observed +0.95 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +1.78 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +0.66 pp<br>**Observed uplift (randomised cells)**: +0.95 pp<br>**Guests the model sends to Room Hero**: 94%<br>**Note**: the serving model estimates the room-framing effect; this contrast is copy-only, so CATE is shown for reference |
| 12 Decision | [OK] SHIP | **Incremental bookings per 1,000 sends**: +2.8<br>**Incremental revenue per 1,000 sends**: $1,658<br>**RPE diff bootstrap 95% CI**: [-$1.55, $4.64]<br>**Revenue gain if the treated cell had all 10,119 sends**: $16,778<br>**Unsubscribe rate (t / c)**: 0.235% / 0.239%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.597)<br>**Decision**: SHIP |

#### B7. Woodstock promotional - full treatment, Couple Weekend Getaways - SHIP

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#1b9e77,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#1b9e77,color:#fff,stroke:none
  style n5 fill:#1b9e77,color:#fff,stroke:none
  style n6 fill:#1b9e77,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#1b9e77,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 1,994 treated vs 2,055 control sends | **Contrast**: Room Hero + Descriptive  vs  Lifestyle + Vague (Control)<br>**Slice**: Hotel Woodstock, Promotional offer, Couple_Weekend_Getaway<br>**4-cell SRM (24,762 sends)**: p = 0.61<br>**Max standardised mean difference (3 covariates)**: 0.086 |
| 2 Creative encoder | [info] architectural clarity 0.78 vs 0.06 | **Architectural clarity (t / c)**: 0.78 / 0.06<br>**Clutter (t / c)**: 0.08 / 0.75<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [OK] CTR 1.22% -> 2.91% (2.39x), p = 1.5e-04 | **Open rate**: 15.86% -> 20.71%  p = 6.5e-05<br>**CTR**: 1.22% -> 2.91%  diff +1.69 pp, 95% CI [+0.82 pp, +2.57 pp]<br>**CTOR**: 7.67% -> 14.04%  diff +6.37 pp  p = 0.005<br>**Booking CVR**: 0.34% -> 0.70%  p = 0.109<br>**RPE**: $1.18 -> $2.71  diff $1.53, 95% CI [-$0.72, $3.78] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 3.8% | **CTR effect raw / CUPED**: +1.69 pp / +1.89 pp<br>**CTR variance reduction**: 3.8%<br>**RPE effect raw / CUPED**: $1.53 / $1.73<br>**RPE variance reduction**: 2.6% |
| 5 Sequential | [OK] stops at look 15 of 20 (75% of traffic) | **mSPRT always-valid p (CTR)**: 0.003<br>**First look below 0.05**: 15<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [OK] CTR survives BH q = 3.6e-04, Holm p = 5.8e-04 | **Open rate**: raw 6.5e-05 · BH 3.3e-04 · Holm 3.3e-04<br>**CTR**: raw 1.5e-04 · BH 3.6e-04 · Holm 5.8e-04<br>**CTOR (delta method)**: raw 0.005 · BH 0.008 · Holm 0.014<br>**Booking CVR**: raw 0.109 · BH 0.137 · Holm 0.219<br>**RPE (Welch)**: raw 0.183 · BH 0.183 · Holm 0.219 |
| 7 Bayesian | [OK] P(treated CTR > control) = 1.000 | **P(CTR treated > control)**: 0.9999<br>**Expected loss if shipped (CTR)**: +0.000 pp<br>**CTR lift 95% CrI**: [+0.82 pp, +2.61 pp]<br>**P(RPE treated > control)**: 0.930 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.42, raw 0.50 | **Room effect, hierarchical (logit)**: 0.421<br>**Room effect, no pooling (logit)**: 0.500<br>**Room effect, ground truth (logit)**: 0.482<br>**Copy effect on open, hierarchical (logit)**: 0.403<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.985) |
| 9 Creative router | [OK] router predicts CTR 1.44% -> 3.95% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.44%<br>**Router CTR, C1 Lifestyle+Descr**: 2.08%<br>**Router CTR, C2 Room+Vague**: 2.29%<br>**Router CTR, C3 Room+Descr**: 3.95%<br>**Cell the router picks most**: Room Hero + Descriptive (99% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: 75.9% Room Hero / 68.9% descriptive<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 24.0% -> 55.2% | **Clickers (t / c)**: 58 / 25<br>**Clicks within 2 h**: 24.0% -> 55.2%<br>**Median hours to click**: 2.79 -> 1.64<br>**Mann-Whitney p**: 0.020<br>**Per-send clicks within 2 h**: 0.29% -> 1.60% |
| 11 Causal uplift | [info] serving CATE +1.42 pp · truth +2.14 pp · observed +1.69 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +1.42 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +2.14 pp<br>**Observed uplift (randomised cells)**: +1.69 pp<br>**Guests the model sends to Room Hero**: 92%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [OK] SHIP | **Incremental bookings per 1,000 sends**: +3.6<br>**Incremental revenue per 1,000 sends**: $1,530<br>**RPE diff bootstrap 95% CI**: [-$0.66, $3.87]<br>**Revenue gain if the treated cell had all 4,038 sends**: $6,178<br>**Unsubscribe rate (t / c)**: 0.251% / 0.438%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.901)<br>**Decision**: SHIP |

#### B8. Woodstock promotional - room hero only, Family Vacationers - HOLD

```mermaid
flowchart LR
  n0["Data & randomisation"]
  n1["Creative encoder"]
  n2["Frequentist"]
  n3["Variance reduction"]
  n4["Sequential"]
  n5["Multiplicity"]
  n6["Bayesian"]
  n7["Hierarchical hotels"]
  n8["Creative router"]
  n9["Click velocity"]
  n10["Causal uplift"]
  n11["Decision"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
  n4 --> n5
  n5 --> n6
  n6 --> n7
  n7 --> n8
  n8 --> n9
  n9 --> n10
  n10 --> n11
  style n0 fill:#1b9e77,color:#fff,stroke:none
  style n1 fill:#9aa5b1,color:#fff,stroke:none
  style n2 fill:#d95f02,color:#fff,stroke:none
  style n3 fill:#9aa5b1,color:#fff,stroke:none
  style n4 fill:#d95f02,color:#fff,stroke:none
  style n5 fill:#d95f02,color:#fff,stroke:none
  style n6 fill:#d95f02,color:#fff,stroke:none
  style n7 fill:#9aa5b1,color:#fff,stroke:none
  style n8 fill:#1b9e77,color:#fff,stroke:none
  style n9 fill:#1b9e77,color:#fff,stroke:none
  style n10 fill:#9aa5b1,color:#fff,stroke:none
  style n11 fill:#d95f02,color:#fff,stroke:none
```

| Step | Result | Metrics |
|---|---|---|
| 1 Data & randomisation | [OK] 930 treated vs 971 control sends | **Contrast**: Room Hero + Vague  vs  Lifestyle + Vague (Control)<br>**Slice**: Hotel Woodstock, Promotional offer, Family_Vacationer<br>**4-cell SRM (24,762 sends)**: p = 0.61<br>**Max standardised mean difference (3 covariates)**: 0.032 |
| 2 Creative encoder | [info] architectural clarity 0.79 vs 0.06 | **Architectural clarity (t / c)**: 0.79 / 0.06<br>**Clutter (t / c)**: 0.08 / 0.76<br>**Visual-copy alignment (t / c)**: 0.83 / 0.38 |
| 3 Frequentist | [STOP] CTR 0.82% -> 1.08% (1.31x), p = 0.572 | **Open rate**: 13.08% -> 16.45%  p = 0.038<br>**CTR**: 0.82% -> 1.08%  diff +0.25 pp, 95% CI [-0.62 pp, +1.12 pp]<br>**CTOR**: 6.30% -> 6.54%  diff +0.24 pp  p = 0.936<br>**Booking CVR**: 0.10% -> 0.32%  p = 0.296<br>**RPE**: $0.15 -> $1.35  diff $1.20, 95% CI [-$0.59, $2.99] |
| 4 Variance reduction | [info] variance of the CTR effect reduced 5.1% | **CTR effect raw / CUPED**: +0.25 pp / +0.20 pp<br>**CTR variance reduction**: 5.1%<br>**RPE effect raw / CUPED**: $1.20 / $1.14<br>**RPE variance reduction**: 1.9% |
| 5 Sequential | [STOP] never crosses the boundary | **mSPRT always-valid p (CTR)**: 1.000<br>**First look below 0.05**: none<br>**Naive peeking would risk**: ~29% false positives (A/A, 40 looks) |
| 6 Multiplicity | [STOP] CTR survives BH q = 0.714, Holm p = 1.000 | **Open rate**: raw 0.038 · BH 0.190 · Holm 0.190<br>**CTR**: raw 0.572 · BH 0.714 · Holm 1.000<br>**CTOR (delta method)**: raw 0.936 · BH 0.936 · Holm 1.000<br>**Booking CVR**: raw 0.296 · BH 0.494 · Holm 0.889<br>**RPE (Welch)**: raw 0.188 · BH 0.470 · Holm 0.752 |
| 7 Bayesian | [STOP] P(treated CTR > control) = 0.708 | **P(CTR treated > control)**: 0.7080<br>**Expected loss if shipped (CTR)**: +0.084 pp<br>**CTR lift 95% CrI**: [-0.65 pp, +1.20 pp]<br>**P(RPE treated > control)**: 0.977 |
| 8 Hierarchical hotels | [info] room effect on CTOR logit: pooled 0.42, raw 0.50 | **Room effect, hierarchical (logit)**: 0.421<br>**Room effect, no pooling (logit)**: 0.500<br>**Room effect, ground truth (logit)**: 0.482<br>**Copy effect on open, hierarchical (logit)**: 0.403<br>**Pooling beat raw estimates?**: no - slightly worse (shrinkage factor 0.985) |
| 9 Creative router | [OK] router predicts CTR 1.30% -> 1.79% for the contrast | **Router CTR, C0 Lifestyle+Vague**: 1.30%<br>**Router CTR, C1 Lifestyle+Descr**: 1.98%<br>**Router CTR, C2 Room+Vague**: 1.79%<br>**Router CTR, C3 Room+Descr**: 2.69%<br>**Cell the router picks most**: Room Hero + Descriptive (78% of 150 guests)<br>**LinUCB pulls for this segment (2nd half)**: 27.8% Room Hero / 41.9% descriptive<br>**Bandit vs always-Cell-3**: does not beat it (all three bandits lose) |
| 10 Click velocity | [OK] clickers within 2 h: 25.0% -> 50.0% | **Clickers (t / c)**: 10 / 8<br>**Clicks within 2 h**: 25.0% -> 50.0%<br>**Median hours to click**: 3.29 -> 2.68<br>**Mann-Whitney p**: 0.965<br>**Per-send clicks within 2 h**: 0.21% -> 0.54% |
| 11 Causal uplift | [info] serving CATE +0.22 pp · truth +0.11 pp · observed +0.25 pp | **Serving-model CATE of room framing (mean of 150 guests)**: +0.22 pp<br>**Ground-truth effect of THIS contrast (all slice rows)**: +0.11 pp<br>**Observed uplift (randomised cells)**: +0.25 pp<br>**Guests the model sends to Room Hero**: 51%<br>**Note**: the serving model estimates the room-framing effect |
| 12 Decision | [STOP] HOLD: CTR not significant after BH | **Incremental bookings per 1,000 sends**: +2.2<br>**Incremental revenue per 1,000 sends**: $1,203<br>**RPE diff bootstrap 95% CI**: [-$0.15, $3.15]<br>**Revenue gain if the treated cell had all 1,872 sends**: $2,253<br>**Unsubscribe rate (t / c)**: 0.323% / 0.309%  (rule: breach = >10% worse and Fisher p < 0.05; p = 0.636)<br>**Decision**: HOLD |
<!-- FLOW_END -->

## 8. Live API and dashboard screenshots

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

### 17a_flow_overall_metrics

![17a_flow_overall_metrics](outputs/screenshots/17a_flow_overall_metrics.png)

### 17b_flow_stage_metrics

![17b_flow_stage_metrics](outputs/screenshots/17b_flow_stage_metrics.png)

### 18a_flowA_journey_1

![18a_flowA_journey_1](outputs/screenshots/18a_flowA_journey_1.png)

### 18b_flowA_journey_2

![18b_flowA_journey_2](outputs/screenshots/18b_flowA_journey_2.png)

### 18c_flowA_journey_3

![18c_flowA_journey_3](outputs/screenshots/18c_flowA_journey_3.png)

### 18d_flowA_journey_4

![18d_flowA_journey_4](outputs/screenshots/18d_flowA_journey_4.png)

### 18e_flowA_journey_5

![18e_flowA_journey_5](outputs/screenshots/18e_flowA_journey_5.png)

### 18f_flowA_journey_6

![18f_flowA_journey_6](outputs/screenshots/18f_flowA_journey_6.png)

### 18g_flowA_journey_7

![18g_flowA_journey_7](outputs/screenshots/18g_flowA_journey_7.png)

### 18h_flowA_journey_8

![18h_flowA_journey_8](outputs/screenshots/18h_flowA_journey_8.png)

### 19a_flowB_scenario_1

![19a_flowB_scenario_1](outputs/screenshots/19a_flowB_scenario_1.png)

### 19b_flowB_scenario_2

![19b_flowB_scenario_2](outputs/screenshots/19b_flowB_scenario_2.png)

### 19c_flowB_scenario_3

![19c_flowB_scenario_3](outputs/screenshots/19c_flowB_scenario_3.png)

### 19d_flowB_scenario_4

![19d_flowB_scenario_4](outputs/screenshots/19d_flowB_scenario_4.png)

### 19e_flowB_scenario_5

![19e_flowB_scenario_5](outputs/screenshots/19e_flowB_scenario_5.png)

### 19f_flowB_scenario_6

![19f_flowB_scenario_6](outputs/screenshots/19f_flowB_scenario_6.png)

### 19g_flowB_scenario_7

![19g_flowB_scenario_7](outputs/screenshots/19g_flowB_scenario_7.png)

### 19h_flowB_scenario_8

![19h_flowB_scenario_8](outputs/screenshots/19h_flowB_scenario_8.png)
<!-- SHOTS_END -->

## 9. Run time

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

## Presentation deck

An end-to-end deck lives in [presentation/](presentation/): **Visual_Subject_Framing_End_to_End.pptx** (+ .pdf), 165 slides built with python-pptx (native charts and tables, every number read from `outputs/results_summary.json`, the dataset and the flow module).

| Section | Slides | Content |
|---|---|---|
| Front matter | 1-7 | title, table of contents, reading guide, executive summary |
| 1 Programme & Documentation Overview | 8-20 | problem, hypotheses, 2x2 design, architecture, repo, run book, API, dashboard, tests, limits |
| 2 Data, Design & Calibration | 21-33 | schema, balance and SRM, calibration (targets vs achieved), heterogeneity, potential outcomes |
| 3 The Six-Stage Pipeline | 34-76 | every stage and module with metrics, charts and caveats |
| 4 Model Comparison Across the Flow | 77-94 | all models compared with metrics, model inventory, cross-flow scorecard |
| 5 Metrics | 95-108 | overall, flow-level (journeys, scenarios) and stage-level metrics |
| 6 Scenario Story | 109-131 | the Streamlit screenshots told as a story: 5 guests, 8 journeys, 8 scenarios |
| 7 Decision, Risks & Next Steps | 132-136 | recommendation, rollout, risks and shortfalls |
| 8 Appendix | 137-150 | API examples, config, environment, tests, hyper-parameters, full tables, file map |
| 9 Glossary & Abbreviations | 151-165 | domain terms first, then statistics, ML and technology, then an abbreviation index |

Rebuild: `python presentation/build_presentation.py [--qa]` (PDF export and the layout QA use the installed PowerPoint). Like everything here the deck is SIMULATED data; Cells 2 and 3 are derived assumptions and the shortfalls are shown as such.
## Quick start

```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                       # generate -> 6 stages -> tests -> screenshots -> README
uvicorn api.main:app --port 8000        # Swagger UI at /docs
streamlit run app/streamlit_app.py
```

Layout: `config/` (calibration targets), `data/synthetic_generator.py`, `src/` (stages 1-6, `evaluation/`), `api/`, `app/`, `scripts/`, `tests/`, `outputs/`.
On Windows cuML and CuPy are not installable, so PyTorch is the GPU backend; the API process never initialises CUDA.

