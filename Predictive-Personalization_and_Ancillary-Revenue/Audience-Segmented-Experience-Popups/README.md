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

## End-to-end flow

The dashboard's **End-to-End Flow** tab and the sections below are generated from the same code (`src/flow.py`):
overall experiment metrics, the metric each analysis stage produced, **Flow A** (visitor journeys through the popup
funnel, 6 real sessions) and **Flow B** (audience x device scenarios through 9 analysis stages, 4 scenarios).

<!-- FLOW_START -->
### Overall experiment metrics

| Metric | Control | Treatment | Change |
|---|---|---|---|
| Booking CVR (primary KPI) | 1.60% | 5.02% | +213.9% (3.14x) |
| Modal shown | 96.0% | 54.5% | -41.5 pp |
| Dismissed immediately | shown (guardrail) | 78.4% | 24.1% | -54.3 pp |
| Immediate bounce (guardrail) | 34.2% | 14.8% | -19.4 pp |
| Offer redemption rate | 1.43% | 2.93% | +105% |
| Revenue / visitor | $12.53 | $39.52 | +215% |
| Net margin / visitor | $4.56 | $14.61 | +220% |

### Metrics produced at each analysis stage (whole experiment)

| Stage | Key metric | Verdict |
|---|---|---|
| Data & SRM | 110,000 sessions, SRM p = 0.995 | no mismatch |
| Frequentist | z p = 1e-220; Fieller CI +192% to +239% vs naive +190% to +237% | significant, skew-aware |
| Variance reduction | CUPED -7.3%, CUPAC -8.7% CI width | tighter CI |
| Multiple testing | 15 BH / 15 Holm rejections of 15 slices | lift holds in every slice |
| Sequential | mSPRT day 1, OBF day 2; A/A FP 26% naive vs 1.3% mSPRT | safe to peek |
| Bayesian | P(seg>blanket) 1.000, lift CrI +191% to +238%; hierarchical OR 3.16 | ship |
| Persona & timing | classifier acc 97.8%; delays First 30s, Loyalty 40s, Cart 45s | segment identifiable live |
| Bandits | LinUCB $16.87 vs rules $14.78 vs blanket $4.65 / visitor | learns the trigger mapping |
| Causal ML | best dragonnet: corr 0.76, PEHE 0.0353; DND recall 14% | heterogeneity recovered |
| Policy value | blanket $4.71 / rules $14.80 / model $14.73 / oracle $15.33 | ship segmented rules |

![overall flow](outputs/screenshots/streamlit_flow_overview.png)

### Flow A: visitor journeys (6 real simulated sessions)

Each stage shows the session's outcome (green = reached / healthy, red = missed or guardrail trip) beside the arm's population rate for the same audience segment.

**Treatment, first-time browser on mobile web: scrolls past 50%, discovery badge slides in, offer engaged, booking made** (session #108759, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>48% of treatment traffic is First Time Browser"]:::ok
  n1["Behavioral telemetry<br/>median 48s, 48% scroll, exit intent 18%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>59.7% of treatment First Time Browser sessions fire a popup"]:::ok
  n1 --> n2
  n3["Popup shown<br/>59.7% shown"]:::ok
  n2 --> n3
  n4["Reaction<br/>25.2% of shown popups dismissed immediately"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>15.7% bounce"]:::ok
  n4 --> n5
  n6["Booking<br/>2.65% CVR"]:::ok
  n5 --> n6
  n7["Revenue & margin<br/>$7.57 margin / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +1.86 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | First Time Browser, Mobile Web, tier None, stage Search | 48% of treatment traffic is First Time Browser |
| Behavioral telemetry | yes | 158s on site, 5 pages, 25% scroll, exit intent yes, cart $0 | median 48s, 48% scroll, exit intent 18% |
| Trigger evaluation | yes | rule: 35 s engagement OR 50% scroll; fired | 59.7% of treatment First Time Browser sessions fire a popup |
| Popup shown | yes | Discovery Badge: New here? Unlock 15% Off + Free Breakfast on your first 2+ night stay | 59.7% shown |
| Reaction | yes | engaged with the popup | 25.2% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | yes | stayed on site | 15.7% bounce |
| Booking | yes | booked (1 redeemed the offer) | 2.65% CVR |
| Revenue & margin | yes | list $1,129 -> paid $960; net margin $351 | $7.57 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 1.16% vs segmented 5.71% -> true uplift +4.55 pp, quadrant Persuadable | mean true uplift +1.86 pp |

**Control, first-time browser: blanket modal blocks the page at 3 s, dismissed immediately, visitor bounces** (session #91109, control)

```mermaid
flowchart LR
  n0["Visitor context<br/>48% of control traffic is First Time Browser"]:::ok
  n1["Behavioral telemetry<br/>median 48s, 48% scroll, exit intent 18%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>96.1% of control First Time Browser sessions fire a popup"]:::ok
  n1 --> n2
  n3["Popup shown<br/>96.1% shown"]:::ok
  n2 --> n3
  n4["Reaction<br/>80.3% of shown popups dismissed immediately"]:::bad
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>35.0% bounce"]:::bad
  n4 --> n5
  n6["Booking<br/>0.95% CVR"]:::bad
  n5 --> n6
  n7["Revenue & margin<br/>$2.61 margin / visitor"]:::bad
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +1.84 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | First Time Browser, Desktop, tier None, stage Search | 48% of control traffic is First Time Browser |
| Behavioral telemetry | yes | 34s on site, 5 pages, 66% scroll, exit intent no, cart $0 | median 48s, 48% scroll, exit intent 18% |
| Trigger evaluation | yes | rule: blanket modal fires 3 s after landing for everyone; fired | 96.1% of control First Time Browser sessions fire a popup |
| Popup shown | yes | Blanket Modal: SPECIAL OFFER: 15% Off + Complimentary Breakfast on 2+ Night Stays | 96.1% shown |
| Reaction | no | dismissed immediately | 80.3% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | no | immediate bounce | 35.0% bounce |
| Booking | no | no booking | 0.95% CVR |
| Revenue & margin | no | no order | $2.61 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 0.46% vs segmented 4.06% -> true uplift +3.59 pp, quadrant Persuadable | mean true uplift +1.84 pp |

**Treatment, Gold loyalty member on the app: member-recognition banner after search, booking made** (session #13439, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>30% of treatment traffic is Loyalty Member"]:::ok
  n1["Behavioral telemetry<br/>median 71s, 53% scroll, exit intent 14%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>66.0% of treatment Loyalty Member sessions fire a popup"]:::ok
  n1 --> n2
  n3["Popup shown<br/>66.0% shown"]:::ok
  n2 --> n3
  n4["Reaction<br/>24.9% of shown popups dismissed immediately"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>14.4% bounce"]:::ok
  n4 --> n5
  n6["Booking<br/>6.79% CVR"]:::ok
  n5 --> n6
  n7["Revenue & margin<br/>$19.62 margin / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +3.95 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | Loyalty Member, Mobile App, tier Gold, stage Rate_Select | 30% of treatment traffic is Loyalty Member |
| Behavioral telemetry | yes | 61s on site, 8 pages, 63% scroll, exit intent no, cart $0 | median 71s, 53% scroll, exit intent 14% |
| Trigger evaluation | yes | rule: login / search event; fired | 66.0% of treatment Loyalty Member sessions fire a popup |
| Popup shown | yes | Member Banner: Welcome back - apply your exclusive 15% Member Rate + Free Breakfast | 66.0% shown |
| Reaction | yes | engaged with the popup | 24.9% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | yes | stayed on site | 14.4% bounce |
| Booking | yes | booked (1 redeemed the offer) | 6.79% CVR |
| Revenue & margin | yes | list $554 -> paid $471; net margin $165 | $19.62 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 2.85% vs segmented 12.12% -> true uplift +9.27 pp, quadrant Persuadable | mean true uplift +3.95 pp |

**Treatment, cart abandoner at checkout: exit intent triggers the urgency overlay, visitor returns and books** (session #66747, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>22% of treatment traffic is Cart Abandoner"]:::ok
  n1["Behavioral telemetry<br/>median 87s, 58% scroll, exit intent 46%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>27.6% of treatment Cart Abandoner sessions fire a popup"]:::ok
  n1 --> n2
  n3["Popup shown<br/>27.6% shown"]:::ok
  n2 --> n3
  n4["Reaction<br/>16.5% of shown popups dismissed immediately"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>13.4% bounce"]:::ok
  n4 --> n5
  n6["Booking<br/>7.72% CVR"]:::ok
  n5 --> n6
  n7["Revenue & margin<br/>$22.96 margin / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +5.92 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | Cart Abandoner, Mobile App, tier None, stage Checkout | 22% of treatment traffic is Cart Abandoner |
| Behavioral telemetry | yes | 64s on site, 3 pages, 37% scroll, exit intent yes, cart $376 | median 87s, 58% scroll, exit intent 46% |
| Trigger evaluation | yes | rule: exit intent AND active checkout; fired | 27.6% of treatment Cart Abandoner sessions fire a popup |
| Popup shown | yes | Exit Overlay: Don't lose your room! Complete your booking now for 15% Off + Free Breakfast | 27.6% shown |
| Reaction | yes | engaged with the popup | 16.5% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | yes | stayed on site | 13.4% bounce |
| Booking | yes | booked (1 redeemed the offer) | 7.72% CVR |
| Revenue & margin | yes | list $376 -> paid $320; net margin $107 | $22.96 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 0.23% vs segmented 8.35% -> true uplift +8.12 pp, quadrant Persuadable | mean true uplift +5.92 pp |

**Treatment, cart abandoner without exit intent: trigger not met, no popup fires (the blanket modal would have)** (session #55653, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>22% of treatment traffic is Cart Abandoner"]:::ok
  n1["Behavioral telemetry<br/>median 87s, 58% scroll, exit intent 46%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>27.6% of treatment Cart Abandoner sessions fire a popup"]:::bad
  n1 --> n2
  n3["Popup shown<br/>27.6% shown"]:::bad
  n2 --> n3
  n4["Reaction<br/>16.5% of shown popups dismissed immediately"]:::bad
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>13.4% bounce"]:::ok
  n4 --> n5
  n6["Booking<br/>7.72% CVR"]:::bad
  n5 --> n6
  n7["Revenue & margin<br/>$22.96 margin / visitor"]:::bad
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +5.92 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | Cart Abandoner, Mobile Web, tier None, stage Rate_Select | 22% of treatment traffic is Cart Abandoner |
| Behavioral telemetry | yes | 184s on site, 6 pages, 83% scroll, exit intent no, cart $657 | median 87s, 58% scroll, exit intent 46% |
| Trigger evaluation | no | rule: exit intent AND active checkout; NOT met - popup stays closed | 27.6% of treatment Cart Abandoner sessions fire a popup |
| Popup shown | no | no popup (page unobstructed) | 27.6% shown |
| Reaction | no | n/a | 16.5% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | yes | stayed on site | 13.4% bounce |
| Booking | no | no booking | 7.72% CVR |
| Revenue & margin | no | no order | $22.96 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 3.71% vs segmented 20.26% -> true uplift +16.55 pp, quadrant Persuadable | mean true uplift +5.92 pp |

**Sure Thing: a high-intent member with a high organic booking probability still redeems the offer, burning discount** (session #14840, treatment)

```mermaid
flowchart LR
  n0["Visitor context<br/>30% of treatment traffic is Loyalty Member"]:::ok
  n1["Behavioral telemetry<br/>median 71s, 53% scroll, exit intent 14%"]:::ok
  n0 --> n1
  n2["Trigger evaluation<br/>66.0% of treatment Loyalty Member sessions fire a popup"]:::ok
  n1 --> n2
  n3["Popup shown<br/>66.0% shown"]:::ok
  n2 --> n3
  n4["Reaction<br/>24.9% of shown popups dismissed immediately"]:::ok
  n3 --> n4
  n5["Session continues (bounce guardrail)<br/>14.4% bounce"]:::ok
  n4 --> n5
  n6["Booking<br/>6.79% CVR"]:::ok
  n5 --> n6
  n7["Revenue & margin<br/>$19.62 margin / visitor"]:::ok
  n6 --> n7
  n8["Ground truth (simulation)<br/>mean true uplift +3.95 pp"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | OK | This session | Arm population rate |
|---|---|---|---|
| Visitor context | yes | Loyalty Member, Mobile Web, tier Gold, stage Search | 30% of treatment traffic is Loyalty Member |
| Behavioral telemetry | yes | 167s on site, 9 pages, 84% scroll, exit intent no, cart $0 | median 71s, 53% scroll, exit intent 14% |
| Trigger evaluation | yes | rule: login / search event; fired | 66.0% of treatment Loyalty Member sessions fire a popup |
| Popup shown | yes | Member Banner: Welcome back - apply your exclusive 15% Member Rate + Free Breakfast | 66.0% shown |
| Reaction | yes | engaged with the popup | 24.9% of shown popups dismissed immediately |
| Session continues (bounce guardrail) | yes | stayed on site | 14.4% bounce |
| Booking | yes | booked (1 redeemed the offer) | 6.79% CVR |
| Revenue & margin | yes | list $729 -> paid $620; net margin $221 (Sure Thing: 46% of the treated booking probability would happen anyway, so the discount is partly wasted) | $19.62 margin / visitor |
| Ground truth (simulation) | yes | P(book) blanket 21.47% vs segmented 46.22% -> true uplift +24.74 pp, quadrant Sure Thing | mean true uplift +3.95 pp |

![flow A](outputs/screenshots/streamlit_flow_a_journeys.png)

### Flow B: analysis pipeline (4 audience x device scenarios)

An audience x device slice goes through nine analysis stages; every stage box carries the headline metric its method produced.

**Mobile-web first-time browser** (First Time Browser · Mobile Web)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 27,377 (C 13,578 / T 13,799)"]:::ok
  n1["2 Frequentist<br/>CVR 0.88% -> 2.50% (+183%)"]:::ok
  n0 --> n1
  n2["3 Variance reduction<br/>slice CUPED CI -0.9%"]:::ok
  n1 --> n2
  n3["4 Bayesian<br/>P(seg > blanket) = 100.0%"]:::ok
  n2 --> n3
  n4["5 Sequential<br/>mSPRT day 1 / OBF day 3"]:::ok
  n3 --> n4
  n5["6 Persona & timing<br/>persona recall 100%, delay 30s"]:::ok
  n4 --> n5
  n6["7 Bandit policy<br/>LinUCB mostly serves discovery_badge (77%)"]:::ok
  n5 --> n6
  n7["8 Causal ML<br/>uplift +1.64 pp (truth +1.97)"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$4,801 margin per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 27,377 (24.9% of all) |
| 1 Data & SRM | Control / Treatment | 13,578 / 13,799 |
| 1 Data & SRM | Bookings C / T | 120 / 345 |
| 1 Data & SRM | Slice SRM p | 0.18 |
| 1 Data & SRM | Global SRM p | 0.995 |
| 2 Frequentist | CVR C -> T | 0.88% -> 2.50% (2.83x) |
| 2 Frequentist | Abs lift 95% CI | [+1.31, +1.92] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+132%, +252%] |
| 2 Frequentist | z-test p / Fisher p | 4.2e-25 / 5.6e-26 |
| 2 Frequentist | Global lift | +213.9% |
| 3 Variance reduction | Slice CUPED theta | 1.115 |
| 3 Variance reduction | Slice CI width naive -> CUPED | 0.61 -> 0.60 pp / 2 |
| 3 Variance reduction | Slice CI shrink | 0.9% |
| 3 Variance reduction | Global CUPED / CUPAC-XGB / CUPAC-LGBM | 7.3% / 8.7% / 8.6% |
| 4 Bayesian | P(segmented > blanket) | 1.0000 |
| 4 Bayesian | Relative lift 95% CrI | [+130%, +247%] |
| 4 Bayesian | Expected loss if shipped | 0.00e+00 |
| 4 Bayesian | Hierarchical cells (tier x device x stage) | 4 cells, median shrunk lift +254% |
| 4 Bayesian | Global P(T>C) / odds ratio | 1.000 / 3.16 |
| 5 Sequential | Slice mSPRT stop day | 1 |
| 5 Sequential | Slice OBF stop day | 3 |
| 5 Sequential | Day-14 always-valid p | 5.4e-23 |
| 5 Sequential | Day-14 confidence sequence | [+1.12, +2.12] pp |
| 5 Sequential | Global mSPRT / OBF stop day | 1 / 2 |
| 5 Sequential | A/A false positives (naive / mSPRT / OBF) | 26% / 1.3% / 5.0% |
| 6 Persona & timing | Segment recall (live telemetry only) | 99.9% |
| 6 Persona & timing | Classifier accuracy / macro-F1 | 97.8% / 0.980 |
| 6 Persona & timing | Trigger rule | 35 s engagement OR 50% scroll |
| 6 Persona & timing | Hazard model: survival at 35 s | 0.72 |
| 6 Persona & timing | Recommended delay (heuristic) | 30 s; value 0.659 vs 3 s blanket 0.262 |
| 7 Bandit policy | LinUCB action mix | discovery_badge 77%, no_popup 16%, exit_overlay 3% |
| 7 Bandit policy | Policy value LinUCB / shipped rules / blanket | $16.87 / $14.78 / $4.65 |
| 7 Bandit policy | Oracle policy value | $18.23 per visitor |
| 7 Bandit policy | Best algorithm by value | epsilon_greedy |
| 8 Causal ML | Predicted mean uplift (T-learner XGB) | +1.64 pp |
| 8 Causal ML | Ground-truth mean CATE | +1.97 pp |
| 8 Causal ML | Observed lift | +1.62 pp |
| 8 Causal ML | True quadrant mix | Persuadable 57%, Lost Cause 38%, Do Not Disturb 4%, Sure Thing 1% |
| 8 Causal ML | Corr(pred, true CATE) in slice | 0.31 |
| 8 Causal ML | Global best learner (t_lightgbm) corr | 0.74 |
| 9 Decision | Incremental margin per 1k visitors | $4,801 |
| 9 Decision | Margin / visitor C -> T | $2.30 -> $7.10 |
| 9 Decision | Modal shown C -> T | 96.3% -> 59.3% |
| 9 Decision | Dismissed | shown C -> T | 83.9% -> 29.3% (OK) |
| 9 Decision | Immediate bounce C -> T | 37.8% -> 17.4% (OK) |
| 9 Decision | Decision | SHIP segmented popup |

**Loyalty member on the app** (Loyalty Member · Mobile App)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 11,411 (C 5,747 / T 5,664)"]:::ok
  n1["2 Frequentist<br/>CVR 2.07% -> 7.79% (+276%)"]:::ok
  n0 --> n1
  n2["3 Variance reduction<br/>slice CUPED CI -11.3%"]:::ok
  n1 --> n2
  n3["4 Bayesian<br/>P(seg > blanket) = 100.0%"]:::ok
  n2 --> n3
  n4["5 Sequential<br/>mSPRT day 1 / OBF day 2"]:::ok
  n3 --> n4
  n5["6 Persona & timing<br/>persona recall 93%, delay 40s"]:::ok
  n4 --> n5
  n6["7 Bandit policy<br/>LinUCB mostly serves member_banner (69%)"]:::ok
  n5 --> n6
  n7["8 Causal ML<br/>uplift +5.03 pp (truth +4.57)"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$16,938 margin per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 11,411 (10.4% of all) |
| 1 Data & SRM | Control / Treatment | 5,747 / 5,664 |
| 1 Data & SRM | Bookings C / T | 119 / 441 |
| 1 Data & SRM | Slice SRM p | 0.44 |
| 1 Data & SRM | Global SRM p | 0.995 |
| 2 Frequentist | CVR C -> T | 2.07% -> 7.79% (3.76x) |
| 2 Frequentist | Abs lift 95% CI | [+4.93, +6.50] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+211%, +365%] |
| 2 Frequentist | z-test p / Fisher p | 2.5e-45 / 1.0e-47 |
| 2 Frequentist | Global lift | +213.9% |
| 3 Variance reduction | Slice CUPED theta | 1.435 |
| 3 Variance reduction | Slice CI width naive -> CUPED | 1.58 -> 1.40 pp / 2 |
| 3 Variance reduction | Slice CI shrink | 11.3% |
| 3 Variance reduction | Global CUPED / CUPAC-XGB / CUPAC-LGBM | 7.3% / 8.7% / 8.6% |
| 4 Bayesian | P(segmented > blanket) | 1.0000 |
| 4 Bayesian | Relative lift 95% CrI | [+208%, +359%] |
| 4 Bayesian | Expected loss if shipped | 0.00e+00 |
| 4 Bayesian | Hierarchical cells (tier x device x stage) | 6 cells, median shrunk lift +231% |
| 4 Bayesian | Global P(T>C) / odds ratio | 1.000 / 3.16 |
| 5 Sequential | Slice mSPRT stop day | 1 |
| 5 Sequential | Slice OBF stop day | 2 |
| 5 Sequential | Day-14 always-valid p | 2.8e-42 |
| 5 Sequential | Day-14 confidence sequence | [+4.46, +6.97] pp |
| 5 Sequential | Global mSPRT / OBF stop day | 1 / 2 |
| 5 Sequential | A/A false positives (naive / mSPRT / OBF) | 26% / 1.3% / 5.0% |
| 6 Persona & timing | Segment recall (live telemetry only) | 93.0% |
| 6 Persona & timing | Classifier accuracy / macro-F1 | 97.8% / 0.980 |
| 6 Persona & timing | Trigger rule | login / search event |
| 6 Persona & timing | Hazard model: survival at 35 s | 0.83 |
| 6 Persona & timing | Recommended delay (heuristic) | 40 s; value 0.644 vs 3 s blanket 0.190 |
| 7 Bandit policy | LinUCB action mix | member_banner 69%, no_popup 21%, blanket_modal 7% |
| 7 Bandit policy | Policy value LinUCB / shipped rules / blanket | $16.87 / $14.78 / $4.65 |
| 7 Bandit policy | Oracle policy value | $18.23 per visitor |
| 7 Bandit policy | Best algorithm by value | epsilon_greedy |
| 8 Causal ML | Predicted mean uplift (T-learner XGB) | +5.03 pp |
| 8 Causal ML | Ground-truth mean CATE | +4.57 pp |
| 8 Causal ML | Observed lift | +5.72 pp |
| 8 Causal ML | True quadrant mix | Persuadable 69%, Lost Cause 28%, Sure Thing 3% |
| 8 Causal ML | Corr(pred, true CATE) in slice | 0.87 |
| 8 Causal ML | Global best learner (t_lightgbm) corr | 0.74 |
| 9 Decision | Incremental margin per 1k visitors | $16,938 |
| 9 Decision | Margin / visitor C -> T | $5.89 -> $22.83 |
| 9 Decision | Modal shown C -> T | 95.7% -> 66.0% |
| 9 Decision | Dismissed | shown C -> T | 79.7% -> 24.4% (OK) |
| 9 Decision | Immediate bounce C -> T | 33.5% -> 13.9% (OK) |
| 9 Decision | Decision | SHIP segmented popup |

**Desktop cart abandoner at checkout** (Cart Abandoner · Desktop)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 10,944 (C 5,471 / T 5,473)"]:::ok
  n1["2 Frequentist<br/>CVR 1.92% -> 8.11% (+323%)"]:::ok
  n0 --> n1
  n2["3 Variance reduction<br/>slice CUPED CI -9.6%"]:::ok
  n1 --> n2
  n3["4 Bayesian<br/>P(seg > blanket) = 100.0%"]:::ok
  n2 --> n3
  n4["5 Sequential<br/>mSPRT day 2 / OBF day 4"]:::ok
  n3 --> n4
  n5["6 Persona & timing<br/>persona recall 100%, delay 45s"]:::ok
  n4 --> n5
  n6["7 Bandit policy<br/>LinUCB mostly serves exit_overlay (52%)"]:::ok
  n5 --> n6
  n7["8 Causal ML<br/>uplift +5.84 pp (truth +5.96)"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$18,962 margin per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 10,944 (9.9% of all) |
| 1 Data & SRM | Control / Treatment | 5,471 / 5,473 |
| 1 Data & SRM | Bookings C / T | 105 / 444 |
| 1 Data & SRM | Slice SRM p | 0.98 |
| 1 Data & SRM | Global SRM p | 0.995 |
| 2 Frequentist | CVR C -> T | 1.92% -> 8.11% (4.23x) |
| 2 Frequentist | Abs lift 95% CI | [+5.38, +7.00] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+247%, +430%] |
| 2 Frequentist | z-test p / Fisher p | 8.0e-50 / 5.7e-53 |
| 2 Frequentist | Global lift | +213.9% |
| 3 Variance reduction | Slice CUPED theta | 1.683 |
| 3 Variance reduction | Slice CI width naive -> CUPED | 1.62 -> 1.46 pp / 2 |
| 3 Variance reduction | Slice CI shrink | 9.6% |
| 3 Variance reduction | Global CUPED / CUPAC-XGB / CUPAC-LGBM | 7.3% / 8.7% / 8.6% |
| 4 Bayesian | P(segmented > blanket) | 1.0000 |
| 4 Bayesian | Relative lift 95% CrI | [+243%, +420%] |
| 4 Bayesian | Expected loss if shipped | 0.00e+00 |
| 4 Bayesian | Hierarchical cells (tier x device x stage) | 4 cells, median shrunk lift +240% |
| 4 Bayesian | Global P(T>C) / odds ratio | 1.000 / 3.16 |
| 5 Sequential | Slice mSPRT stop day | 2 |
| 5 Sequential | Slice OBF stop day | 4 |
| 5 Sequential | Day-14 always-valid p | 4.0e-47 |
| 5 Sequential | Day-14 confidence sequence | [+4.91, +7.48] pp |
| 5 Sequential | Global mSPRT / OBF stop day | 1 / 2 |
| 5 Sequential | A/A false positives (naive / mSPRT / OBF) | 26% / 1.3% / 5.0% |
| 6 Persona & timing | Segment recall (live telemetry only) | 100.0% |
| 6 Persona & timing | Classifier accuracy / macro-F1 | 97.8% / 0.980 |
| 6 Persona & timing | Trigger rule | exit intent AND checkout |
| 6 Persona & timing | Hazard model: survival at 35 s | 0.86 |
| 6 Persona & timing | Recommended delay (heuristic) | 45 s; value 0.627 vs 3 s blanket 0.158 |
| 7 Bandit policy | LinUCB action mix | exit_overlay 52%, no_popup 24%, blanket_modal 19% |
| 7 Bandit policy | Policy value LinUCB / shipped rules / blanket | $16.87 / $14.78 / $4.65 |
| 7 Bandit policy | Oracle policy value | $18.23 per visitor |
| 7 Bandit policy | Best algorithm by value | epsilon_greedy |
| 8 Causal ML | Predicted mean uplift (T-learner XGB) | +5.84 pp |
| 8 Causal ML | Ground-truth mean CATE | +5.96 pp |
| 8 Causal ML | Observed lift | +6.19 pp |
| 8 Causal ML | True quadrant mix | Persuadable 61%, Lost Cause 36%, Sure Thing 3%, Do Not Disturb 0% |
| 8 Causal ML | Corr(pred, true CATE) in slice | 0.80 |
| 8 Causal ML | Global best learner (t_lightgbm) corr | 0.74 |
| 9 Decision | Incremental margin per 1k visitors | $18,962 |
| 9 Decision | Margin / visitor C -> T | $5.94 -> $24.90 |
| 9 Decision | Modal shown C -> T | 96.0% -> 25.5% |
| 9 Decision | Dismissed | shown C -> T | 69.1% -> 12.8% (OK) |
| 9 Decision | Immediate bounce C -> T | 31.1% -> 12.7% (OK) |
| 9 Decision | Decision | SHIP segmented popup |

**Mobile-web cart abandoner** (Cart Abandoner · Mobile Web)

```mermaid
flowchart LR
  n0["1 Data & SRM<br/>n = 9,807 (C 4,872 / T 4,935)"]:::ok
  n1["2 Frequentist<br/>CVR 1.74% -> 7.76% (+345%)"]:::ok
  n0 --> n1
  n2["3 Variance reduction<br/>slice CUPED CI -8.8%"]:::ok
  n1 --> n2
  n3["4 Bayesian<br/>P(seg > blanket) = 100.0%"]:::ok
  n2 --> n3
  n4["5 Sequential<br/>mSPRT day 2 / OBF day 3"]:::ok
  n3 --> n4
  n5["6 Persona & timing<br/>persona recall 100%, delay 45s"]:::ok
  n4 --> n5
  n6["7 Bandit policy<br/>LinUCB mostly serves exit_overlay (52%)"]:::ok
  n5 --> n6
  n7["8 Causal ML<br/>uplift +5.75 pp (truth +6.18)"]:::ok
  n6 --> n7
  n8["9 Decision<br/>SHIP: +$16,138 margin per 1k visitors"]:::ok
  n7 --> n8
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & SRM | Slice sessions | 9,807 (8.9% of all) |
| 1 Data & SRM | Control / Treatment | 4,872 / 4,935 |
| 1 Data & SRM | Bookings C / T | 85 / 383 |
| 1 Data & SRM | Slice SRM p | 0.52 |
| 1 Data & SRM | Global SRM p | 0.995 |
| 2 Frequentist | CVR C -> T | 1.74% -> 7.76% (4.45x) |
| 2 Frequentist | Abs lift 95% CI | [+5.18, +6.85] pp |
| 2 Frequentist | Fieller 95% CI (relative lift) | [+258%, +473%] |
| 2 Frequentist | z-test p / Fisher p | 2.3e-44 / 1.5e-47 |
| 2 Frequentist | Global lift | +213.9% |
| 3 Variance reduction | Slice CUPED theta | 1.516 |
| 3 Variance reduction | Slice CI width naive -> CUPED | 1.66 -> 1.52 pp / 2 |
| 3 Variance reduction | Slice CI shrink | 8.8% |
| 3 Variance reduction | Global CUPED / CUPAC-XGB / CUPAC-LGBM | 7.3% / 8.7% / 8.6% |
| 4 Bayesian | P(segmented > blanket) | 1.0000 |
| 4 Bayesian | Relative lift 95% CrI | [+253%, +460%] |
| 4 Bayesian | Expected loss if shipped | 0.00e+00 |
| 4 Bayesian | Hierarchical cells (tier x device x stage) | 4 cells, median shrunk lift +254% |
| 4 Bayesian | Global P(T>C) / odds ratio | 1.000 / 3.16 |
| 5 Sequential | Slice mSPRT stop day | 2 |
| 5 Sequential | Slice OBF stop day | 3 |
| 5 Sequential | Day-14 always-valid p | 6.0e-42 |
| 5 Sequential | Day-14 confidence sequence | [+4.70, +7.33] pp |
| 5 Sequential | Global mSPRT / OBF stop day | 1 / 2 |
| 5 Sequential | A/A false positives (naive / mSPRT / OBF) | 26% / 1.3% / 5.0% |
| 6 Persona & timing | Segment recall (live telemetry only) | 100.0% |
| 6 Persona & timing | Classifier accuracy / macro-F1 | 97.8% / 0.980 |
| 6 Persona & timing | Trigger rule | exit intent AND checkout |
| 6 Persona & timing | Hazard model: survival at 35 s | 0.86 |
| 6 Persona & timing | Recommended delay (heuristic) | 45 s; value 0.627 vs 3 s blanket 0.158 |
| 7 Bandit policy | LinUCB action mix | exit_overlay 52%, no_popup 24%, blanket_modal 19% |
| 7 Bandit policy | Policy value LinUCB / shipped rules / blanket | $16.87 / $14.78 / $4.65 |
| 7 Bandit policy | Oracle policy value | $18.23 per visitor |
| 7 Bandit policy | Best algorithm by value | epsilon_greedy |
| 8 Causal ML | Predicted mean uplift (T-learner XGB) | +5.75 pp |
| 8 Causal ML | Ground-truth mean CATE | +6.18 pp |
| 8 Causal ML | Observed lift | +6.02 pp |
| 8 Causal ML | True quadrant mix | Persuadable 59%, Lost Cause 37%, Sure Thing 4%, Do Not Disturb 0% |
| 8 Causal ML | Corr(pred, true CATE) in slice | 0.74 |
| 8 Causal ML | Global best learner (t_lightgbm) corr | 0.74 |
| 9 Decision | Incremental margin per 1k visitors | $16,138 |
| 9 Decision | Margin / visitor C -> T | $5.57 -> $21.71 |
| 9 Decision | Modal shown C -> T | 95.7% -> 30.3% |
| 9 Decision | Dismissed | shown C -> T | 79.2% -> 21.0% (OK) |
| 9 Decision | Immediate bounce C -> T | 36.6% -> 14.5% (OK) |
| 9 Decision | Decision | SHIP segmented popup |

**Scenario scorecard**

| Scenario | n | CVR C | CVR T | Lift | z p | P(T>C) | mSPRT day | Pred uplift pp | True pp | Margin/1k | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mobile-web first-time browser | 27377 | 0.88% | 2.50% | +183% | 4e-25 | 1.00 | 1 | +1.64 | +1.97 | $4,801 | SHIP |
| Loyalty member on the app | 11411 | 2.07% | 7.79% | +276% | 2e-45 | 1.00 | 1 | +5.03 | +4.57 | $16,938 | SHIP |
| Desktop cart abandoner at checkout | 10944 | 1.92% | 8.11% | +323% | 8e-50 | 1.00 | 2 | +5.84 | +5.96 | $18,962 | SHIP |
| Mobile-web cart abandoner | 9807 | 1.74% | 7.76% | +345% | 2e-44 | 1.00 | 2 | +5.75 | +6.18 | $16,138 | SHIP |

Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual effect.

![flow B](outputs/screenshots/streamlit_flow_b_pipeline.png)
<!-- FLOW_END -->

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
app/streamlit_app.py            11-tab dashboard: results, live popup simulator, end-to-end flow
src/flow.py                     worked journeys (Flow A) and analysis-pipeline scenarios (Flow B)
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

## Presentation

`presentation/Audience_Segmented_Popups_End_to_End.pptx` (and `.pdf`): a 93-slide end-to-end deck with a table of contents,
high-level documentation, the nine-stage flow, overall / stage-level / flow-level metrics, a comparison of every model
(12 CATE models, 4 bandits, CUPED/CUPAC variants, sequential and Bayesian methods), the Streamlit dashboard told as a
story (6 visitor journeys, 4 scenarios, popup-simulator presets, API calls), a decision section, an appendix and a
glossary with abbreviations. Rebuild with `python presentation/make_crops.py && python presentation/build_presentation.py`.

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

#### streamlit flow a journeys

![streamlit_flow_a_journeys](outputs/screenshots/streamlit_flow_a_journeys.png)

#### streamlit flow b pipeline

![streamlit_flow_b_pipeline](outputs/screenshots/streamlit_flow_b_pipeline.png)

#### streamlit flow overview

![streamlit_flow_overview](outputs/screenshots/streamlit_flow_overview.png)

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
