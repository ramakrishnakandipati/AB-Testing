# HMA Resort - Intent-Aligned Send Time Optimization (STO) & Behavioural Trigger Program

> **Everything in this repository is SIMULATED.** The 120,000 email records are generated on the GPU and *calibrated* to the benchmark figures in the
> brief, so the headline cells reproduce them by construction (to the integer count). Intervals, tests and models describe sampling noise around those
> calibrated cells and the structure the simulator was given - they are **not** independent confirmation of the real-world claims. Inputs that the
> brief did not specify are marked *assumed* below and in `config/experiment_config.yaml`. Every number in the tables of this README is injected from
> `outputs/results_summary.json` by `scripts/update_readme.py`; weaker-than-hoped results are shown, not hidden.

## 1. Hypothesis and mechanism

HMA Resort sends its email on one uniform schedule: a weekly **Thursday 10:00 AM batch**. The hypothesis is that matching send time to the guest's
*decision horizon* beats the batch, and that the right match differs by what the email asks the guest to decide:

| Stream | Decision horizon | Intent-aligned treatment | Why |
|---|---|---|---|
| **Leisure Stay Offers** | weeks to months (fly-in planners) | midweek **Wednesday** window | travellers plan the next getaway midweek |
| **F&B and Spa local offers** | days (the local drive market) | **Tuesday / Wednesday** | weekend plans are still open |
| **Booking-recovery triggers** | minutes to hours | **event-driven** email 15 / 60 minutes after abandonment | intent decays within the hour |

Aligned sends should raise Open Rate, **Click-to-Open Rate (CTOR = clicks / opens, a ratio metric)**, booking conversion and **Revenue Per Email
(RPE)**, while *lowering* subscriber fatigue (unsubscribes).

## 2. Results at a glance

<!-- KPIS_START -->
**Leisure Stay Offers** - aligned window: Wednesday; SRM p = 1.00

| KPI | Thursday 10:00 batch | Aligned window | Change | p-value | Whole randomised arm |
|---|---|---|---|---|---|
| Open rate | 14.10% | 22.82% | x1.62 | 5.5e-42 | 18.02% |
| CTOR (clicks / opens) | 9.79% | 16.81% | x1.72 | 5.5e-07 | 12.39% |
| Conversion rate | 0.92% | 2.46% | x2.68 | 1.9e-16 | 1.43% |
| Revenue per email | $5.45 | $14.80 | x2.72 | 4.8e-07 | $8.86 |
| Unsubscribe rate | 0.90% | 0.36% | **-60%** | 9.8e-04 | 0.62% |

Per 1,000 emails sent in the aligned window instead of the batch: **15.4** extra bookings, **$9,350** revenue, **5.4** unsubscribes avoided.

**F&B and Spa local offers** - aligned window: Tuesday + Wednesday; SRM p = 1.00

| KPI | Thursday 10:00 batch | Aligned window | Change | p-value | Whole randomised arm |
|---|---|---|---|---|---|
| Open rate | 17.50% | 24.60% | x1.41 | 2.1e-33 | 20.45% |
| CTOR (clicks / opens) | 7.40% | 12.73% | x1.72 | 7.9e-08 | 10.20% |
| Conversion rate | 1.41% | 3.10% | x2.20 | 2.0e-17 | 2.06% |
| Revenue per email | $3.15 | $6.90 | x2.19 | 3.3e-09 | $4.78 |
| Unsubscribe rate | 0.95% | 0.40% | **-58%** | 5.6e-05 | 0.76% |

Per 1,000 emails sent in the aligned window instead of the batch: **16.9** extra bookings, **$3,750** revenue, **5.5** unsubscribes avoided.

**Booking-recovery trigger** - aligned window: trigger 15 + 60 min; SRM p = 1.00

| KPI | Thursday 10:00 batch | Aligned window | Change | p-value | Whole randomised arm |
|---|---|---|---|---|---|
| Open rate | 17.00% | 37.80% | x2.22 | 2.2e-260 | 31.05% |
| CTOR (clicks / opens) | 10.98% | 28.40% | x2.59 | 7.0e-62 | 24.57% |
| Conversion rate | 1.60% | 8.11% | x5.07 | 6.0e-129 | 5.69% |
| Revenue per email | $9.60 | $48.60 | x5.06 | 2.3e-58 | $33.96 |
| Unsubscribe rate | 0.70% | 0.29% | **-58%** | 1.2e-04 | 0.52% |

Per 1,000 emails sent in the aligned window instead of the batch: **65.1** extra bookings, **$39,000** revenue, **4.1** unsubscribes avoided.

Pooled across the three aligned cells the unsubscribe rate falls from 0.828% to 0.345% (**-58.3%**) - but that rests on only 58 unsubscribes in 16,788 aligned emails, so its 95% interval is wide (see Stage 2).
<!-- KPIS_END -->

### Headline claims, checked

`SHORTFALL` marks a stage that ran but did not deliver what was hoped, or a reading of the brief that the data do not clear.

<!-- CLAIMS_START -->
**39 pass, 9 shortfall, 0 fail** of 48.

|  | Claim | Target | Observed | 95% interval | Note |
|---|---|---|---|---|---|
| PASS | Leisure Wednesday open rate | 0.2283 | 0.2282 | 0.215 - 0.242 | 95% Wilson CI 0.2147-0.2422; integer-count calibration, n = 3,572 |
| PASS | Leisure Wednesday CTOR (clicks / opens) | 0.1675 | 0.1681 | 0.144 - 0.195 | 95% Wilson CI 0.1440-0.1953; integer-count calibration, n = 815 |
| PASS | Leisure Thursday-10:00 open rate | 0.1410 | 0.1410 | 0.137 - 0.145 | 95% Wilson CI 0.1367-0.1454; integer-count calibration, n = 25,000 |
| PASS | Leisure Thursday-10:00 CTOR | 0.0980 | 0.0979 | 0.088 - 0.108 | 95% Wilson CI 0.0885-0.1081; integer-count calibration, n = 3,525 |
| PASS | Leisure Wednesday beats Thursday on open rate (significant) | >0, p<0.05 | 0.0872 | 0.073 - 0.102 | +8.72 pts, p=5.5e-42 |
| PASS | Leisure Wednesday beats Thursday on CTOR (significant) | >0, p<0.05 | 0.0702 | 0.043 - 0.098 | +7.02 pts, p=8.9e-09 |
| PASS | Wednesday is the best Leisure day (open rate, CTOR and RPE) | Wednesday | open_rate: Wednesday, ctor: Wednesday, rpe_usd: Wednesday |  | open-rate margin over the runner-up day 1.82 pts (sampling SE about 0.7 pts) |
| PASS | F&B/Spa Tuesday CTOR above 12% | > 12% | 0.1262 | 0.104 - 0.153 | point estimate only: 95% CI 0.104-0.153 includes 12%, one-sided p = 0.30 (n opens = 713) |
| PASS | F&B/Spa Wednesday CTOR above 12% | > 12% | 0.1284 | 0.106 - 0.155 | point estimate only: 95% CI 0.106-0.155 includes 12%, one-sided p = 0.25 (n opens = 693) |
| PASS | F&B/Spa Tue+Wed CTOR beats the Thursday batch (significant) | >0, p<0.05 | 0.0533 | 0.034 - 0.073 | 7.40% -> 12.73%, p=3.2e-09 |
| PASS | F&B/Spa Tue+Wed open rate | 0.2460 | 0.2460 | 0.235 - 0.257 | 95% Wilson CI 0.2350-0.2573; integer-count calibration, n = 5,716 |
| PASS | Trigger (<= 1h) open rate | 0.3780 | 0.3780 | 0.367 - 0.389 | 95% Wilson CI 0.3671-0.3890; integer-count calibration, n = 7,500 |
| PASS | Trigger (<= 1h) conversion rate | 0.0810 | 0.0811 | 0.075 - 0.087 | 95% Wilson CI 0.0751-0.0875; integer-count calibration, n = 7,500 |
| PASS | Trigger beats its own Thursday batch on conversion | >1x | 5.0667 |  | 1.60% -> 8.11% (the batch control rates are ASSUMED) |
| PASS | Trigger conversion and RPE exceed 3.3x every Thursday-10:00 batch (Leisure, F&B, its own batch control) | > 3.3x | 5.0625 |  | Leisure Stay Offers: conv 8.8x, RPE 8.9x; F&B and Spa: conv 5.7x, RPE 15.4x; Booking-Recovery Trigger: conv 5.1x, RPE 5.1x (the trigger-stream batch rates are ASSUMED) |
| PASS | Trigger conversion is about 3.3x the Leisure Wednesday cell: the 95% interval contains 3.3x | contains 3.3x | 3.2906 | 2.674 - 4.159 | brief figures give 3.306x; realised 3.291x; bootstrap P(ratio > 3.3) = 0.49 |
| **SHORTFALL** | Trigger conversion strictly above 3.3x the Leisure Wednesday cell | > 3.3x | 3.2906 | 2.674 - 4.159 | realised 3.291x (brief figures 3.306x): does NOT clear the brief's '>3.3x' |
| PASS | Trigger RPE is about 3.3x the Leisure Wednesday cell: the 95% interval contains 3.3x | contains 3.3x | 3.2838 | 2.573 - 4.371 | brief figures give 3.284x; realised 3.284x; bootstrap P(ratio > 3.3) = 0.49 |
| PASS | Trigger RPE >= 3.2x the Leisure Wednesday cell | >= 3.2x | 3.2838 | 2.573 - 4.371 | bootstrap P(ratio > 3.2) = 0.58 |
| **SHORTFALL** | Trigger RPE strictly above 3.3x the Leisure Wednesday cell | > 3.3x | 3.2838 | 2.573 - 4.371 | realised 3.284x (brief figures 3.284x): does NOT clear the brief's '>3.3x' |
| **SHORTFALL** | Trigger conversion strictly above 3.3x the F&B/Spa Tue+Wed cell | > 3.3x | 2.6179 | 2.233 - 3.110 | realised 2.618x (brief figures 2.613x): does NOT clear the brief's '>3.3x' |
| PASS | Trigger RPE strictly above 3.3x the F&B/Spa Tue+Wed cell | > 3.3x | 7.0435 | 5.884 - 8.684 | realised 7.043x (brief figures 7.043x): clears 3.3x |
| PASS | Unsubscribes fall 58% when sends align with the decision horizon (pooled aligned cells) | 0.5800 | 0.5826 |  | 0.828% -> 0.345% (58 unsubscribes in 16,788 aligned sends) |
| PASS | Leisure Stay Offers: unsubscribe reduction in the aligned cell | 0.5800 | 0.5956 |  | whole randomised arm: 31% |
| PASS | F&B and Spa: unsubscribe reduction in the aligned cell | 0.5800 | 0.5764 |  | whole randomised arm: 20% |
| PASS | Booking-Recovery Trigger: unsubscribe reduction in the aligned cell | 0.5800 | 0.5810 |  | whole randomised arm: 26% |
| PASS | Leisure Stay Offers: the randomised STO arm (all 28 slots) beats Thursday on RPE | >control | 8.8584 |  | $5.45 -> $8.86 (the aligned peak alone: $14.80) |
| PASS | F&B and Spa: the randomised STO arm (all 28 slots) beats Thursday on RPE | >control | 4.7806 |  | $3.15 -> $4.78 (the aligned peak alone: $6.90) |
| PASS | Every calibrated cell hits its target to the integer count | 29 cells | 29 |  |  |
| PASS | [Stage 1] Per-guest send-window surface ranks slots far better than a random slot (top-1 hit rate, Leisure) | > 0.036 | 0.5228 |  | top-3 hit rate 0.82; open-rate regret 1.53 pts vs 10.5 pts for a random slot |
| PASS | [Stage 1] The model's best day is Wednesday for Leisure and Tue / Wed for F&B | Wed ; Tue+Wed | Leisure_Stay_Offer: Wednesday, Tuesday, FnB_Spa_Local_Offer: Wednesday, Tuesday |  |  |
| PASS | [Stage 1] Personalising the slot beats using the stream's best single slot for every guest (open-rate regret, Leisure) | lower regret | 0.0153 |  | 1.53 vs 1.84 pts; but one-slot-for-all hits the exact top slot more often (0.58 vs 0.52) because most guests share the Wednesday-evening optimum |
| PASS | [Stage 1] Unsupervised horizon clusters recover the CRM segments they never saw (ARI vs guest segment) | > 0.10 | 0.2761 |  | NMI 0.30; clusters: Short-window local (8 d, 69 mi); Mid-horizon (29 d, 473 mi); Mid-horizon (35 d, 482 mi); Long-horizon fly-in planner (53 d, 717 mi). Only a moderate alignment: horizon and distance overlap across segments, and no cluster is a clean real-time group |
| PASS | [Stage 2] CUPED / CUPAC reduce the variance of the RPE effect estimate | > 0% | Leisure_Stay_Offer: 5.1496, FnB_Spa_Local_Offer: 7.2752, Booking_Recovery_Trigger: 8.0801 |  | modest, 4-8%: the pre-period covariates carry little signal about a 2-8% conversion outcome (out-of-fold R2 0.03-0.06) |
| PASS | [Stage 2] Naive daily peeking inflates Type-I error; mSPRT keeps it below 5% | naive > 10%, mSPRT <= 5% | naive: 0.1860, msprt: 0.0190, obf: 0.0610, fixed_horizon: 0.0583 |  | A/A study: naive 18.6%, mSPRT 1.9%, O'Brien-Fleming 6.1% (nominal 5%), fixed horizon 5.8% |
| PASS | [Stage 2] Benjamini-Hochberg keeps false discoveries <= 5% across the 7 x 4 x 3 = 84 slot hypotheses | FDP <= 0.05 | 0.0000 |  | discoveries none 58 / Bonferroni 49 / Holm 52 / BH 55; power 0.76; permutation null: 4.2 false rejections uncorrected vs 0.07 with BH |
| **SHORTFALL** | [Stage 3] Hierarchical partial pooling beats raw cell rates (RMSE vs the realised cell open rate) | hierarchical < no pooling | no_pooling: 1.1460, complete_pooling_global: 5.9950, complete_pooling_stream: 4.2630, hierarchical: 1.3570 |  | it beats complete pooling by a wide margin but NOT no pooling: with 860-2,700 emails per cell the raw rate is already precise and the scoring target is the realised cell mean |
| PASS | [Stage 3] The hierarchical model identifies the best day (Leisure Wednesday; F&B Tuesday / Wednesday) | P(best) > 0.9 (Leisure); top-2 = Tue, Wed (F&B) | leisure_wed: 0.9722, fnb_tue_wed: 1.0000 |  |  |
| PASS | [Stage 4] The best contextual bandit beats the Thursday 10:00 batch (holdout expected RPE) | > $4.16 | 20.2563 |  | linucb_shared: $20.26 vs $4.16; captures 80% of the oracle-vs-Thursday gap |
| **SHORTFALL** | [Stage 4] The best contextual bandit beats the hindsight-best FIXED window (the aligned window with no personalisation) | > $21.25 | 20.2563 |  | linucb_shared: $20.26 vs $21.25; per-guest headroom is only $3.00 per email and the learner does not recover it within the 60k-email budget |
| PASS | [Stage 5] Night sends open much later than daytime sends (median hours to open, Leisure) | Night > Morning | Morning: 4.8060, Midday: 4.9765, Evening: 5.3310, Night: 11.9680 |  | 12.0 h vs 4.8 h: the email waits in the inbox until morning |
| PASS | [Stage 5] The abandonment-recovery window closes: conversion falls as the trigger is delayed (15m > 1h > 4h > 24h) | monotone decreasing | 0.087, 0.075, 0.037, 0.029 |  | pooled <= 1h 8.11% vs batch 1.60%; effect half-life about 2.6 h |
| PASS | [Stage 5] Cox PH discriminates open timing on held-out emails (C-index) | >= 0.65 | 0.6944 |  | discrete-time hazard network 0.696 |
| PASS | [Stage 6] The best CATE model ranks guests by true effect better than chance within every stream (Spearman) | > 0.4 in each stream | Leisure_Stay_Offer: 0.6907, FnB_Spa_Local_Offer: 0.6674, Booking_Recovery_Trigger: 0.8335 |  | best learner by Qini: linear_s; pooled Qini 1.60; the three streams differ ~15x in revenue scale, so only within-stream ranking is meaningful |
| **SHORTFALL** | [Stage 6] The doubly-robust ATE interval covers the true ATE in every stream and pooled (best learner) | 4 / 4 cover | Leisure_Stay_Offer: True, FnB_Spa_Local_Offer: False, Booking_Recovery_Trigger: True, pooled: True |  | 3 of 4 cover; the average effect is estimated to within about $0.46 per email pooled |
| **SHORTFALL** | [Stage 6] Deep uplift nets (TARNet / DragonNet) beat the best meta-learner on Qini | > 1.596 | 1.5772 |  | 1.577 vs 1.596 (paired-bootstrap sd of the difference ~0.015): competitive, not better |
| **SHORTFALL** | [Stage 6] An estimated net-value / fatigue-aware policy beats sending to everyone (truth-based value) | > $0 / 1,000 emails | net_value_optimal_shrunk: -53.1000 |  | best estimated policy net_value_optimal_shrunk: $-53 / 1,000 vs the oracle's +$51: the STO effect is positive for 94% of guests, so sending to everyone is near-optimal and the CATE is too noisy to find the few exceptions |
| **SHORTFALL** | [Stage 6] The fatigue flag finds the true 'sleeping dogs' (precision and recall) | >= 0.5 each | precision: 0.3683, recall: 0.1418 |  | 8.2% of guests are true sleeping dogs; the unsubscribe CATE ranks them (AUC 0.83) better than it thresholds them |
<!-- CLAIMS_END -->

![Trigger vs batch](outputs/plots/04_trigger_vs_batch.png)
![Leisure day of week](outputs/plots/01_leisure_day_of_week.png)
![F&B day of week](outputs/plots/02_fnb_day_of_week.png)
![Daypart heatmaps](outputs/plots/03_daypart_heatmaps.png)

## 3. The simulated experiment

**120,000 emails** = 50,000 Leisure Stay Offers + 40,000 F&B / Spa local campaigns + 30,000 booking-recovery emails. Every row is one email to one guest,
randomised 50/50 within its stream:

* **Control (`deployment_mode = 0`)** - the uniform Thursday 10:00 batch (`slot_id` 12) for every stream. For the recovery stream the batch email goes out
  at the next Thursday 10:00 after abandonment (about 86 hours later on average).
* **Treatment (`deployment_mode = 1`)** - Leisure and F&B emails are sent in a slot drawn **uniformly at random from 7 days x 4 dayparts = 28 slots**
  (logged propensity 1/28; Morning 06-10, Midday 11-15, Evening 16-20, Night 21-05). Recovery emails are triggered **15, 60, 240 or 1,440 minutes**
  after abandonment (3,750 each). Randomising the slot makes every (day, daypart) cell an unbiased read and gives the bandit and off-policy
  evaluation a known logging policy. Consequently the *treated arm as a whole* is a mix of good and bad slots; the **aligned peak cells** (Leisure
  Wednesday, F&B Tuesday + Wednesday, trigger <= 1 hour) are the brief's windows.
* **Guest features** (the only legal model inputs): segment (`Destination_Leisure_Planner`, `Local_Drive_Market_Guest`, `Spa_Wellness_Enthusiast`,
  `High_Intent_Cart_Abandoner`, `Repeat_Resort_VIP`), `distance_to_resort_miles` (5-1,500), `decision_horizon_days` (1-120), `historical_open_rate`,
  `historical_ctor`, `pre_campaign_rpe_usd`, contact pressure, stays, cart value and the guest's historical open-timing shares by day and daypart.
* **Outcomes**: opened, clicked, converted, unsubscribed, revenue, and time-to-open / time-to-booking (right-censored). *Conversion* is a booking attributed
  within 7 days of an **open** (a click or a direct follow-up), per email delivered - the one reading under which every RPE in the brief equals
  conversion x a near-constant booking value (about $600 for Leisure and recovery, $223 for F&B) and conversion never exceeds opens.

**Response model.** One logit-additive model generates every funnel stage (open -> click | open -> booking | open -> unsubscribe) for *both* arms from
coupled uniforms, so every guest has known potential outcomes and a known true effect. Each stage = guest propensities + a stream-specific
day-of-week x daypart (or trigger-lag) surface + a **guest-specific tilt** of the best slot (long-horizon fly-in planners and local short-horizon
guests prefer different days) + a fatigue term for over-mailed guests. Calibration is *exact on the realised sample, to the integer count*: control
intercepts are solved per stage on the Thursday-10:00 rows, one effect scale per stage solves the aligned peak cell, and the booking value is scaled so
RPE hits its target to the cent.

<!-- CALIBRATION_START -->
All 29 / 29 calibration cells hit their targets to within half an integer count.

| Stream | Cell | Metric | Observed | Target | Tolerance (half a count) |  | Passed |
|---|---|---|---|---|---|---|---|
| Leisure Stay Offers | control Thu 10:00 | open | 0.1410 | 0.1410 | 0.00002 |  | yes |
| Leisure Stay Offers | control Thu 10:00 | ctor | 0.0979 | 0.0980 | 0.00014 |  | yes |
| Leisure Stay Offers | control Thu 10:00 | conv | 0.0092 | 0.0092 | 0.00002 |  | yes |
| Leisure Stay Offers | control Thu 10:00 | rpe | 5.4500 | 5.4500 | 0.00510 |  | yes |
| Leisure Stay Offers | aligned peak | open | 0.2282 | 0.2283 | 0.00014 |  | yes |
| Leisure Stay Offers | aligned peak | conv | 0.0246 | 0.0245 | 0.00014 |  | yes |
| Leisure Stay Offers | aligned peak | rpe | 14.8000 | 14.8000 | 0.00510 |  | yes |
| Leisure Stay Offers | aligned peak | ctor | 0.1681 | 0.1675 | 0.00061 |  | yes |
| Leisure Stay Offers | control Thu 10:00 | unsub | 0.0090 | 0.0090 | 0.00002 | assumed | yes |
| F&B and Spa local offers | control Thu 10:00 | open | 0.1750 | 0.1750 | 0.00003 | assumed | yes |
| F&B and Spa local offers | control Thu 10:00 | ctor | 0.0740 | 0.0740 | 0.00014 |  | yes |
| F&B and Spa local offers | control Thu 10:00 | conv | 0.0141 | 0.0141 | 0.00003 | assumed | yes |
| F&B and Spa local offers | control Thu 10:00 | rpe | 3.1500 | 3.1500 | 0.00510 |  | yes |
| F&B and Spa local offers | aligned peak | open | 0.2460 | 0.2460 | 0.00009 |  | yes |
| F&B and Spa local offers | aligned peak | conv | 0.0310 | 0.0310 | 0.00009 |  | yes |
| F&B and Spa local offers | aligned peak | rpe | 6.9000 | 6.9000 | 0.00510 |  | yes |
| F&B and Spa local offers | aligned peak Tuesday | ctor | 0.1262 | 0.1260 | 0.00070 |  | yes |
| F&B and Spa local offers | aligned peak Wednesday | ctor | 0.1284 | 0.1290 | 0.00072 |  | yes |
| F&B and Spa local offers | control Thu 10:00 | unsub | 0.0095 | 0.0095 | 0.00003 | assumed | yes |
| Booking-recovery trigger | control Thu 10:00 | open | 0.1700 | 0.1700 | 0.00003 | assumed | yes |
| Booking-recovery trigger | control Thu 10:00 | ctor | 0.1098 | 0.1100 | 0.00020 | assumed | yes |
| Booking-recovery trigger | control Thu 10:00 | conv | 0.0160 | 0.0160 | 0.00003 | assumed | yes |
| Booking-recovery trigger | control Thu 10:00 | rpe | 9.6000 | 9.6000 | 0.00510 | assumed | yes |
| Booking-recovery trigger | aligned peak | open | 0.3780 | 0.3780 | 0.00007 |  | yes |
| Booking-recovery trigger | aligned peak | conv | 0.0811 | 0.0810 | 0.00007 |  | yes |
| Booking-recovery trigger | aligned peak | rpe | 48.6000 | 48.6000 | 0.00510 |  | yes |
| Booking-recovery trigger | aligned peak | ctor | 0.2840 | 0.2840 | 0.00018 |  | yes |
| Booking-recovery trigger | control Thu 10:00 | unsub | 0.0070 | 0.0070 | 0.00003 | assumed | yes |
| all aligned cells | pooled | unsub_reduction | 0.5826 | 0.5800 | 0.01000 |  | yes |
<!-- CALIBRATION_END -->

**Assumed inputs (not in the brief):**

<!-- ASSUMED_START -->
* F&B Thursday-batch open rate 17.5% and conversion 1.41% (its CTOR 7.40% and RPE $3.15 are from the brief)
* Trigger-stream Thursday-batch control: open 17.0%, CTOR 11.0%, conversion 1.60%, RPE $9.60
* Unsubscribe baselines of the Thursday batch: Leisure Stay Offers 0.90%, F&B and Spa local offers 0.95%, Booking-recovery trigger 0.70%; the -58% is applied to the aligned cells
* The shape of the non-peak days and dayparts (Thursday the trough, weekends low, Monday / Tuesday / Sunday in between) and the trigger-lag decay (a 4-hour delay keeps 60% of the effect, a 24-hour delay 25%)
* The F&B Tuesday / Wednesday CTORs are calibrated to the objective's 12.6% / 12.9% (the data-spec figure of 12.85% is the pooled value to within 0.1 pt)
* Segment affinities for streams a guest is not natively in, the size of the guest-specific tilt of the best slot, the fatigue harm and the economics (margin, unsubscribe LTV)
<!-- ASSUMED_END -->

## 4. Architecture

```mermaid
flowchart LR
  G["data/synthetic_generator.py<br/>120,000 emails on CUDA<br/>integer-count calibration, potential outcomes"] --> S1["Stage 1: temporal and intent features<br/>GPU K-Means / GMM / temporal autoencoder,<br/>send-window surface (XGBoost-CUDA, LightGBM, MLP)"]
  S1 --> S2["Stage 2: frequentist<br/>z, delta-method CTOR ratio, GPU bootstrap RPE,<br/>CUPED + CUPAC, mSPRT + OBF, BH / Holm over 84 cells"]
  S1 --> S3["Stage 3: Bayesian<br/>Beta-Binomial, hurdle-LogNormal RPE on GPU,<br/>hierarchical day-of-week pooling (Pyro SVI)"]
  S1 --> S4["Stage 4: contextual bandits<br/>LinUCB / Thompson / neural,<br/>60 actions: stream x day x daypart + trigger lag"]
  S1 --> S5["Stage 5: survival<br/>GPU CoxPH + discrete-time hazard,<br/>inbox decay and recovery windows"]
  S1 --> S6["Stage 6: causal ML<br/>S/T/X/R, EconML DML + forest, TARNet / DragonNet,<br/>net-RPE and fatigue policy"]
  S2 --> R[("outputs/results_summary.json<br/>+ plots, serving models")]
  S3 --> R
  S4 --> R
  S5 --> R
  S6 --> R
  R --> A["FastAPI<br/>/analyze-schedule /optimize-send-time<br/>/predict-uplift /health"]
  R --> D["Streamlit dashboard<br/>6 tabs incl. STO Scheduler Simulator"]
```

```mermaid
flowchart TD
  g["Guest CRM profile<br/>horizon, distance, engagement, open-timing history, contact pressure"] --> st{"Email stream?"}
  st -->|"Leisure / F&B"| sc["Send-window scorer<br/>expected open and CTOR for each of 28 slots"]
  sc --> pick["Pick the best slot<br/>(typically a Wednesday window)"]
  st -->|"Cart abandoner"| tr["Event-driven trigger<br/>15 minutes after abandonment<br/>(the window closes within hours)"]
  g --> up["Uplift model<br/>RPE and unsubscribe CATE"]
  up --> net{"net value =<br/>incremental RPE x margin<br/>- unsubscribe uplift x LTV loss<br/>- send cost  > 0 ?"}
  pick --> net
  tr --> net
  net -->|"yes"| send["Send in the chosen window"]
  net -->|"no"| hold["Hold to the batch / suppress<br/>protects the list"]
```

## 5. The six stages

### Stage 1 - GPU temporal and intent features, guest horizon clustering, send-window surface

Cyclic (sin/cos) day-of-week and hour encodings, log decision horizon and distance and each guest's open-timing history feed torch-on-CUDA K-Means,
a Gaussian mixture and a temporal autoencoder (cuML is not installable on Windows; an optional `cuml` import path exists). A second model estimates
P(open) and P(click | open) for every guest in each of the 28 slots (XGBoost `device="cuda"`, LightGBM, a small PyTorch MLP; the best by held-out
log-loss is kept) and is scored against the simulator's truth surface.

<!-- STAGE1_START -->
**Decision-horizon clusters** - production method `kmeans_gpu` (k = 4, silhouette 0.260); agreement with the CRM segment the clusterer never saw: ARI 0.28, NMI 0.30.

| Cluster | Guests | Mean horizon (d) | Mean distance (mi) | Usually opens | Open rate: batch | Open rate: randomised STO | RPE: batch | RPE: STO |
|---|---|---|---|---|---|---|---|---|
| Short-window local | 34,791 | 7.9 | 69 | Sunday morning | 14.8% | 19.3% | $2.58 | $6.46 |
| Mid-horizon | 18,329 | 29.0 | 473 | Monday night | 11.7% | 18.7% | $2.88 | $11.91 |
| Mid-horizon | 21,293 | 34.7 | 482 | Sunday morning | 30.7% | 41.1% | $19.00 | $43.08 |
| Long-horizon fly-in planner | 45,587 | 53.1 | 717 | Monday night | 11.6% | 16.8% | $2.98 | $6.57 |

Clustering methods compared (silhouette in the common standardised space):

| Method | k | Silhouette | ARI vs segment | NMI vs tilt-day* | NMI vs tilt-daypart* |
|---|---|---|---|---|---|
| kmeans_gpu | 4 | 0.260 | 0.276 | 0.006 | 0.000 |
| gmm_gpu | 4 | 0.175 | 0.201 | 0.008 | 0.000 |
| temporal_autoencoder | 4 | 0.216 | 0.255 | 0.007 | 0.000 |
| kmeans_gpu_horizon_distance | 4 | 0.120 | 0.379 | 0.057 | 0.000 |

\* evaluation only: the simulator's hidden best-day / best-daypart tilt.

* Production method 'kmeans_gpu' chosen by silhouette in the common standardised intent features space (tolerance 0.01); serving = nearest centroid (agreement with the stored labels on 8,000 guests: 1.000). ARI / NMI vs guest_segment, tilt_day_true and tilt_part_true are evaluation-only.
* Horizon clusters are led by decision horizon, distance, engagement and fatigue (the 5 intent columns); open timing is the separate timing clustering.
* Alignment with guest_segment is only moderate (ARI 0.28, NMI 0.30): intent overlaps across segments (VIP, cart abandoners and some destination planners share mid-range horizons) and the engagement / fatigue columns add within-segment noise; the horizon-and-distance-only alternative 'kmeans_gpu_horizon_distance' is reported for comparison.
* No cluster has a mean horizon <= 3.5 d at this k, so no cluster is labelled Real-time (the shortest-horizon guests sit inside the Short-window cluster); the labels follow the cluster means, not a forced taxonomy.

**Timing clusters** (a separate clustering of the open-timing history; k = 6):

| Cluster | Guests | Usually opens | Open rate: batch | Open rate: randomised STO |
|---|---|---|---|---|
| Mon morning openers | 18,935 | Monday morning | 18.0% | 21.3% |
| Mon night openers | 18,732 | Monday night | 13.7% | 21.9% |
| Tue morning openers | 16,418 | Tuesday morning | 18.1% | 21.5% |
| Tue night openers | 16,668 | Tuesday night | 13.8% | 22.7% |
| Sun morning openers | 24,811 | Sunday morning | 18.1% | 21.5% |
| Sun night openers | 24,436 | Sunday night | 14.0% | 23.4% |

**Send-window surface** (out-of-fold, scored against the simulator's truth for all 28 slots of every guest; best learner per target: open = xgboost, CTOR = xgboost):

| Stream | Policy | Top-1 slot hit rate | Top-3 hit rate | Open-rate regret vs best slot (pts) |
|---|---|---|---|---|
| Leisure Stay Offers | Per-guest model | 0.523 | 0.823 | 1.53 |
| Leisure Stay Offers | One best slot for every guest | 0.585 | 0.595 | 1.84 |
| Leisure Stay Offers | Random slot | nan | nan | 10.54 |
| Leisure Stay Offers | Thursday 10:00 | nan | nan | 14.38 |
| F&B and Spa local offers | Per-guest model | 0.285 | 0.685 | 1.81 |
| F&B and Spa local offers | One best slot for every guest | 0.107 | 0.425 | 4.03 |
| F&B and Spa local offers | Random slot | nan | nan | 10.34 |
| F&B and Spa local offers | Thursday 10:00 | nan | nan | 14.40 |

* Surface scored vs the simulator truth (truth_surface.npz open / ctor, guest's own stream): evaluation only, never a feature or target.
* Treated guests are scored with the fold model that never saw them; control guests (never in training) with the all-data model.
* The day-of-week / daypart MAIN effects are large and the guest-specific tilt is modest by design, so most of the Spearman / top-1 hit-rate comes from the population surface; see 'global_stream_mean' vs 'personalised' for what per-guest personalisation adds.
* rpe_index = open x CTOR (clicks per delivered email) is a unitless proxy: bookings are too sparse to model a per-slot RPE surface here.
* CTOR is learned from 8,593 treated openers only (975 clicks) - its surface is much noisier than the open surface.
* Leisure_Stay_Offer ctor: the per-guest surface has HIGHER regret (0.0116) than the guest-agnostic stream-mean surface (0.0098) - personalisation adds noise there.
* FnB_Spa_Local_Offer ctor: the per-guest surface has HIGHER regret (0.0106) than the guest-agnostic stream-mean surface (0.0020) - personalisation adds noise there.
<!-- STAGE1_END -->

![Send-window surface](outputs/plots/07_send_window_surface.png)
![Send-window scorer](outputs/plots/08_send_window_scorer_accuracy.png)
![Horizon clusters](outputs/plots/09_horizon_clusters.png)

### Stage 2 - Frequentist: ratio metric, variance reduction, sequential testing, multiplicity

CTOR = clicks / opens is a *ratio of two correlated random variables*, so it is tested with the **delta method** (variance of R = sum(click) / sum(open)
from the per-email covariance), not as a plain proportion. RPE is zero-inflated, so its interval is a **GPU bootstrap**. **CUPED** (pre-campaign open
rate and RPE) and **CUPAC** (a cross-fitted GPU XGBoost prediction of RPE from pre-campaign features) shrink the variance; **mSPRT** gives always-valid
p-values and an **O'Brien-Fleming** boundary spends alpha over the 21-day window; **Benjamini-Hochberg FDR** and Holm are applied across the
7 days x 4 dayparts x 3 streams = **84** hypotheses.

<!-- STAGE2_START -->
**Leisure Stay Offers** (aligned window vs Thursday batch)

| Metric | Batch | Aligned | Difference | 95% CI of difference | Relative lift | p-value |
|---|---|---|---|---|---|---|
| Open rate | 0.1410 | 0.2282 | 0.0872 | 0.0727 to 0.1016 | +61.8% | 5.5e-42 |
| CTOR (delta method) | 0.0979 | 0.1681 | 0.0702 | 0.0427 to 0.0977 | +71.8% | 5.5e-07 |
| Conversion rate | 0.0092 | 0.0246 | 0.0154 | 0.0102 to 0.0207 | +167.8% | 1.9e-16 |
| Unsubscribe rate | 0.0090 | 0.0036 | -0.0054 | -0.0077 to -0.0031 | -59.6% | 9.8e-04 |
| RPE ($, bootstrap CI) | 5.45 | 14.80 | 9.35 | 5.89 to 13.01 | +171.6% | 4.8e-07 |

**F&B and Spa local offers** (aligned window vs Thursday batch)

| Metric | Batch | Aligned | Difference | 95% CI of difference | Relative lift | p-value |
|---|---|---|---|---|---|---|
| Open rate | 0.1750 | 0.2460 | 0.0710 | 0.0586 to 0.0833 | +40.6% | 2.1e-33 |
| CTOR (delta method) | 0.0740 | 0.1273 | 0.0533 | 0.0338 to 0.0728 | +72.0% | 7.9e-08 |
| Conversion rate | 0.0141 | 0.0310 | 0.0169 | 0.0121 to 0.0216 | +119.6% | 2.0e-17 |
| Unsubscribe rate | 0.0095 | 0.0040 | -0.0055 | -0.0076 to -0.0034 | -57.6% | 5.6e-05 |
| RPE ($, bootstrap CI) | 3.15 | 6.90 | 3.75 | 2.50 to 5.03 | +119.0% | 3.3e-09 |

**Booking-recovery trigger** (aligned window vs Thursday batch)

| Metric | Batch | Aligned | Difference | 95% CI of difference | Relative lift | p-value |
|---|---|---|---|---|---|---|
| Open rate | 0.1700 | 0.3780 | 0.2080 | 0.1955 to 0.2205 | +122.4% | 2.2e-260 |
| CTOR (delta method) | 0.1098 | 0.2840 | 0.1741 | 0.1536 to 0.1947 | +158.6% | 7.0e-62 |
| Conversion rate | 0.0160 | 0.0811 | 0.0651 | 0.0586 to 0.0716 | +406.7% | 6.0e-129 |
| Unsubscribe rate | 0.0070 | 0.0029 | -0.0041 | -0.0059 to -0.0023 | -58.1% | 1.2e-04 |
| RPE ($, bootstrap CI) | 9.60 | 48.60 | 39.00 | 34.54 to 43.97 | +406.3% | 2.3e-58 |

**F&B CTOR above 12% - a point estimate, not an established claim:**

| Cell | CTOR | 95% CI | one-sided p vs 12% | lower bound > 12% | opens |
|---|---|---|---|---|---|
| Tuesday | 0.1262 | 0.102 - 0.151 | 0.31 | False | 713 |
| Wednesday | 0.1284 | 0.104 - 0.153 | 0.25 | False | 693 |
| Tue Wed pooled | 0.1273 | 0.110 - 0.145 | 0.21 | False | 1406 |

* Trigger (lag<=1h) vs Leisure-Wednesday: conversion multiple 3.29x (95% bootstrap CI 2.68-4.15; bootstrap share > 3.3x = 0.49), RPE multiple 3.28x (CI 2.56-4.33; share > 3.3x = 0.49, share > 3.2x = 0.58).
* The brief says the trigger is '>3.3x'; the realised RPE multiple (3.284x) and conversion multiple (3.291x) do NOT clear 3.3x, and both CIs include 3.2x and 3.3x - '>3.3x' is not supported as a strict inequality (the multiples are statistically indistinguishable from 3.2-3.3x).
* F&B CTOR Tuesday: 0.1262 (95% CI 0.1018-0.1506), one-sided p vs 12% = 0.31 - the point estimate clears 12% but the lower bound does not, so '>12%' is not statistically established.
* F&B CTOR Wednesday: 0.1284 (95% CI 0.1035-0.1533), one-sided p vs 12% = 0.25 - the point estimate clears 12% but the lower bound does not, so '>12%' is not statistically established.
* F&B CTOR Tue_Wed_pooled: 0.1273 (95% CI 0.1099-0.1447), one-sided p vs 12% = 0.21 - the point estimate clears 12% but the lower bound does not, so '>12%' is not statistically established.
* Pooled unsubscribe reduction 0.583 (95% delta CI 0.45-0.68) rests on only 58 peak-cell unsubscribes, so the CI is wide.
* All-treated vs control (a random mix of slots / lags) shows the smaller, un-targeted effect of the randomised policy; the peak-cell numbers are the brief's pre-stated aligned windows. The data are SIMULATED and calibrated so those cells hit the brief's figures on the realised sample, so the intervals describe sampling noise around the calibrated cells - they are not independent confirmation of the real-world claims.

**Variance reduction of the RPE effect estimate (peak cell vs control):**

| Stream | Naive CI width ($) | CUPED | CUPAC | CUPAC + CUPED | CUPAC out-of-fold R2 |
|---|---|---|---|---|---|
| Leisure Stay Offers | 7.27 | 4.4% | 4.4% | 5.1% | 0.031 |
| F&B and Spa local offers | 2.48 | 7.3% | 5.4% | 7.2% | 0.039 |
| Booking-recovery trigger | 9.42 | 7.3% | 7.5% | 8.1% | 0.058 |

* Leisure Stay Offers peak: variance reduction CUPED 4.4%, CUPAC 4.4%, CUPAC+CUPED 5.1% (naive SE $1.85).
* Leisure Stay Offers all_treated: variance reduction CUPED 3.9%, CUPAC 3.8%, CUPAC+CUPED 4.5% (naive SE $0.70).
* F&B and Spa peak: variance reduction CUPED 7.3%, CUPAC 5.4%, CUPAC+CUPED 7.2% (naive SE $0.63).
* F&B and Spa all_treated: variance reduction CUPED 6.3%, CUPAC 4.4%, CUPAC+CUPED 6.3% (naive SE $0.36).
* Booking-Recovery Trigger peak: variance reduction CUPED 7.3%, CUPAC 7.5%, CUPAC+CUPED 8.1% (naive SE $2.40).
* Booking-Recovery Trigger all_treated: variance reduction CUPED 5.6%, CUPAC 6.0%, CUPAC+CUPED 6.4% (naive SE $1.58).
* Variance reduction is modest (best 8.1% across all streams / comparisons): RPE is dominated by rare, heavy-tailed booking values (a few % of emails pay) that pre-campaign covariates predict only weakly (cross-fitted out-of-fold R2 of the CUPAC model Leisure Stay Offers 0.031, F&B and Spa 0.039, Booking-Recovery Trigger 0.058). Reported as measured; no tuning was done to raise it. Mean variance reduction over streams / comparisons: CUPED 5.8%, CUPAC 5.3%, CUPAC+CUPED 6.3%.

**Sequential testing over 21 days** - the day each rule would first have stopped on the RPE difference, and a 1,000-replicate A/A peeking study:

| Stream | Naive daily z-test | mSPRT | O'Brien-Fleming |
|---|---|---|---|
| Leisure Stay Offers | 4 | 9 | 10 |
| F&B and Spa local offers | 4 | 7 | 8 |
| Booking-recovery trigger | 1 | 1 | 3 |

| A/A Type-I error at the last look | Fixed horizon | Naive daily peeking | mSPRT | O'Brien-Fleming |
|---|---|---|---|---|
| Rate (nominal 5%) | 5.8% | 18.6% | 1.9% | 6.1% |

* A/A (no true effect, 1000 label permutations per stream, 21 looks, alpha 0.05): naive daily peeking rejects in 18.6% of runs (fixed horizon 5.8%), mSPRT 1.9%, O'Brien-Fleming 6.1% (Monte-Carlo SE about 0.7 points at 5%).
* Leisure Stay Offers: first stop day naive 4, mSPRT 9, OBF 10; final z 5.04.
* F&B and Spa: first stop day naive 4, mSPRT 7, OBF 8; final z 5.92.
* Booking-Recovery Trigger: first stop day naive 1, mSPRT 1, OBF 3; final z 16.22.
* Leisure Stay Offers A/A Type-I error above nominal even with the min-payers guard (OBF 7.3% vs 5%): the heavy-tailed RPE Welch z is not exactly normal at these sample sizes.
* RPE is heavy-tailed (most emails earn $0); the normal approximation behind the Welch z, mSPRT and OBF is checked by the A/A rows, not assumed. Looks need >= 10 paying emails per arm to be eligible (without that guard the Welch z is degenerate early on and the Leisure A/A inflates). mSPRT mixing sd = mixing_sd_frac x the outcome sd (tuned to small effects); the OBF boundary is very wide at the first looks (almost no alpha spent).

**Multiple testing over 84 (stream x day x daypart) open-rate hypotheses** (72 are true-effect cells by the simulator):

| Procedure | Discoveries | False discoveries | FDP | Power | False rejections in a permutation null |
|---|---|---|---|---|---|
| No correction | 58 | 1 | 0.017 | 0.79 | 4.19 |
| Bonferroni | 49 | 0 | 0.000 | 0.68 | 0.06 |
| Holm | 52 | 0 | 0.000 | 0.72 | 0.06 |
| Benjamini-Hochberg | 55 | 0 | 0.000 | 0.76 | 0.07 |

* 84 hypotheses, 72 true-effect cells (> 0.5 pp true open lift vs control). Discoveries (two-sided) / FDP / power: none 58 / 0.02 / 0.79; bonferroni 49 / 0.00 / 0.68; holm 52 / 0.00 / 0.72; bh 55 / 0.00 / 0.76.
* Permutation null (no effect anywhere): mean false rejections of none 4.19, bonferroni 0.06, holm 0.06, bh 0.07 out of 84; P(any) none 0.99, bonferroni 0.06, holm 0.06, bh 0.06.
* BH misses 17 of 72 true-effect cells: their median true open lift is 1.8 pp vs 10.2 pp for the detected cells - a power limit of 300-900 emails per slot, not an error-rate failure.
* Config keys assumed (not in the yaml): multiple_testing.truth_threshold_pp (default 0.5), multiple_testing.null_reps (default 500).
<!-- STAGE2_END -->

![CTOR ratio intervals](outputs/plots/15_ratio_intervals.png)
![Variance reduction](outputs/plots/12_variance_reduction.png)
![Sequential monitoring](outputs/plots/16_sequential_monitoring.png)
![Multiple testing](outputs/plots/17_multiple_testing.png)

### Stage 3 - Bayesian: Beta-Binomial, hurdle-LogNormal RPE, hierarchical pooling

Open, CTOR, conversion and unsubscribe get Beta-Binomial posteriors (GPU Monte Carlo). RPE gets a **hurdle-LogNormal** posterior: P(book) ~ Beta, and log
booking value | book ~ Normal-Inverse-Gamma, so RPE = P(book) x E[value | book]. A Pyro model on the GPU pools stream x day-of-week x segment.

<!-- STAGE3_START -->
**Posterior P(aligned window better than the Thursday batch)** (Beta-Binomial; RPE from the hurdle-LogNormal model):

| Stream | open | CTOR | conversion | unsubscribe lower | RPE | RPE posterior mean, batch | RPE posterior mean, aligned |
|---|---|---|---|---|---|---|---|
| Leisure Stay Offers | 1.0000 | 1.0000 | 1.0000 | 0.9998 | 1.0000 | $5.49 | $14.93 |
| F&B and Spa local offers | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | $3.16 | $7.02 |
| Booking-recovery trigger | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | $9.64 | $48.88 |

| Trigger (<= 1h) multiple | Posterior mean | 95% HDI | P(> 3.3x) | P(> 3.2x) |
|---|---|---|---|---|
| RPE vs Leisure Wednesday | 3.32x | 2.51 - 4.19 | 0.49 | 0.59 |
| conversion vs Leisure Wednesday | 3.30x | 2.60 - 4.05 | 0.47 | 0.58 |
| RPE vs its own batch | 5.10x | 4.21 - 6.02 | 1.00 | 1.00 |
| conversion vs its own batch | 5.07x | 4.35 - 5.83 | 1.00 | 1.00 |

Pooled unsubscribe reduction in the aligned cells: posterior mean 56.3%, 95% HDI 44% - 68%, P(>= 58%) = 0.41.

* Trigger (lag<=1h) vs Leisure Wednesday - RPE multiple: posterior mean 3.32x, 95% HDI 2.51-4.19, P(>3.3x) = 0.49, P(>3.2x) = 0.59; conversion multiple 3.30x (HDI 2.60-4.05), P(>3.3x) = 0.47. The '>3.3x' headline is not established (about a coin flip on the calibrated data); 'about 3.3x' is what the data support.
* Pooled unsubscribe reduction in the aligned cells: posterior mean 56.3% (95% HDI 44%-68%), P(>= 58%) = 0.41.
* Posterior-predictive check: the hurdle-lognormal reproduces the observed mean RPE in every stream's peak and control cell (two-sided PPC p >= 0.05).
* Priors are weak (uniform Beta; NIG with 0.01 pseudo-observations), so posterior probabilities largely mirror the frequentist intervals; they add a graded answer to 'is the multiple > 3.3' rather than new information. Data are SIMULATED and calibrated to the brief's cell means.

**Hierarchical pooling over stream x day x segment (35 cells), RMSE vs the realised cell rate (percentage points):**

| Model | Open rate RMSE | Conversion RMSE |
|---|---|---|
| No pooling (raw cell) | 1.15 | 0.37 |
| Hierarchical (partial pooling) | 1.36 | 0.39 |
| Complete pooling within stream | 4.26 | 0.95 |
| Complete pooling, everything | 6.00 | 1.68 |

Partial pooling beats complete pooling by a wide margin but **not** the raw cell rates (cells hold 860-2,700 emails each, so the raw rate is already precise).

| Stream | P(best day) - open | P(best day) - conversion |
|---|---|---|
| Leisure Stay Offers | Wed 0.97, Tue 0.03 | Wed 0.98, Tue 0.02 |
| F&B and Spa local offers | Tue 0.72, Wed 0.28 | Wed 0.63, Tue 0.37 |
| Booking-recovery trigger | Tue 0.22, Wed 0.19 | Tue 0.24, Sat 0.21 |

* Open rate: RMSE vs truth (pp) hierarchical 1.357, no pooling 1.146, stream-level pooling 4.263, global pooling 5.995. Smallest third of cells (n <= 1306): hierarchical 1.860 vs no pooling 1.445. Hierarchical is 18% WORSE than no pooling overall and 29% WORSE on the smallest cells; it beats no pooling in: Booking-Recovery Trigger.
* Conversion: RMSE vs truth (pp) hierarchical 0.392, no pooling 0.374, stream-level pooling 0.953, global pooling 1.680. Smallest third of cells (n <= 1306): hierarchical 0.535 vs no pooling 0.470. Hierarchical is 5% WORSE than no pooling overall and 14% WORSE on the smallest cells; it beats no pooling in: Leisure Stay Offers, Booking-Recovery Trigger.
* With 860-2,700 treated emails per cell the raw cell rates are already precise (SE about 1 pp), so there is little noise to remove; the scoring target is the REALISED cell mean of p_open1 / p_conv1 (it includes each cell's random daypart mix and guest composition), which the raw rate tracks and a shared-structure model smooths away. Partial pooling therefore pays only where the day curve is flat (the trigger stream) and does not improve on no pooling elsewhere. Complete pooling is far worse everywhere. Reported as measured.
* Best day (open): Leisure Stay Offers Wednesday (P=0.97; true Wednesday, raw Wednesday); F&B and Spa Tuesday (P=0.72; true Tuesday, raw Tuesday); Booking-Recovery Trigger Tuesday (P=0.22; true Wednesday, raw Tuesday).
* Best day (conv): Leisure Stay Offers Wednesday (P=0.98; true Wednesday, raw Wednesday); F&B and Spa Wednesday (P=0.63; true Wednesday, raw Wednesday); Booking-Recovery Trigger Tuesday (P=0.24; true Sunday, raw Tuesday).
* Mean-field AutoNormal ignores posterior correlation between the group sds and the effects, so cell intervals can be slightly too narrow; the full-rank cross-check (AutoMultivariateNormal) is reported for the open-rate fit. RMSE is scored on one realised data set against the generator's cell means, so differences of a few percent are within noise.
* Segment mix differs across streams (Leisure 75/25, F&B 55/45, trigger single segment); 'day' for the trigger stream is the send day of its event-driven emails, which carries no real day-of-week effect (the generator gives the trigger no day shape), so its P(best day) should be near uniform.
<!-- STAGE3_END -->

![RPE posteriors](outputs/plots/19_rpe_posteriors.png)
![Hierarchical pooling](outputs/plots/18_hierarchical_pooling.png)

### Stage 4 - Contextual bandits: route each guest to a (campaign type, day, daypart / trigger lag)

60 actions: Leisure x 28 slots, F&B x 28 slots, and 4 trigger lags, with a per-segment eligibility mask. Policies - random, the Thursday batch, the
hindsight-best *fixed* window, LinUCB, linear Thompson sampling (per-arm and shared-parameter variants) and an MC-dropout neural bandit - are run on
identical contexts and reward draws, and scored on a disjoint holdout of guests with the simulator's expected RPE.

<!-- STAGE4_START -->
Holdout of 24,000 guests; 60,000 simulated sends to learn from; expected revenue per email of each policy's greedy decision:

| Policy | Holdout value / email | % of oracle-vs-Thursday gap | % of headroom over the best fixed window | Mean regret / email |
|---|---|---|---|---|
| Thursday 10:00 batch (arm 12) | $4.16 | 0% | -570% | $20.02 |
| Random eligible action | $6.68 | 13% | -486% | $17.35 |
| LinUCB | $19.65 | 77% | -53% | $6.93 |
| Linear Thompson | $18.86 | 73% | -80% | $8.44 |
| LinUCB (shared parameters) | $20.26 | 80% | -33% | $5.37 |
| Linear Thompson (shared parameters) | $19.68 | 77% | -52% | $6.79 |
| Neural bandit (MC-dropout) | $18.63 | 72% | -87% | $8.43 |
| Best fixed window per stream (hindsight, no personalisation) | $21.25 | 85% | 0% | $2.97 |
| Oracle (true best action per guest) | $24.25 | 100% | 100% | $0.00 |

The learner is chosen by online performance over the last 20% of rounds, not by the holdout. Per-guest headroom over the best fixed window is only $3.00 per email, against $17.09 for the population move off Thursday.

**Learning-budget sensitivity** (240,000 simulated sends):

| Policy | Holdout value at the headline budget | Holdout value, long run |
|---|---|---|
| Random eligible action | $6.68 | $6.68 |
| Thursday 10:00 batch (arm 12) | $4.16 | $4.16 |
| Best fixed window per stream (hindsight, no personalisation) | $21.25 | $21.25 |
| LinUCB | $19.65 | $20.59 |
| Linear Thompson | $18.86 | $21.14 |
| LinUCB (shared parameters) | $20.26 | $20.94 |
| Linear Thompson (shared parameters) | $19.68 | $21.39 |
| Neural bandit (MC-dropout) | $18.63 | $20.02 |
| Oracle (true best action per guest) | $24.25 | $24.25 |

Off-policy cross-check on the logged randomised emails: self-normalised IPW value $18.51 (95% CI $15.84-$21.76) vs the truth-surface value $20.43.

* Rewards are simulated from the truth surface: Bernoulli(conv) x booking value (mean-1 lognormal noise, sigma 0.5), so E[reward] = RPE; policies see only pre-campaign context and observed rewards.
* Baseline 'thursday_batch' = arm 12 (Leisure | Thu Morning) for every guest. 'wednesday_for_all' is the hindsight-best FIXED arm per native stream - the aligned window with no personalisation.
* Arm 12 is a LEISURE offer even for F&B-native and cart-abandoner guests, so it understates a native-stream Thursday batch: the 'thursday_native_stream' reference is $4.63 per email vs $4.16 (the Thursday gap is overstated by $0.47 per email - small, because Thursday is weak in every stream).
* Per-guest personalisation headroom (oracle vs wednesday_for_all) is $3.00 per email (14.1% of the Wednesday value) versus $17.09 for simply moving off Thursday: the guest tilt is modest by design.
* Learned policy (linucb_shared) captures 80.1% of the oracle-vs-Thursday gap and -33.2% of the oracle-vs-Wednesday headroom (holdout, expected RPE).
* The learner recovers little of the per-guest headroom beyond the Wednesday-for-all window: most of the value is the population-level move.
* The learned policy is WORSE than the best fixed Wednesday window on the holdout.
* Long-run sensitivity (240,000 rounds, same holdout): learners $20.02-$21.39 vs Wednesday-for-all $21.25 and oracle $24.25; linear_ts_shared reach or beat Wednesday-for-all (at 60,000 rounds the best learner had $20.26). The best learner ends $+0.14 vs Wednesday-for-all: with 4x the data the learners recover the population-level window but little or none of the $3.00 per-guest headroom above it.
<!-- STAGE4_END -->

![Bandit policies](outputs/plots/10_bandit_policies.png)
![Bandit slot choices](outputs/plots/11_bandit_slot_choices.png)

### Stage 5 - Survival: inbox decay and abandonment-recovery windows

Time-to-open is right-censored at 72 hours; a PyTorch-GPU Cox PH (Breslow) and a discrete-time hazard network describe the **inbox decay curve** by
daypart. For the recovery stream, time since abandonment to booking gives the **recovery window** by trigger lag (15 minutes, 1 hour, 4 hours, 24 hours).

<!-- STAGE5_START -->
**Inbox open-decay** (time to open, right-censored at 72 h; the median is among the emails that were opened):

| Stream | Group | Open rate | Median hours to open | Opens within 1h | within 4h | within 24h |
|---|---|---|---|---|---|---|
| Leisure Stay Offers | Control (Thu 10:00 batch) | 0.141 | 5.2 | 0.13 | 0.43 | 0.87 |
| Leisure Stay Offers | Treated Morning | 0.170 | 4.8 | 0.15 | 0.45 | 0.88 |
| Leisure Stay Offers | Treated Midday | 0.178 | 5.0 | 0.14 | 0.43 | 0.88 |
| Leisure Stay Offers | Treated Evening | 0.207 | 5.3 | 0.13 | 0.42 | 0.87 |
| Leisure Stay Offers | Treated Night | 0.166 | 12.0 | 0.00 | 0.06 | 0.81 |
| F&B and Spa local offers | Control (Thu 10:00 batch) | 0.175 | 3.0 | 0.21 | 0.58 | 0.93 |
| F&B and Spa local offers | Treated Morning | 0.211 | 3.2 | 0.19 | 0.55 | 0.93 |
| F&B and Spa local offers | Treated Midday | 0.216 | 3.0 | 0.20 | 0.58 | 0.93 |
| F&B and Spa local offers | Treated Evening | 0.208 | 3.0 | 0.23 | 0.58 | 0.94 |
| F&B and Spa local offers | Treated Night | 0.182 | 9.8 | 0.00 | 0.07 | 0.90 |
| Booking-recovery trigger | Control (Thu 10:00 batch) | 0.170 | 0.5 | 0.70 | 0.94 | 1.00 |
| Booking-recovery trigger | Treated Morning | 0.316 | 0.5 | 0.69 | 0.95 | 1.00 |
| Booking-recovery trigger | Treated Midday | 0.330 | 0.5 | 0.71 | 0.94 | 1.00 |
| Booking-recovery trigger | Treated Evening | 0.341 | 0.5 | 0.71 | 0.94 | 1.00 |
| Booking-recovery trigger | Treated Night | 0.265 | 9.2 | 0.00 | 0.05 | 1.00 |

GPU Cox PH held-out C-index 0.694; discrete-time hazard network 0.696. Hazard ratio of opening, STO vs batch: 1.46 (95% CI 1.40-1.52); night sends have a hazard ratio of 0.78 (the email waits for the morning).

**Abandonment-recovery windows** - pooled <= 1 hour trigger conversion **8.11%** (95% CI 7.5% - 8.7%) vs 1.60% for the Thursday batch = 5.1x; the trigger effect halves after about 2.6 hours of delay.

| Trigger lag | Conversion | 95% CI | Open rate | CTOR | RPE | x Thursday batch | Simulator truth (conversion) |
|---|---|---|---|---|---|---|---|
| 15 min | 8.69% | 0.078 - 0.096 | 39.2% | 28.3% | $49.18 | 5.43 | 8.26% |
| 60 min | 7.52% | 0.067 - 0.084 | 36.4% | 28.5% | $48.02 | 4.70 | 7.35% |
| 240 min | 3.65% | 0.031 - 0.043 | 27.0% | 21.3% | $22.83 | 2.28 | 3.75% |
| 1440 min | 2.88% | 0.024 - 0.035 | 21.6% | 15.2% | $15.83 | 1.80 | 2.56% |

Recommended trigger lag by decision-horizon band (model vs the simulator's truth):

| Band | Guests | Model-recommended lag (min) | Truth-best lag (min) |
|---|---|---|---|
| short (<= 7 d) | 3,809 | 15 | 15 |
| medium (8-30 d) | 16,060 | 15 | 15 |
| long (> 30 d) | 10,131 | 60 | 60 |

* Time-to-open is right-censored at 72 h and only 14-25% of emails are ever opened, so the Kaplan-Meier median is undefined (NaN); the median time-to-open is reported among openers and the half-life is the time to reach half of the eventual opens.
* Bookings are EMAIL-ATTRIBUTED (a booking within 7 days of an open). Organic bookings after an abandonment are not observed, so the batch arm's early recovery windows are ~0 mechanically (its email is sent ~86 h after abandonment).
* Proportional hazards is a convenience here: the open-decay shape differs by daypart (night sends wait for the morning) and the lag arms have different timing; the discrete-time hazard network is the non-proportional model.
<!-- STAGE5_END -->

![Inbox open decay](outputs/plots/13_inbox_open_decay.png)
![Abandonment recovery](outputs/plots/14_abandonment_recovery.png)
![Trigger lag decay](outputs/plots/05_trigger_lag_decay.png)

### Stage 6 - Causal ML and the fatigue / unsubscribe guardrail

Treatment is the randomised STO policy (`deployment_mode`); the target is the CATE on RPE, and secondarily on conversion and unsubscribe. S / T / X / R
meta-learners (GPU XGBoost, CatBoost-GPU for the T-learner, LightGBM, a ridge baseline), EconML `LinearDML` and `CausalForestDML`, and PyTorch-GPU `TARNet`
and `DragonNet` are compared with Qini curves on the *observed* revenue and against the simulator's true effects. A net-RPE policy trades incremental
revenue against unsubscribe cost.

<!-- STAGE6_START -->
True average effect of the randomised STO policy per email: pooled **$7.70** (trigger $23.51, F&B $2.68, Leisure $2.22); positive for 94% of guests. True ATE of the observed difference in means: $8.05 (SE 0.51).

| Model | Qini (observed revenue) | Spearman pooled | Spearman Leisure | Spearman F&B | Spearman trigger | Doubly-robust ATE [95% CI] | CI covers truth |
|---|---|---|---|---|---|---|---|
| Ridge S-learner | 1.596 | 0.80 | 0.69 | 0.67 | 0.83 | $8.16 [7.19, 9.13] | True |
| TARNet (PyTorch GPU) | 1.577 | 0.71 | 0.51 | 0.59 | 0.79 | $8.10 [7.14, 9.06] | True |
| DragonNet (PyTorch GPU) | 1.572 | 0.68 | 0.48 | 0.57 | 0.78 | $8.10 [7.14, 9.06] | True |
| S-learner (XGBoost GPU) | 1.536 | 0.73 | 0.66 | 0.69 | 0.83 | $8.17 [7.20, 9.14] | True |
| EconML CausalForestDML | 1.504 | 0.70 | 0.44 | 0.52 | 0.86 | $8.16 [7.19, 9.12] | True |
| X-learner (XGBoost GPU) | 1.494 | 0.72 | 0.59 | 0.57 | 0.82 | $8.19 [7.22, 9.16] | True |
| X-learner (LightGBM) | 1.463 | 0.72 | 0.59 | 0.58 | 0.81 | $8.16 [7.20, 9.13] | True |
| T-learner (XGBoost GPU) | 1.393 | 0.63 | 0.45 | 0.48 | 0.78 | $8.23 [7.26, 9.19] | True |
| T-learner (CatBoost GPU) | 1.381 | 0.73 | 0.61 | 0.57 | 0.86 | $8.18 [7.21, 9.14] | True |
| R-learner (XGBoost GPU) | 1.365 | 0.64 | 0.49 | 0.44 | 0.73 | $8.17 [7.20, 9.14] | True |
| EconML LinearDML | 1.313 | 0.50 | 0.21 | 0.38 | 0.75 | $8.20 [7.24, 9.17] | True |
| T-learner (LightGBM) | 1.258 | 0.61 | 0.43 | 0.48 | 0.75 | $8.19 [7.23, 9.16] | True |

The streams differ ~15x in revenue scale, so the pooled correlations are inflated by between-stream differences; judge ranking skill by the within-stream Spearman and Qini.

* SIMULATED data. Treatment = randomised STO policy vs the Thursday batch; the CATE averages over the random send slot (cate_rpe_true). Truth columns are used for scoring only.
* Revenue is zero-inflated and heavy-tailed (1-4% of emails book, bookings run to ~$5k): individual CATEs are noisy and observed Qini / uplift@k carry wide standard errors - read them with the se fields.
* The three streams differ ~15x in revenue scale; the pooled correlation is inflated by between-stream differences, so judge ranking skill by the within-stream Spearman / Qini.

* SIMULATED data; DML targets the effect of the randomised STO policy on revenue per email (cate_rpe_true), averaged over the slot draw.
* Within-stream Spearman vs truth - LinearDML: Leisure 0.21, F&B 0.38, trigger 0.75; CausalForestDML: 0.44, 0.52, 0.86.
* Each fit uses <= 20000 rows (forests do not scale linearly), i.e. 40-80% of a stream's training folds, so the forests are expected to lag the boosted meta-learners that use every training row.
* ate_dr (inside each model block) is the doubly-robust CI from out-of-fold predictions on all rows; econml_ate is EconML's own inference from one fit on the subsample (wider; the forest pooled CI ignores covariance between streams).

* SIMULATED data; the networks target the effect of the randomised STO policy on revenue per email (cate_rpe_true).
* Pooled observed Qini - TARNet 1.577, DragonNet 1.572 vs the best meta-learner linear_s 1.596 (paired-bootstrap sd of that difference for TARNet: 0.015); Pearson with the true CATE 0.87 / 0.87 vs 0.81.  The nets are competitive with the best meta-learner, not clearly better, and DragonNet's targeted regularisation adds nothing measurable here (the propensity is the known constant 0.5).
* Early stopping uses factual validation loss on 10% of each training fold; 3 folds x 1 seed, so the nets carry seed noise a larger ensemble would reduce.

**EconML average effects** (the packages' own intervals - not the doubly-robust ones above):

| Model | Scope | ATE | 95% CI | True ATE | Covers |
|---|---|---|---|---|---|
| EconML LinearDML | pooled | $10.20 | 7.87 - 12.52 | $7.70 | False |
| EconML LinearDML | Leisure_Stay_Offer | $6.64 | 3.08 - 10.20 | $2.22 | False |
| EconML LinearDML | FnB_Spa_Local_Offer | $1.38 | -0.41 - 3.16 | $2.68 | True |
| EconML LinearDML | Booking_Recovery_Trigger | $27.88 | 21.10 - 34.65 | $23.51 | True |
| EconML CausalForestDML | Leisure_Stay_Offer | $2.67 | -8.76 - 14.10 | $2.22 | True |
| EconML CausalForestDML | FnB_Spa_Local_Offer | $2.47 | -2.99 - 7.93 | $2.68 | True |
| EconML CausalForestDML | Booking_Recovery_Trigger | $24.34 | 5.77 - 42.91 | $23.51 | True |
| EconML CausalForestDML | pooled | $8.02 | 1.13 - 14.92 | $7.70 | True |

**Net-RPE policy** - net value of an STO send vs holding to the batch = margin (0.6) x incremental RPE - unsubscribe CATE x LTV loss ($85.0) - send cost; value per 1,000 emails relative to sending everyone (truth-based, and from held-out randomised data by IPW):

| Policy | Share sent | Gain vs send-everyone, truth ($ / 1,000) | Gain, held-out IPW ($ / 1,000) [95% CI] | Unsubscribes avoided / 1,000 |
|---|---|---|---|---|
| send_everyone | 100.0% | -0.0 | 0.0 [0, 0] | 0.00 |
| top30_uplift | 30.0% | -1226.7 | -1179.3 [-1428, -930] | -1.27 |
| top50_uplift | 50.0% | -589.2 | -613.5 [-792, -435] | -0.92 |
| top70_uplift | 70.0% | -258.5 | -285.6 [-410, -162] | -0.58 |
| top90_uplift | 90.0% | -64.4 | -54.0 [-127, 19] | -0.20 |
| net_rpe_optimal | 69.9% | -128.7 | -99.5 [-207, 8] | -0.61 |
| fatigue_aware | 69.4% | -129.6 | -95.0 [-203, 13] | -0.61 |
| net_value_optimal | 72.0% | -113.7 | -104.7 [-210, 0] | -0.55 |
| net_rpe_optimal_shrunk | 85.5% | -68.7 | -43.5 [-129, 42] | -0.31 |
| fatigue_aware_shrunk | 85.4% | -68.7 | -43.5 [-129, 42] | -0.31 |
| net_value_optimal_shrunk | 88.7% | -53.1 | -86.9 [-160, -14] | -0.24 |
| oracle | 95.6% | 50.7 | -46.6 [-190, 97] | -0.05 |

**Sleeping dogs** (guests whose unsubscribe risk an STO send raises): 8.2% of guests, 4.4% of them net-negative to send to. Detection against the true sleeping dogs:

| Rule | Flagged share | Precision | Recall | F1 |
|---|---|---|---|---|
| Model fatigue flag | 3.2% | 0.37 | 0.14 | 0.20 |
| Top decile of unsubscribe CATE | 10.0% | 0.40 | 0.49 | 0.44 |
| Unsubscribe CATE > 0 | 17.4% | 0.30 | 0.64 | 0.41 |
| Reference only: contacts >= 6 (knows the simulator's threshold) | 22.9% | 0.32 | 0.89 | 0.47 |

* SIMULATED data and ASSUMED economics (margin_rate, unsub_ltv_loss_usd, send_cost_usd in the config); net value is vs the Thursday batch.
* The STO effect is positive for 94% of guests by design, so sending to everyone is already near-optimal: the ORACLE policy (true effects) adds only 51 USD per 1000 emails over send-everyone (1.1% of its 4778), almost all of it in Leisure.
* Estimated policies vs send-everyone - net_value_optimal (raw CATEs): -114 USD/1000 (truth), -105 [-210, +0] (held-out IPW), sends 72%; shrunk: -53 USD/1000 (truth), -87 [-160, -14] (held-out IPW), sends 89%; fatigue_aware (raw): -130 USD/1000 (truth), -95 [-203, +13] (held-out IPW), sends 69%; shrunk: -69 USD/1000 (truth), -44 [-129, +42] (held-out IPW), sends 85%.
* Individual revenue CATEs are too noisy to identify the few guests whose effect is below zero, so thresholding them at zero holds back many guests who would have paid; a policy that gains over send-everyone would need a much sharper CATE than the data supports.
* suppression_budget: every budget tried loses vs send-everyone (truth) - even holding back only the lowest 1% of each stream by estimated net value costs -14 USD/1000 - i.e. the guests the model ranks lowest are not, on average, guests who are worth less than the batch.
* The IPW gain intervals are wide because revenue is zero-inflated (1-4% of emails book); treat the truth-based values as the cleaner read and the IPW values as the model-free sanity check.
* tau_unsub (logit_s) is a weak signal: pooled Spearman 0.40 with the true unsubscribe CATE (unsubscribes are ~0.6-0.9% of sends); it ranks true sleeping dogs better (pooled AUC 0.83) than it thresholds them - see sleeping_dogs.detection.  Its observed calibration slope is 0.20 +- 0.25, i.e. not identifiable from the randomised data, so the 'shrunk' unsubscribe CATE (and with it fatigue_aware_shrunk) is unstable.
* Top-k% policies are chosen within each stream by tau_rpe alone; they throw away positive-effect guests, so they trail send-everyone whenever the effect is positive for most guests.
<!-- STAGE6_END -->

![Unsubscribe guardrail](outputs/plots/06_unsubscribe_guardrail.png)
![Qini curves](outputs/plots/20_qini_curves.png)
![CATE models](outputs/plots/21_cate_model_comparison.png)
![Fatigue policy](outputs/plots/22_fatigue_policy.png)

## 6. FastAPI serving layer

`uvicorn api.main:app --port 8000` (Swagger UI at `/docs`). The endpoint logic lives in plain functions that the dashboard also calls; the API process
never touches CUDA (serving models are CPU-only).

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness, loaded models, the hardware status recorded by the benchmark |
| `GET /presets`, `GET /benchmark` | HMA guest / campaign presets; the checked claims |
| `POST /analyze-schedule` | reads out a send window vs the Thursday batch: SRM, open / CTOR / conversion / RPE / unsubscribe tests, benchmark check, verdict |
| `POST /optimize-send-time` | best (day, daypart) slot for a guest - or the best trigger lag for an abandoner - with the 7 x 4 surface |
| `POST /predict-uplift` | per-guest uplift on RPE, conversion and unsubscribe, net value, and the send / hold action |

![Swagger overview](outputs/screenshots/01_fastapi_swagger_overview.png)
![analyze-schedule](outputs/screenshots/01b_swagger_analyze_schedule.png)
![optimize-send-time](outputs/screenshots/01c_swagger_optimize_send_time.png)
![predict-uplift](outputs/screenshots/01d_swagger_predict_uplift.png)

## 7. Streamlit dashboard

`streamlit run app/streamlit_app.py` - six tabs: Executive Readout, **STO Scheduler Simulator** (guest presets, the best slot, the 7 x 4 surface, an email
preview and a campaign read-out), Temporal Explorer, Statistics Deep-Dive, Bandits & Survival, Causal ML & Fatigue Policy.

![Executive readout](outputs/screenshots/02_streamlit_executive_readout.png)
![Fly-in leisure planner](outputs/screenshots/03a_simulator_fly_in_leisure_planner.png)
![Local diner](outputs/screenshots/03b_simulator_local_diner.png)
![Spa enthusiast](outputs/screenshots/03c_simulator_spa_enthusiast.png)
![Cart abandoner](outputs/screenshots/03d_simulator_cart_abandoner.png)
![Over-mailed local guest](outputs/screenshots/03e_simulator_overmailed_local.png)
![Temporal explorer](outputs/screenshots/04_streamlit_temporal_explorer.png)
![Statistics deep-dive](outputs/screenshots/05_streamlit_statistics_deep_dive.png)
![Bandits and survival](outputs/screenshots/06_streamlit_bandits_survival.png)
![Causal ML and fatigue policy](outputs/screenshots/07_streamlit_causal_ml_fatigue_policy.png)

## 8. Hardware acceleration

Every stage module calls `log_acceleration_status` and records what it ran on. PyTorch with CUDA is the GPU array backend, XGBoost uses
`tree_method="hist", device="cuda"`, CatBoost `task_type="GPU"` (T-learner only: about 1.5 s fixed setup per fit), LightGBM stays on CPU. **cuML and CuPy
are not installable on Windows**, so K-Means, GMM and the autoencoder are written in torch; `FORCE_CPU=1` runs the whole pipeline on torch-CPU. Serving
models are CPU-only (a CUDA XGBoost booster inside a FastAPI worker thread crashes on Windows at shutdown).

<!-- ACCEL_START -->
CUDA **ON** - NVIDIA GeForce RTX 3090 (25.8 GB); torch 2.15.0+cu132; cupy=no, cuml=no, xgboost=yes, lightgbm=yes, catboost=yes

Per-stage wall-clock on the run that produced this README (seconds): temporal_clusters 12.2, frequentist_tests 0.4, variance_reduction 5.1, sequential 11.1, multiple_testing 0.2, bayesian 1, bayesian_hierarchical 54.5, send_window_scorer 27, bandits 65.7, survival 11.6, meta_learners 72.4, dml_forests 24.2, deep_uplift 11.1, fatigue_policy 3.2, serving 12.5
<!-- ACCEL_END -->

## 9. Reproduce

```bash
pip install -r requirements.txt          # install the CUDA build of torch first; then: playwright install chromium
python run_all.py                        # generate data -> 6 stages -> tests -> screenshots -> README
python run_all.py --n 20000 --skip-tests # smaller in-memory run
python data/synthetic_generator.py       # data + the calibration report only
python -m pytest tests -q                # the test-suite
```

`--n` is a smoke test of the machinery (it was run on the CPU with `FORCE_CPU=1`: all stages complete, every calibration cell still hits its target). It
**overwrites** `outputs/` with the reduced sample's results, and at 20,000 emails several statistical claims legitimately *fail* (a thinner Wednesday margin,
a noisier A/A peeking study, BH's false-discovery proportion a little above 5%) - the claim thresholds are meant for the full 120,000-email dataset.

```text
config/experiment_config.yaml   targets, shapes, assumptions, GPU flags
data/synthetic_generator.py     GPU generator, exact integer-count calibration
src/domain.py, src/presets.py   levels, slot / arm indexing, design matrix, HMA presets
src/utils/                      gpu_backend (CUDA detection), metrics (open, CTOR, conversion, RPE, SRM, cells)
src/temporal/                   horizon_clusterer, send_window_scorer          (Stage 1)
src/frequentist/                hypothesis_tests, variance_reduction, sequential_testing, multiple_testing   (Stage 2)
src/bayesian/                   rpe_bayesian, hierarchical_schedule            (Stage 3)
src/bandits/                    contextual_bandits                             (Stage 4)
src/survival/                   engagement_hazard                              (Stage 5)
src/causal_ml/                  meta_learners, dml_and_forests, deep_uplift, fatigue_policy, serving   (Stage 6)
src/evaluation/                 benchmark_runner, visualizer
api/, app/, scripts/, tests/    FastAPI, Streamlit, Playwright capture + README injection, pytest
outputs/                        results_summary.json, plots/ (300 DPI), screenshots/, models/
```

## 10. What this data cannot tell you

* The aligned-cell figures *are* the brief's, by construction. What the simulation can show is whether the **machinery** (the tests, intervals,
  corrections, bandit, hazard and uplift models) recovers a known structure, and how much statistical evidence a campaign of this size would provide.
* The brief's "> 3.3x on conversion and RPE" for the trigger holds against every Thursday batch, but against the best scheduled windows it is at
  best marginal (see the claims table). The "> 12% CTOR" for F&B midweek is a point estimate whose interval includes 12%.
* Several control-arm rates (F&B open / conversion, every trigger-batch rate, unsubscribe baselines) are assumed, so any multiple that has one of them
  in a denominator inherits that assumption.
* The guest-specific tilt of the best slot is deliberately modest (the oracle's per-guest headroom over the best fixed window is small), so the
  learned policies mostly recover the *population* move off Thursday, which a hand-picked "Wednesday" rule also captures.
* Recovery bookings are email-attributed; organic returns after an abandonment are not simulated.
