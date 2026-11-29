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
  R --> D["Streamlit dashboard<br/>7 tabs incl. STO Scheduler Simulator<br/>and End-to-End Flow"]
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

`streamlit run app/streamlit_app.py` - seven tabs: Executive Readout, **STO Scheduler Simulator** (guest presets, the best slot, the 7 x 4 surface, an email
preview and a campaign read-out), Temporal Explorer, Statistics Deep-Dive, Bandits & Survival, Causal ML & Fatigue Policy, and the **End-to-End Flow**
(section 8).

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

## 8. End-to-end flow

Dashboard tab 7 (`src/flow.py`, CPU-only, rebuilt here from the same module so the README and the tab always agree) follows the programme from one email to the
experiment-wide verdict. **Flow A** traces six real simulated emails - two per stream - through the programme: guest, CRM profile, horizon cluster, send plan,
delivery and time-to-open, open, click, booking, the unsubscribe guardrail, the causal-uplift model, revenue and the simulator's ground truth. **Flow B** pushes six
send windows - an aligned and a contrasting one per stream - through 13 analysis stages to a ship / hold decision. Overall and per-stage metrics come first.

<!-- FLOW_START -->
### Overall experiment metrics

| Metric | Thursday 10:00 batch | Aligned window | Whole randomised arm | Change |
|---|---|---|---|---|
| Leisure Stay Offers: emails | 25,000 | 3,572 | 25,000 | aligned window = Wednesday |
| Leisure Stay Offers: open rate | 14.10% | 22.82% | 18.02% | +8.7 pts (1.62x) |
| Leisure Stay Offers: CTOR (clicks / opens) | 9.79% | 16.81% | 12.39% | +7.0 pts (1.72x) |
| Leisure Stay Offers: conversion rate | 0.92% | 2.46% | 1.43% | 2.68x |
| Leisure Stay Offers: revenue per email (RPE) | $5.45 | $14.80 | $8.86 | 2.72x ($9.35 per email) |
| Leisure Stay Offers: unsubscribe rate | 0.900% | 0.364% | 0.620% | -60% in the window (-31% whole arm) |
| Leisure Stay Offers: booking value | $592.39 | $600.75 | $618.60 |  |
| Leisure Stay Offers: incremental revenue | n/a | $33,398 | n/a | 15.4 extra bookings / 5.4 unsubscribes avoided per 1,000 |
| F&B and Spa: emails | 20,000 | 5,716 | 20,000 | aligned window = Tue + Wed |
| F&B and Spa: open rate | 17.50% | 24.60% | 20.45% | +7.1 pts (1.41x) |
| F&B and Spa: CTOR (clicks / opens) | 7.40% | 12.73% | 10.20% | +5.3 pts (1.72x) |
| F&B and Spa: conversion rate | 1.41% | 3.10% | 2.06% | 2.20x |
| F&B and Spa: revenue per email (RPE) | $3.15 | $6.90 | $4.78 | 2.19x ($3.75 per email) |
| F&B and Spa: unsubscribe rate | 0.950% | 0.402% | 0.760% | -58% in the window (-20% whole arm) |
| F&B and Spa: booking value | $223.40 | $222.83 | $232.07 |  |
| F&B and Spa: incremental revenue | n/a | $21,435 | n/a | 16.9 extra bookings / 5.5 unsubscribes avoided per 1,000 |
| Booking-Recovery Trigger: emails | 15,000 | 7,500 | 15,000 | aligned window = trigger 15 + 60 min |
| Booking-Recovery Trigger: open rate | 17.00% | 37.80% | 31.05% | +20.8 pts (2.22x) |
| Booking-Recovery Trigger: CTOR (clicks / opens) | 10.98% | 28.40% | 24.57% | +17.4 pts (2.59x) |
| Booking-Recovery Trigger: conversion rate | 1.60% | 8.11% | 5.69% | 5.07x |
| Booking-Recovery Trigger: revenue per email (RPE) | $9.60 | $48.60 | $33.96 | 5.06x ($39.00 per email) |
| Booking-Recovery Trigger: unsubscribe rate | 0.700% | 0.293% | 0.520% | -58% in the window (-26% whole arm) |
| Booking-Recovery Trigger: booking value | $600.00 | $599.51 | $597.26 |  |
| Booking-Recovery Trigger: incremental revenue | n/a | $292,500 | n/a | 65.1 extra bookings / 4.1 unsubscribes avoided per 1,000 |
| All aligned cells: unsubscribe rate | n/a | 0.345% | n/a | -58.3% vs 0.828% (58 unsubscribes) |

### Metrics produced at each analysis stage (whole experiment)

| Stage | Leisure Stay Offers | F&B and Spa | Booking-Recovery Trigger | Verdict |
|---|---|---|---|---|
| 1 Data & randomisation | 50,000 emails; SRM p = 1.00 | 40,000 emails; SRM p = 1.00 | 30,000 emails; SRM p = 1.00 | balanced 50/50 per stream; slots / lags uniformly randomised |
| 2 Horizon clusters | Long-horizon fly-in planner holds 72% of the stream | Short-window local holds 77% of the stream | Mid-horizon holds 36% of the stream | k = 4 kmeans_gpu clusters; ARI vs segment 0.28 |
| 3 Send plan | top-1 slot hit 52%, regret 1.5 pts | top-1 slot hit 29%, regret 1.8 pts | trigger-lag model recommends short: 15m, medium: 15m, long: 60m | ranks the 28 slots far better than chance; best day Wednesday |
| 4 Frequentist | RPE 5.45 -> 14.80, p 5e-07; CTOR p 6e-07 | RPE 3.15 -> 6.90, p 3e-09; CTOR p 8e-08 | RPE 9.60 -> 48.60, p 2e-58; CTOR p 7e-62 | all aligned windows significant; F&B CTOR > 12% only as a point estimate |
| 5 Variance reduction | CUPED 4.4% / CUPAC 4.4% / both 5.1% | CUPED 7.3% / CUPAC 5.4% / both 7.2% | CUPED 7.3% / CUPAC 7.5% / both 8.1% | modest: pre-period covariates say little about a 2-8% outcome |
| 6 Sequential | mSPRT day 9, OBF day 10, naive day 4 | mSPRT day 7, OBF day 8, naive day 4 | mSPRT day 1, OBF day 3, naive day 1 | A/A false positives: naive 19% vs mSPRT 1.9% |
| 7 Multiplicity | 16 of 28 cells BH-rejected | 11 of 28 cells BH-rejected | 28 of 28 cells BH-rejected | BH false-discovery proportion 0.00 over 84 cells |
| 8 Bayesian | P(RPE better) 1.000; P(open better) 1.000 | P(RPE better) 1.000; P(open better) 1.000 | P(RPE better) 1.000; P(open better) 1.000 | trigger vs Leisure Wednesday: P(RPE multiple > 3.3x) = 0.49 |
| 9 Hierarchical | P(best day) Wed 0.97, Tue 0.03 | P(best day) Tue 0.72, Wed 0.28 | no weekday curve (max P(best) 0.22) | finds the best day, but partial pooling is not better than raw cell rates |
| 10 Bandit value | holdout $/email: Thursday 6.30, learner 12.17, oracle 16.92 | holdout $/email: Thursday 1.64, learner 9.63, oracle 11.92 | holdout $/email: Thursday 4.01, learner 47.15, oracle 52.15 | the learner finds the population move; per-guest headroom over a fixed window is small |
| 11 Survival | median hours to open: Morning 4.8, Evening 5.3, Night 12.0 | median hours to open: Morning 3.2, Evening 3.0, Night 9.8 | recovery by 24 h: 0.2% batch vs 8.3% at a 15-min trigger | Cox C-index 0.694; the recovery window closes within hours |
| 12 Causal ML | best linear_s: Spearman 0.69; DR ATE 3.50 vs true 2.22 | best linear_s: Spearman 0.67; DR ATE 1.67 vs true 2.68 | best x_xgb: Spearman 0.82; DR ATE 24.49 vs true 23.51 | heterogeneity ranked well; the average effect is estimated less well per stream |
| 12 Fatigue policy | oracle gain +117 $/1,000 vs send-all; sleeping dogs 5.8% | oracle gain +5 $/1,000 vs send-all; sleeping dogs 10.4% | oracle gain +0 $/1,000 vs send-all; sleeping dogs 9.4% | no estimated policy beats sending to everyone |

<img src="outputs/screenshots/08a_streamlit_flow_overview.png" width="900">

### Flow A: email journeys (6 real simulated emails, 2 per stream)

Each box carries the step and this email's value; the table gives the detail beside the population rate of the same cell (same stream, arm and send day or trigger lag). Green = healthy / reached, red = no outcome, an unsubscribe, or a send that is not at the model's best slot, grey = not applicable. The emails are drawn at random (fixed seed) from the emails matching each path, so the red steps are real misses, not staged ones.

**Leisure Stay Offer, intent-aligned: a fly-in Destination planner gets the email on a Wednesday, opens, clicks and books**  
*email #50363 - intent-aligned - Leisure Stay Offers - Destination Leisure Planner*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>aligned"]:::ok
    n1["CRM profile<br/>2 emails / 30 d"]:::ok
    n2["Horizon cluster (Stage 1)<br/>Long-horizon fly-in planner"]:::ok
    n3["Send plan (Stages 1, 4)<br/>Wed Morning (best Wed Midday)"]:::ok
    n4["Delivery &amp; time to open (Stage 5)<br/>3.8 h"]:::ok
    n5["Opened<br/>yes"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>yes"]:::ok
    n7["Booked (conversion)<br/>yes"]:::ok
    n8["Unsubscribe guardrail<br/>stayed"]:::ok
    n9["Causal uplift (Stage 6)<br/>$3.05, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$512.91"]:::ok
    n11["Ground truth (simulation)<br/>$15.76 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | Leisure Stay Offers email #50363 to a Destination Leisure Planner (887 miles away, decision horizon 120 days); intent-aligned: randomised slot Wednesday 10:00 (Morning) | 3,572 emails in this cell |
| CRM profile | yes | historical open 30.5%, CTOR 18.8%, pre-campaign RPE $51.55, 2 emails in 30 days, usually opens Saturday morning | cell median: open 17.5%, 3 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Long-horizon fly-in planner (53 d horizon, 717 mi) (Long-horizon fly-in planner); timing cluster: Sun morning openers | 71% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | yes | model's best slot for this guest (highest expected open x CTOR): Wed Midday (open 26.7%, CTOR 12.8%); this email: Wed Morning (open 27.3%, CTOR 11.7%); the uniform batch would use Thu Morning (open 19.0%, CTOR 6.9%) | cell: expected open (model) 21.6%, observed 22.8% |
| Delivery & time to open (Stage 5) | yes | delivered Wednesday 10:00 (Morning); opened 3.8 hours after delivery | cell: median 7.0 h to open; 8% of opens within 1 h, 88% within 24 h |
| Opened | yes | opened the email | open rate 22.8% in this cell (Thursday batch 14.1%) |
| Clicked | yes | clicked through | CTOR 16.8% in this cell (Thursday batch 9.8%) |
| Booked (conversion) | yes | booked within 7 days of the open, 22 hours after delivery | conversion 2.46% in this cell (Thursday batch 0.92%) |
| Unsubscribe guardrail | yes | stayed on the list | 0.364% unsubscribe in this cell (Thursday batch 0.900%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $3.05 on RPE, unsubscribe uplift -0.34 pts, net value $2.12 -> STO_send (band $1.38 to $2.69; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $3.26; true cell mean $2.14 |
| Revenue (RPE) | yes | booking value $512.91 (this email's revenue-per-email contribution; the cell averages $14.80) | RPE $14.80 in this cell vs $5.45 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $11.08 vs under this STO slot $26.84 vs the best action for this guest $26.84 (Leisure \| Wed Morning); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO no | cell mean true effect $5.47 per email |

**Leisure Stay Offer, Thursday batch: the same kind of guest gets the 10:00 batch, does not book - and would have booked in a Wednesday window**  
*email #51779 - Thursday batch - Leisure Stay Offers - Destination Leisure Planner*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>Thursday batch"]:::ok
    n1["CRM profile<br/>2 emails / 30 d"]:::ok
    n2["Horizon cluster (Stage 1)<br/>Long-horizon fly-in planner"]:::ok
    n3["Send plan (Stages 1, 4)<br/>Thu Morning (best Wed Evening)"]:::bad
    n4["Delivery &amp; time to open (Stage 5)<br/>never"]:::bad
    n5["Opened<br/>no"]:::bad
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>n/a"]:::bad
    n7["Booked (conversion)<br/>no"]:::bad
    n8["Unsubscribe guardrail<br/>stayed"]:::ok
    n9["Causal uplift (Stage 6)<br/>$4.14, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$0.00"]:::bad
    n11["Ground truth (simulation)<br/>$10.34 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | Leisure Stay Offers email #51779 to a Destination Leisure Planner (544 miles away, decision horizon 46 days); control: the uniform Thursday 10:00 batch | 25,000 emails in this cell |
| CRM profile | yes | historical open 33.7%, CTOR 16.9%, pre-campaign RPE $75.01, 2 emails in 30 days, usually opens Monday morning | cell median: open 17.4%, 3 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Long-horizon fly-in planner (53 d horizon, 717 mi) (Long-horizon fly-in planner); timing cluster: Tue morning openers | 71% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | no | model's best slot for this guest (highest expected open x CTOR): Wed Evening (open 30.8%, CTOR 11.8%); this email: Thu Morning (open 21.3%, CTOR 6.9%); the uniform batch would use Thu Morning (open 21.3%, CTOR 6.9%) | cell: expected open (model) 14.3%, observed 14.1% |
| Delivery & time to open (Stage 5) | no | delivered Thursday 10:00 (Morning); never opened within the 72-hour window | cell: median 5.2 h to open; 13% of opens within 1 h, 87% within 24 h |
| Opened | no | did not open | open rate 14.1% in this cell (Thursday batch 14.1%) |
| Clicked | no | not reached (never opened) | CTOR 9.8% in this cell (Thursday batch 9.8%) |
| Booked (conversion) | no | no booking within 7 days of the open | conversion 0.92% in this cell (Thursday batch 0.92%) |
| Unsubscribe guardrail | yes | stayed on the list | 0.900% unsubscribe in this cell (Thursday batch 0.900%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $4.14 on RPE, unsubscribe uplift -0.50 pts, net value $2.90 -> STO_send (band $2.64 to $3.56; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $3.38; true cell mean $2.21 |
| Revenue (RPE) | no | no booking, $0 (the cell averages $5.45 per email; the Thursday batch of this stream $5.45) | RPE $5.45 in this cell vs $5.45 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $8.69 vs under this STO slot $19.03 vs the best action for this guest $20.35 (Leisure \| Wed Evening); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO no | cell mean true effect $2.17 per email |

<img src="outputs/screenshots/08b_streamlit_flow_a_leisure.png" width="900">

**F&B and Spa, intent-aligned: a local drive-market diner gets a Tuesday offer, opens, clicks and books a table**  
*email #36316 - intent-aligned - F&B and Spa - Local Drive Market Guest*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>aligned"]:::ok
    n1["CRM profile<br/>5 emails / 30 d"]:::ok
    n2["Horizon cluster (Stage 1)<br/>Short-window local"]:::ok
    n3["Send plan (Stages 1, 4)<br/>Tue Evening (best Wed Midday)"]:::bad
    n4["Delivery &amp; time to open (Stage 5)<br/>33.1 h"]:::ok
    n5["Opened<br/>yes"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>yes"]:::ok
    n7["Booked (conversion)<br/>yes"]:::ok
    n8["Unsubscribe guardrail<br/>stayed"]:::ok
    n9["Causal uplift (Stage 6)<br/>$1.41, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$152.26"]:::ok
    n11["Ground truth (simulation)<br/>$7.41 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | F&B and Spa email #36316 to a Local Drive Market Guest (39 miles away, decision horizon 6 days); intent-aligned: randomised slot Tuesday 19:00 (Evening) | 2,860 emails in this cell |
| CRM profile | yes | historical open 24.5%, CTOR 25.3%, pre-campaign RPE $23.46, 5 emails in 30 days, usually opens Monday morning | cell median: open 17.2%, 4 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Short-window local (8 d horizon, 69 mi) (Short-window local); timing cluster: Tue morning openers | 78% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | no | model's best slot for this guest (highest expected open x CTOR): Wed Midday (open 37.5%, CTOR 10.9%); this email: Tue Evening (open 34.2%, CTOR 9.0%); the uniform batch would use Thu Morning (open 27.4%, CTOR 6.1%) | cell: expected open (model) 25.2%, observed 24.9% |
| Delivery & time to open (Stage 5) | yes | delivered Tuesday 19:00 (Evening); opened 33.1 hours after delivery | cell: median 4.5 h to open; 17% of opens within 1 h, 94% within 24 h |
| Opened | yes | opened the email | open rate 24.9% in this cell (Thursday batch 17.5%) |
| Clicked | yes | clicked through | CTOR 12.6% in this cell (Thursday batch 7.4%) |
| Booked (conversion) | yes | booked within 7 days of the open, 35 hours after delivery | conversion 3.01% in this cell (Thursday batch 1.41%) |
| Unsubscribe guardrail | yes | stayed on the list | 0.455% unsubscribe in this cell (Thursday batch 0.950%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $1.41 on RPE, unsubscribe uplift -0.31 pts, net value $1.11 -> STO_send (band $0.47 to $1.91; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $1.68; true cell mean $2.66 |
| Revenue (RPE) | yes | booking value $152.26 (this email's revenue-per-email contribution; the cell averages $6.53) | RPE $6.53 in this cell vs $3.15 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $10.72 vs under this STO slot $18.14 vs the best action for this guest $35.59 (F&B-Spa \| Wed Morning); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO no | cell mean true effect $5.62 per email |

**F&B and Spa, fatigue: an over-mailed local guest (8+ emails in 30 days) unsubscribes - the 'sleeping dog' the fatigue guardrail watches for**  
*email #45117 - intent-aligned - F&B and Spa - Local Drive Market Guest*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>aligned"]:::ok
    n1["CRM profile<br/>8 emails / 30 d"]:::bad
    n2["Horizon cluster (Stage 1)<br/>Mid-horizon"]:::ok
    n3["Send plan (Stages 1, 4)<br/>Tue Evening (best Wed Midday)"]:::bad
    n4["Delivery &amp; time to open (Stage 5)<br/>14 min"]:::ok
    n5["Opened<br/>yes"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>yes"]:::ok
    n7["Booked (conversion)<br/>yes"]:::ok
    n8["Unsubscribe guardrail<br/>unsubscribed"]:::bad
    n9["Causal uplift (Stage 6)<br/>$2.12, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$151.09"]:::ok
    n11["Ground truth (simulation)<br/>$4.65 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | F&B and Spa email #45117 to a Local Drive Market Guest (13 miles away, decision horizon 5 days); intent-aligned: randomised slot Tuesday 19:00 (Evening) | 2,860 emails in this cell |
| CRM profile | no | historical open 51.2%, CTOR 46.7%, pre-campaign RPE $3.62, 8 emails in 30 days (over-mailed), usually opens Saturday night | cell median: open 17.2%, 4 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Mid-horizon (35 d horizon, 482 mi) (Mid-horizon); timing cluster: Sun night openers | 12% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | no | model's best slot for this guest (highest expected open x CTOR): Wed Midday (open 51.7%, CTOR 10.9%); this email: Tue Evening (open 47.9%, CTOR 9.0%); the uniform batch would use Thu Morning (open 36.1%, CTOR 6.1%) | cell: expected open (model) 25.2%, observed 24.9% |
| Delivery & time to open (Stage 5) | yes | delivered Tuesday 19:00 (Evening); opened 14 minutes after delivery | cell: median 4.5 h to open; 17% of opens within 1 h, 94% within 24 h |
| Opened | yes | opened the email | open rate 24.9% in this cell (Thursday batch 17.5%) |
| Clicked | yes | clicked through | CTOR 12.6% in this cell (Thursday batch 7.4%) |
| Booked (conversion) | yes | booked within 7 days of the open, 40 hours after delivery | conversion 3.01% in this cell (Thursday batch 1.41%) |
| Unsubscribe guardrail | no | UNSUBSCRIBED | 0.455% unsubscribe in this cell (Thursday batch 0.950%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $2.12 on RPE, unsubscribe uplift +0.61 pts, net value $0.75 -> STO_send (band -$0.39 to $1.49; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $1.68; true cell mean $2.66 |
| Revenue (RPE) | yes | booking value $151.09 (this email's revenue-per-email contribution; the cell averages $6.53) | RPE $6.53 in this cell vs $3.15 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $2.18 vs under this STO slot $6.83 vs the best action for this guest $9.52 (F&B-Spa \| Wed Midday); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO yes | cell mean true effect $5.62 per email |

<img src="outputs/screenshots/08c_streamlit_flow_a_fnb.png" width="900">

**Booking recovery, trigger: a high-intent cart abandoner gets an email 15 minutes after abandoning, opens within minutes and books**  
*email #23550 - intent-aligned - Booking-Recovery Trigger - High Intent Cart Abandoner*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>aligned"]:::ok
    n1["CRM profile<br/>2 emails / 30 d"]:::ok
    n2["Horizon cluster (Stage 1)<br/>Short-window local"]:::ok
    n3["Send plan (Stages 1, 4)<br/>trigger at 15 min"]:::ok
    n4["Delivery &amp; time to open (Stage 5)<br/>14 min"]:::ok
    n5["Opened<br/>yes"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>yes"]:::ok
    n7["Booked (conversion)<br/>yes"]:::ok
    n8["Unsubscribe guardrail<br/>stayed"]:::ok
    n9["Causal uplift (Stage 6)<br/>$12.90, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$256.53"]:::ok
    n11["Ground truth (simulation)<br/>$6.17 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | Booking-Recovery Trigger email #23550 to a High Intent Cart Abandoner (27 miles away, decision horizon 18 days); intent-aligned: event trigger 15 min after abandonment | 3,750 emails in this cell |
| CRM profile | yes | historical open 15.1%, CTOR 15.1%, pre-campaign RPE $2.69, 2 emails in 30 days, usually opens Sunday night, cart $345 | cell median: open 20.2%, 5 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Short-window local (8 d horizon, 69 mi) (Short-window local); timing cluster: Sun night openers | 11% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | yes | hazard-lag model recommends a 15-minute trigger for a medium-horizon guest (18 days); sent 15 minutes after abandonment | cell: median abandonment-to-send gap 15 min |
| Delivery & time to open (Stage 5) | yes | delivered Monday 17:00 (Evening); opened 14 minutes after delivery | cell: median 0.7 h to open; 56% of opens within 1 h, 100% within 24 h |
| Opened | yes | opened the email | open rate 39.2% in this cell (Thursday batch 17.0%) |
| Clicked | yes | clicked through | CTOR 28.3% in this cell (Thursday batch 11.0%) |
| Booked (conversion) | yes | booked within 7 days of the open, 12 hours after delivery | conversion 8.69% in this cell (Thursday batch 1.60%) |
| Unsubscribe guardrail | yes | stayed on the list | 0.320% unsubscribe in this cell (Thursday batch 0.700%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $12.90 on RPE, unsubscribe uplift -0.15 pts, net value $7.86 -> STO_send (band $4.77 to $10.70; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $26.03; true cell mean $23.98 |
| Revenue (RPE) | yes | booking value $256.53 (this email's revenue-per-email contribution; the cell averages $49.18) | RPE $49.18 in this cell vs $9.60 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $0.36 vs under this STO slot $6.53 vs the best action for this guest $6.53 (Trigger \| 15m after abandonment); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO no | cell mean true effect $40.49 per email |

**Booking recovery, Thursday batch: the abandoner's recovery email goes out days later; no booking - a trigger would have recovered it**  
*email #66203 - Thursday batch - Booking-Recovery Trigger - High Intent Cart Abandoner*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["Guest &amp; campaign<br/>Thursday batch"]:::ok
    n1["CRM profile<br/>5 emails / 30 d"]:::ok
    n2["Horizon cluster (Stage 1)<br/>Mid-horizon"]:::ok
    n3["Send plan (Stages 1, 4)<br/>batch, +164 h"]:::bad
    n4["Delivery &amp; time to open (Stage 5)<br/>11 min"]:::ok
    n5["Opened<br/>yes"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["Clicked<br/>no"]:::bad
    n7["Booked (conversion)<br/>no"]:::bad
    n8["Unsubscribe guardrail<br/>stayed"]:::ok
    n9["Causal uplift (Stage 6)<br/>$48.58, STO_send"]:::ok
    n10["Revenue (RPE)<br/>$0.00"]:::bad
    n11["Ground truth (simulation)<br/>$108.33 per email"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  row0 --> row1
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | OK | This email | Population rate (same cell) |
|---|---|---|---|
| Guest & campaign | yes | Booking-Recovery Trigger email #66203 to a High Intent Cart Abandoner (1273 miles away, decision horizon 53 days); control: the uniform Thursday 10:00 batch | 15,000 emails in this cell |
| CRM profile | yes | historical open 26.9%, CTOR 36.9%, pre-campaign RPE $117.02, 5 emails in 30 days, usually opens Sunday morning, cart $771 | cell median: open 20.0%, 5 emails / 30 d |
| Horizon cluster (Stage 1) | yes | Mid-horizon (35 d horizon, 482 mi) (Mid-horizon); timing cluster: Sun morning openers | 24% of this cell sits in the same horizon cluster |
| Send plan (Stages 1, 4) | no | hazard-lag model recommends a 60-minute trigger; instead the recovery email waits for the next Thursday 10:00 batch, 164 hours (6.8 days) after abandonment | cell: median abandonment-to-send gap 86 h |
| Delivery & time to open (Stage 5) | yes | delivered Thursday 10:00 (Morning); opened 11 minutes after delivery | cell: median 0.5 h to open; 70% of opens within 1 h, 100% within 24 h |
| Opened | yes | opened the email | open rate 17.0% in this cell (Thursday batch 17.0%) |
| Clicked | no | did not click | CTOR 11.0% in this cell (Thursday batch 11.0%) |
| Booked (conversion) | no | no booking within 7 days of the open | conversion 1.60% in this cell (Thursday batch 1.60%) |
| Unsubscribe guardrail | yes | stayed on the list | 0.700% unsubscribe in this cell (Thursday batch 0.700%) |
| Causal uplift (Stage 6) | yes | serving model: STO uplift $48.58 on RPE, unsubscribe uplift -0.24 pts, net value $29.35 -> STO_send (band $26.43 to $33.86; the model estimates the AVERAGE randomised-policy effect, not a specific slot) | cell mean predicted uplift $23.68; true cell mean $23.56 |
| Revenue (RPE) | no | no booking, $0 (the cell averages $9.60 per email; the Thursday batch of this stream $9.60) | RPE $9.60 in this cell vs $9.60 for the Thursday batch |
| Ground truth (simulation) | yes | expected RPE under the batch $23.35 vs under this STO slot $131.67 vs the best action for this guest $162.53 (Trigger \| 15m after abandonment); counterfactual outcomes: batch no booking / STO books; unsubscribe batch no / STO no | cell mean true effect $23.49 per email |

<img src="outputs/screenshots/08d_streamlit_flow_a_trigger.png" width="900">

### Flow B: analysis pipeline (6 scenarios, 2 per stream)

A whole send window goes through thirteen analysis stages - the six pipeline stages and their sub-methods - and every box carries the headline metric its method produced (green = supports shipping, red = does not, grey = not applicable). Window-level numbers are computed on that window and its own Thursday-batch control with the same estimators as the benchmark; stream-level reference rows sit beside them. Each stream has an aligned window and a contrasting one.

**Leisure Stay Offer - Wednesday window, Destination planners (fly-in, long horizon)**  
*Leisure Stay Offers - window: Wednesday*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>2,688 aligned vs 18,797 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Long-horizon fly-in planner: 76%"]:::ok
    n2["3 Send plan<br/>model open 20.2% vs Thursday 12.2%"]:::ok
    n3["4 Frequentist<br/>RPE $3.60 -&gt; $11.10 (p 3.4e-05)"]:::ok
    n4["5 Variance reduction<br/>CUPED CI width -1.2%"]:::ok
    n5["6 Sequential<br/>mSPRT day 11 / OBF day 11"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>4 of 4 cells rejected by BH"]:::ok
    n7["8 Bayesian<br/>P(RPE better) = 100.0%"]:::ok
    n8["9 Hierarchical<br/>P(best day) = 0.97"]:::ok
    n9["10 Bandit value<br/>expected RPE $3.84 -&gt; $8.01 (oracle $11.01)"]:::ok
    n10["11 Survival<br/>opened within 24 h: 10.3% -&gt; 17.9%"]:::ok
    n11["12 Causal uplift<br/>uplift $2.88/email, net $1.93"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>SHIP: +$4,951 net value per 1,000"]:::ok
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | Leisure Stay Offers: Wednesday, segments Destination Leisure Planner |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 2,688 / 18,797 |
| 1 Data & randomisation | Stream SRM (50,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 14.3% under uniform slot allocation) | 14.3% (binomial p = 0.99) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.019 / 0.005 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Long-horizon fly-in planner (53 d horizon, 717 mi) 76%, Mid-horizon (35 d horizon, 482 mi) 16%, Mid-horizon (29 d horizon, 473 mi) 8% |
| 2 Horizon clusters | Mean decision horizon / distance | 61 days / 776 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun night openers 19%, Mon night openers 18% |
| 2 Horizon clusters | Guest segments in the cell | Destination Leisure Planner 100% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Model: expected open rate at the window's slots | 20.19% |
| 3 Send plan | Model: expected open rate at Thursday 10:00 (same guests) | 12.16% |
| 3 Send plan | Observed open rate in the window / Thursday-batch control | 20.57% / 12.08% |
| 3 Send plan | Model's best day for these guests | Wednesday (20.2% expected open) |
| 3 Send plan | Leisure Stay Offers surface accuracy: top-1 / top-3 slot hit, regret vs best | 0.52 / 0.82, 1.53 pts |
| 4 Frequentist | Open rate C -> T | 12.08% -> 20.57% (z-test p 3.2e-34) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 8.99% -> 15.73%; difference +6.75 pts, 95% CI +3.49 to +10.00 (p 4.9e-05) |
| 4 Frequentist | Conversion rate C -> T | 0.65% -> 1.90% (2.90x, p 1.8e-11) |
| 4 Frequentist | Unsubscribe rate C -> T | 0.867% -> 0.335% (p 0.004) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $3.60 -> $11.10; difference $7.50, 95% CI $3.95 to $11.06 (p 3.4e-05) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | $4.34 to $11.00 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | $7.50 -> $7.48 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $1.188 -> $1.173 |
| 5 Variance reduction | Cell CI width shrink | 1.2% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.145 |
| 5 Variance reduction | Leisure Stay Offers stream variance reduction: CUPED / CUPAC / both | 4.4% / 4.4% / 5.1% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | day 11 / day 11 / day 4 |
| 6 Sequential | Day-21 always-valid p | 0.001 |
| 6 Sequential | Day-21 z | 4.14 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells in this window | 4 (day x daypart) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 4 / 4 / 4 / 4 of 4 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 9.0e-29 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +8.7 pts (simulator truth +9.5) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 1.0000 / 1.0000 / 0.9990 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 1.0000 |
| 8 Bayesian | RPE posterior median, batch -> window | $3.65 -> $11.25 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 3.08x [2.10x, 4.48x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 123 / 51 |
| 9 Hierarchical | Open rate by day: raw -> hierarchical (truth, audit) | Wed 22.9% -> 22.5% (23.6%) |
| 9 Hierarchical | Shrinkage factor (share of the day's raw deviation kept) | Wed 0.07 |
| 9 Hierarchical | Posterior P(best day of the week) for the window's day(s) | 0.97 |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $3.84 / $8.01 / $11.01 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 35% -> 73% |
| 10 Bandit value | Leisure Stay Offers holdout value: Thursday / best learner / best fixed window / oracle | $6.30 / $12.17 / $13.32 / $16.92 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Median hours to open (openers): batch -> window | 5.4 -> 7.7 |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, window | 8% / 32% / 87% |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, batch | 12% / 42% / 86% |
| 11 Survival | Emails opened within 24 h of delivery: batch -> window | 10.3% -> 17.9% |
| 11 Survival | Cox PH hazard ratio of opening, STO vs batch (all streams) | 1.46 (held-out C-index 0.694) |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $2.88 / -0.24 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $1.93, 100% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $2.88 vs $1.51 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | $7.50 / $4.17 |
| 12 Causal uplift | Leisure Stay Offers best CATE model by Qini / within-stream Spearman vs truth | linear_s / 0.69 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $3.60 -> $11.10 (+209%) |
| 13 Decision | Incremental revenue per 1,000 emails | $7,504 |
| 13 Decision | Incremental bookings per 1,000 emails | +12.4 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 8.7 -> 3.3 (-5.3); one-sided p(rise) = 1.00 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $4,951 |
| 13 Decision | Decision | SHIP: send this window; the stream's best aligned window earns $14.80 per email, so this window leaves $3.70 per email on the table |

**Leisure Stay Offer - a Thursday slot, all guests (no real change)**  
*Leisure Stay Offers - window: Thursday*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>3,572 aligned vs 25,000 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Long-horizon fly-in planner: 72%"]:::ok
    n2["3 Send plan<br/>model open 14.5% vs Thursday 14.0%"]:::ok
    n3["4 Frequentist<br/>RPE $5.45 -&gt; $4.69 (p 0.454)"]:::bad
    n4["5 Variance reduction<br/>CUPED CI width -1.5%"]:::ok
    n5["6 Sequential<br/>mSPRT not reached in 21 days / OBF not reached in 21 days"]:::bad
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>0 of 4 cells rejected by BH"]:::bad
    n7["8 Bayesian<br/>P(RPE better) = 28.7%"]:::bad
    n8["9 Hierarchical<br/>P(best day) = 0.00"]:::bad
    n9["10 Bandit value<br/>expected RPE $6.29 -&gt; $6.15 (oracle $16.66)"]:::bad
    n10["11 Survival<br/>opened within 24 h: 12.2% -&gt; 12.2%"]:::bad
    n11["12 Causal uplift<br/>uplift $3.27/email, net $2.20"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>HOLD: -$364 net value per 1,000"]:::bad
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | Leisure Stay Offers: Thursday |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 3,572 / 25,000 |
| 1 Data & randomisation | Stream SRM (50,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 14.3% under uniform slot allocation) | 14.3% (binomial p = 0.99) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.013 / 0.001 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Long-horizon fly-in planner (53 d horizon, 717 mi) 72%, Mid-horizon (35 d horizon, 482 mi) 19%, Mid-horizon (29 d horizon, 473 mi) 8% |
| 2 Horizon clusters | Mean decision horizon / distance | 55 days / 715 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun morning openers 21%, Sun night openers 20% |
| 2 Horizon clusters | Guest segments in the cell | Destination Leisure Planner 75%, Repeat Resort VIP 25% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Model: expected open rate at the window's slots | 14.54% |
| 3 Send plan | Model: expected open rate at Thursday 10:00 (same guests) | 14.04% |
| 3 Send plan | Observed open rate in the window / Thursday-batch control | 14.39% / 14.10% |
| 3 Send plan | Model's best day for these guests | Wednesday (22.2% expected open) |
| 3 Send plan | Leisure Stay Offers surface accuracy: top-1 / top-3 slot hit, regret vs best | 0.52 / 0.82, 1.53 pts |
| 4 Frequentist | Open rate C -> T | 14.10% -> 14.39% (z-test p 0.642) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 9.79% -> 8.17%; difference -1.62 pts, 95% CI -4.18 to +0.95 (p 0.217) |
| 4 Frequentist | Conversion rate C -> T | 0.92% -> 0.84% (0.91x, p 0.637) |
| 4 Frequentist | Unsubscribe rate C -> T | 0.900% -> 0.784% (p 0.488) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $5.45 -> $4.69; difference -$0.76, 95% CI -$2.76 to $1.23 (p 0.454) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | -$2.62 to $1.41 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | -$0.76 -> -$0.72 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $1.161 -> $1.144 |
| 5 Variance reduction | Cell CI width shrink | 1.5% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.162 |
| 5 Variance reduction | Leisure Stay Offers stream variance reduction: CUPED / CUPAC / both | 4.4% / 4.4% / 5.1% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | not reached in 21 days / not reached in 21 days / not reached in 21 days |
| 6 Sequential | Day-21 always-valid p | 0.616 |
| 6 Sequential | Day-21 z | -0.75 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells in this window | 4 (day x daypart) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 0 / 0 / 0 / 0 of 4 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 0.170 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +0.3 pts (simulator truth +0.0) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 0.6847 / 0.3496 / 0.7296 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 0.2873 |
| 8 Bayesian | RPE posterior median, batch -> window | $5.48 -> $4.86 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 0.89x [0.57x, 1.35x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 230 / 30 |
| 9 Hierarchical | Open rate by day: raw -> hierarchical (truth, audit) | Thu 14.4% -> 14.6% (14.1%) |
| 9 Hierarchical | Shrinkage factor (share of the day's raw deviation kept) | Thu 0.04 |
| 9 Hierarchical | Posterior P(best day of the week) for the window's day(s) | 0.00 |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $6.29 / $6.15 / $16.66 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 38% -> 37% |
| 10 Bandit value | Leisure Stay Offers holdout value: Thursday / best learner / best fixed window / oracle | $6.30 / $12.17 / $13.32 / $16.92 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Median hours to open (openers): batch -> window | 5.2 -> 7.3 |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, window | 10% / 33% / 85% |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, batch | 13% / 43% / 87% |
| 11 Survival | Emails opened within 24 h of delivery: batch -> window | 12.2% -> 12.2% |
| 11 Survival | Cox PH hazard ratio of opening, STO vs batch (all streams) | 1.46 (held-out C-index 0.694) |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $3.27 / -0.28 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $2.20, 100% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $3.27 vs $2.15 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | -$0.76 / -$0.15 |
| 12 Causal uplift | Leisure Stay Offers best CATE model by Qini / within-stream Spearman vs truth | linear_s / 0.69 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $5.45 -> $4.69 (-14%) |
| 13 Decision | Incremental revenue per 1,000 emails | $-764 |
| 13 Decision | Incremental bookings per 1,000 emails | -0.8 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 9.0 -> 7.8 (-1.2); one-sided p(rise) = 0.76 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $-364 |
| 13 Decision | Decision | HOLD: no significant lift in revenue per email (p 0.454); no incremental net value - keep these guests on the current schedule or move them to a better window |

<img src="outputs/screenshots/08e_streamlit_flow_b_leisure.png" width="900">

**F&B and Spa - Tuesday + Wednesday window, Local drive-market guests**  
*F&B and Spa - window: Tuesday, Wednesday*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>3,106 aligned vs 11,060 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Short-window local: 82%"]:::ok
    n2["3 Send plan<br/>model open 22.3% vs Thursday 16.4%"]:::ok
    n3["4 Frequentist<br/>RPE $2.84 -&gt; $4.48 (p 0.011)"]:::ok
    n4["5 Variance reduction<br/>CUPED CI width -2.0%"]:::ok
    n5["6 Sequential<br/>mSPRT not reached in 21 days / OBF day 17"]:::bad
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>7 of 8 cells rejected by BH"]:::ok
    n7["8 Bayesian<br/>P(RPE better) = 99.7%"]:::ok
    n8["9 Hierarchical<br/>P(best day) = 1.00"]:::ok
    n9["10 Bandit value<br/>expected RPE $2.17 -&gt; $6.26 (oracle $9.11)"]:::ok
    n10["11 Survival<br/>opened within 24 h: 15.6% -&gt; 21.6%"]:::ok
    n11["12 Causal uplift<br/>uplift $0.97/email, net $0.70"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>SHIP: +$1,415 net value per 1,000"]:::ok
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | F&B and Spa: Tuesday, Wednesday, segments Local Drive Market Guest |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 3,106 / 11,060 |
| 1 Data & randomisation | Stream SRM (40,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 28.6% under uniform slot allocation) | 28.6% (binomial p = 0.98) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.008 / 0.037 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Short-window local (8 d horizon, 69 mi) 82%, Mid-horizon (35 d horizon, 482 mi) 9%, Mid-horizon (29 d horizon, 473 mi) 9% |
| 2 Horizon clusters | Mean decision horizon / distance | 6 days / 51 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun morning openers 29%, Sun night openers 22% |
| 2 Horizon clusters | Guest segments in the cell | Local Drive Market Guest 100% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Model: expected open rate at the window's slots | 22.28% |
| 3 Send plan | Model: expected open rate at Thursday 10:00 (same guests) | 16.36% |
| 3 Send plan | Observed open rate in the window / Thursday-batch control | 23.15% / 16.86% |
| 3 Send plan | Model's best day for these guests | Wednesday (22.8% expected open) |
| 3 Send plan | F&B and Spa surface accuracy: top-1 / top-3 slot hit, regret vs best | 0.29 / 0.68, 1.81 pts |
| 4 Frequentist | Open rate C -> T | 16.86% -> 23.15% (z-test p 1.1e-15) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 7.18% -> 12.66%; difference +5.47 pts, 95% CI +2.77 to +8.17 (p 7.1e-05) |
| 4 Frequentist | Conversion rate C -> T | 1.32% -> 2.41% (1.83x, p 1.4e-05) |
| 4 Frequentist | Unsubscribe rate C -> T | 0.995% -> 0.483% (p 0.007) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $2.84 -> $4.48; difference $1.64, 95% CI $0.37 to $2.91 (p 0.011) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | $0.42 to $2.85 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | $1.64 -> $1.85 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $0.611 -> $0.598 |
| 5 Variance reduction | Cell CI width shrink | 2.0% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.191 |
| 5 Variance reduction | F&B and Spa stream variance reduction: CUPED / CUPAC / both | 7.3% / 5.4% / 7.2% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | not reached in 21 days / day 17 / day 14 |
| 6 Sequential | Day-21 always-valid p | 0.191 |
| 6 Sequential | Day-21 z | 2.53 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells in this window | 8 (day x daypart) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 8 / 7 / 7 / 7 of 8 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 3.6e-13 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +7.1 pts (simulator truth +8.5) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 1.0000 / 1.0000 / 0.9972 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 0.9969 |
| 8 Bayesian | RPE posterior median, batch -> window | $2.88 -> $4.59 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 1.59x [1.14x, 2.22x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 146 / 75 |
| 9 Hierarchical | Open rate by day: raw -> hierarchical (truth, audit) | Tue 24.9% -> 24.6% (26.1%); Wed 24.2% -> 23.9% (25.9%) |
| 9 Hierarchical | Shrinkage factor (share of the day's raw deviation kept) | Tue 0.08, Wed 0.08 |
| 9 Hierarchical | Posterior P(best day of the week) for the window's day(s) | 1.00 |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $2.17 / $6.26 / $9.11 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 24% -> 69% |
| 10 Bandit value | F&B and Spa holdout value: Thursday / best learner / best fixed window / oracle | $1.64 / $9.63 / $10.63 / $11.92 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Median hours to open (openers): batch -> window | 3.2 -> 4.7 |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, window | 17% / 45% / 93% |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, batch | 19% / 57% / 93% |
| 11 Survival | Emails opened within 24 h of delivery: batch -> window | 15.6% -> 21.6% |
| 11 Survival | Cox PH hazard ratio of opening, STO vs batch (all streams) | 1.46 (held-out C-index 0.694) |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $0.97 / -0.14 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $0.70, 68% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $0.97 vs $1.91 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | $1.64 / $4.10 |
| 12 Causal uplift | F&B and Spa best CATE model by Qini / within-stream Spearman vs truth | linear_s / 0.67 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $2.84 -> $4.48 (+58%) |
| 13 Decision | Incremental revenue per 1,000 emails | $1,639 |
| 13 Decision | Incremental bookings per 1,000 emails | +10.9 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 9.9 -> 4.8 (-5.1); one-sided p(rise) = 1.00 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $1,415 |
| 13 Decision | Decision | SHIP: send this window; the stream's best aligned window earns $6.90 per email, so this window leaves $2.42 per email on the table |

**F&B and Spa - Friday window, all guests (a weak day)**  
*F&B and Spa - window: Friday*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>2,856 aligned vs 20,000 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Short-window local: 77%"]:::ok
    n2["3 Send plan<br/>model open 17.5% vs Thursday 17.3%"]:::ok
    n3["4 Frequentist<br/>RPE $3.15 -&gt; $3.56 (p 0.509)"]:::bad
    n4["5 Variance reduction<br/>CUPED CI width -2.7%"]:::ok
    n5["6 Sequential<br/>mSPRT not reached in 21 days / OBF not reached in 21 days"]:::bad
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>0 of 4 cells rejected by BH"]:::bad
    n7["8 Bayesian<br/>P(RPE better) = 79.0%"]:::bad
    n8["9 Hierarchical<br/>P(best day) = 0.00"]:::bad
    n9["10 Bandit value<br/>expected RPE $2.64 -&gt; $4.16 (oracle $11.61)"]:::bad
    n10["11 Survival<br/>opened within 24 h: 16.3% -&gt; 17.0%"]:::ok
    n11["12 Causal uplift<br/>uplift $1.55/email, net $1.09"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>HOLD: +$157 net value per 1,000"]:::bad
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | F&B and Spa: Friday |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 2,856 / 20,000 |
| 1 Data & randomisation | Stream SRM (40,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 14.3% under uniform slot allocation) | 14.3% (binomial p = 0.99) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.004 / 0.018 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Short-window local (8 d horizon, 69 mi) 77%, Mid-horizon (35 d horizon, 482 mi) 12%, Mid-horizon (29 d horizon, 473 mi) 9% |
| 2 Horizon clusters | Mean decision horizon / distance | 8 days / 68 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun morning openers 22%, Sun night openers 20% |
| 2 Horizon clusters | Guest segments in the cell | Local Drive Market Guest 55%, Spa Wellness Enthusiast 45% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Model: expected open rate at the window's slots | 17.55% |
| 3 Send plan | Model: expected open rate at Thursday 10:00 (same guests) | 17.28% |
| 3 Send plan | Observed open rate in the window / Thursday-batch control | 17.96% / 17.50% |
| 3 Send plan | Model's best day for these guests | Wednesday (24.8% expected open) |
| 3 Send plan | F&B and Spa surface accuracy: top-1 / top-3 slot hit, regret vs best | 0.29 / 0.68, 1.81 pts |
| 4 Frequentist | Open rate C -> T | 17.50% -> 17.96% (z-test p 0.544) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 7.40% -> 9.94%; difference +2.54 pts, 95% CI -0.19 to +5.27 (p 0.068) |
| 4 Frequentist | Conversion rate C -> T | 1.41% -> 1.65% (1.17x, p 0.323) |
| 4 Frequentist | Unsubscribe rate C -> T | 0.950% -> 1.050% (p 0.607) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $3.15 -> $3.56; difference $0.41, 95% CI -$0.81 to $1.63 (p 0.509) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | -$0.82 to $1.61 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | $0.41 -> $0.53 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $0.646 -> $0.629 |
| 5 Variance reduction | Cell CI width shrink | 2.7% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.225 |
| 5 Variance reduction | F&B and Spa stream variance reduction: CUPED / CUPAC / both | 7.3% / 5.4% / 7.2% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | not reached in 21 days / not reached in 21 days / not reached in 21 days |
| 6 Sequential | Day-21 always-valid p | 0.860 |
| 6 Sequential | Day-21 z | 0.66 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells in this window | 4 (day x daypart) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 0 / 0 / 0 / 0 of 4 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 0.164 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +0.5 pts (simulator truth +1.5) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 0.7327 / 0.8515 / 0.2725 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 0.7896 |
| 8 Bayesian | RPE posterior median, batch -> window | $3.16 -> $3.67 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 1.16x [0.81x, 1.65x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 282 / 47 |
| 9 Hierarchical | Open rate by day: raw -> hierarchical (truth, audit) | Fri 17.9% -> 18.1% (19.0%) |
| 9 Hierarchical | Shrinkage factor (share of the day's raw deviation kept) | Fri 0.06 |
| 9 Hierarchical | Posterior P(best day of the week) for the window's day(s) | 0.00 |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $2.64 / $4.16 / $11.61 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 23% -> 36% |
| 10 Bandit value | F&B and Spa holdout value: Thursday / best learner / best fixed window / oracle | $1.64 / $9.63 / $10.63 / $11.92 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Median hours to open (openers): batch -> window | 3.0 -> 4.6 |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, window | 15% / 47% / 95% |
| 11 Survival | Share of opens within 1 h / 4 h / 24 h, batch | 21% / 58% / 93% |
| 11 Survival | Emails opened within 24 h of delivery: batch -> window | 16.3% -> 17.0% |
| 11 Survival | Cox PH hazard ratio of opening, STO vs batch (all streams) | 1.46 (held-out C-index 0.694) |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $1.55 / -0.20 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $1.09, 78% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $1.55 vs $2.67 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | $0.41 / $1.52 |
| 12 Causal uplift | F&B and Spa best CATE model by Qini / within-stream Spearman vs truth | linear_s / 0.67 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $3.15 -> $3.56 (+13%) |
| 13 Decision | Incremental revenue per 1,000 emails | $410 |
| 13 Decision | Incremental bookings per 1,000 emails | +2.4 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 9.5 -> 10.5 (+1.0); one-sided p(rise) = 0.30 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $157 |
| 13 Decision | Decision | HOLD: no significant lift in revenue per email (p 0.509) - keep these guests on the current schedule or move them to a better window |

<img src="outputs/screenshots/08f_streamlit_flow_b_fnb.png" width="900">

**Booking recovery - trigger within 1 hour, short-horizon abandoners (<= 7 days)**  
*Booking-Recovery Trigger - window: 15 min, 60 min*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>943 aligned vs 1,945 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Mid-horizon: 35%"]:::na
    n2["3 Send plan<br/>model's lag for short-horizon guests: 15 min"]:::ok
    n3["4 Frequentist<br/>RPE $13.54 -&gt; $82.30 (p 1.2e-17)"]:::ok
    n4["5 Variance reduction<br/>CUPED CI width -3.3%"]:::ok
    n5["6 Sequential<br/>mSPRT day 6 / OBF day 6"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>28 of 28 cells rejected by BH"]:::ok
    n7["8 Bayesian<br/>P(RPE better) = 100.0%"]:::ok
    n8["9 Hierarchical<br/>no weekday curve (trigger)"]:::na
    n9["10 Bandit value<br/>expected RPE $12.01 -&gt; $82.94 (oracle $97.89)"]:::ok
    n10["11 Survival<br/>recovered within 24 h: 0.4% -&gt; 14.4%"]:::ok
    n11["12 Causal uplift<br/>uplift $33.94/email, net $20.52"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>SHIP: +$42,076 net value per 1,000"]:::ok
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | Booking-Recovery Trigger: 15 min, 60 min, decision horizon 1-7 days |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 943 / 1,945 |
| 1 Data & randomisation | Stream SRM (30,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 50.0% under uniform lag allocation) | 50.0% (binomial p = 1.00) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.023 / 0.045 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Mid-horizon (29 d horizon, 473 mi) 35%, Short-window local (8 d horizon, 69 mi) 35%, Mid-horizon (35 d horizon, 482 mi) 22% |
| 2 Horizon clusters | Mean decision horizon / distance | 5 days / 521 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun night openers 39%, Sun morning openers 36% |
| 2 Horizon clusters | Guest segments in the cell | High Intent Cart Abandoner 100% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Decision-horizon bands in the cell | short 100% |
| 3 Send plan | Hazard-model recommended lag by band | short: 15 min, medium: 15 min, long: 60 min |
| 3 Send plan | Simulator-truth best lag by band | short: 15 min, medium: 15 min, long: 60 min |
| 3 Send plan | Lag(s) in this window | 15 min, 60 min |
| 3 Send plan | Model-predicted conversion by lag (dominant band) | 15m 14.9%, 60m 11.1%, 240m 3.3%, 1440m 2.3% |
| 4 Frequentist | Open rate C -> T | 16.56% -> 48.04% (z-test p 1.1e-71) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 11.49% -> 30.02%; difference +18.53 pts, 95% CI +13.06 to +24.01 (p 3.3e-11) |
| 4 Frequentist | Conversion rate C -> T | 2.06% -> 15.06% (7.32x, p 1.9e-41) |
| 4 Frequentist | Unsubscribe rate C -> T | 1.080% -> 0.106% (p 0.005) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $13.54 -> $82.30; difference $68.75, 95% CI $53.00 to $84.51 (p 1.2e-17) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | $52.86 to $84.32 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | $68.75 -> $66.81 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $6.559 -> $6.345 |
| 5 Variance reduction | Cell CI width shrink | 3.3% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.252 |
| 5 Variance reduction | Booking-Recovery Trigger stream variance reduction: CUPED / CUPAC / both | 7.3% / 7.5% / 8.1% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | day 6 / day 6 / day 6 |
| 6 Sequential | Day-21 always-valid p | 2.7e-13 |
| 6 Sequential | Day-21 z | 8.55 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells of the stream (send slots, lags pooled) | 28 (day x daypart send slots) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 28 / 28 / 28 / 28 of 28 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 7.5e-43 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +14.3 pts (simulator truth +14.2) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 1.0000 / 1.0000 / 0.9987 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 1.0000 |
| 8 Bayesian | RPE posterior median, batch -> window | $13.52 -> $83.32 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 6.16x [4.12x, 9.31x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 40 / 142 |
| 9 Hierarchical | Day-of-week curve | flat: the trigger's timing effect is the lag, not the weekday (max P(best day) 0.22) |
| 9 Hierarchical | Posterior mean open rate by day | Mon 30.9%, Tue 31.1%, Wed 31.1%, Thu 31.0%, Fri 30.8%, Sat 31.0%, Sun 31.0% |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $12.01 / $82.94 / $97.89 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 12% -> 85% |
| 10 Bandit value | Booking-Recovery Trigger holdout value: Thursday / best learner / best fixed window / oracle | $4.01 / $47.15 / $47.88 / $52.15 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Abandoners recovered within 1 h / 4 h / 24 h / 72 h, batch | 0.0% / 0.0% / 0.4% / 0.7% |
| 11 Survival | Abandoners recovered within 1 h / 4 h / 24 h / 72 h, window | 0.5% / 4.6% / 14.4% / 15.1% |
| 11 Survival | Median abandonment-to-send gap: batch / window | 85.3 h / 0.25 h |
| 11 Survival | Pooled <= 1 h trigger conversion vs batch (stream) | 8.11% vs 1.60% (5.1x); effect half-life about 2.6 h |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $33.94 / -0.19 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $20.52, 100% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $33.94 vs $37.17 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | $68.75 / $70.94 |
| 12 Causal uplift | Booking-Recovery Trigger best CATE model by Qini / within-stream Spearman vs truth | x_xgb / 0.82 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $13.54 -> $82.30 (+508%) |
| 13 Decision | Incremental revenue per 1,000 emails | $68,754 |
| 13 Decision | Incremental bookings per 1,000 emails | +130.0 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 10.8 -> 1.1 (-9.7); one-sided p(rise) = 1.00 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $42,076 |
| 13 Decision | Decision | SHIP: send this window |

**Booking recovery - trigger 24 hours after abandonment (the window has closed)**  
*Booking-Recovery Trigger - window: 1440 min*

```mermaid
flowchart TB
  subgraph row0[" "]
    direction LR
    n0["1 Data &amp; randomisation<br/>3,750 aligned vs 15,000 batch emails"]:::ok
    n1["2 Horizon clusters<br/>Mid-horizon: 36%"]:::na
    n2["3 Send plan<br/>model's lag for medium-horizon guests: 15 min"]:::bad
    n3["4 Frequentist<br/>RPE $9.60 -&gt; $15.83 (p 0.001)"]:::ok
    n4["5 Variance reduction<br/>CUPED CI width -2.0%"]:::ok
    n5["6 Sequential<br/>mSPRT day 4 / OBF day 12"]:::ok
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
  end
  subgraph row1[" "]
    direction LR
    n6["7 Multiplicity<br/>28 of 28 cells rejected by BH"]:::ok
    n7["8 Bayesian<br/>P(RPE better) = 100.0%"]:::ok
    n8["9 Hierarchical<br/>no weekday curve (trigger)"]:::na
    n9["10 Bandit value<br/>expected RPE $8.53 -&gt; $14.95 (oracle $50.66)"]:::bad
    n10["11 Survival<br/>recovered within 24 h: 0.2% -&gt; 0.0%"]:::bad
    n11["12 Causal uplift<br/>uplift $23.28/email, net $14.12"]:::ok
    n6 --> n7
    n7 --> n8
    n8 --> n9
    n9 --> n10
    n10 --> n11
  end
  subgraph row2[" "]
    direction LR
    n12["13 Decision<br/>SHIP: +$3,649 net value per 1,000"]:::ok
  end
  row0 --> row1
  row1 --> row2
  style row0 fill:none,stroke:none
  style row1 fill:none,stroke:none
  style row2 fill:none,stroke:none
  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20
  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b
  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

| Stage | Metric | Value |
|---|---|---|
| 1 Data & randomisation | Window | Booking-Recovery Trigger: 1440 min |
| 1 Data & randomisation | Aligned / Thursday-batch emails | 3,750 / 15,000 |
| 1 Data & randomisation | Stream SRM (30,000 emails, planned 50/50) | p = 1.00 |
| 1 Data & randomisation | Share of the stream's treated emails in this window (expected 25.0% under uniform lag allocation) | 25.0% (binomial p = 1.00) |
| 1 Data & randomisation | Standardised mean difference, historical open rate / pre-campaign RPE | 0.023 / 0.027 (randomisation check) |
| 2 Horizon clusters | Horizon-cluster mix of the cell | Mid-horizon (29 d horizon, 473 mi) 36%, Long-horizon fly-in planner (53 d horizon, 717 mi) 30%, Mid-horizon (35 d horizon, 482 mi) 23% |
| 2 Horizon clusters | Mean decision horizon / distance | 30 days / 521 miles |
| 2 Horizon clusters | Timing-cluster mix (usual open day / daypart) | Sun night openers 21%, Sun morning openers 20% |
| 2 Horizon clusters | Guest segments in the cell | High Intent Cart Abandoner 100% |
| 2 Horizon clusters | Clustering: method / silhouette / ARI vs segment (evaluation only) | kmeans_gpu / 0.260 / 0.28 |
| 3 Send plan | Decision-horizon bands in the cell | medium 53%, long 34%, short 13% |
| 3 Send plan | Hazard-model recommended lag by band | short: 15 min, medium: 15 min, long: 60 min |
| 3 Send plan | Simulator-truth best lag by band | short: 15 min, medium: 15 min, long: 60 min |
| 3 Send plan | Lag(s) in this window | 1440 min |
| 3 Send plan | Model-predicted conversion by lag (dominant band) | 15m 8.9%, 60m 7.6%, 240m 3.8%, 1440m 3.0% |
| 4 Frequentist | Open rate C -> T | 17.00% -> 21.57% (z-test p 6.5e-11) |
| 4 Frequentist | CTOR (clicks / opens) C -> T, delta method | 10.98% -> 15.20%; difference +4.22 pts, 95% CI +1.47 to +6.98 (p 0.003) |
| 4 Frequentist | Conversion rate C -> T | 1.60% -> 2.88% (1.80x, p 2.1e-07) |
| 4 Frequentist | Unsubscribe rate C -> T | 0.700% -> 0.800% (p 0.517) |
| 4 Frequentist | Revenue per email C -> T (Welch) | $9.60 -> $15.83; difference $6.23, 95% CI $2.50 to $9.96 (p 0.001) |
| 4 Frequentist | Revenue per email difference, bootstrap percentile CI (1,000 resamples) | $2.51 to $10.21 |
| 5 Variance reduction | Cell effect on RPE, raw -> CUPED | $6.23 -> $6.81 |
| 5 Variance reduction | Cell SE, raw -> CUPED | $1.738 -> $1.704 |
| 5 Variance reduction | Cell CI width shrink | 2.0% |
| 5 Variance reduction | corr(pre-campaign RPE, RPE) in the cell | 0.181 |
| 5 Variance reduction | Booking-Recovery Trigger stream variance reduction: CUPED / CUPAC / both | 7.3% / 7.5% / 8.1% |
| 6 Sequential | RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop | day 4 / day 12 / day 2 |
| 6 Sequential | Day-21 always-valid p | 0.023 |
| 6 Sequential | Day-21 z | 3.27 |
| 6 Sequential | A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming | 18.6% / 1.9% / 6.1% (nominal 5%) |
| 7 Multiplicity | Cells of the stream (send slots, lags pooled) | 28 (day x daypart send slots) |
| 7 Multiplicity | Open-rate cells rejected: raw / Bonferroni / Holm / BH | 28 / 28 / 28 / 28 of 28 |
| 7 Multiplicity | Smallest BH-adjusted p in the window | 7.5e-43 |
| 7 Multiplicity | Mean observed open-rate lift of these cells | +14.3 pts (simulator truth +14.2) |
| 7 Multiplicity | All 84 cells, discoveries: none / Bonferroni / Holm / BH | 58 / 49 / 52 / 55 (BH false-discovery proportion 0.00) |
| 7 Multiplicity | Permutation null, false rejections per 84 tests: raw / BH | 4.2 / 0.07 |
| 8 Bayesian | P(window beats batch): open / conversion / unsubscribe lower | 1.0000 / 1.0000 / 0.2365 |
| 8 Bayesian | P(RPE better), hurdle-LogNormal posterior | 0.9999 |
| 8 Bayesian | RPE posterior median, batch -> window | $9.64 -> $15.97 |
| 8 Bayesian | RPE multiple: posterior median and 95% credible interval | 1.66x [1.27x, 2.16x] |
| 8 Bayesian | Bookings behind the posterior (batch / window) | 240 / 108 |
| 9 Hierarchical | Day-of-week curve | flat: the trigger's timing effect is the lag, not the weekday (max P(best day) 0.22) |
| 9 Hierarchical | Posterior mean open rate by day | Mon 30.9%, Tue 31.1%, Wed 31.1%, Thu 31.0%, Fri 30.8%, Sat 31.0%, Sun 31.0% |
| 9 Hierarchical | All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream | 1.15 / 1.36 / 4.26 |
| 10 Bandit value | Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit) | $8.53 / $14.95 / $50.66 |
| 10 Bandit value | Value capture of the oracle: batch -> window | 17% -> 30% |
| 10 Bandit value | Booking-Recovery Trigger holdout value: Thursday / best learner / best fixed window / oracle | $4.01 / $47.15 / $47.88 / $52.15 |
| 10 Bandit value | Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails) | 80% (the fixed best window: 85%) |
| 11 Survival | Abandoners recovered within 1 h / 4 h / 24 h / 72 h, batch | 0.0% / 0.0% / 0.2% / 0.6% |
| 11 Survival | Abandoners recovered within 1 h / 4 h / 24 h / 72 h, window | 0.0% / 0.0% / 0.0% / 2.9% |
| 11 Survival | Median abandonment-to-send gap: batch / window | 86.3 h / 24.00 h |
| 11 Survival | Pooled <= 1 h trigger conversion vs batch (stream) | 8.11% vs 1.60% (5.1x); effect half-life about 2.6 h |
| 12 Causal uplift | Serving model: mean uplift on RPE / unsubscribe uplift | $23.28 / -0.18 pts |
| 12 Causal uplift | Serving model: net value per email, share told to send | $14.12, 100% 'STO_send' |
| 12 Causal uplift | Effect of the RANDOMISED STO policy (model estimate vs simulator truth) | $23.28 vs $22.77 |
| 12 Causal uplift | Effect of THIS window: observed difference / simulator truth | $6.23 / $6.42 |
| 12 Causal uplift | Booking-Recovery Trigger best CATE model by Qini / within-stream Spearman vs truth | x_xgb / 0.82 |
| 12 Causal uplift | Note | the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job |
| 13 Decision | Revenue per email, batch -> window | $9.60 -> $15.83 (+65%) |
| 13 Decision | Incremental revenue per 1,000 emails | $6,230 |
| 13 Decision | Incremental bookings per 1,000 emails | +12.8 |
| 13 Decision | Unsubscribes per 1,000: batch -> window | 7.0 -> 8.0 (+1.0); one-sided p(rise) = 0.26 |
| 13 Decision | Net value per 1,000 (margin 60% x dRPE - unsubscribe LTV $85 x dUnsub - send cost) | $3,649 |
| 13 Decision | Decision | SHIP: send this window; the stream's best aligned window earns $48.60 per email, so this window leaves $32.77 per email on the table |

**Scenario scorecard**

| Scenario | Emails (window / batch) | Open C -> T | CTOR C -> T | Conv C -> T | RPE C -> T | RPE p | P(RPE better) | mSPRT day | BH cells | Pred uplift | True window effect | Net / 1k | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leisure Stay Offer - Wednesday window | 2,688 / 18,797 | 12.1% -> 20.6% | 9.0% -> 15.7% | 0.65% -> 1.90% | $3.60 -> $11.10 | 3.4e-05 | 1.00 | 11 | 4/4 | $2.88 | $4.17 | $4,951 | SHIP |
| Leisure Stay Offer - a Thursday slot | 3,572 / 25,000 | 14.1% -> 14.4% | 9.8% -> 8.2% | 0.92% -> 0.84% | $5.45 -> $4.69 | 0.454 | 0.29 | none | 0/4 | $3.27 | -$0.15 | $-364 | HOLD |
| F&B and Spa - Tuesday + Wednesday window | 3,106 / 11,060 | 16.9% -> 23.1% | 7.2% -> 12.7% | 1.32% -> 2.41% | $2.84 -> $4.48 | 0.011 | 1.00 | none | 7/8 | $0.97 | $4.10 | $1,415 | SHIP |
| F&B and Spa - Friday window | 2,856 / 20,000 | 17.5% -> 18.0% | 7.4% -> 9.9% | 1.41% -> 1.65% | $3.15 -> $3.56 | 0.509 | 0.79 | none | 0/4 | $1.55 | $1.52 | $157 | HOLD |
| Booking recovery - trigger within 1 hour | 943 / 1,945 | 16.6% -> 48.0% | 11.5% -> 30.0% | 2.06% -> 15.06% | $13.54 -> $82.30 | 1.2e-17 | 1.00 | 6 | 28/28 | $33.94 | $70.94 | $42,076 | SHIP |
| Booking recovery - trigger 24 hours after abandonment (the window has closed) | 3,750 / 15,000 | 17.0% -> 21.6% | 11.0% -> 15.2% | 1.60% -> 2.88% | $9.60 -> $15.83 | 0.001 | 1.00 | 4 | 28/28 | $23.28 | $6.42 | $3,649 | SHIP |

Pred uplift is the serving model's mean estimate of the *randomised-policy* effect - it cannot see which slot an email used - while 'True window effect' is the simulator's expected effect of that window (audit only). A Thursday or Friday slot is held because nothing in the data separates it from the batch; the 24-hour trigger is shipped because it still beats the batch, but it leaves most of the value of a trigger within the hour on the table.

<img src="outputs/screenshots/08g_streamlit_flow_b_trigger_scorecard.png" width="900">
<!-- FLOW_END -->

### Presentation deck

An end-to-end deck lives in `presentation/` (**281 slides**, PPTX + PDF): executive summary and table of contents; high-level end-to-end documentation; data and simulation design;
overall, flow-level and stage-level metrics; every model at every stage and compared across the flow; the Streamlit dashboard told as a scenario story (six email journeys and six
scenario pipelines); decision, risks and next steps; an appendix (full calibration and claims tables, configuration, tests, API examples); and a glossary with abbreviations and
domain definitions. Every number in it is read from `outputs/results_summary.json`, the data and `src/flow.py`, and the weaker findings (the 9 SHORTFALL claims) are shown as plainly as the strong ones.

- `presentation/HMA_Intent_Aligned_STO_End_to_End.pptx` and `.pdf`
- rebuild: `python presentation/capture_panels.py`, `python presentation/make_crops.py`, `python presentation/build_presentation.py` (the PDF export and the layout check use PowerPoint on Windows; use `--no-pdf` to skip the export, `--qa` for the layout check)

## 9. Hardware acceleration

Every stage module calls `log_acceleration_status` and records what it ran on. PyTorch with CUDA is the GPU array backend, XGBoost uses
`tree_method="hist", device="cuda"`, CatBoost `task_type="GPU"` (T-learner only: about 1.5 s fixed setup per fit), LightGBM stays on CPU. **cuML and CuPy
are not installable on Windows**, so K-Means, GMM and the autoencoder are written in torch; `FORCE_CPU=1` runs the whole pipeline on torch-CPU. Serving
models are CPU-only (a CUDA XGBoost booster inside a FastAPI worker thread crashes on Windows at shutdown).

<!-- ACCEL_START -->
CUDA **ON** - NVIDIA GeForce RTX 3090 (25.8 GB); torch 2.15.0+cu132; cupy=no, cuml=no, xgboost=yes, lightgbm=yes, catboost=yes

Per-stage wall-clock on the run that produced this README (seconds): temporal_clusters 12.2, frequentist_tests 0.4, variance_reduction 5.1, sequential 11.1, multiple_testing 0.2, bayesian 1, bayesian_hierarchical 54.5, send_window_scorer 27, bandits 65.7, survival 11.6, meta_learners 72.4, dml_forests 24.2, deep_uplift 11.1, fatigue_policy 3.2, serving 12.5
<!-- ACCEL_END -->

## 10. Reproduce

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
presentation/                   281-slide end-to-end deck (PPTX + PDF), its builder, glossary data and story crops
outputs/                        results_summary.json, plots/ (300 DPI), screenshots/, models/
```

## 11. What this data cannot tell you

* The aligned-cell figures *are* the brief's, by construction. What the simulation can show is whether the **machinery** (the tests, intervals,
  corrections, bandit, hazard and uplift models) recovers a known structure, and how much statistical evidence a campaign of this size would provide.
* The brief's "> 3.3x on conversion and RPE" for the trigger holds against every Thursday batch, but against the best scheduled windows it is at
  best marginal (see the claims table). The "> 12% CTOR" for F&B midweek is a point estimate whose interval includes 12%.
* Several control-arm rates (F&B open / conversion, every trigger-batch rate, unsubscribe baselines) are assumed, so any multiple that has one of them
  in a denominator inherits that assumption.
* The guest-specific tilt of the best slot is deliberately modest (the oracle's per-guest headroom over the best fixed window is small), so the
  learned policies mostly recover the *population* move off Thursday, which a hand-picked "Wednesday" rule also captures.
* Recovery bookings are email-attributed; organic returns after an abandonment are not simulated.
