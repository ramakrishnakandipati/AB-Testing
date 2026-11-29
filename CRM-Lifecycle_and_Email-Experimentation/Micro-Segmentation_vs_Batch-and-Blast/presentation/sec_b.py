"""Section 6: stage-level metrics and every model, Stage 1 to Stage 6."""
from __future__ import annotations

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403

NAME_METHOD = {"kmeans_gpu": "K-Means (GPU)", "gmm_gpu": "GMM (GPU, EM)", "hdbscan": "HDBSCAN", "dec_autoencoder": "DEC autoencoder"}


def divider6() -> None:
    divider(ALL_SEC[5], "Stage 1 to Stage 6: every model, its metrics and what it tells us")


def stage1() -> None:
    k = "Stage 1: segmentation"
    bullet_slide(k, "Four GPU segmenters, one hard cap", [
        ("Methods:", "torch-GPU K-Means (k-means++), torch-GPU diagonal GMM (EM), HDBSCAN (sklearn on a 12k subsample + GPU nearest-centroid propagation), and a PyTorch autoencoder with Deep Embedded Clustering."),
        ("Cap:", "enforce_size_cap() recursively bisects any cluster of 5,000 or more and merges slivers, then asserts max < 5,000 for every method and tier."),
        ("Selection:", "unsupervised: top silhouette within a tolerance (ties to K-Means), never agreement with hidden archetypes; Davies-Bouldin reported."),
        ("Naming:", "z-score templates over behaviour name each segment (e.g. 'Anniversary Fine-Dining Repeaters [core-spend]'), with a rule, offer and action."),
        ("Serving:", f"nearest centroid of the selected method; reproduces the training labels for {SG[W]['centroid_assignment_agreement']:.0%} of Hotel Wailea guests and {SG[R]['centroid_assignment_agreement']:.0%} of Revinate contacts (recursive splits make Revinate leaf centroids slightly less exact).")],
        callout_txt=f"Selected: {NAME_METHOD[SG[W]['best_method']]} in both tiers. Hotel Wailea {SG[W]['n_segments']} segments (max {SG[W]['max_segment_size']:,}); Revinate {SG[R]['n_segments']} segments (max {SG[R]['max_segment_size']:,}).")
    rows = [["Tier", "Method", "k", "Segments raw", "Largest raw", "Segments capped", "Largest capped", "Silhouette", "Davies-Bouldin", "Purity*", "Time s"]]
    for t in TIERS:
        for m, x in SG[t]["methods"].items():
            rows.append([BL[t], NAME_METHOD[m] + (" *" if m == SG[t]["best_method"] else ""), str(x.get("k", "-")), str(x["n_segments_raw"]), f"{x['max_size_raw']:,}", str(x["n_segments"]), f"{x['max_size']:,}",
                         f"{x['silhouette']:.3f}", f"{x['davies_bouldin']:.2f}", f"{x['archetype_purity']:.2f}" if "archetype_purity" in x else "-", f"{x['time_s']:.2f}"])
    table_slide(k, "Segmentation methods compared", rows, [1.9, 2.2, 0.5, 1.0, 1.1, 1.1, 1.1, 1.0, 1.2, 0.9, 0.8], size=10.5, row_h=0.5, align=[L_, L_] + [CTR] * 9,
                caption="* selected method. Purity vs hidden archetypes is an audit only. Every method respects the 5,000 cap after enforcement; K-Means is selected on silhouette with ties to K-Means.")
    img_slide(k, "Segment sizes vs the 5,000-contact cap", PLOTS / "05_segment_sizes_vs_cap.png", "All 8 Hotel Wailea and 28 Revinate segments sit below the cap (largest 4,073 and 4,886).", h=4.6)
    img_slide(k, "Segmentation methods compared on silhouette, Davies-Bouldin and purity", PLOTS / "06_segmentation_methods.png", "K-Means and GMM lead on silhouette; K-Means wins ties and is the serving rule.", h=4.6)
    img_slide(k, "Hotel Wailea segment profiles", PLOTS / "07_segment_profiles.png", "Behavioural z-scores per segment: what makes each one distinct (spa share, dining share, lead time, recency, engagement).", h=4.6)
    seg = SG[W]["segments"]
    lift = {x["segment_hat"]: x for x in SG[W]["segment_lift"]}
    rows = [["Segment", "Guests", "Name", "Offer", "Open lift", "CTR lift", "Repeat lift"]] + [
        [s["segment_id"], f"{s['size']:,}", short(s["name"], 52), s["recommended_offer"].replace("_", " "), f"{lift[s['segment_id']]['open_rel_lift']:+.0%}", f"{lift[s['segment_id']]['ctr_rel_lift']:+.0%}", f"{lift[s['segment_id']]['primary_rel_lift']:+.0%}"] for s in seg]
    table_slide(k, "Hotel Wailea micro-segments and their within-segment lift", rows, [1.0, 0.9, 4.6, 2.4, 1.0, 1.0, 1.1], size=11, row_h=0.5, align=[L_, CTR, L_, L_, CTR, CTR, CTR],
                caption=f"Naming accuracy vs the hidden archetypes (audit): {SG[W]['naming_accuracy_vs_archetype']['row_accuracy']:.0%} Wailea, {SG[R]['naming_accuracy_vs_archetype']['row_accuracy']:.0%} Revinate. Every segment is below 5,000.")
    sl = content_slide(k, "Naming accuracy by hidden archetype (audit only)")
    pa = SG[W]["naming_accuracy_vs_archetype"]["per_archetype"]
    hbar(sl, [CFG["archetype_label"].get(a, a) for a in pa], list(pa.values()), 0.6, 1.5, 8.2, 4.6, [TEAL] * len(pa), fmt="0%", size=11)
    bullets(sl, [("Strong:", "Weekend Couples, Cabana Seekers, Spa Escapists are recovered from behaviour alone."), ("Weakest:", f"Anniversary Fine-Dining Repeaters ({pa['Anniversary_Fine_Dining_Repeaters']:.0%}), the one archetype the segments only partly recover."),
                 ("Purpose:", "an audit that segment names are meaningful; it never selects the model.")], 9.1, 1.7, 3.7, 4.2, size=13.5)
    callout(sl, "The segments are explainable: every name is backed by a behavioural rule a CRM manager can read.", 0.6, 6.3, 12.1, 0.55, size=12.5)


def stage2() -> None:
    k = "Stage 2: frequentist"
    bullet_slide(k, "Four layers of frequentist evidence", [
        ("Tests:", "two-proportion z, Fisher exact, delta and Fieller ratio intervals, GPU bootstrap, Welch on revenue, TOST on ADR, cohort-level size-trend regression."),
        ("Variance reduction:", "CUPED (engagement + prior repeat rate) and CUPAC (out-of-fold XGBoost on the GPU as control variate) shrink the intervals."),
        ("Sequential:", "mSPRT always-valid p-values and confidence sequences, Monte-Carlo O'Brien-Fleming boundary, and an A/A study of false positives."),
        ("Multiplicity:", "Bonferroni, Holm, Benjamini-Hochberg and e-BH across the cohort-level tests, plus a hypergeometric permutation null.")])
    rows = [["Tier", "Metric", "Blast", "Micro", "Ratio", "Fieller 95% CI", "z-test p", "Fisher p"]]
    for t in TIERS:
        for kk, m in F[t]["metrics"].items():
            ci = m["ratio_ci_fieller"]
            rows.append([BL[t], kk, pc(m["rate_control"]), pc(m["rate_treatment"]), f"{m['ratio']:.3f}", f"{ci[0]:.2f} - {ci[1]:.2f}", pval(m["p_value"]), pval(m["fisher_p"])])
    table_slide(k, "Two-proportion tests and Fieller ratio intervals", rows, [2.3, 1.8, 1.2, 1.2, 1.1, 1.9, 1.3, 1.3], size=11, row_h=0.5, align=[L_, L_] + [CTR] * 6)
    rows = [["Interval for the primary ratio", "Revinate conversion", "Hotel Wailea repeat"]]
    for lab, key in (("Delta method (log ratio)", "ratio_ci_delta"), ("Fieller", "ratio_ci_fieller"), ("GPU bootstrap (5,000 draws)", "ratio_ci_bootstrap")):
        row = [lab]
        for t in TIERS:
            m = F[t]["metrics"][PK[t]]
            ci = m.get(key)
            row.append(f"{ci[0]:.2f} - {ci[1]:.2f}" if ci else "-")
        rows.append(row)
    rows.append(["Bayesian 95% HDI (Beta-Binomial)"] + [f"{BAY[t]['metrics']['primary_rate']['ratio_hdi'][0]:.2f} - {BAY[t]['metrics']['primary_rate']['ratio_hdi'][1]:.2f}" for t in TIERS])
    rows.append(["Point estimate"] + [f"{F[t]['metrics'][PK[t]]['ratio']:.3f}" for t in TIERS])
    table_slide(k, "Five ways to put an interval on the headline ratio", rows, [4.6, 3.8, 3.7], size=14, row_h=0.7, align=[L_, CTR, CTR],
                caption="The intervals agree closely; the point estimate sits inside all of them, and none implies the true multiplier is exactly 10.")
    rows = [["Tier", "Metric", "CUPED var.", "CUPAC var.", "Both var.", "CUPED CI width", "CUPAC CI width", "both CI width", "corr(CUPAC, y)"]]
    for t in TIERS:
        for m, x in V[t].items():
            rows.append([BL[t], m, f"{x['cuped']['variance_reduction_pct']:.1f}%", f"{x['cupac']['variance_reduction_pct']:.1f}%", f"{x['cupac_plus_cuped']['variance_reduction_pct']:.1f}%",
                         f"-{x['cuped']['ci_width_reduction_pct']:.1f}%", f"-{x['cupac']['ci_width_reduction_pct']:.1f}%", f"-{x['cupac_plus_cuped']['ci_width_reduction_pct']:.1f}%", f"{x['corr_cupac_with_y_control']:.2f}"])
    table_slide(k, "CUPED and CUPAC: variance and confidence-interval reduction", rows, [2.0, 2.4, 1.1, 1.1, 1.1, 1.3, 1.3, 1.3, 1.3], size=10, row_h=0.43, align=[L_, L_] + [CTR] * 7,
                caption="Engagement-driven outcomes (opens, Wailea repeat) gain most; rare outcomes (Revinate conversion, unsubscribes) gain little. CUPAC + CUPED is best on every metric.")
    img_slide(k, "Variance reduction by metric", PLOTS / "08_variance_reduction.png", "Unadjusted vs CUPED vs CUPAC vs both, on opens, clicks, primary outcome, unsubscribes and net revenue.", h=4.6)
    rows = [["Tier", "Metric", "mSPRT stop day", "O'Brien-Fleming stop day", "Naive 1.96 stop day", "Final z", "Final always-valid p"]]
    for t in TIERS:
        for kk, m in SQ[t]["monitor"].items():
            rows.append([BL[t], kk, str(m["stop_day_msprt"]), str(m["stop_day_obf"]), str(m["stop_day_naive_peek"]), f"{m['final_z']:.1f}", pval(m["final_p_always_valid"])])
    table_slide(k, "Sequential monitoring: first send day each rule would stop (21 looks)", rows, [2.3, 1.5, 1.8, 2.4, 2.0, 1.3, 2.0], size=11, row_h=0.5, align=[L_, L_] + [CTR] * 5,
                caption="With effects this large every rule stops in the first days; the value of mSPRT is that stopping early stays valid.")
    rows = [["Tier", "Metric", "Fixed horizon", "Naive peeking", "O'Brien-Fleming", "mSPRT"]]
    for t in TIERS:
        for kk, a in SQ[t]["aa"].items():
            rows.append([BL[t], kk, pc(a["fixed_horizon_fpr"], 1), pc(a["naive_peeking_fpr"], 1), pc(a["obf_fpr"], 1), pc(a["msprt_fpr"], 1)])
    table_slide(k, "A/A false-positive rate when peeking every day (600 random splits)", rows, [2.4, 1.6, 2.0, 2.0, 2.1, 1.8], size=13, row_h=0.62, align=[L_, L_] + [CTR] * 4,
                caption="Naive peeking at 1.96 inflates false positives to 22-26%; O'Brien-Fleming holds about 5% and mSPRT about 1-2% (conservative).")
    img_slide(k, "Sequential evidence and the A/A study", PLOTS / "09_sequential_monitoring.png", "Always-valid p-values and confidence sequences over 21 send days; A/A false positives by rule.", h=4.6)
    rows = [["Tier", "Metric", "Tests", "Raw", "Bonferroni", "Holm", "BH-FDR", "e-BH", "Null: raw / BH false rej."]]
    for t in TIERS:
        for kk, v in MT[t]["summary"].items():
            ns = MT[t]["null_study"][kk]
            rows.append([BL[t], kk, str(v["n_tests"]), str(v["raw"]), str(v["bonferroni"]), str(v["holm"]), str(v["bh"]), str(v["e_bh"]), f"{ns['raw']['mean_false_rejections']:.2f} / {ns['bh']['mean_false_rejections']:.3f}"])
    table_slide(k, "Multiplicity across micro-campaigns: discoveries by procedure", rows, [2.2, 1.4, 0.9, 0.9, 1.4, 0.9, 1.1, 0.9, 2.5], size=10.5, row_h=0.43, align=[L_, L_] + [CTR] * 7,
                caption="Raw testing would produce about one false rejection per 26-cohort family; BH keeps it near 0.04 while keeping most true discoveries.")
    img_slide(k, "Multiplicity: discoveries and the permutation null", PLOTS / "10_multiple_testing.png", "Discoveries per procedure, and the probability of any false rejection when there is no effect.", h=4.6)
    rows = [["Tier", "Net revenue / contact blast", "micro", "difference", "95% CI", "t", "ADR diff (USD)", "TOST margin", "TOST p"]]
    for t in TIERS:
        r = F[t]["revenue_per_contact"]["net"]
        a = F[t]["adr_tost"]
        rows.append([BL[t], f"${r['mean_control']:.2f}", f"${r['mean_treatment']:.2f}", f"{r['diff']:+.2f}", f"{r['diff_ci'][0]:.2f} to {r['diff_ci'][1]:.2f}", f"{r['t']:.1f}", f"{a['diff']:+.2f}", f"${a['margin']:.0f}", pval(a["p_value"])])
    table_slide(k, "Revenue per contact (Welch) and ADR non-inferiority (TOST)", rows, [2.2, 1.8, 1.2, 1.3, 1.8, 0.8, 1.4, 1.2, 1.2], size=11.5, row_h=0.8, align=[L_] + [CTR] * 8,
                caption="Net revenue rises by $10.70 (Revinate) and $228.17 (Wailea) per contact; ADR is non-inferior in both tiers (TOST p << 0.001).")


def stage3() -> None:
    k = "Stage 3: Bayesian"
    bullet_slide(k, "Beta-Binomial posteriors, then hierarchical pooling", [
        ("Beta-Binomial:", "Beta(1,1) priors with binomial counts; 2,000,000 GPU draws give posteriors for open, CTR, primary and unsubscribe rates, ratio and difference HDIs, and threshold probabilities."),
        ("Hierarchical model:", "per-cohort log-odds lifts drawn from a common distribution (non-centred), fitted by hand-written full-rank Gaussian SVI on the GPU."),
        ("Cross-check:", f"Pyro AutoMultivariateNormal; the global CTR lift (log-odds) agrees: hand-written SVI vs Pyro {HIER[W]['pyro_crosscheck_ctr']['hand_written']['mu_d']:.2f} vs {HIER[W]['pyro_crosscheck_ctr']['pyro']['mu_d_mean']:.2f} (Wailea), {HIER[R]['pyro_crosscheck_ctr']['hand_written']['mu_d']:.2f} vs {HIER[R]['pyro_crosscheck_ctr']['pyro']['mu_d_mean']:.2f} (Revinate)."),
        ("Question:", "does partial pooling recover small-cohort effects better than no pooling or complete pooling? Graded against the simulator's true cohort effect.")])
    rows = [["Tier", "Metric", "P(micro better)", "Ratio mean [95% HDI]", "Threshold probabilities"]]
    for t in TIERS:
        for kk, m in BAY[t]["metrics"].items():
            if kk == "unsub_rate":
                th = "P(reduction >= 50 / 65 / 75%) = " + " / ".join(f"{m['p_reduction_ge'][a]:.2f}" for a in ("0.5", "0.65", "0.75"))
                pm = 1 - m["p_treatment_gt_control"]
            else:
                th = "P(ratio >= 2 / 5 / 8 / 10x) = " + " / ".join(f"{m['p_ratio_ge'][a]:.2f}" for a in ("2.0", "5.0", "8.0", "10.0"))
                pm = m["p_treatment_gt_control"]
            rows.append([BL[t], kk, f"{pm:.4f}", f"{m['ratio_mean']:.2f} [{m['ratio_hdi'][0]:.2f}, {m['ratio_hdi'][1]:.2f}]", th])
    table_slide(k, "Beta-Binomial posteriors for every funnel metric", rows, [2.0, 1.6, 1.5, 2.9, 4.6], size=10.5, row_h=0.5, align=[L_, L_, CTR, CTR, L_],
                caption=f"Revinate conversion ratio: mean {BAY[R]['metrics']['primary_rate']['ratio_mean']:.2f}x, P(>= 8x) = {BAY[R]['metrics']['primary_rate']['p_ratio_ge']['8.0']:.3f}, P(>= 10x) = {BAY[R]['metrics']['primary_rate']['p_ratio_ge']['10.0']:.3f}.")
    img_slide(k, "Posterior distributions: blast vs micro-segment", PLOTS / "04_beta_binomial_posteriors.png", "The posteriors do not overlap for CTR, conversion or repeat stays.", h=4.6)
    rows = [["Tier", "Metric", "All: no pool", "All: complete", "All: hierarchical", "Small: no pool", "Small: complete", "Small: hierarchical"]]
    for t in TIERS:
        for kk in ("open_rate", "primary_rate", "unsub_rate"):
            r = HIER[t][kk]["rmse_vs_truth"]
            rows.append([BL[t], kk, f"{r['all']['no_pooling']:.3f}", f"{r['all']['complete_pooling']:.3f}", f"{r['all']['hierarchical']:.3f}", f"{r['small_cohorts']['no_pooling']:.3f}", f"{r['small_cohorts']['complete_pooling']:.3f}", f"{r['small_cohorts']['hierarchical']:.3f}"])
    table_slide(k, "Hierarchical pooling: RMSE of the per-cohort log ratio vs the true cohort effect", rows, [2.0, 1.6, 1.3, 1.3, 1.5, 1.4, 1.5, 1.6], size=11, row_h=0.62, align=[L_, L_] + [CTR] * 6,
                caption="Pooling helps small, rare-event cohorts (Revinate small cohorts: 0.57 vs 1.04) and does not help where counts are plentiful (Hotel Wailea): the tables show both.")
    img_slide(k, "Small cohorts are shrunk toward the global lift", PLOTS / "11_hierarchical_pooling.png", "No-pooling estimates scatter widely for small audiences; the hierarchical estimates sit closer to the truth.", h=4.6)
    hc = HIER[W]["primary_rate"]["cohorts"]
    names = {c["cohort_id"]: c["cohort_name"] for c in S["cohorts"]}
    rows = [["Cohort", "Audience", "Blast events", "Micro events", "No-pool ratio", "Hierarchical ratio (95% CrI)", "True ratio (audit)"]] + [
        [f"{c['cohort_id']} {short(names[c['cohort_id']], 34)}", f"{c['audience_size']:,}", str(c["k_control"]), str(c["k_treatment"]), f"{c['ratio_no_pooling']:.2f}",
         f"{c['ratio_hierarchical']:.2f} ({c['ratio_hier_ci'][0]:.2f}-{c['ratio_hier_ci'][1]:.2f})", f"{c['ratio_truth']:.2f}"] for c in hc]
    table_slide(k, "Hotel Wailea cohorts: repeat-stay ratio, unpooled vs hierarchical", rows, [4.3, 1.1, 1.1, 1.1, 1.3, 2.9, 1.5], size=11, row_h=0.62, align=[L_] + [CTR] * 6,
                caption=f"Pyro cross-check of the Revinate CTR lift: hand-written SVI {HIER[R]['pyro_crosscheck_ctr']['hand_written']['mu_d']:.2f} vs Pyro {HIER[R]['pyro_crosscheck_ctr']['pyro']['mu_d_mean']:.2f} (log-odds).")


def stage4() -> None:
    k = "Stage 4: bandits"
    bullet_slide(k, "Learning the offer, send slot and subject online", [
        ("Arms:", "6 offers x 3 send slots x 2 subject styles = 36 arms; context = the guest's CRM features."),
        ("Policies:", "LinUCB, linear Thompson sampling and a neural (MC-dropout) bandit, against random, the blast (always generic) and the oracle."),
        ("Environment:", "60,000 rounds in batches of 500 with common random numbers; rewards drawn from the generator's per-offer, slot and subject response probabilities."),
        ("Scoring:", "cumulative regret, and the value of the greedy policy on a 4,000-guest holdout, as a multiple of the blast and as a share of the oracle's value.")],
        callout_txt="The policies never see the true probability columns; the environment is built from them, which the caveats state.")
    rows = [["Tier", "Policy", "Cum. regret", "Holdout value", "x vs blast", "Capture of oracle value", "Oracle offer chosen (last 20%)"]]
    for t in TIERS:
        for n, p in BD[t]["policies"].items():
            rows.append([BL[t], n, f"{p['cumulative_regret']:.0f}", f"{p['holdout_greedy_value']:.4f}", f"{p['holdout_value_vs_blast']:.2f}", pc(p["holdout_value_capture"], 0), f"{p['pct_oracle_offer_last20pct']:.0f}%"])
    table_slide(k, "Five policies, two tiers", rows, [1.9, 1.9, 1.4, 1.6, 1.2, 2.3, 2.6], size=10.5, row_h=0.43, align=[L_, L_] + [CTR] * 5,
                caption="Linear Thompson and LinUCB capture about 71-76% of the oracle's value (about 2.2x the blast on Wailea, about 11x on Revinate); random and blast are far behind.")
    img_slide(k, "Cumulative regret by policy", PLOTS / "12_bandit_regret.png", "Learning policies flatten; random grows linearly and the blast grows fastest.", h=4.6)
    sl = content_slide(k, "Share of oracle value captured on the holdout")
    pol = ["random", "blast_generic", "linucb", "linear_ts", "neural"]
    hbar_multi(sl, ["Random", "Blast (generic offer)", "LinUCB", "Linear Thompson", "Neural bandit"], [(BL[t], [100 * BD[t]["policies"][p]["holdout_value_capture"] for p in pol]) for t in TIERS],
               0.6, 1.5, 7.6, 4.8, [TEAL, PURPLE], fmt='0"%"', size=11)
    off = BD[W]["oracle_offer_share_holdout"]
    ls = BD[W]["policies"]["linear_ts"]["greedy_offer_share"]
    rows = [["Offer", "Oracle", "LinTS"]] + [[o.replace("_", " "), pc(off[o], 0), pc(ls[o], 0)] for o in D.OFFERS]
    table(sl, rows, 8.5, 1.55, 4.3, [2.4, 0.9, 0.9], row_h=0.42, size=11, align=[L_, CTR, CTR])
    text(sl, "Hotel Wailea offer mix: oracle vs learned", 8.5, 4.7, 4.3, 0.3, 12, True, NAVY)
    callout(sl, "The bandit abandons the generic offer almost entirely (under 2% of choices) and splits traffic across spa, cabana and dining.", 0.6, 6.4, 12.1, 0.55, size=12.5)


def stage5() -> None:
    k = "Stage 5: survival"
    t = SV["timing"]
    h = t["hit_rate"]["all"]
    bullet_slide(k, "When will a Hotel Wailea guest re-book, and when to send?", [
        ("Models:", "GPU Cox proportional hazards (Breslow ties, L-BFGS), cross-checked with lifelines, and a discrete-time hazard network on 15-day intervals."),
        ("Censoring:", "administrative at 365 days only, so the calibrated repeat rate stays exact."),
        ("Send day:", "the peak of the predicted booking-time density minus a 14-day nurture lead; judged by whether re-bookings land within 45 days after the send."),
        ("Caution:", "timing is alignment of sends with re-bookings, not a randomised timing experiment.")])
    rows = [["Measure", "Value"], ["Cox PH (GPU) held-out C-index", f"{SV['cox_gpu']['c_index_test']:.3f}"],
            ["lifelines CoxPHFitter: C-index / coefficient correlation with GPU Cox", f"{SV['lifelines_check']['c_index_test']:.3f} / {SV['lifelines_check']['coef_correlation_with_gpu_cox']:.4f}"],
            ["Micro-segment hazard ratio: GPU Cox (bootstrap 95% CI) / lifelines", f"{SV['cox_gpu']['arm_hazard_ratio_all']:.2f} [{SV['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][0]:.2f}, {SV['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][1]:.2f}] / {SV['lifelines_check']['arm_hr']:.2f}"],
            ["Discrete-time hazard network held-out C-index", f"{SV['discrete_time']['c_index_test']:.3f}"],
            ["Calibration MAE across risk deciles at 90 / 180 / 365 days", " / ".join(f"{SV['discrete_time']['calibration'][d]['mae']:.3f}" for d in ("90", "180", "365"))],
            ["Micro-segment guests re-book earlier by (RMST, 365 days)", f"{SV['rmst_365']['diff_days_earlier']:.1f} days"],
            [f"Re-bookings inside the {t['response_window_days']}-day window: model / fixed day-30 / random / oracle", f"{pc(h['model_timed'], 1)} / {pc(h['fixed_day_30'], 1)} / {pc(h['random'], 1)} / {pc(h['oracle'], 1)}"],
            ["Send-day error vs true window (MAE days): model / median variant / fixed", f"{t['mae_days_vs_true_window']['model']:.1f} / {t['mae_days_vs_true_window']['median_variant']:.1f} / {t['mae_days_vs_true_window']['fixed_day_30']:.1f}"]]
    table_slide(k, "Survival metrics", rows, [7.4, 4.7], size=12.5, row_h=0.55, align=[L_, CTR])
    img_slide(k, "Time-to-repeat-booking and send timing", PLOTS / "14_survival_timing.png", "Observed vs predicted repeat curves, and re-bookings inside the response window by send rule.", h=4.6)
    img_slide(k, "Predicted hazard by Hotel Wailea cohort", PLOTS / "13_cohort_hazard_curves.png", "Each micro-segment re-books in its own window; the hazard peak sets that cohort's send day.", h=4.6)
    sl = content_slide(k, "Timing hit rate by send rule")
    hr = t["hit_rate"]
    cats = ["All repeat bookers", "Micro-segment arm", "Blast arm"]
    colbar(sl, cats, [(lab, [100 * hr[a][key] for a in ("all", "micro_segment_arm", "blast_arm")]) for lab, key in (("Model-timed", "model_timed"), ("Fixed day 30", "fixed_day_30"), ("Random", "random"), ("Oracle", "oracle"))],
           0.6, 1.5, 12.1, 4.6, [TEAL, AMBER, GREY, NAVY], fmt='0"%"', size=11)
    callout(sl, f"Model-timed sends land {h['model_timed'] / h['fixed_day_30']:.1f}x as many re-bookings in the window as a fixed day-30 schedule; the oracle (true window) is the ceiling.", 0.6, 6.25, 12.1, 0.6, size=12.5)
    cox = SV["cox_gpu"]["top_coefficients"]
    rows = [["Cox feature", "Coefficient", "Hazard ratio per SD"]] + [[c["feature"], f"{c['coef']:+.3f}", f"{c['hazard_ratio_per_sd']:.2f}"] for c in cox]
    table_slide(k, "Cox model: strongest drivers of re-booking", rows, [5.8, 3.0, 3.3], size=12, row_h=0.43, align=[L_, CTR, CTR],
                caption="Being in a micro-segment campaign is the strongest coefficient (hazard ratio about 2.0 per arm), followed by prior repeat rate and number of past stays.")
    cal = SV["discrete_time"]["calibration"]["365"]["table"]
    sl = content_slide(k, "Discrete-time hazard calibration at 365 days (by risk decile)")
    colbar(sl, [str(r["decile"]) for r in cal], [("Predicted", [100 * r["pred"] for r in cal]), ("Observed (Kaplan-Meier)", [100 * r["observed_km"] for r in cal])], 0.6, 1.5, 12.1, 4.6, [TEAL, GREY], fmt='0.0"%"', size=10)
    callout(sl, f"Predicted vs observed re-booking probability within 365 days, by decile of predicted risk (MAE {SV['discrete_time']['calibration']['365']['mae']:.3f}); the top decile is predicted at 38% vs 36% observed.", 0.6, 6.25, 12.1, 0.6, size=12.5)


def stage6() -> None:
    k = "Stage 6: causal ML"
    bullet_slide(k, "Eleven uplift models, graded against the true individual effect", [
        ("Meta-learners:", "S, T, X and R over XGBoost (GPU), CatBoost (GPU) and LightGBM, 5-fold cross-fitted."),
        ("Double ML:", "EconML LinearDML (average effect with a confidence interval) and CausalForestDML (individual effects)."),
        ("Deep uplift:", "TARNet and DragonNet in PyTorch on CUDA."),
        ("Grading:", "Qini coefficient and AUUC gain, CATE RMSE, Pearson and Spearman against the true CATE, mean effect vs truth, and top-30% value capture."),
        ("Policies:", "persuasion quadrants and a fatigue-aware net-value policy, with an unsubscribe-uplift model and an LTV sensitivity sweep.")])
    for t in (W, R):
        m = uplift_models(t)
        rows = [["Model", "Family", "Qini coef", "AUUC gain %", "CATE RMSE", "Spearman", "Mean CATE (true)", "Top-30% capture"]]
        for kk in sorted(m, key=lambda z: -m[z]["qini_coef"]):
            v = m[kk]
            rows.append([UPLIFT_LABEL[kk], UPLIFT_FAMILY[kk], f"{v['qini_coef']:.5f}", f"{v['auuc_gain_pct']:.1f}", f"{v['rmse']:.4f}", f"{v['spearman']:.3f}", f"{v['ate_hat']:.4f} ({v['ate_true']:.4f})", f"{v.get('top30_value_capture', float('nan')):.2f}"])
        best_q = max(m, key=lambda z: m[z]["qini_coef"])
        best_s = max(m, key=lambda z: m[z]["spearman"])
        table_slide(k, f"{BL[t]}: all uplift models ranked by Qini", rows, [3.2, 1.3, 1.2, 1.2, 1.2, 1.1, 2.0, 1.4], size=10.5, row_h=0.37, align=[L_, L_] + [CTR] * 6,
                    caption=f"Best Qini: {UPLIFT_LABEL[best_q]}; best rank correlation with the true effect: {UPLIFT_LABEL[best_s]}. The two rankings differ, so no single model wins on every metric.")
    img_slide(k, "Qini curves for the leading learners", PLOTS / "15_qini_curves.png", "Cumulative incremental outcomes when guests are targeted by predicted uplift, against random targeting.", h=4.6)
    img_slide(k, "CATE model comparison: Qini coefficient and RMSE vs the true effect", PLOTS / "16_cate_model_comparison.png", "CausalForestDML, TARNet and DragonNet lead on Qini and rank correlation; T- and R-learners trail.", h=4.6)
    rows = [["Estimate", "Hotel Wailea", "Revinate benchmark"]]
    for lab, fn in (("Observed ATE (difference in rates)", lambda t: f"{DM[t]['ate_observed']:.4f}"), ("LinearDML ATE", lambda t: f"{DM[t]['linear_dml_ate']['ate']:.4f}"),
                    ("LinearDML 95% CI", lambda t: f"{DM[t]['linear_dml_ate']['ci95'][0]:.4f} to {DM[t]['linear_dml_ate']['ci95'][1]:.4f}"), ("LinearDML p-value", lambda t: pval(DM[t]["linear_dml_ate"]["p_value"])),
                    ("True ATE (simulator, audit)", lambda t: f"{DM[t]['dml_forest']['ate_true']:.4f}"), ("Forest top feature", lambda t: f"{DM[t]['forest_top_features'][0]['feature']} ({DM[t]['forest_top_features'][0]['importance']:.2f})"),
                    ("Forest second feature", lambda t: f"{DM[t]['forest_top_features'][1]['feature']} ({DM[t]['forest_top_features'][1]['importance']:.2f})")):
        rows.append([lab, fn(W), fn(R)])
    table_slide(k, "Double ML: average effect and what drives heterogeneity", rows, [4.6, 3.8, 3.7], size=13, row_h=0.62, align=[L_, CTR, CTR],
                caption="LinearDML's average effect is close to the observed and true ATE; forest importance puts engagement and prior repeat behaviour first.")
    rows = [["Tier", "Unsubscribe-uplift model", "RMSE", "Pearson", "Spearman", "Mean (true)", "Top-30% overlap", "Observed Qini"]]
    for t in TIERS:
        for n, c in ML[t]["unsub_uplift"]["candidates"].items():
            rows.append([BL[t], n + (" (default)" if n == ML[t]["unsub_uplift"]["default"] else ""), f"{c['rmse']:.4f}", f"{c['pearson']:.3f}", f"{c['spearman']:.3f}", f"{c['ate_hat']:.4f} ({c['ate_true']:.4f})", f"{c['top30_overlap_with_oracle']:.2f}", f"{c['observed_qini_reduction']:.5f}"])
    table_slide(k, "Unsubscribe uplift: a rare outcome, a noisy model", rows, [1.9, 2.8, 1.0, 1.0, 1.0, 1.8, 1.4, 1.4], size=11, row_h=0.6, align=[L_, L_] + [CTR] * 6,
                caption="Correlation with the true unsubscribe effect is low (0.08-0.12) because there are only 95-340 events per arm. The regularised logistic S-learner was chosen after comparison with truth: a disclosed selection effect.")
    cm = {t: FP[t]["quadrant_confusion"] for t in (W, R)}
    img_slide(k, "Persuasion quadrants: predicted vs true", PLOTS / "17_persuasion_quadrants.png", f"Quadrant accuracy {cm[W]['accuracy']:.0%} (Hotel Wailea) and {cm[R]['accuracy']:.0%} (Revinate); persuadables are found reliably, Sleeping Dogs are hardest.", h=4.6)
    rows = [["Tier", "Quadrant", "Precision", "Recall", "F1"]]
    for t in (W, R):
        for q, v in cm[t]["per_class"].items():
            rows.append([BL[t], q.replace("_", " "), f"{v['precision']:.2f}", f"{v['recall']:.2f}", f"{v['f1']:.2f}"])
    table_slide(k, "Quadrant classifier: per-class precision, recall and F1", rows, [2.8, 3.2, 2.0, 2.0, 2.0], size=12, row_h=0.46, align=[L_, L_, CTR, CTR, CTR],
                caption=f"Macro F1 {cm[W]['macro_f1']:.2f} (Wailea) and {cm[R]['macro_f1']:.2f} (Revinate): the rare classes (Lost Cause, Sleeping Dog) are the hard ones.")
    for t in (W, R):
        f = FP[t]
        rows = [["Policy", "Contacted", "Incremental outcomes / 1,000", "Unsubscribes change / 1,000", "Net value / 1,000 $", "Value vs oracle"]] + [
            [n, pc(p["contact_share"], 0), f"{p['incremental_primary_per_1000']:.1f}", f"{p['unsub_change_per_1000']:+.2f}", f"{p['net_value_per_1000_usd']:,.0f}", pc(p["value_capture_vs_oracle"], 1)] for n, p in f["policies"].items()]
        table_slide(k, f"{BL[t]}: targeting policies compared", rows, [3.2, 1.3, 2.4, 2.4, 1.9, 1.5], size=11.5, row_h=0.55, align=[L_] + [CTR] * 5,
                    caption=f"Value per booking ${f['value_per_booking_usd']:,.0f}; true Sleeping Dogs {pc(f['sleeping_dog_summary']['true_share'], 1)}; contacts with 8+ emails {pc(f['sleeping_dog_summary']['share_with_contacts_ge_8'], 1)}. Sending to everyone is already near-optimal.")
    rows = [["Tier", "Unsubscribe cost x LTV", "LTV $", "Suppressed (est.)", "Suppressed (oracle)", "Gain vs send-all $/1,000 (est.)", "Gain (oracle)"]]
    for t in (W, R):
        for r in FP[t]["ltv_sensitivity"]:
            rows.append([BL[t], f"{r['ltv_multiplier']}x", f"{r['ltv_usd']:,.0f}", pc(r["suppressed_share"], 1), pc(r["oracle_suppressed_share"], 1), f"{r['gain_vs_send_all_per_1000']:+.1f}", f"{r['oracle_gain_vs_send_all_per_1000']:+.1f}"])
    table_slide(k, "Does suppressing Sleeping Dogs pay? LTV sensitivity", rows, [2.0, 2.0, 1.2, 1.8, 1.9, 2.5, 1.7], size=11, row_h=0.46, align=[L_] + [CTR] * 6,
                caption="Only if an unsubscribe costs 10-25x the assumed LTV does the oracle gain become material, and the estimated policy still cannot capture it: the guardrail monitors, it does not suppress.")
    img_slide(k, "Fatigue policy and LTV sensitivity", PLOTS / "18_fatigue_policy.png", "Net value captured by each policy; whether suppressing Sleeping Dogs pays as the unsubscribe cost rises.", h=4.6)
