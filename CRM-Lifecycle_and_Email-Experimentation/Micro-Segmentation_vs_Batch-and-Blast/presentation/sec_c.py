"""Section 7 (model comparison across the flow) and Section 8 (scenario story with Streamlit screenshots)."""
from __future__ import annotations

import pandas as pd
from PIL import Image

import api.main as A
from api import schemas as SC
from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from src.presets import GUEST_PRESETS
from sec_b import NAME_METHOD

POLICY_LABEL = {"random": "Random", "blast_generic": "Blast (generic)", "linucb": "LinUCB", "linear_ts": "Linear Thompson", "neural": "Neural bandit"}


def _img_ar(name: str) -> float:
    im = Image.open(ASSETS / f"{name}.png")
    return im.width / im.height


def panel_slide(kicker, title, name, points, takeaway=None, size=13.5):
    """Dashboard panel plus commentary: side-by-side for tall panels, image-over-bullets for wide ones."""
    ar = _img_ar(name)
    if ar >= 2.3:
        sl = content_slide(kicker, title)
        ih = min(3.85, 12.1 / ar)
        picture(sl, ASSETS / f"{name}.png", 0.6, 1.45, 12.1, ih)
        bullets(sl, points, 0.7, 1.45 + ih + 0.25, 11.9, 6.9 - (1.45 + ih + 0.25) - (0.6 if takeaway else 0), size=size, gap=6)
        if takeaway:
            callout(sl, takeaway, 0.6, 6.45, 12.1, 0.5, size=12)
        return sl
    return story_slide(kicker, title, ASSETS / f"{name}.png", points, img_w=8.2, size=size, takeaway=takeaway)


# ===================================================================================================== section 7
def build_s7() -> None:
    divider(ALL_SEC[6], "Every model, at every stage, side by side: inventory, winners, ranks, compute and fit-for-purpose")
    k = "Model comparison"
    sg = {t: SG[t]["methods"] for t in TIERS}

    def sil(t, m):
        return f"{sg[t][m]['silhouette']:.3f}"

    cp = {t: BD[t]["policies"] for t in TIERS}
    rows = [["Stage", "Model / method", "Role", "Key metric: Hotel Wailea | Revinate", "Compute", "Served?"]]
    for m in ("kmeans_gpu", "gmm_gpu", "hdbscan", "dec_autoencoder"):
        rows.append(["1", NAME_METHOD[m], "segmentation", f"silhouette {sil(W, m)} | {sil(R, m)}", f"{sg[W][m]['time_s']:.2f} s | {sg[R][m]['time_s']:.2f} s", "yes (nearest centroid)" if m == "kmeans_gpu" else "no"])
    rows += [["2", "CUPED / CUPAC / both", "variance reduction", f"var. -{V[W]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.1f}% | -{V[R]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.1f}% (primary)", f"{TM['variance_reduction']:.0f} s (GPU)", "no"],
             ["2", "mSPRT / O'Brien-Fleming", "sequential", f"A/A FPR open: mSPRT {pc(SQ[W]['aa']['open']['msprt_fpr'], 1)} | {pc(SQ[R]['aa']['open']['msprt_fpr'], 1)}", f"{TM['sequential']:.1f} s", "no"],
             ["2", "BH / Holm / e-BH", "multiplicity", f"BH discoveries {MT[W]['summary']['primary']['bh']}/{MT[W]['summary']['primary']['n_tests']} | {MT[R]['summary']['primary']['bh']}/{MT[R]['summary']['primary']['n_tests']}", f"{TM['multiple_testing']:.1f} s", "no"],
             ["3", "Beta-Binomial", "posterior", f"P(micro>blast) {BAY[W]['metrics']['primary_rate']['p_treatment_gt_control']:.3f} | {BAY[R]['metrics']['primary_rate']['p_treatment_gt_control']:.3f}", f"{TM['bayesian']:.1f} s (GPU MC)", "API (analytic)"],
             ["3", "Hierarchical SVI (+ Pyro check)", "partial pooling", f"small-cohort RMSE {HIER[W]['primary_rate']['rmse_vs_truth']['small_cohorts']['hierarchical']:.2f} | {HIER[R]['primary_rate']['rmse_vs_truth']['small_cohorts']['hierarchical']:.2f}", f"{TM['bayesian_hierarchical']:.0f} s (GPU)", "no"]]
    table_slide(k, "Model inventory (1/2): segmentation and inference", rows, [0.7, 3.0, 1.9, 4.2, 1.7, 1.6], size=10, row_h=0.4, align=[CTR, L_, L_, L_, L_, L_])
    rows = [["Stage", "Model / method", "Role", "Key metric: Hotel Wailea | Revinate", "Compute", "Served?"]]
    for p in ("linucb", "linear_ts", "neural", "random"):
        rows.append(["4", POLICY_LABEL[p], "offer x slot x subject", f"oracle capture {pc(cp[W][p]['holdout_value_capture'], 0)} | {pc(cp[R][p]['holdout_value_capture'], 0)}", f"{cp[W][p]['train_time_s']:.2f} s | {cp[R][p]['train_time_s']:.2f} s", "no"])
    rows += [["5", "Cox PH (GPU)", "time to repeat", f"C-index {SV['cox_gpu']['c_index_test']:.3f}; HR {SV['cox_gpu']['arm_hazard_ratio_all']:.2f}", "GPU L-BFGS", "no"],
             ["5", "lifelines Cox (check)", "validation", f"C-index {SV['lifelines_check']['c_index_test']:.3f}; HR {SV['lifelines_check']['arm_hr']:.2f}", "CPU", "no"],
             ["5", "Discrete-time hazard net", "booking day, send day", f"C-index {SV['discrete_time']['c_index_test']:.3f}; timing hit {pc(SV['timing']['hit_rate']['all']['model_timed'], 0)}", f"{TM['survival']:.0f} s (GPU)", "yes (send timing)"]]
    rows += [["6", "S/T/X/R meta-learners (7)", "uplift", f"best Qini {max(ML[W]['learners'].values(), key=lambda v: v['qini_coef'])['qini_coef']:.4f} | {max(ML[R]['learners'].values(), key=lambda v: v['qini_coef'])['qini_coef']:.4f}", f"{TM['meta_learners']:.0f} s (GPU/CPU)", "X-learner (XGB)"],
             ["6", "LinearDML / CausalForestDML", "ATE / individual uplift", f"Spearman {DM[W]['dml_linear']['spearman']:.2f} / {DM[W]['dml_forest']['spearman']:.2f} | {DM[R]['dml_linear']['spearman']:.2f} / {DM[R]['dml_forest']['spearman']:.2f}", f"{TM['dml_forests']:.0f} s", "no"],
             ["6", "TARNet / DragonNet", "uplift (deep)", f"Spearman {DU[W]['tarnet']['spearman']:.2f} / {DU[W]['dragonnet']['spearman']:.2f} | {DU[R]['tarnet']['spearman']:.2f} / {DU[R]['dragonnet']['spearman']:.2f}", f"{TM['deep_uplift']:.0f} s (CUDA)", "no"],
             ["6", "Fatigue-aware policy", "send / hold", f"{pc(FP[W]['policies']['fatigue_aware_net_value']['value_capture_vs_oracle'], 1)} | {pc(FP[R]['policies']['fatigue_aware_net_value']['value_capture_vs_oracle'], 1)} of oracle", f"{TM['fatigue_policy']:.1f} s", "yes (/predict-uplift)"]]
    table_slide(k, "Model inventory (2/2): bandits, survival and causal ML", rows, [0.7, 3.0, 1.9, 4.2, 1.7, 1.6], size=10, row_h=0.4, align=[CTR, L_, L_, L_, L_, L_])
    sl = content_slide(k, "Segmentation head-to-head: silhouette (higher is better)")
    ms = ["kmeans_gpu", "gmm_gpu", "hdbscan", "dec_autoencoder"]
    hbar_multi(sl, [NAME_METHOD[m] for m in ms], [(BL[t], [sg[t][m]["silhouette"] for m in ms]) for t in TIERS], 0.6, 1.5, 6.0, 4.6, [TEAL, PURPLE], fmt="0.000", size=11)
    hbar_multi(sl, [NAME_METHOD[m] for m in ms], [(BL[t], [sg[t][m]["davies_bouldin"] for m in ms]) for t in TIERS], 6.8, 1.5, 5.9, 4.6, [TEAL, PURPLE], fmt="0.00", size=11)
    text(sl, "Silhouette (higher is better)", 0.6, 6.12, 6, 0.3, 12, True, NAVY)
    text(sl, "Davies-Bouldin (lower is better)", 6.8, 6.12, 6, 0.3, 12, True, NAVY)
    callout(sl, "K-Means and GMM are close; K-Means wins ties and is the serving rule. HDBSCAN is noisier and needs the cap the most.", 0.6, 6.45, 12.1, 0.5, size=12)
    sl = content_slide(k, "Inference methods head-to-head: tighter intervals and fewer false alarms")
    mets = ["opened", "clicked", "primary", "net_revenue_per_contact"]
    for i, t in enumerate(TIERS):
        colbar(sl, ["Open", "Click", "Primary", "Net revenue"], [(lab, [V[t][m][key]["ci_width_reduction_pct"] for m in mets]) for lab, key in (("CUPED", "cuped"), ("CUPAC", "cupac"), ("Both", "cupac_plus_cuped"))],
               0.6 + i * 6.15, 1.5, 5.9, 3.5, [NAVY, TEAL, AMBER], fmt='0.0"%"', size=10)
        text(sl, f"{BL[t]}: CI-width reduction", 0.6 + i * 6.15, 5.05, 5.9, 0.3, 12, True, NAVY)
    rows = [["Monitoring rule", "A/A false-positive rate (open, 600 splits)"], ["Naive peeking at 1.96", " | ".join(f"{BL[t]} {pc(SQ[t]['aa']['open']['naive_peeking_fpr'], 1)}" for t in TIERS)],
            ["O'Brien-Fleming", " | ".join(f"{BL[t]} {pc(SQ[t]['aa']['open']['obf_fpr'], 1)}" for t in TIERS)], ["mSPRT", " | ".join(f"{BL[t]} {pc(SQ[t]['aa']['open']['msprt_fpr'], 1)}" for t in TIERS)]]
    table(sl, rows, 0.6, 5.45, 12.1, [3.0, 9.1], row_h=0.34, size=11, align=[L_, L_])
    sl = content_slide(k, "Bandits and survival models head-to-head")
    pol = ["random", "blast_generic", "linucb", "linear_ts", "neural"]
    hbar_multi(sl, [POLICY_LABEL[p] for p in pol], [(BL[t], [BD[t]["policies"][p]["holdout_value_vs_blast"] for p in pol]) for t in TIERS], 0.6, 1.5, 6.3, 4.4, [TEAL, PURPLE], fmt='0.0"x"', size=11)
    text(sl, "Holdout value, multiple of the blast", 0.6, 5.95, 6.3, 0.3, 12, True, NAVY)
    hbar(sl, ["Cox PH (GPU)", "lifelines Cox", "Discrete-time hazard"], [SV["cox_gpu"]["c_index_test"], SV["lifelines_check"]["c_index_test"], SV["discrete_time"]["c_index_test"]], 7.2, 1.5, 5.5, 2.4, [NAVY, GREY, TEAL], fmt="0.000", size=11)
    text(sl, "Held-out C-index (Hotel Wailea)", 7.2, 3.95, 5.5, 0.3, 12, True, NAVY)
    bullets(sl, [("Bandits:", "linear Thompson and LinUCB lead; the neural bandit is close but slower."), ("Survival:", "GPU Cox matches lifelines (coefficient correlation 0.9994); the hazard network trades a little ranking for timing.")], 7.2, 4.4, 5.5, 2.0, size=12.5)
    callout(sl, "The Revinate bandit multiple (10x+) is large because the blast's generic offer is so far from each guest's best offer.", 0.6, 6.45, 12.1, 0.5, size=12)

    # ---- uplift models head to head
    sl = content_slide(k, "Uplift models head-to-head: Spearman correlation with the true effect")
    keys = list(UPLIFT_LABEL)
    order = sorted(keys, key=lambda z: -(uplift_models(W)[z]["spearman"] + uplift_models(R)[z]["spearman"]))
    hbar_multi(sl, [UPLIFT_LABEL[z] for z in order], [(BL[t], [uplift_models(t)[z]["spearman"] for z in order]) for t in (W, R)], 0.6, 1.45, 12.1, 4.9, [PURPLE, TEAL], fmt="0.00", size=10.5)
    callout(sl, "DragonNet, TARNet and the DML models rank guests best in both tiers; the T- and R-learners are weakest on Hotel Wailea.", 0.6, 6.45, 12.1, 0.5, size=12)
    sl = content_slide(k, "Uplift models head-to-head: Qini coefficient and CATE RMSE")
    for i, t in enumerate((W, R)):
        m = uplift_models(t)
        od = sorted(keys, key=lambda z: -m[z]["qini_coef"])
        hbar(sl, [UPLIFT_LABEL[z] for z in od], [m[z]["qini_coef"] for z in od], 0.6 + i * 6.15, 1.75, 5.95, 3.1, [TEAL if z == od[0] else GREY for z in od], fmt="0.0000", size=8.5)
        text(sl, f"{BL[t]}: Qini coefficient (higher is better)", 0.6 + i * 6.15, 1.45, 5.9, 0.3, 11, True, NAVY)
        orr = sorted(keys, key=lambda z: m[z]["rmse"])
        hbar(sl, [UPLIFT_LABEL[z] for z in orr], [m[z]["rmse"] for z in orr], 0.6 + i * 6.15, 4.95, 5.95, 1.95, [TEAL if z == orr[0] else GREY for z in orr], fmt="0.000", size=7.5)
        text(sl, f"RMSE vs true CATE (lower is better)", 0.6 + i * 6.15, 4.72, 5.9, 0.25, 10.5, True, NAVY)
    # rank table
    rk = {}
    for t in (W, R):
        m = uplift_models(t)
        df_ = pd.DataFrame({z: {"qini": m[z]["qini_coef"], "spearman": m[z]["spearman"], "rmse": m[z]["rmse"], "top30": m[z].get("top30_value_capture", float("nan"))} for z in keys}).T
        r_ = pd.DataFrame({"qini": df_.qini.rank(ascending=False), "spearman": df_.spearman.rank(ascending=False), "rmse": df_.rmse.rank(), "top30": df_.top30.rank(ascending=False)})
        rk[t] = r_.assign(mean=r_.mean(1))
    tot = (rk[W]["mean"] + rk[R]["mean"]) / 2
    rows = [["Model", "W: Qini", "Spear.", "RMSE", "Top30", "W mean", "R: Qini", "Spear.", "RMSE", "Top30", "R mean", "Overall"]]
    for z in tot.sort_values().index:
        w_, r_ = rk[W].loc[z], rk[R].loc[z]
        rows.append([UPLIFT_LABEL[z], f"{w_.qini:.0f}", f"{w_.spearman:.0f}", f"{w_.rmse:.0f}", f"{w_.top30:.0f}", f"{w_['mean']:.1f}", f"{r_.qini:.0f}", f"{r_.spearman:.0f}", f"{r_.rmse:.0f}", f"{r_.top30:.0f}", f"{r_['mean']:.1f}", f"{tot[z]:.1f}"])
    table_slide(k, "Consensus ranking of the 11 uplift models (rank 1 = best)", rows, [3.2] + [0.8] * 11, size=10, row_h=0.4, align=[L_] + [CTR] * 11, highlight=[1],
                caption=f"Mean rank across Qini, Spearman, RMSE and top-30% capture, both tiers: best overall is {UPLIFT_LABEL[tot.idxmin()]}. The ranking is stable across tiers (rank correlation {rk[W]['mean'].corr(rk[R]['mean'], method='spearman'):.2f}).")
    rows = [["Stage", "Winner", "Why", "Runner-up / note"],
            ["1 Segmentation", NAME_METHOD[SG[W]["best_method"]], "top silhouette within tolerance; its decision rule is the serving rule", "GMM is close; HDBSCAN needs the cap most"],
            ["2 Variance reduction", "CUPAC + CUPED", "largest CI shrinkage on every metric", f"CUPAC alone; gain is {V[W]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.0f}% (Wailea) vs {V[R]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.0f}% (Revinate)"],
            ["2 Monitoring", "mSPRT", "lowest false-positive rate under peeking", "O'Brien-Fleming holds 5% too"],
            ["3 Pooling", "Hierarchical (small rare-event cohorts)", f"RMSE {HIER[R]['primary_rate']['rmse_vs_truth']['small_cohorts']['hierarchical']:.2f} vs {HIER[R]['primary_rate']['rmse_vs_truth']['small_cohorts']['no_pooling']:.2f} unpooled", "no pooling on large Wailea cohorts"],
            ["4 Offer routing", f"{POLICY_LABEL[max(BD[W]['policies'], key=lambda p: BD[W]['policies'][p]['holdout_value_capture'])]} (Wailea), {POLICY_LABEL[max(BD[R]['policies'], key=lambda p: BD[R]['policies'][p]['holdout_value_capture'])]} (Revinate)", "highest share of oracle value", "all learning policies within a few points"],
            ["5 Survival", "GPU Cox (ranking), hazard net (timing)", "C-index 0.785; send-day hit rate 39% vs 13% fixed", "lifelines confirms the Cox fit"],
            ["6 Uplift ranking", UPLIFT_LABEL[tot.idxmin()], "best mean rank across four metrics and both tiers", "DragonNet / TARNet / DML close behind"],
            ["6 Policy", "Send to all (micro-campaign)", "fatigue-aware policy cannot beat it at assumed economics", "guardrail monitors unsubscribe uplift"]]
    table_slide(k, "Winner per stage", rows, [2.0, 3.5, 3.9, 2.7], size=10.5, row_h=0.55, align=[L_] * 4)
    rows = [["Question", "Model family", "Needs randomised data?", "Best metric here", "Risk if used alone"],
            ["Which groups exist?", "Segmentation", "no", f"silhouette {sg[W]['kmeans_gpu']['silhouette']:.2f} / {sg[R]['kmeans_gpu']['silhouette']:.2f}", "groups may not be actionable"],
            ["Is the lift real?", "Frequentist / Bayesian", "yes", "Fieller CI 8.4-12.4x; P(micro>blast) = 1", "average hides cohort variation"],
            ["Which offer?", "Contextual bandit", "rewards (logged)", f"{pc(cp[W]['linear_ts']['holdout_value_capture'], 0)} / {pc(cp[R]['linucb']['holdout_value_capture'], 0)} of oracle", "exploration cost"],
            ["When to send?", "Survival", "no (alignment)", f"hit rate {pc(SV['timing']['hit_rate']['all']['model_timed'], 0)} vs 13%", "not a causal timing test"],
            ["Whom to mail?", "Uplift / DML / deep", "yes", f"Spearman up to {max(v['spearman'] for v in uplift_models(R).values()):.2f}", "needs baseline risk and cost"],
            ["Whom to hold back?", "Fatigue policy", "yes", f"{pc(FP[W]['policies']['fatigue_aware_net_value']['value_capture_vs_oracle'], 1)} of oracle", "unsubscribe uplift is noisy"]]
    table_slide(k, "Different questions, complementary answers", rows, [2.3, 2.5, 2.2, 3.0, 2.6], size=11, row_h=0.7, align=[L_] * 5,
                caption="The pipeline uses all of them: segments define the audience, bandits pick the offer, survival picks the day, uplift and the fatigue policy decide whether to send.")
    sl = content_slide(k, "Compute cost against quality")
    cats = ["Segmentation (4)", "Frequentist + CUPAC", "Hierarchical SVI", "Bandits (5)", "Survival (3)", "Meta-learners (7)", "DML + forest", "TARNet + DragonNet"]
    secs = [TM["segmentation"], TM["frequentist_tests"] + TM["variance_reduction"] + TM["sequential"] + TM["multiple_testing"], TM["bayesian_hierarchical"] + TM["bayesian"], TM["bandits"], TM["survival"], TM["meta_learners"], TM["dml_forests"], TM["deep_uplift"]]
    hbar(sl, cats, secs, 0.6, 1.5, 8.0, 4.9, [TEAL] * 8, fmt='0.0" s"', size=11)
    bullets(sl, [("Cheap and decisive:", "segmentation, tests and bandits take seconds."), ("Expensive:", "cross-fitted meta-learners and hierarchical SVI dominate; both run once per benchmark."),
                 ("Serving:", "none of it at request time; the API loads CPU bundles and answers in about a millisecond.")], 8.9, 1.7, 3.9, 4.5, size=13.5)
    callout(sl, f"The whole benchmark takes {sum(TM.values()):.0f} s on the RTX 3090.", 0.6, 6.45, 12.1, 0.5, size=12.5)


# ===================================================================================================== section 8
def preset_story(i: int, name: str, narrative: str) -> None:
    g = SC.GuestFeatures(**GUEST_PRESETS[name])
    seg, up = A.assign_microsegment(g), A.predict_uplift(g)
    send = f"; send on day {up.send_timing['optimal_send_day']:.0f} (predicted booking ~day {up.send_timing['predicted_booking_day']:.0f})" if up.send_timing else ""
    panel_slide("Story: campaign builder", f"Chapter 2.{i}: {name}", f"panel_builder{i}_1",
                [("Segment:", f"{seg.name} ({seg.segment_id}, {seg.segment_size:,} guests, below the cap)."), ("Prediction:", f"P(act) blast {pc(up.p_outcome_blast)} to micro {pc(up.p_outcome_micro)}; uplift {100 * up.uplift:+.2f} pts; unsubscribe uplift {100 * up.unsubscribe_uplift:+.2f} pts."),
                 ("Decision:", f"{up.quadrant.replace('_', ' ')}, net value ${up.net_value_usd:,.0f}: {up.action.replace('_', ' ')}{send}."), ("Why:", narrative)])


def build_s8() -> None:
    divider(ALL_SEC[7], "Following the dashboard from the executive readout to individual contacts and cohorts")
    k = "Story: the readout"
    panel_slide(k, "Chapter 1: the executive readout", "panel_exec_1", [("Revinate:", f"open {pc(rv_['treatment']['open_rate'], 1)} vs {pc(rv_['control']['open_rate'], 1)}, CTR {pc(rv_['treatment']['ctr'])} vs {pc(rv_['control']['ctr'])}, conversion {pc(rv_['treatment']['conversion_rate'])} (x{rv_['multiplier']:.2f}), unsubscribes {pc(rv_['treatment']['unsub_rate'])} (-72%)."),
                                                          ("Hotel Wailea:", f"repeat guests {pc(wl_['treatment']['repeat_rate'])} vs {pc(wl_['control']['repeat_rate'])} (+100.3%), ADR ${wl_['treatment']['adr_usd']:.2f}, ${S['incremental_value'][W]['incremental_net_revenue_per_1000_usd']:,.0f} incremental net revenue per 1,000 guests."),
                                                          ("First question:", "do the targets hold? The next panel checks all 16 claims.")])
    panel_slide(k, "Chapter 1: sixteen claims, sixteen checks", "panel_exec_2", [("PASS everywhere:", "open, CTR, conversion, unsubscribe, repeat rate, ADR, audience caps and the Stage-1 cap."), ("Careful wording:", "the 10x check reports the interval (8.38-12.44, contains 10) and the posterior probability, not just a pass."),
                                                                          ("Why it matters:", "a green board is the starting point, not the conclusion; the next panels show how sure we are.")])
    panel_slide(k, "Chapter 1: the funnel and the audience-size contrast", "panel_exec_3", [("Orange vs blue:", "blast vs micro-segment for open, CTR, primary outcome and unsubscribes in both tiers."), ("Pattern:", "the gain grows deeper in the funnel and unsubscribes fall.")])
    panel_slide(k, "Chapter 1: every cohort out-clicks its own blast look-alike", "panel_exec_4", [("Dots:", "each micro-campaign (blue) against the blast look-alike (orange) for the same cohort; below 5,000 contacts to the left of the cap line."), ("Honest note:", "bottom dots are Lapsed Value Seekers and Deal Hunters: they gain but remain poor click targets."),
                                                                                         ("Blast:", "the 50,000+ audiences sit far to the right.")])
    k = "Story: live decisions"
    panel_slide(k, "Chapter 2.0: the CRM Campaign Builder", "panel_builder1_1", [("Preset buttons:", "six guest profiles (four Hotel Wailea archetypes, two Revinate)."), ("What happens on click:", "the app calls the same function as POST /assign-microsegment and POST /predict-uplift."),
                                                                                   ("Output:", "segment, uplift, unsubscribe uplift, net value, quadrant, decision, a personalised email preview and the optimal send day.")])
    preset_story(1, "Anniversary Fine-Dining Repeater (Hotel Wailea)", "an anniversary-gap guest with high dining spend; the wine-pairing email is timed for the weeks around the stay anniversary.")
    preset_story(2, "90-Day Lead-Time Oceanview Suite Loyalist (Hotel Wailea)", "a planner who books 90 days ahead; the early-bird suite hold fits, and the send day moves with the booking window.")
    preset_story(3, "High-Ancillary Weekend Couple (Hotel Wailea)", "high cabana and excursion spend; a cabana and sunset-excursion offer, with a weekend-leisure send slot.")
    preset_story(4, "Over-mailed Deal Hunter, 26 emails/30d (Revinate benchmark)", "26 emails in 30 days: a Sleeping Dog. The model holds the send rather than adding to the pressure - the fatigue guardrail in action.")
    panel_slide(k, "Chapter 2.5: campaign preview and the POST /analyze-campaign read-out", "panel_builder1_2", [("Campaign preview:", "for a planned audience, expected opens, clicks, repeat guests and unsubscribes under blast vs micro-segment, using the segment's observed rates."), ("Read-out:", "counts in, verdict out: SRM, cap check, z / Fieller / Bayes per metric, unsubscribe guardrail."),
                                                                                              ("Verdict:", "PASS when the lift is significant, the audience is under the cap and unsubscribes fall by more than 65%.")])
    img_slide(k, "Chapter 2.6: the same decisions over the API (Swagger UI)", ASSETS / "swagger.png", "FastAPI documents and executes /analyze-campaign, /assign-microsegment and /predict-uplift live.", h=4.6)
    k = "Story: segmentation"
    panel_slide(k, "Chapter 3: the segmentation explorer", "panel_seg_1", [("Table:", "all four methods per tier before and after the cap: segments, largest segment, silhouette, Davies-Bouldin, purity audit."), ("Cap:", "largest before cap 18,488 (Revinate K-Means) becomes 4,886 after enforcement."), ("Selected:", "K-Means (marked).")])
    panel_slide(k, "Chapter 3: methods compared and the segment profile heat map", "panel_seg_2", [("Left:", "silhouette, Davies-Bouldin and purity bars per method and tier; the selected method is blue."), ("Right:", "the Hotel Wailea behavioural profile: red = high z-score, blue = low, for spa/dining/cabana share, lead time, recency, engagement, contacts.")])
    panel_slide(k, "Chapter 3: the named segments", "panel_seg_3", [("Each row:", "segment id, size, behavioural name, recommended offer, action and the rule that defines it."), ("Audit:", "86% of Hotel Wailea guests land in the segment named for their hidden archetype.")])
    k = "Story: statistics"
    panel_slide(k, "Chapter 4: frequentist tests", "panel_stats_1", [("Table:", "control and micro-segment rates, ratio, Fieller CI, z-test and Fisher p-values for every funnel metric."), ("Read:", "Revinate conversion 10.05x [8.38, 12.44]; Wailea repeat 2.00x [1.83, 2.20].")])
    panel_slide(k, "Chapter 4: CUPED / CUPAC", "panel_stats_3", [("Table and bars:", "variance reduction per metric for CUPED, CUPAC and both."), ("Reading:", "engagement-driven metrics gain 15-18%; rare outcomes gain 1-4%.")])
    panel_slide(k, "Chapter 4: sequential monitoring and multiplicity", "panel_stats_4", [("Top row:", "O'Brien-Fleming boundary, mSPRT evidence and A/A false-positive rates."), ("Bottom row:", "discoveries per procedure and the permutation-null false-discovery probabilities (raw 69% vs BH 4%).")])
    panel_slide(k, "Chapter 4: hierarchical pooling", "panel_stats_6", [("Left:", "per-cohort ratios no pooling, hierarchical and truth against audience size."), ("Right:", "error vs truth for the smallest third of cohorts: hierarchical wins on Revinate."), ("Reading:", "where counts are plentiful, no pooling is as good or better.")])
    k = "Story: bandits & survival"
    panel_slide(k, "Chapter 5: bandit policies", "panel_bandit_1", [("Table:", "cumulative regret, holdout value, multiple of the blast and share of the oracle's value for five policies in both tiers."), ("Plots:", "regret curves; random grows linearly, learners flatten.")])
    panel_slide(k, "Chapter 5: time-to-repeat-booking", "panel_bandit_2", [("KPI cards:", f"Cox C-index {SV['cox_gpu']['c_index_test']:.3f}, hazard ratio {SV['cox_gpu']['arm_hazard_ratio_all']:.2f}, model-timed hit rate {pc(SV['timing']['hit_rate']['all']['model_timed'], 1)} vs fixed day-30 {pc(SV['timing']['hit_rate']['all']['fixed_day_30'], 1)}, {SV['rmst_365']['diff_days_earlier']:.0f} days earlier."),
                                                                         ("Curves:", "micro-segment guests re-book faster; the model tracks the observed curves.")])
    panel_slide(k, "Chapter 5: each cohort re-books in its own window", "panel_bandit_3", [("Hazard curves:", "predicted re-booking hazard per 15-day interval for the six Hotel Wailea cohorts; the peak sets the cohort's send day."), ("Caution:", "alignment of sends with re-bookings is not a randomised timing experiment.")])
    k = "Story: causal ML"
    panel_slide(k, "Chapter 6: uplift models", "panel_causal_1", [("Table:", "Qini coefficient, CATE RMSE, Spearman and top-30% capture for all 11 models, both tiers."), ("Leaders:", "CausalForestDML, TARNet and DragonNet on Qini; DragonNet, TARNet and LinearDML on rank correlation (Hotel Wailea).")])
    panel_slide(k, "Chapter 6: Qini curves", "panel_causal_2", [("Curves:", "incremental outcomes per 1,000 guests as targeting widens, against random targeting."), ("Reading:", "all leading learners bend well above the diagonal; the differences among them are small.")])
    panel_slide(k, "Chapter 6: persuasion quadrants", "panel_causal_4", [("Confusion matrices:", "predicted vs true quadrant; accuracy 93% (Wailea) and 84% (Revinate)."), ("Hard cases:", "Lost Causes and Sleeping Dogs are rare and are partly mistaken for each other.")])
    panel_slide(k, "Chapter 6: fatigue policy and LTV sensitivity", "panel_causal_5", [("Left:", "net value captured by each policy: sending to everyone is already at the ceiling."), ("Right:", "suppressing Sleeping Dogs pays only if an unsubscribe costs 10-25x the assumed LTV, and the estimated policy cannot capture it.")])
    panel_slide(k, "Chapter 6: the honest reading", "panel_causal_6", [("Table:", "policy results for both tiers."), ("Yellow box:", "the dashboard states the limitation: unsubscribe uplift is too noisy to beat send-all by suppressing.")])
    build_flow_story()


rv_, wl_ = ARMS[R], ARMS[W]


def pack_stages(stages: list[dict], budget: float = 5.0) -> list[tuple[int, int]]:
    """Greedy split of the 11 stages into slides so every metric table fits (long values wrap to 2-3 lines)."""
    out, lo, used = [], 0, 0.0
    for i, s in enumerate(stages):
        h = sum(0.06 + 0.15 * max(1, -(-len(k) // 62), -(-len(v) // 82)) for k, v in s["metrics"].items())
        if used + h > budget and i > lo:
            out.append((lo, i))
            lo, used = i, 0.0
        used += h
    out.append((lo, len(stages)))
    return out


def build_flow_story() -> None:
    k = "Story: end-to-end flow"
    divider("Chapter 7: the end-to-end flow tab", "Overall metrics, per-stage metrics, six contact journeys and six cohort pipelines", kicker="STORY CHAPTER")
    story_slide(k, "Chapter 7: overall and per-stage metrics on one page", ASSETS / "story_flow_overall_metrics.png",
                [("Top:", "overall control-vs-micro-segment metrics for both tiers."), ("Cards:", "conversion x10.05, unsubscribes -72%, repeat +100.3%, largest micro-audience 4,900, $2.82M incremental net revenue."),
                 ("Below:", "the headline each analysis stage produced, with a verdict.")], img_w=8.4)
    story_slide(k, "Chapter 7: the stage scoreboard", ASSETS / "story_flow_stage_metrics.png", [("Columns:", "one per tier, so each stage's conclusion is comparable."), ("Verdicts:", "'the 10x is a point estimate with a wide CI'; 'send-all is near-optimal'."),
                                                                                            ("Same data:", "generated from src/flow.py, shared with the README and this deck.")], img_w=8.4)
    # ---- Flow A
    divider("Flow A: six contact journeys", "Real simulated contacts traced through 12 steps beside the cohort-arm population rate", kicker="STORY CHAPTER")
    for i, (lbl, row, steps) in enumerate(JOURNEYS, 1):
        arm = "micro-segment" if row.campaign_type else "batch-and-blast"
        head, tail = lbl.split(": ", 1) if ": " in lbl else (lbl, "")
        sl = content_slide(f"Story: Flow A, journey {i}", head)
        text(sl, tail, 0.6, 1.3, 12.1, 0.55, 14, False, MUTED)
        picture(sl, ASSETS / f"story_journey_{i}_strip.png", 0.6, 1.95, 12.1, 2.85)
        bad = [s for s in steps if s["ok"] is False]
        okc = sum(1 for s in steps if s["ok"])
        pts = [("Contact:", f"#{int(row.guest_id)}, {arm}, {BL[row.property_cohort]}, cohort {row.cohort_id} ({short(row.cohort_name, 52)})."),
               ("Healthy steps:", f"{okc} of 12 green" + (f"; red: {', '.join(s['step'].split(' (')[0] for s in bad)}." if bad else ".")),
               ("Decision:", next(s["detail"] for s in steps if s["step"].startswith("Causal uplift"))[:230]),
               ("Truth:", next(s["detail"] for s in steps if s["step"].startswith("Ground truth"))[:230])]
        bullets(sl, pts, 0.7, 5.0, 11.9, 1.95, size=12.5, gap=4)
        sl = content_slide(f"Story: Flow A, journey {i}", f"Journey {i} in detail: step, outcome and the population rate beside it")
        rows = [["Step", "OK", "This contact", "Population rate (same cohort-arm)"]] + [[s["step"], {True: "yes", False: "no", None: "n/a"}[s["ok"]], s["detail"], s["population"]] for s in steps]
        table(sl, rows, 0.6, 1.4, 12.1, [1.9, 0.5, 6.1, 3.6], row_h=0.43, size=8.5, align=[L_, CTR, L_, L_], bold_first_col=True)
    # ---- Flow B
    divider("Flow B: six cohort pipelines", "Each micro-segment cohort goes through 11 analysis stages to a ship or hold decision", kicker="STORY CHAPTER")
    for i, tr in enumerate(TR, 1):
        c = tr["ctx"]
        sc = tr["scorecard"]
        sl = content_slide(f"Story: Flow B, cohort {i}", short(tr["name"], 84))
        picture(sl, ASSETS / f"story_scenario_{i}_strip.png", 1.2, 1.4, 10.9, 2.5)
        rows = [["Stage", "Headline metric", "Supports shipping?"]] + [[s["stage"], s["headline"], {True: "yes", False: "no", None: "n/a"}[s["ok"]]] for s in tr["stages"]]
        table(sl, rows, 0.6, 4.0, 12.1, [2.3, 8.3, 1.5], row_h=0.245, size=9, align=[L_, L_, CTR], bold_first_col=True)
        notes(sl, f"{BL[c['tier']]} cohort {c['cohort_id']} ({tr['cohort_name']}); decision {sc['Decision']}; primary {sc['Primary C']} to {sc['Primary T']}.")
        for lo, hi in pack_stages(tr["stages"]):
            lab = f"stage {lo + 1}" if hi - lo == 1 else f"stages {lo + 1}-{hi}"
            sl = content_slide(f"Story: Flow B, cohort {i}", f"{short(tr['name'].split(' (')[0], 70)}: {lab}")
            rows = [["Stage", "Metric", "Value"]] + [[s["stage"], kk, v] for s in tr["stages"][lo:hi] for kk, v in s["metrics"].items()]
            table(sl, rows, 0.6, 1.4, 12.1, [2.0, 4.6, 5.5], row_h=0.22, size=9, align=[L_, L_, L_], bold_first_col=True)
    sl = content_slide("Story: Flow B", "Scenario scorecard as shown in the dashboard")
    picture(sl, ASSETS / "story_scorecard.png", 0.6, 1.45, 12.1, 3.6)
    bullets(sl, [("Six rows:", "primary rates, ratio, p, P(T>C), CUPED shrink, mSPRT day, BH q, hierarchical ratio, predicted vs true uplift, net revenue and decision."),
                 ("Five SHIP, one HOLD:", "the deal-hunter cohort has no conversions in either arm."),
                 ("Read the caveat:", "86x and 'n/a' ratios come from 0-2 control events; use the hierarchical ratio.")], 0.7, 5.3, 11.9, 1.6, size=14)
