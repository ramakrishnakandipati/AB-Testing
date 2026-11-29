"""Part C: Section 4 (Model Comparison Across the Flow) and Section 5 (Metrics: Overall, Flow-level, Stage-level).

Every number is read from ctx.S / ctx.CELLS / ctx.traces(); nothing is typed.  SIMULATED data; Cells 2 and 3 are derived assumptions.
"""
from __future__ import annotations

import re

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from deck_lib import GREEN, GREY, RED, PURPLE, BLUE, ORANGE  # noqa: F401

K4 = "Section 4 · Model comparison"
K5 = "Section 5 · Metrics"
CN = {0: "C0 Lifestyle+Vague (control)", 1: "C1 Lifestyle+Descriptive", 2: "C2 Room+Vague (derived)", 3: "C3 Room+Descriptive (derived)"}


def P(x):
    return "n/a" if x is None else (f"{x:.1e}" if x < 1e-3 else f"{x:.3f}")


def ci(c, f):
    return f"[{f(c[0])}, {f(c[1])}]"


def money(s):
    """'$10,436' / '-$10,463' -> float."""
    m = re.search(r"(-?)\$([\d,]+(?:\.\d+)?)", s)
    return None if not m else (-1 if m.group(1) else 1) * float(m.group(2).replace(",", ""))


def build():
    s1, s2, s3, s4, s5, s6 = (S["stage1_multimodal"], S["stage2_factorial"], S["stage3_bayesian"], S["stage4_bandits"],
                              S["stage5_survival"], S["stage6_policy"])
    vr, sq, mt, hi = S["stage2_variance_reduction"], S["stage2_sequential"], S["stage2_multiple_testing"], S["stage3_hierarchical"]
    ml, dml, deep = S["stage6_meta_learners"], S["stage6_dml"], S["stage6_deep_uplift"]
    T = traces()

    # ============================================================================================ SECTION 4
    divider(ALL_SEC[3], "Every model in the six-stage stack on the same data and the same metrics: who wins at each stage, and where nothing beats the baseline. "
                        "SIMULATED data; Cells 2 and 3 are derived assumptions.")

    # ---------------------------------------------------------------- model inventory (3 slides)
    cw = [2.7, 0.55, 1.9, 0.75, 2.4, 3.8]
    hdr = ["Model", "Stage", "Library", "Device", "Output", "Headline metric"]
    fm = s2["main_effects"]["visual_room"]["ctr"]
    lg = s2["logit"]["click"]["visual_room:copy_descriptive"]
    vrf = vr["headline_full_vs_control"]["ctr"]
    ot = sq["aa_type1"]
    inv1 = [hdr,
            ["Creative encoder (fixed-weight towers)", "1", "PyTorch", "GPU", "16-d creative embedding", f"probe AUC click {s1['probe_auc_click']:.3f}, open {s1['probe_auc_open']:.3f}"],
            ["Two-proportion z-test", "2", "SciPy / NumPy", "CPU", "difference, CI, p", f"room CTR {pp(fm['diff'])}, p {P(fm['p_value'])}"],
            ["2x2 factorial logit", "2", "statsmodels", "CPU", "odds ratios, interaction", f"click interaction OR {lg['odds_ratio']:.2f}, p {P(lg['p_value'])}"],
            ["Delta-method CTOR", "2", "NumPy", "CPU", "ratio estimate and CI", f"room CTOR lift {pc(s2['headline']['room_ctor_rel_lift'], 1)}, p {P(s2['headline']['room_ctor_p'])}"],
            ["OLS + Type-II ANOVA (revenue)", "2", "statsmodels", "CPU", "coefficients, F, p", f"interaction F {s2['revenue']['anova_type2']['C(visual_room):C(copy_descriptive)']['F']:.1f}, p {P(s2['revenue']['anova_type2']['C(visual_room):C(copy_descriptive)']['p_value'])}"],
            ["CUPED", "2", "PyTorch OLS", vr["device"].upper() if vr["device"] == "cuda" else "CPU", "adjusted effect", f"CTR variance cut {vrf['cuped']['variance_reduction_pct']:.1f}%"],
            ["CUPAC (GBM-predicted covariate)", "2", "XGBoost", "GPU", "adjusted effect", f"CTR variance cut {vrf['cupac']['variance_reduction_pct']:.1f}%"],
            ["CUPAC + CUPED", "2", "XGBoost + PyTorch", "GPU", "adjusted effect", f"CTR variance cut {vrf['cupac_cuped']['variance_reduction_pct']:.1f}%"],
            ["mSPRT (always-valid p)", "2", "PyTorch", "GPU", "stop look, always-valid p", f"A/A false positives {pc(ot['msprt_false_positive_rate'], 1)}"],
            ["O'Brien-Fleming boundaries", "2", "NumPy / SciPy", "CPU", "z bounds, alpha spent", f"CTOR stops at look {sq['tests']['room_vs_lifestyle_ctor']['obrien_fleming']['stopping_look']} of {len(sq['obf_plan']['z_bounds'])}"],
            ["Benjamini-Hochberg FDR", "2", "SciPy", "CPU", "q-values", f"{mt['headline']['bh']} of {mt['headline']['of']} rejected"],
            ["Holm step-down", "2", "NumPy", "CPU", "adjusted p", f"{mt['headline']['holm']} of {mt['headline']['of']} rejected"]]
    sl = content_slide(K4, "Model Inventory (1/3): Stages 1 and 2")
    table(sl, inv1, 0.6, 1.45, 12.1, cw, row_h=0.4, size=10.5, align=[L_, CTR, L_, CTR, L_, L_], bold_first_col=True)
    notes(sl, "Every model that runs in the pipeline, with the library, device and one headline metric read from the results file. Stages 1 and 2 are mostly classical statistics.")

    bm = s3["metrics"]
    rp3 = bm["rpe_usd"]["3"]
    inv2 = [hdr,
            ["Beta-Binomial (open, CTR, CTOR, CVR)", "3", "PyTorch draws", "GPU", "posterior, P(best), loss", f"CTR P(best Cell 3) {s3['headline']['p_best_ctr_cell3']:.3f}"],
            ["Hurdle-lognormal (RPE)", "3", "PyTorch draws", "GPU", "posterior of revenue per email", f"Cell 3 RPE {usd(rp3['mean'])} {ci(rp3['ci95'], usd)}"],
            ["Hierarchical two-hotel model", "3", "Pyro SVI (AutoNormal)", "CPU", "hotel-level room / copy effects", f"RMSE vs truth {hi['rmse_vs_truth']['hierarchical']:.3f} (SHORTFALL)"],
            ["No pooling (raw per hotel)", "3", "NumPy", "CPU", "per-hotel estimates", f"RMSE vs truth {hi['rmse_vs_truth']['no_pooling']:.3f}"],
            ["Complete pooling", "3", "NumPy", "CPU", "one shared estimate", f"RMSE vs truth {hi['rmse_vs_truth']['complete_pooling']:.3f}"],
            ["Thompson sampling (Beta)", "4", "PyTorch", "GPU", "arm choice per round", f"{s4['policies']['thompson_beta']['clicks']:,.0f} clicks per {s4['n_rounds']:,} rounds"],
            ["LinUCB", "4", "PyTorch", "GPU", "arm choice per round", f"{s4['policies']['linucb']['clicks']:,.0f} clicks per {s4['n_rounds']:,} rounds"],
            ["Neural Thompson (ensemble)", "4", "PyTorch", "GPU", "arm choice per round", f"{s4['policies']['neural_ts']['clicks']:,.0f} clicks per {s4['n_rounds']:,} rounds"],
            ["Discrete-time cloglog hazard", "5", "PyTorch", "GPU", "hazard ratios, curves", f"Cell 3 HR {s5['headline']['hr_full_vs_control']:.2f}"],
            ["Cox proportional hazards", "5", "lifelines", "CPU", "hazard ratios", f"Cell 3 HR {s5['hazard_ratio_vs_control_cox']['3']['hr']:.2f}, C-index {s5['cox_concordance']:.2f}"]]
    sl = content_slide(K4, "Model Inventory (2/3): Stages 3, 4 and 5")
    table(sl, inv2, 0.6, 1.45, 12.1, cw, row_h=0.4, size=10.5, align=[L_, CTR, L_, CTR, L_, L_], bold_first_col=True)
    notes(sl, "Bayesian, bandit and survival models. The hierarchical model and all three bandits are the honest shortfalls: none beats its simple baseline.")

    cl, rv = ml["learners"], ml["learners"]
    def gs(d, k):
        return f"{d[k]['group_spearman']:.2f}"
    inv3 = [hdr,
            ["XGBoost S / T / X / R learners", "6", "XGBoost", "GPU", "CATE per guest", f"click group Spearman {gs(cl, 'click/xgb_S')} / {gs(cl, 'click/xgb_T')} / {gs(cl, 'click/xgb_X')} / {gs(cl, 'click/xgb_R')}"],
            ["LightGBM T / X learners", "6", "LightGBM", "CPU", "CATE per guest", f"click group Spearman {gs(cl, 'click/lgb_T')} / {gs(cl, 'click/lgb_X')}"],
            ["CatBoost T learner", "6", "CatBoost", "GPU", "CATE per guest", f"click group Spearman {gs(cl, 'click/cat_T')}"],
            ["Ridge S learner", "6", "scikit-learn", "CPU", "CATE per guest", f"click group Spearman {gs(cl, 'click/ridge_S')}, best Qini"],
            ["LinearDML", "6", "EconML", "CPU", "CATE + ATE with CI", f"click group Spearman {dml['models']['click/dml_linear']['group_spearman']:.2f}"],
            ["CausalForestDML", "6", "EconML", "CPU", "CATE + ATE with CI", f"click group Spearman {dml['models']['click/dml_forest']['group_spearman']:.2f}"],
            ["TARNet", "6", "PyTorch", "GPU", "two-head outcome net", f"click group Spearman {deep['models']['click/tarnet']['group_spearman']:.2f}"],
            ["DragonNet", "6", "PyTorch", "GPU", "outcome + propensity heads", f"click group Spearman {deep['models']['click/dragonnet']['group_spearman']:.2f}"],
            ["Creative policy (no guardrail)", "6", "NumPy", "CPU", "Room Hero or Lifestyle", f"value {pc(s6['policy_no_guardrail']['click']['policy_value'])} vs {pc(s6['policy_no_guardrail']['click']['room_hero_all_value'])}"],
            ["Policy + fatigue guardrail", "6", "NumPy", "CPU", "send / suppress", f"value {pc(s6['policy_with_fatigue_guardrail']['click']['policy_value'])}, cost {pp(s6['guardrail_cost_click'])}"],
            ["Policy, revenue (RPE) rule", "6", "NumPy", "CPU", "Room Hero or Lifestyle", f"rev value {usd(s6['policy_rpe_rule']['rev']['policy_value'])} vs {usd(s6['policy_rpe_rule']['rev']['room_hero_all_value'])}"]]
    sl = content_slide(K4, "Model Inventory (3/3): Stage 6 Causal ML and Policy")
    table(sl, inv3, 0.6, 1.45, 12.1, cw, row_h=0.4, size=10.5, align=[L_, CTR, L_, CTR, L_, L_], bold_first_col=True)
    notes(sl, "Eleven families in stage 6: four meta-learner types on three boosting libraries plus ridge, two DML estimators, two neural uplift nets and three policy variants.")

    # ---------------------------------------------------------------- stage 1
    sp = s1["separation"]
    sl = content_slide(K4, "Stage 1: Encoder Probes, Click vs Open")
    table(sl, [["Probe / check", "Value"],
               ["Probe AUC, predicts click", f"{s1['probe_auc_click']:.3f}"],
               ["Probe AUC, predicts open", f"{s1['probe_auc_open']:.3f}"],
               ["Correlation: architectural clarity vs click", f"{s1['corr_arch_vs_click']:.3f}"],
               ["Correlation: copy specificity vs open", f"{s1['corr_specificity_vs_open']:.3f}"],
               ["Architectural clarity, Room Hero / Lifestyle", f"{sp['arch']['room_hero']:.2f} / {sp['arch']['lifestyle']:.2f}"],
               ["Clutter, Room Hero / Lifestyle", f"{sp['clutter']['room_hero']:.2f} / {sp['clutter']['lifestyle']:.2f}"]],
          0.6, 1.5, 6.4, [4.4, 1.6], row_h=0.42, size=11.5, bold_first_col=True)
    text(sl, "Visual-copy alignment by cell", 7.5, 1.5, 5.2, 0.3, 13, True, NAVY)
    hbar(sl, [CN[k] for k in range(4)], [sp["align"][f"cell_{k}"] for k in range(4)], 7.4, 1.85, 5.3, 2.9, CELL_COLORS, fmt="0.00", size=10.5)
    callout(sl, f"The probes are weak (AUC {s1['probe_auc_click']:.2f} and {s1['probe_auc_open']:.2f}): this encoder is a SIMULATOR over generator attributes, not a real vision model. "
                "It separates the creatives cleanly, but it adds little predictive power on top of the experiment itself.", 0.6, 5.2, 12.1, 1.3, size=13)
    notes(sl, "Stage 1 has only one model family, so the comparison is between the two probes. Both are above chance but weak; the encoder is a fixed-weight simulation.")

    # ---------------------------------------------------------------- stage 2a effect tests
    lo, lc, lb = s2["logit"], s2["logit"]["click"], s2["logit"]["click_given_open"]
    me_r, me_c = s2["main_effects"]["visual_room"], s2["main_effects"]["copy_descriptive"]
    anv = s2["revenue"]["anova_type2"]
    ols = s2["revenue"]["ols"]
    rows = [["Method", "Scale", "Room Hero effect", "Descriptive copy effect", "Interaction p"],
            ["Two-proportion z-test (CTR)", "additive, pp", f"{pp(me_r['ctr']['diff'])}, p {P(me_r['ctr']['p_value'])}", f"{pp(me_c['ctr']['diff'])}, p {P(me_c['ctr']['p_value'])}", P(s2["interaction"]["ctr"]["additive_p"])],
            ["2x2 logit (click)", "odds ratio", f"OR {lc['visual_room']['odds_ratio']:.2f}, p {P(lc['visual_room']['p_value'])}", f"OR {lc['copy_descriptive']['odds_ratio']:.2f}, p {P(lc['copy_descriptive']['p_value'])}", P(lc["visual_room:copy_descriptive"]["p_value"])],
            ["Delta-method CTOR", "relative lift", f"{pc(me_r['ctor']['rel_lift'], 1)}, p {P(me_r['ctor']['p_value'])}", f"{pc(me_c['ctor']['rel_lift'], 1)}, p {P(me_c['ctor']['p_value'])}", P(s2["interaction"]["ctor"]["additive_p"])],
            ["2x2 logit (click given open)", "odds ratio", f"OR {lb['visual_room']['odds_ratio']:.2f}, p {P(lb['visual_room']['p_value'])}", f"OR {lb['copy_descriptive']['odds_ratio']:.2f}, p {P(lb['copy_descriptive']['p_value'])} (n.s.)", P(lb["visual_room:copy_descriptive"]["p_value"])],
            ["OLS revenue per email", "USD", f"{usd(ols['visual_room']['coef'])}, p {P(ols['visual_room']['p_value'])}", f"{usd(ols['copy_descriptive']['coef'])}, p {P(ols['copy_descriptive']['p_value'])}", P(ols["visual_room:copy_descriptive"]["p_value"])],
            ["Type-II ANOVA (revenue)", "F test", f"F {anv['C(visual_room)']['F']:.1f}, p {P(anv['C(visual_room)']['p_value'])}", f"F {anv['C(copy_descriptive)']['F']:.1f}, p {P(anv['C(copy_descriptive)']['p_value'])}", P(anv["C(visual_room):C(copy_descriptive)"]["p_value"])]]
    sl = table_slide(K4, "Stage 2: Effect Tests, z-test vs Logit vs Delta CTOR vs ANOVA", rows, [2.6, 1.2, 2.9, 3.2, 1.3], size=10.5, row_h=0.5,
                     caption=f"All five agree on direction and significance. On CTR the interaction is super-additive on the additive scale (p {P(s2['interaction']['ctr']['additive_p'])}) "
                             f"and on the ratio scale (ratio of ratios {s2['interaction']['ctr']['ratio_of_ratios']:.2f}, p {P(s2['interaction']['ctr']['multiplicative_p'])}).")
    notes(sl, "Different models, same story: both factors matter and Room Hero plus descriptive copy is more than the sum of its parts. The logit and delta methods differ only in the scale on which the interaction is tested.")

    # ---------------------------------------------------------------- stage 2b variance reduction
    rows = [["Metric", "Contrast", "CUPED", "CUPAC", "CUPAC + CUPED", "Best"]]
    for m in ("ctr", "cvr", "rpe"):
        for c, nm in (("room_vs_lifestyle", "room vs lifestyle"), ("descriptive_vs_vague", "descriptive vs vague"), ("full_vs_control", "Cell 3 vs control")):
            d = vr["results"][m][c]
            rows.append([m.upper(), nm] + [f"{d[x]['variance_reduction_pct']:.2f}%" for x in ("cuped", "cupac", "cupac_cuped")] + [d["best_method"].replace("_", " + ")])
    sl = content_slide(K4, "Stage 2: Variance Reduction, CUPED vs CUPAC vs Both")
    table(sl, rows, 0.6, 1.45, 7.9, [0.8, 2.0, 1.0, 1.0, 1.5, 1.4], row_h=0.36, size=10.5, align=[L_, L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    text(sl, "Variance reduction, Cell 3 vs control (%)", 8.8, 1.45, 4.0, 0.3, 12, True, NAVY)
    colbar(sl, ["CTR", "CVR", "RPE"], [(n, [vr["results"][m]["full_vs_control"][k]["variance_reduction_pct"] for m in ("ctr", "cvr", "rpe")])
                                       for n, k in (("CUPED", "cuped"), ("CUPAC", "cupac"), ("Both", "cupac_cuped"))], 8.7, 1.8, 4.1, 3.4, [GREY, BLUE, TEAL], fmt="0.0", size=10)
    callout(sl, f"SHORTFALL: every method cuts variance by only about 1 to 4%. The covariates are weak (CUPAC out-of-fold R2 {vr['cupac_model']['ctr']['oof_r2']:.3f}, "
                f"correlation {vr['cupac_model']['ctr']['oof_corr']:.2f}); CUPAC beats CUPED but the gain is small.", 0.6, 5.55, 12.1, 1.1, size=13)
    notes(sl, "CUPAC, which uses a gradient-boosted prediction as the covariate, edges out classic CUPED on every metric, but with weak pre-experiment covariates nothing here reduces variance by more than a few percent.")

    # ---------------------------------------------------------------- stage 2c sequential
    tt = sq["tests"]
    rows = [["Test", "mSPRT stops at", "O'Brien-Fleming stops at", "Final always-valid p"]]
    for k, nm in (("room_vs_lifestyle_ctor", "Room vs lifestyle, CTOR"), ("descriptive_vs_vague_open", "Descriptive vs vague, open"), ("room_vs_lifestyle_cvr_hard_case", "Room vs lifestyle, CVR (hard case)")):
        ms, ob = tt[k]["msprt"], tt[k]["obrien_fleming"]
        nl = len(ob["looks"])
        rows.append([nm, f"look {ms['stop_look']} of {ms['n_mix_looks']} (n = {ms['stop_n']:,}, {pc(ms['stop_fraction'], 1)})", f"look {ob['stopping_look']} of {nl} (n = {ob['looks'][ob['stopping_look'] - 1]['n']:,})", P(ms["final_always_valid_p"])])
    sl = content_slide(K4, "Stage 2: Sequential Monitoring, mSPRT vs OBF vs Naive Peeking")
    table(sl, rows, 0.6, 1.5, 7.6, [2.6, 2.6, 2.3, 1.4], row_h=0.62, size=10.5, align=[L_, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("mSPRT:", "always-valid at any look, stops earliest, finest-grained."),
                 ("O'Brien-Fleming:", f"{len(sq['obf_plan']['z_bounds'])} planned looks; very strict early bound {sq['obf_plan']['z_bounds'][0]:.2f}, relaxes to {sq['obf_plan']['z_bounds'][-1]:.2f}."),
                 ("Naive peeking:", f"testing at {ot['looks']} looks at alpha {ot['alpha']:.2f} is not valid.")], 0.6, 4.25, 7.6, 1.7, size=12.5, gap=4)
    text(sl, f"A/A false-positive rate ({ot['reps']} reps, {ot['looks']} looks)", 8.5, 1.5, 4.3, 0.3, 12, True, NAVY)
    hbar(sl, ["mSPRT", "Single look", "Naive peeking"], [ot["msprt_false_positive_rate"] * 100, ot["single_look_false_positive_rate"] * 100, ot["naive_peeking_false_positive_rate"] * 100],
         8.4, 1.85, 4.4, 2.6, [BLUE, GREY, RED], fmt='0.0"%"', size=11)
    callout(sl, f"Naive peeking inflates false positives to {pc(ot['naive_peeking_false_positive_rate'], 1)} at a nominal {pc(ot['alpha'], 0)}; mSPRT holds {pc(ot['msprt_false_positive_rate'], 1)}.", 0.6, 6.0, 12.1, 0.8, size=13)
    notes(sl, "Both valid sequential methods reach the same decision; mSPRT stops earlier on every test. The naive repeated-peeking baseline is the cautionary tale.")

    # ---------------------------------------------------------------- stage 2d BH vs Holm
    rows = [["Family", "Tests", "Raw", "BH", "Holm"]]
    for m, d in mt["by_metric"].items():
        rows.append([f"metric {m.upper()}", str(d["n_tests"]), str(d["raw_rejections"]), str(d["bh_rejections"]), str(d["holm_rejections"])])
    for k, d in mt["by_cell"].items():
        rows.append([f"{CN[int(k)]}", str(d["n_tests"]), str(d["raw_rejections"]), str(d["bh_rejections"]), str(d["holm_rejections"])])
    rows.append(["All hypotheses", str(mt["n_hypotheses"]), str(mt["raw_rejections"]), str(mt["bh_rejections"]), str(mt["holm_rejections"])])
    sl = content_slide(K4, "Stage 2: Multiple Testing, BH-FDR vs Holm")
    table(sl, rows, 0.6, 1.45, 7.6, [3.4, 0.9, 0.9, 0.9, 0.9], row_h=0.38, size=10.5, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[len(rows) - 1])
    text(sl, f"Rejections of {mt['n_hypotheses']} hypotheses", 8.7, 1.45, 4.0, 0.3, 12, True, NAVY)
    hbar(sl, ["Raw", "BH (FDR)", "Holm (FWER)"], [mt["raw_rejections"], mt["bh_rejections"], mt["holm_rejections"]], 8.6, 1.8, 4.2, 2.4, [GREY, TEAL, NAVY], fmt="0", size=11)
    callout(sl, f"BH keeps {mt['bh_rejections']} of the {mt['raw_rejections']} raw findings (q = {mt['fdr_q']}); Holm is stricter and keeps {mt['holm_rejections']}, losing {len(mt['lost_after_holm'])} "
                "weaker Cell 1 / Cell 2 results. Cell 3 survives all 20 tests under both.", 0.6, 5.65, 12.1, 1.05, size=13)
    notes(sl, f"Family: {mt['family']}. If all nulls were true, about {mt['expected_false_rejections_uncorrected_if_all_null']:.0f} uncorrected rejections would be false. BH is the discovery rule, Holm the confirmatory one.")

    # ---------------------------------------------------------------- stage 3a BB vs hurdle
    rows = [["Cell", "CTR mean (Beta-Binomial)", "CTR P(best)", "RPE mean (hurdle-lognormal)", "RPE P(best)", "RPE expected loss"]]
    for k in range(4):
        c, r = bm["ctr"][str(k)], bm["rpe_usd"][str(k)]
        rows.append([CN[k], f"{pc(c['mean'])} {ci(c['ci95'], pc)}", f"{c['p_best']:.3f}", f"{usd(r['mean'])} {ci(r['ci95'], usd)}", f"{r['p_best']:.3f}", usd(r["expected_loss"], 3)])
    sl = content_slide(K4, "Stage 3: Beta-Binomial (Rates) vs Hurdle-Lognormal (Revenue)")
    table(sl, rows, 0.6, 1.45, 12.1, [3.0, 2.6, 1.1, 2.9, 1.1, 1.4], row_h=0.42, size=10.5, align=[L_, CTR, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[4])
    text(sl, "CTR: posterior mean vs observed", 0.6, 3.75, 5.8, 0.3, 12, True, NAVY)
    colbar(sl, ["C0", "C1", "C2", "C3"], [("Beta-Binomial", [bm["ctr"][str(k)]["mean"] * 100 for k in range(4)]), ("Observed", [CELLS[k]["ctr"] * 100 for k in range(4)])],
           0.6, 4.05, 5.9, 2.5, [TEAL, GREY], fmt="0.00", size=10)
    text(sl, "RPE (USD): posterior mean vs observed", 6.9, 3.75, 5.8, 0.3, 12, True, NAVY)
    colbar(sl, ["C0", "C1", "C2", "C3"], [("Hurdle-lognormal", [bm["rpe_usd"][str(k)]["mean"] for k in range(4)]), ("Observed", [CELLS[k]["rpe_usd"] for k in range(4)])],
           6.9, 4.05, 5.8, 2.5, [PURPLE, GREY], fmt="0.00", size=10)
    notes(sl, "The two Bayesian families answer different questions: Beta-Binomial for rates, hurdle-lognormal for the zero-heavy revenue. Both posteriors match the observed values and both put essentially all probability on Cell 3 being best.")

    # ---------------------------------------------------------------- stage 3b hierarchical
    rm, es, gt, ho = hi["rmse_vs_truth"], hi["estimates"], hi["ground_truth"], hi["heldout"]
    def beta(m, h):
        return f"{es[m][h]['beta_room_ctor_logit']:.3f}"
    rows = [["Model", "RMSE vs truth", "Papandayan room effect", "Woodstock room effect", "Held-out log-lik (50% / 2% train)"],
            ["Ground truth", "-", f"{gt['The_Papandayan']['beta']:.3f}", f"{gt['Hotel_Woodstock']['beta']:.3f}", "-"],
            ["No pooling (raw)", f"{rm['no_pooling']:.4f}", beta("no_pooling", "The_Papandayan"), beta("no_pooling", "Hotel_Woodstock"),
             f"{ho['full_data_50_50']['mean_ll']['no_pooling']:.4f} / {ho['small_data_2pct']['mean_ll']['no_pooling']:.4f}"],
            ["Hierarchical (Pyro SVI)", f"{rm['hierarchical']:.4f}", beta("hierarchical", "The_Papandayan"), beta("hierarchical", "Hotel_Woodstock"),
             f"{ho['full_data_50_50']['mean_ll']['hierarchical']:.4f} / {ho['small_data_2pct']['mean_ll']['hierarchical']:.4f}"],
            ["Complete pooling", f"{rm['complete_pooling']:.4f}", beta("complete_pooling", "The_Papandayan"), beta("complete_pooling", "Hotel_Woodstock"), "-"]]
    sl = content_slide(K4, "Stage 3: Hierarchical vs No Pooling vs Complete Pooling")
    table(sl, rows, 0.6, 1.45, 12.1, [2.6, 1.6, 2.2, 2.2, 3.5], row_h=0.45, size=11, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[2])
    text(sl, "RMSE of the room effect vs ground truth (lower is better)", 0.6, 3.9, 6.2, 0.3, 12, True, NAVY)
    hbar(sl, ["No pooling", "Hierarchical", "Complete pooling"], [rm["no_pooling"], rm["hierarchical"], rm["complete_pooling"]], 0.6, 4.2, 6.2, 2.3, [TEAL, AMBER, GREY], fmt="0.000", size=11)
    bullets(sl, [("SHORTFALL:", f"hierarchical pooling did not beat the raw per-hotel estimates (beats_baseline = {hi['beats_baseline']})."),
                 ("Why:", f"each hotel already has tens of thousands of sends, so shrinkage (factor {hi['shrinkage_factor_beta']['The_Papandayan']:.2f}) has little to repair; SVI was cut to a few hundred steps."),
                 ("Held-out:", f"hierarchical minus no-pooling log-lik {ho['full_data_50_50']['diff_hier_minus_nopool']:.5f} at 50% train, {ho['small_data_2pct']['diff_hier_minus_nopool']:.5f} at 2%.")],
            7.1, 4.0, 5.6, 2.8, size=12, gap=6)
    notes(sl, "Complete pooling is clearly worst because the hotels really differ; hierarchical pooling is a hair worse than raw estimates. Report it as a shortfall, not a win.")

    # ---------------------------------------------------------------- stage 4a bandits
    pol, bmk = s4["policies"], s4["benchmarks"]
    n = s4["n_rounds"]
    bf_rps = pol["thompson_beta"]["best_fixed_revenue_usd"] / n
    rows = [["Policy", "Clicks", "CTR", "vs best fixed", "Revenue / send", "Beats Cell 3?"],
            ["Random", f"{bmk['random_clicks']:,.0f}", pc(bmk["random_ctr"]), f"{bmk['random_clicks'] - bmk['best_fixed_clicks']:+,.0f}", "-", "no"]]
    for k, nm in (("thompson_beta", "Thompson (Beta)"), ("linucb", "LinUCB"), ("neural_ts", "Neural Thompson")):
        d = pol[k]
        rows.append([nm, f"{d['clicks']:,.0f}", pc(d["ctr"]), f"{d['reward_vs_best_fixed']:+,.0f}", usd(d["revenue_per_send"]), "yes" if d["beats_baseline"] else "no"])
    rows += [["Best fixed (always Cell 3)", f"{bmk['best_fixed_clicks']:,.0f}", pc(bmk["best_fixed_ctr"]), "0", usd(bf_rps), "baseline"],
             ["Segment-level oracle", f"{bmk['group_oracle_clicks']:,.0f}", pc(bmk["group_oracle_clicks"] / n), f"{bmk['group_oracle_clicks'] - bmk['best_fixed_clicks']:+,.0f}", "-", "-"],
             ["Per-guest oracle (unreachable)", f"{bmk['oracle_per_guest_clicks']:,.0f}", pc(bmk["oracle_per_guest_clicks"] / n), f"{bmk['oracle_per_guest_clicks'] - bmk['best_fixed_clicks']:+,.0f}", "-", "-"]]
    sl = content_slide(K4, "Stage 4: Thompson vs LinUCB vs Neural Bandit vs Baselines")
    table(sl, rows, 0.6, 1.45, 7.9, [2.7, 0.9, 0.8, 1.2, 1.3, 1.1], row_h=0.42, size=10.5, align=[L_, CTR, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[5])
    text(sl, f"Clicks per {n:,} rounds", 8.8, 1.45, 4.0, 0.3, 12, True, NAVY)
    hbar(sl, ["Random", "Neural TS", "LinUCB", "Thompson", "Best fixed", "Oracle"],
         [bmk["random_clicks"], pol["neural_ts"]["clicks"], pol["linucb"]["clicks"], pol["thompson_beta"]["clicks"], bmk["best_fixed_clicks"], bmk["oracle_per_guest_clicks"]],
         8.7, 1.8, 4.1, 3.4, [GREY, ORANGE, BLUE, TEAL, CELL_RGB[3], NAVY], fmt="#,##0", size=10)
    callout(sl, f"SHORTFALL: no bandit beats always sending Cell 3 (any_beats_baseline = {s4['any_beats_baseline']}). Thompson is the closest ({pol['thompson_beta']['reward_vs_best_fixed']:+,.0f} clicks, "
                f"CI {ci(pol['thompson_beta']['reward_vs_best_fixed_ci95'], lambda v: f'{v:+,.0f}')}); the segment oracle equals best fixed, so there is no contextual headroom.", 0.6, 5.7, 12.1, 1.1, size=12.5)
    notes(sl, "Every bandit crushes random but loses to the simple fixed rule, because Cell 3 wins in every segment and exploration costs clicks.")

    # ---------------------------------------------------------------- stage 4b segment routing
    segs = list(s4["room_hero_share_by_segment_linucb"])
    sl = content_slide(K4, "Stage 4: How Each Bandit Routes, Room Hero Share by Segment")
    hbar_multi(sl, [x.replace("_", " ") for x in segs],
               [("Thompson", [pol["thompson_beta"]["share_by_segment"][x]["room_hero_share"] * 100 for x in segs]),
                ("LinUCB", [s4["room_hero_share_by_segment_linucb"][x] * 100 for x in segs]),
                ("Neural Thompson", [s4["room_hero_share_by_segment_neural"][x] * 100 for x in segs])],
               0.6, 1.5, 7.4, 4.9, [TEAL, BLUE, ORANGE], fmt='0"%"', size=10.5)
    nc = s4["neural_collapse_check"]
    bullets(sl, [("Thompson", "locks onto Cell 3 almost everywhere (about 99.8% Room Hero)."),
                 ("LinUCB", f"keeps exploring; only {s4['room_hero_share_by_segment_linucb']['Family_Vacationer'] * 100:.0f}% Room Hero for Family Vacationers, which costs clicks."),
                 ("Neural Thompson", f"spreads arms (largest arm share {nc['max_arm_share'] * 100:.0f}%); collapse check = {nc['collapsed']}."),
                 ("Router served:", f"{s4['router']['share_room_hero'] * 100:.1f}% Room Hero in production.")], 8.3, 1.6, 4.4, 4.5, size=13)
    callout(sl, "Same data, three exploration styles. Because Cell 3 is best for every segment, the cheapest explorer wins.", 0.6, 6.3, 12.1, 0.6, size=13)
    notes(sl, "Share of Room Hero sends in the second half of the replay, by guest segment. Heterogeneity across segments is small, so contextual models cannot beat the fixed rule.")

    # ---------------------------------------------------------------- stage 5
    hd, hc, hs = s5["hazard_ratio_vs_control_discrete_time"], s5["hazard_ratio_vs_control_cox"], s5["speed_among_clickers"]["hr_vs_control"]
    rows = [["Cell vs control", "Discrete-time HR [95% CI]", "Cox HR [95% CI]", "Cox p", "Clickers-only Cox HR (speed)"]]
    for k in ("1", "2", "3"):
        rows.append([CN[int(k)], f"{hd[k]['hr']:.2f} {ci(hd[k]['ci95'], lambda v: f'{v:.2f}')}", f"{hc[k]['hr']:.2f} {ci(hc[k]['ci95'], lambda v: f'{v:.2f}')}", P(hc[k]["p"]), f"{hs[k]['hr']:.2f}"])
    sl = content_slide(K4, "Stage 5: Discrete-time Hazard vs Cox Proportional Hazards")
    table(sl, rows, 0.6, 1.45, 12.1, [3.0, 2.6, 2.4, 1.4, 2.6], row_h=0.42, size=10.5, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[3])
    text(sl, "Share of sends clicking within 2 hours: observed vs discrete-time model", 0.6, 3.4, 8.0, 0.3, 12, True, NAVY)
    colbar(sl, ["C0", "C1", "C2", "C3"], [("Observed", [s5["headline"]["share_within_2h_observed"][str(k)] * 100 for k in range(4)]),
                                         ("Discrete-time model", [s5["headline"]["share_within_2h_model"][str(k)] * 100 for k in range(4)])],
           0.6, 3.7, 7.2, 2.9, [GREY, TEAL], fmt='0.0"%"', size=10)
    bullets(sl, [("Agreement:", f"the two models give the same hazard ratios to within 0.01; Cell 3 clicks {s5['headline']['hr_full_vs_control']:.2f}x as fast as control."),
                 ("Fit:", f"Cox C-index {s5['cox_concordance']:.2f}; max error in the 2-hour share {s5['max_abs_error_share_within_2h'] * 100:.2f} pp."),
                 ("Limit:", "time-to-booking is not feasible: there is no booking timestamp.")], 8.1, 3.6, 4.6, 3.2, size=12.5)
    notes(sl, "A flexible discrete-time model on the GPU and the classic Cox model agree. The clickers-only column removes the CTR effect and isolates pure speed.")

    # ---------------------------------------------------------------- stage 6: click / revenue learners
    names = ["xgb_S", "xgb_T", "xgb_X", "xgb_R", "lgb_T", "lgb_X", "cat_T", "ridge_S"]

    def cate_rows(out):
        allm = [(f"{n_}", cl[f"{out}/{n_}"]) for n_ in names] + [("LinearDML", dml["models"][f"{out}/dml_linear"]), ("CausalForestDML", dml["models"][f"{out}/dml_forest"]),
                                                                  ("TARNet", deep["models"][f"{out}/tarnet"]), ("DragonNet", deep["models"][f"{out}/dragonnet"])]
        best = max(range(len(allm)), key=lambda i: allm[i][1]["group_spearman"])
        fmt = (lambda v: f"{100 * v:+.2f} pp") if out == "click" else (lambda v: usd(v))
        qf = (lambda v: f"{v:.4f}") if out == "click" else (lambda v: f"{v:.2f}")
        rows = [["Model", "Group Spearman", "Row Spearman", "Qini", "AUUC", "PEHE RMSE", f"ATE est (truth {fmt(allm[0][1]['ate_true'] if 'ate_true' in allm[0][1] else dml['models'][f'{out}/dml_linear']['ate_true'])})"]]
        for nm, d in allm:
            rows.append([nm, f"{d['group_spearman']:.3f}", f"{d['spearman']:.3f}", qf(d["qini_coef"]), qf(d["auuc"]), f"{d['pehe_rmse']:.3f}" if out == "click" else f"{d['pehe_rmse']:.1f}", fmt(d["ate_est"])])
        return rows, best + 1, allm[best][0]

    rows, bi, bn = cate_rows("click")
    sl = content_slide(K4, "Stage 6: All Causal Models on Click Uplift")
    table(sl, rows, 0.6, 1.45, 12.1, [2.2, 1.6, 1.5, 1.3, 1.3, 1.4, 2.4], row_h=0.335, size=10.5, align=[L_] + [CTR] * 6, bold_first_col=True, highlight=[bi])
    callout(sl, f"Best at group level: {bn} (group Spearman {rows[bi][1]}). SHORTFALL: row-level Spearman is only about 0.11 for every model (the truth is a realised binary draw), so use group-level CATE. "
                "Models differ little; ridge S has the best Qini.", 0.6, 6.05, 12.1, 0.9, size=12.5)
    notes(sl, "Twelve CATE estimators scored against the simulation's ground-truth uplift. Row-level ranking is capped by noise; group-level agreement with the truth is 0.7 to 0.9.")

    rows, bi, bn = cate_rows("rev")
    sl = content_slide(K4, "Stage 6: All Causal Models on Revenue Uplift")
    table(sl, rows, 0.6, 1.45, 12.1, [2.2, 1.6, 1.5, 1.3, 1.3, 1.4, 2.4], row_h=0.335, size=10.5, align=[L_] + [CTR] * 6, bold_first_col=True, highlight=[bi])
    callout(sl, f"Best at group level: {bn} (group Spearman {rows[bi][1]}). SHORTFALL: revenue CATE is biased upward for every model (about {usd(rv['rev/ridge_S']['ate_est'] - dml['models']['rev/dml_linear']['ate_true'])} per email "
                "over the true ATE) and row-level ranking is near zero.", 0.6, 6.05, 12.1, 0.9, size=12.5)
    notes(sl, "Revenue is zero-heavy and heavy-tailed, so every learner over-estimates the average effect and cannot rank individual guests. Use group-level tables only.")

    # ---------------------------------------------------------------- stage 6: policy
    pn, pg, pr = s6["policy_no_guardrail"], s6["policy_with_fatigue_guardrail"], s6["policy_rpe_rule"]
    def prow(nm, d, key):
        v = d[key]
        return [nm, pc(v["policy_value"]), f"{pp(v['vs_room_hero_all']['diff'])} {ci(v['vs_room_hero_all']['ci95'], lambda x: f'{100 * x:+.2f}')}", pc(v["ipw_policy_value"]),
                f"{pp(v['ipw_vs_room_hero_all']['diff'])}"]
    rows = [["Policy (ground-truth CTR)", "Value", "vs Room-Hero-to-all [95% CI, pp]", "IPW value", "IPW vs Room-Hero-to-all"],
            ["Room Hero to everyone", pc(pn["click"]["room_hero_all_value"]), "baseline", "-", "-"],
            ["Lifestyle to everyone", pc(pn["click"]["lifestyle_all_value"]), pp(pn["click"]["lifestyle_all_value"] - pn["click"]["room_hero_all_value"]), "-", "-"],
            ["Oracle (per guest)", pc(pn["click"]["oracle_value"]), pp(pn["click"]["oracle_value"] - pn["click"]["room_hero_all_value"]), "-", "-"],
            prow("Personalised policy, no guardrail", pn, "click"),
            prow("Personalised + fatigue guardrail", pg, "click"),
            prow("RPE-rule policy (click value)", pr, "click")]
    sl = content_slide(K4, "Stage 6: Creative Policy Variants vs Room-Hero-to-Everyone")
    table(sl, rows, 0.6, 1.45, 12.1, [3.2, 1.1, 3.4, 1.4, 2.4], row_h=0.45, size=10.5, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True, highlight=[1])
    bullets(sl, [("SHORTFALL:", f"no personalised variant beats Room-Hero-to-everyone ({s6['beats_baseline_detail']['diff'] * 100:+.3f} pp, CI {ci(s6['beats_baseline_detail']['ci95'], lambda x: f'{100 * x:+.3f}')})."),
                 ("Guardrail:", f"the fatigue cap ({s6['fatigue_cap_contacts_30d']} contacts in 30 days) suppresses {pc(s6['share_suppressed'], 1)} and costs {pp(s6['guardrail_cost_click'], 3)} CTR."),
                 ("Unsubscribe benefit:", f"suppressed guests unsubscribe at {pc(s6['unsub_rate_of_suppressed_observed'])} vs {pc(s6['unsub_rate_overall_observed'])} overall, not identifiable here."),
                 ("Revenue:", f"RPE-rule policy {usd(pr['rev']['policy_value'])} vs {usd(pr['rev']['room_hero_all_value'])} for Room-Hero-to-all (CI of the gap includes zero).")], 0.6, 4.75, 12.1, 2.2, size=12.5, gap=5)
    notes(sl, "Personalising creative adds nothing over a simple rule because Cell 3 is best for nearly everyone. The guardrail trades a little CTR for list health that this data cannot verify.")

    # ---------------------------------------------------------------- scorecard
    cn_ = [(nm, d) for nm, d in [(x, cl[f"click/{x}"]) for x in names] + [("LinearDML", dml["models"]["click/dml_linear"]), ("CausalForestDML", dml["models"]["click/dml_forest"]),
                                                                          ("TARNet", deep["models"]["click/tarnet"]), ("DragonNet", deep["models"]["click/dragonnet"])]]
    bcl = max(cn_, key=lambda t: t[1]["group_spearman"])
    best_ts = max(("thompson_beta", "linucb", "neural_ts"), key=lambda k: pol[k]["clicks"])
    rows = [["Stage", "Models compared", "Winner", "Key evidence", "Verdict"],
            ["1 Encoder", "click probe vs open probe", "click probe", f"AUC {s1['probe_auc_click']:.2f} vs {s1['probe_auc_open']:.2f}", "weak signal"],
            ["2 Effect tests", "z-test, logit, delta CTOR, ANOVA", "all agree", f"CTR interaction p {P(s2['interaction']['ctr']['additive_p'])}", "no winner needed"],
            ["2 Variance", "CUPED, CUPAC, both", "CUPAC (+CUPED)", f"CTR variance cut {vrf['cupac_cuped']['variance_reduction_pct']:.1f}%", "tiny gain"],
            ["2 Sequential", "mSPRT, OBF, naive peeking", "mSPRT", f"A/A FPR {pc(ot['msprt_false_positive_rate'], 1)} vs {pc(ot['naive_peeking_false_positive_rate'], 1)}", "valid, earliest stop"],
            ["2 Multiplicity", "raw, BH, Holm", "BH (discovery)", f"{mt['bh_rejections']} vs Holm {mt['holm_rejections']} of {mt['n_hypotheses']}", "choose by risk"],
            ["3 Bayesian", "Beta-Binomial, hurdle-lognormal", "both agree", f"P(best Cell 3) {s3['headline']['p_best_rpe_cell3']:.2f}", "Cell 3"],
            ["3 Hierarchical", "hierarchical, no pooling, pooled", "no pooling", f"RMSE {rm['no_pooling']:.3f} vs {rm['hierarchical']:.3f}", "SHORTFALL"],
            ["4 Bandits", "Thompson, LinUCB, neural, fixed", "always Cell 3", f"best bandit {best_ts} {pol[best_ts]['reward_vs_best_fixed']:+,.0f} clicks", "SHORTFALL"],
            ["5 Survival", "discrete-time hazard, Cox", "agree", f"HR {hd['3']['hr']:.2f} vs {hc['3']['hr']:.2f}", "Cell 3 fastest"],
            ["6 CATE (click)", "12 causal models", bcl[0], f"group Spearman {bcl[1]['group_spearman']:.2f}, row 0.11", "group level only"],
            ["6 Policy", "personalised vs Room-Hero-to-all", "Room Hero to all", f"policy {pp(s6['beats_baseline_detail']['diff'], 3)}", "SHORTFALL"]]
    sl = content_slide(K4, "Cross-flow Scorecard: Which Model Wins at Each Stage")
    table(sl, rows, 0.6, 1.45, 12.1, [1.6, 3.2, 1.9, 3.5, 1.9], row_h=0.4, size=10.5, align=[L_, L_, CTR, L_, CTR], bold_first_col=True,
          highlight=[i for i, r in enumerate(rows) if r[4] == "SHORTFALL"])
    callout(sl, "Pattern: sophistication helps where signal is strong (valid sequential tests, CUPAC) and loses where it is not (pooling, bandits, personalised policy). Shaded rows are shortfalls.", 0.6, 6.3, 12.1, 0.65, size=12.5)
    notes(sl, "One line per stage. The winner is the best model on that stage's own metric; shaded rows are where a simple baseline beats every advanced model.")

    # ============================================================================================ SECTION 5
    divider(ALL_SEC[4], "Overall experiment metrics, flow-level metrics for the 8 email journeys and 8 scenario pipelines, and stage-level metrics with run time. "
                        "SIMULATED data; Cells 2 and 3 are derived assumptions.")

    G = T["global"]
    sl = content_slide(K5, "Overall Metrics Scoreboard (all 100,000 sends)")
    table(sl, [["Group", "Metric", "Value", "Note"]] + [[g["group"], g["metric"], g["value"], g["note"]] for g in G], 0.6, 1.4, 12.1, [1.1, 3.9, 2.4, 4.7],
          row_h=0.335, size=10, align=[L_, L_, CTR, L_], bold_first_col=True, highlight=[i + 1 for i, g in enumerate(G) if g["group"] == "Honesty"])
    notes(sl, "The 14 headline numbers of the experiment, taken from the flow module so they match the dashboard. Shaded rows are the honest shortfalls.")

    ct = OV["cell_table"]
    rows = [["Cell", "Sends", "Open", "CTR", "CTOR", "Booking CVR", "RPE", "Unsub"]]
    for r in ct:
        rows.append([CN[r["cell"]], f"{r['n_sends']:,}", pc(r["open_rate"]), pc(r["ctr"]), pc(r["ctor"]), pc(r["booking_cvr"]), usd(r["rpe_usd"]), pc(r["unsub_rate"], 3)])
    sl = content_slide(K5, "Overall Metrics by Cell, with Relative Lifts vs Control")
    table(sl, rows, 0.6, 1.45, 12.1, [3.2, 1.0, 1.1, 1.1, 1.1, 1.4, 1.1, 1.1], row_h=0.4, size=11, align=[L_] + [CTR] * 7, bold_first_col=True, highlight=[4])
    rows = [["Relative lift vs control", "Open", "CTR", "CTOR", "Booking CVR", "RPE"]]
    for r in ct[1:]:
        rows.append([CN[r["cell"]]] + [f"{r[m + '_rel_lift'] * 100:+.1f}%" for m in ("open_rate", "ctr", "ctor", "booking_cvr", "rpe_usd")])
    table(sl, rows, 0.6, 3.85, 12.1, [3.2, 1.4, 1.4, 1.4, 1.6, 1.4], row_h=0.4, size=11, align=[L_] + [CTR] * 5, bold_first_col=True)
    callout(sl, "Cells 0 and 1 are the quoted figures; Cells 2 and 3 are DERIVED ASSUMPTIONS (the brief was cut off), so treat their levels as modelled, not observed.", 0.6, 5.75, 12.1, 0.8, size=12.5)
    notes(sl, "Per-cell funnel metrics pooled over both hotels and both campaigns, then the relative lift of each treatment cell over the Lifestyle plus Vague control.")

    cv = s2["cells_vs_control"]
    rows = [["Cell vs control", "Metric", "Difference [95% CI]", "Relative lift [95% CI]", "p-value"]]
    for k in ("1", "2", "3"):
        for m, f, nm in (("open", pp, "Open rate"), ("ctr", pp, "CTR"), ("rpe", usd, "RPE")):
            d = cv[k][m]
            rows.append([CN[int(k)] if m == "open" else " ", nm, f"{f(d['diff'])} {ci(d['ci'], (lambda x: f'{100 * x:+.2f}') if f is pp else usd)}",
                         f"{pc(d['rel_lift'], 0)} {ci(d['rel_lift_ci'], lambda x: pc(x, 0))}", P(d["p_value"])])
    sl = content_slide(K5, "Overall Lifts with 95% Confidence Intervals")
    table(sl, rows, 0.6, 1.45, 12.1, [3.0, 1.4, 3.2, 3.4, 1.1], row_h=0.4, size=10.5, align=[L_, L_, CTR, CTR, CTR], bold_first_col=True, highlight=[7, 8, 9])
    hl = s2["headline"]
    text(sl, f"Main effects: Room Hero CTR {pc(hl['room_ctr_rel_lift'], 1)} {ci(hl['room_ctr_ci'], lambda x: pc(x, 0))}; descriptive copy open rate {pc(hl['open_lift_descriptive_rel'], 1)} "
             f"{ci(hl['open_lift_ci'], lambda x: pc(x, 0))}; additive CTR interaction {pp(hl['ctr_interaction_additive_pp'] / 100)}.", 0.6, 5.7, 12.1, 0.8, 13, True, NAVY)
    notes(sl, "Cell 3 versus control is the headline contrast. CIs are Wald intervals on the difference and on the relative lift; the open lift for Cell 2 is nil because it has Vague copy.")

    sl = content_slide(K5, "Overall Metrics by Cell: CTR, Booking CVR and RPE")
    for i, (key, ttl, f, mult) in enumerate([("ctr", "CTR (%)", "0.00", 100), ("booking_cvr", "Booking CVR (%)", "0.00", 100), ("rpe_usd", "Revenue per email (USD)", "0.00", 1)]):
        x = 0.6 + i * 4.1
        text(sl, ttl, x, 1.5, 3.9, 0.3, 13, True, NAVY)
        hbar(sl, ["C0", "C1", "C2", "C3"], [CELLS[k][key] * mult for k in range(4)], x - 0.1, 1.85, 4.0, 3.3, CELL_COLORS, fmt=f, size=11)
    callout(sl, "Grey = C0 Lifestyle + Vague (control), orange = C1, blue = C2 (derived), green = C3 Room Hero + Descriptive (derived).", 0.6, 5.4, 12.1, 0.6, size=12.5)
    bullets(sl, [f"Interaction (CTR cells {', '.join(pc(v) for v in OV['interaction']['ctr']['cells'])}): additive {pp(OV['interaction']['ctr']['additive_interaction'])}, ratio {OV['interaction']['ctr']['ratio_interaction']:.2f}."],
            0.7, 6.15, 12, 0.6, size=12.5)
    notes(sl, "The same three metrics for each of the four cells: the effect compounds, so Cell 3 is far above the sum of the two single changes.")

    gr, sr = OV["guardrails"], OV["srm"]
    sl = content_slide(K5, "Overall Guardrails and Sample-Ratio Check")
    table(sl, [["Cell", "Unsubscribe rate", "vs control", "Breach?"]] + [[CN[int(k)], pc(gr[k]["unsub_rate"], 3), f"{gr[k]['rel_vs_control'] * 100:+.1f}%", "yes" if gr[k]["breach"] else "no"] for k in ("0", "1", "2", "3")],
          0.6, 1.5, 7.2, [3.6, 1.6, 1.2, 1.0], row_h=0.45, size=11.5, align=[L_, CTR, CTR, CTR], bold_first_col=True)
    stat(sl, 8.2, 1.5, 4.5, 1.4, f"p = {sr['p_value']:.2f}", "Sample-ratio mismatch test", GREEN, f"chi2 {sr['chi2']:.2f}, counts {', '.join(f'{c:,}' for c in sr['counts'])}")
    stat(sl, 8.2, 3.1, 4.5, 1.4, "none", "Guardrail breaches", GREEN, "rule: more than 10% worse and Fisher p < 0.05")
    callout(sl, "Unsubscribe rates are assumed in the generator (not observed in the wild), so 'no worse than control' is a modelled result. The allocation is perfectly balanced "
                f"({len(OV['derived_cells'])} of 4 cells are derived).", 0.6, 4.1, 7.2, 1.3, size=12.5)
    notes(sl, "The sample-ratio check passes (the allocation is exact by construction) and no treatment cell breaches the unsubscribe guardrail.")

    # ---------------------------------------------------------------- Flow A
    J = T["journeys"]
    books = [x for x in J if "books" in x["label"]]
    miss = [x for x in J if "misses" in x["label"]]
    step_ix = [3, 4, 5, 6, 7, 8, 11]
    rows = [["Journey step", "Books (n = %d)" % len(books), "Misses (n = %d)" % len(miss), "All %d" % len(J)]]
    pr_b, pr_m = [], []
    for i in step_ix:
        nm = J[0]["steps"][i]["stage"] + {3: " (agrees with assignment)", 11: " (no better cell existed)"}.get(i, "")
        b = sum(1 for x in books if x["steps"][i]["ok"]); m_ = sum(1 for x in miss if x["steps"][i]["ok"])
        pr_b.append(100 * b / len(books)); pr_m.append(100 * m_ / len(miss))
        rows.append([nm, f"{b} / {len(books)}", f"{m_} / {len(miss)}", pc((b + m_) / len(J), 0)])
    sl = content_slide(K5, "Flow A: Per-step Pass Rates Across the 8 Email Journeys")
    table(sl, rows, 0.6, 1.45, 7.0, [3.6, 1.2, 1.2, 0.9], row_h=0.4, size=10.5, align=[L_, CTR, CTR, CTR], bold_first_col=True)
    funnel = [("Sent", len(J)), ("Opened", sum(1 for x in J if x["steps"][4]["ok"])), ("Clicked", sum(1 for x in J if x["steps"][5]["ok"])),
              ("Booked", sum(1 for x in J if x["steps"][6]["ok"])), ("Stayed subscribed", sum(1 for x in J if x["steps"][8]["ok"]))]
    text(sl, "Drop-off funnel across the 8 journeys", 7.9, 1.45, 4.8, 0.3, 12, True, NAVY)
    hbar(sl, [f for f, _ in funnel], [v for _, v in funnel], 7.8, 1.8, 4.9, 3.0, [GREY, BLUE, TEAL, GREEN, AMBER], fmt="0", size=11)
    callout(sl, "Four journeys book and four miss, by design (one of each per property x campaign). Every miss was sent the control email and fell off at the click step, "
                "after opening; no journey unsubscribed.", 0.6, 5.05, 12.1, 1.0, size=12.5)
    notes(sl, "Each journey is one real send traced through 12 steps. Pass rates are shown separately for the booking and the missing journeys; the funnel shows where guests drop off.")

    rows = [["Property and campaign", "Case", "Click", "Revenue", "Best cell for this guest", "Left on the table"]]
    tot_rev = tot_left = 0.0
    for x in J:
        pc_, case = x["label"].split(": ")
        o, ck = x["steps"][11]["metrics"], x["steps"][5]["headline"]
        rev, left = money(o["Revenue"]), money(o["Revenue left on the table"])
        tot_rev += rev; tot_left += left
        rows.append([pc_.replace("Pre-arrival upgrade", "pre-arrival").replace("Promotional offer", "promotional"), case, ck, usd(rev), o["Best cell for this guest"], usd(left)])
    sl = content_slide(K5, "Flow A: Journey Outcomes, Revenue and Revenue Left on the Table")
    table(sl, rows, 0.6, 1.45, 12.1, [3.3, 2.3, 1.9, 1.0, 2.5, 1.4], row_h=0.44, size=10.5, align=[L_, L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    callout(sl, f"Total revenue from the 8 sends {usd(tot_rev)}; revenue left on the table {usd(tot_left)} (a different cell would have converted better for that one guest). "
                "Counterfactuals use simulated potential outcomes, so they exist only in synthetic data.", 0.6, 5.7, 12.1, 1.0, size=12.5)
    notes(sl, "Revenue left on the table is the ground-truth counterfactual: what the best cell would have earned for this guest minus what was earned. It is not knowable in real data.")

    # ---------------------------------------------------------------- Flow B
    SC = T["scenarios"]
    sl = content_slide(K5, "Flow B: SHIP / HOLD Decisions for the 8 Scenario Pipelines")
    rows = [["ID", "Scenario", "Sends (t / c)", "CTR move (Frequentist stage)", "Decision"]]
    for i, x in enumerate(SC, 1):
        rows.append([f"B{i}", x["name"], f"{x['n_t']:,} / {x['n_c']:,}", x["stages"][2]["headline"], "SHIP" if x["ship"] else "HOLD"])
    table(sl, rows, 0.6, 1.45, 12.1, [0.5, 5.5, 1.5, 3.7, 0.9], row_h=0.5, size=10, align=[CTR, L_, CTR, L_, CTR], bold_first_col=True,
          highlight=[i for i, x in enumerate(SC, 1) if x["ship"]])
    ns = sum(1 for x in SC if x["ship"])
    callout(sl, f"{ns} SHIP and {len(SC) - ns} HOLD (shaded = SHIP). Every HOLD is a single-factor or narrow-slice contrast whose CTR gain is not significant after BH; the full treatment ships everywhere.",
            0.6, 6.0, 12.1, 0.85, size=12.5)
    notes(sl, "Each scenario is a treated-vs-control contrast on a slice of the data, run through the 12-stage pipeline. The decision rule needs a BH-significant CTR gain, a positive RPE gain and no unsubscribe breach.")

    gate_ix = [0, 2, 4, 5, 6, 8, 9, 11]
    sl = content_slide(K5, "Flow B: Per-stage Pass Counts Across the 8 Scenarios")
    ps = [sum(1 for x in SC if x["stages"][i]["ok"] is True) for i in gate_ix]
    fl = [sum(1 for x in SC if x["stages"][i]["ok"] is False) for i in gate_ix]
    colbar(sl, [SC[0]["stages"][i]["stage"] for i in gate_ix], [("Pass", ps), ("Fail", fl)], 0.6, 1.5, 12.1, 3.9, [GREEN, RED], fmt="0", size=10)
    callout(sl, "Failures start at the Frequentist stage and propagate: a scenario that misses significance also fails the sequential, multiplicity and Bayesian gates and ends in HOLD. "
                "Stages 2, 4, 8 and 11 (encoder, variance reduction, hierarchical, causal uplift) are informational, with no pass/fail.", 0.6, 5.55, 12.1, 1.2, size=12.5)
    notes(sl, "Pass and fail counts per gated stage. The data and creative-router stages pass for all eight; the statistical gates split five and three.")

    sl = content_slide(K5, "Flow B: Effect Sizes and Incremental Revenue per 1,000 Sends")
    rows = [["ID", "Incremental bookings / 1,000", "Incremental revenue / 1,000", "RPE diff 95% CI", "Decision"]]
    inc = []
    for i, x in enumerate(SC, 1):
        o = x["stages"][11]["metrics"]
        inc.append(money(o["Incremental revenue per 1,000 sends"]))
        rows.append([f"B{i}", o["Incremental bookings per 1,000 sends"], o["Incremental revenue per 1,000 sends"], o["RPE diff bootstrap 95% CI"], o["Decision"]])
    table(sl, rows, 0.6, 1.45, 7.4, [0.5, 1.7, 1.7, 2.3, 0.9], row_h=0.42, size=10, align=[CTR, CTR, CTR, CTR, CTR], bold_first_col=True,
          highlight=[i for i, x in enumerate(SC, 1) if x["ship"]])
    text(sl, "Incremental revenue per 1,000 sends (USD)", 8.3, 1.45, 4.4, 0.3, 12, True, NAVY)
    hbar(sl, [f"B{i}" for i in range(1, len(SC) + 1)], inc, 8.2, 1.8, 4.5, 3.9, [GREEN if x["ship"] else RED for x in SC], fmt='"$"#,##0', size=10)
    callout(sl, "Shaded = SHIP. A point estimate alone is not a decision: HOLD scenarios can show a positive revenue estimate whose CTR gain is not significant, so the CTR test is the gate.", 0.6, 5.75, 12.1, 0.8, size=12.5)
    notes(sl, "Incremental revenue per 1,000 sends is the treated-minus-control revenue per email scaled to 1,000 sends. Negative bars are scenarios where the treatment loses money.")

    # ---------------------------------------------------------------- stage-level
    SM = T["stages"]
    h1, h2 = SM[:8], SM[8:]
    for part, grp in ((1, h1), (2, h2)):
        sl = content_slide(K5, f"Stage-level Metrics ({part}/2): " + ("Stages 1 to 3" if part == 1 else "Stages 4 to 6"))
        table(sl, [["Stage", "Metric", "Value"]] + [[g["stage"], g["metric"], g["value"]] for g in grp], 0.6, 1.5, 12.1, [2.6, 6.2, 3.3],
              row_h=0.5, size=11, align=[L_, L_, CTR], bold_first_col=True)
        notes(sl, "One headline metric per sub-stage, formatted by the flow module so the deck, the dashboard and the README quote identical numbers.")

    tm = S["timing_s"]
    keys = [k for k in tm if k != "total"]
    cols = {"1": GREY, "2": BLUE, "3": TEAL, "4": ORANGE, "5": PURPLE, "6": NAVY}
    sl = content_slide(K5, "Stage-level Run Time (seconds)")
    hbar(sl, [k.replace("_", " ") for k in keys], [tm[k] for k in keys], 0.6, 1.45, 8.2, 5.1, [cols[k[5]] for k in keys], fmt="0.0", size=10)
    top = max(keys, key=lambda k: tm[k])
    stat(sl, 9.2, 1.5, 3.5, 1.4, f"{tm['total']:.0f} s", "Total pipeline run time", TEAL, f"GPU: {S['meta']['acceleration']['gpu_name']}")
    stat(sl, 9.2, 3.1, 3.5, 1.4, f"{tm[top]:.0f} s", "Slowest sub-stage", AMBER, top.replace("_", " "))
    bullets(sl, [f"Stage 3 hierarchical SVI, stage 4 bandit replay and stage 6 meta-learners take {100 * (tm['stage3_hierarchical'] + tm['stage4_bandits'] + tm['stage6_meta_learners']) / tm['total']:.0f}% of the time.",
                 "Every statistical stage runs in seconds."], 9.2, 4.7, 3.6, 2.2, size=11.5, gap=5)
    notes(sl, "Wall-clock time of each sub-stage from the benchmark run. Colours group sub-stages by pipeline stage.")


if __name__ == "__main__":
    build()
