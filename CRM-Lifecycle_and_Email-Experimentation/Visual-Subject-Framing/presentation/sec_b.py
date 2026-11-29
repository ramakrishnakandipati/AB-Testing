"""Part B - Section 3: the six-stage pipeline, stage by stage (every module and sub-method, real metrics from results_summary.json)."""
from __future__ import annotations

import math

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403

CN = {0: "C0 Lifestyle+Vague", 1: "C1 Lifestyle+Descr.", 2: "C2 Room+Vague", 3: "C3 Room+Descr."}
CSH = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}
SEG = ["Business_Executive", "Couple_Weekend_Getaway", "Family_Vacationer", "Solo_Design_Traveler", "Repeat_Loyalty_Guest"]
SEGN = {s: s.replace("_", " ") for s in SEG}
DERIVED = "Cells 2 and 3 are derived assumptions (the brief quoted only Cells 0 and 1)."


def P(p):
    if p is None:
        return "n/a"
    if p < 1e-300:
        return "<1e-300"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def CI(ci, d=2, f=None):
    f = f or (lambda v: f"{v:.{d}f}")
    return f"[{f(ci[0])}, {f(ci[1])}]"


def kick(n, name):
    return f"Stage {n}  ·  {name}"


def build():
    S1, S2f, S2v, S2s, S2m = S["stage1_multimodal"], S["stage2_factorial"], S["stage2_variance_reduction"], S["stage2_sequential"], S["stage2_multiple_testing"]
    S3, S3h, S4, S5 = S["stage3_bayesian"], S["stage3_hierarchical"], S["stage4_bandits"], S["stage5_survival"]
    S6m, S6d, S6u, S6p = S["stage6_meta_learners"], S["stage6_dml"], S["stage6_deep_uplift"], S["stage6_policy"]
    T = S["timing_s"]

    divider(ALL_SEC[2], "Six stages, ten modules: what each does, how it works, what it found, and where it fell short. SIMULATED data throughout.")

    # ================================================================== STAGE 1
    k = kick(1, "Multimodal creative encoder")
    sl = content_slide(k, "Stage 1: a simulated multimodal creative encoder")
    flow_row(sl, [
        ("Creative attributes", "Four generator attributes stand in for vision and text model output: room-area ratio, face count, subject specificity, value-prop clarity."),
        ("Fixed-weight towers", "Seeded random PyTorch projections of the visual and text attributes. Not trained; NOT a real vision model."),
        (f"{S1['embedding_dim']}-d embedding", "Visual and text halves concatenated into one creative embedding per email."),
        ("Two scores", "Architectural clarity = room-area x (1 - clutter). Visual-copy alignment = cosine of the two halves, rescaled to [0, 1]."),
        ("Validation", "Do the scores separate the two factors? Does a logistic probe on the embedding predict click and open out-of-sample?"),
    ], 0.6, 1.6, 12.1, 3.0, size=11.5)
    bullets(sl, [("Why:", "gives the later stages and the dashboard mock-up a creative representation to reason about (Room Hero = architectural, Lifestyle = people-shots)."),
                 ("Reuse:", "encode(df) feeds the Streamlit mock-up simulator; stage-6 models deliberately do NOT use the scores (they are functions of the assigned cell)."),
                 ("Runtime:", f"{T['stage1_multimodal']:.2f} s (GPU, one module: creative_encoder.py).")], 0.7, 4.85, 11.9, 1.9, size=13.5)
    notes(sl, "Stage 1 is a simulator, not a vision model; its job is to validate that the creative attributes behave sensibly before the statistics start.")

    sl = content_slide(k, "Encoder results: clean factor separation, modest prediction")
    sep = S1["separation"]
    text(sl, "Mean score by hero imagery", 0.6, 1.5, 5.6, 0.3, 13, True, NAVY)
    colbar(sl, ["Architectural clarity", "Clutter"], [("Room Hero", [sep["arch"]["room_hero"], sep["clutter"]["room_hero"]]), ("Lifestyle", [sep["arch"]["lifestyle"], sep["clutter"]["lifestyle"]])],
           0.6, 1.85, 5.6, 2.9, [CELL_RGB[2], CELL_RGB[0]], fmt="0.00")
    text(sl, "Visual-copy alignment by cell", 6.9, 1.5, 5.8, 0.3, 13, True, NAVY)
    hbar(sl, [CN[i] for i in range(4)], [sep["align"][f"cell_{i}"] for i in range(4)], 6.9, 1.85, 5.8, 2.9, CELL_COLORS, fmt="0.00", size=11)
    stat(sl, 0.6, 4.95, 2.9, 1.2, f"{S1['probe_auc_click']:.3f}", "Probe AUC, click", TEAL, "held-out logistic probe")
    stat(sl, 3.7, 4.95, 2.9, 1.2, f"{S1['probe_auc_open']:.3f}", "Probe AUC, open", TEAL, "held-out logistic probe")
    stat(sl, 6.8, 4.95, 2.9, 1.2, f"{S1['corr_arch_vs_click']:+.3f}", "corr(arch. clarity, click)", AMBER)
    stat(sl, 9.8, 4.95, 2.9, 1.2, f"{S1['corr_specificity_vs_open']:+.3f}", "corr(specificity, open)", AMBER)
    callout(sl, "Scores separate the factors cleanly; as predictors they are weak (AUC 0.55-0.59), which is realistic for a 2-4% click event. " + DERIVED, 0.6, 6.3, 12.1, 0.65, size=11.5)
    notes(sl, "Architectural clarity is high for Room Hero and low for Lifestyle, clutter the reverse; alignment is high only for the Room Hero cells. Probe AUCs are modest.")

    # ================================================================== STAGE 2
    k = kick(2, "Frequentist")
    sl = content_slide(k, "Stage 2: four frequentist modules")
    flow_row(sl, [
        ("2a Factorial tests", "Logit main effects + interaction (open, click, book, click|open); type-II ANOVA on revenue; two-proportion z; delta-method CTOR; lifts with CIs; per-slice cuts."),
        ("2b CUPED / CUPAC", "Variance reduction for CTR, CVR, RPE: CUPED on 3 pre-campaign covariates; CUPAC = 5-fold cross-fitted XGBoost control variate; both."),
        ("2c Sequential", "mSPRT always-valid p-values and a Lan-DeMets O'Brien-Fleming 5-look plan; A/A check of type-I error vs naive peeking."),
        ("2d Multiplicity", f"{S2m['n_hypotheses']} hypotheses (property x campaign x cell x metric); Benjamini-Hochberg FDR and Holm FWER."),
    ], 0.6, 1.6, 12.1, 3.1, size=12)
    bullets(sl, [("Contrasts:", "room vs lifestyle (pooled over copy), descriptive vs vague (pooled over visual), and cell vs control C0."),
                 ("Runtime:", f"2a {T['stage2_factorial']:.2f} s, 2b {T['stage2_variance_reduction']:.2f} s (GPU), 2c {T['stage2_sequential']:.2f} s, 2d {T['stage2_multiple_testing']:.2f} s."),
                 ("Status:", "SIMULATED data; Cells 2/3 are derived assumptions; per-slice tests are exploratory unless adjusted in 2d.")], 0.7, 4.95, 11.9, 1.9, size=13.5)
    notes(sl, "Stage 2 is the confirmatory core: effect sizes with intervals, variance reduction, sequential monitoring and multiplicity control.")

    # 2a logit
    lg = S2f["logit"]
    rows = [["Outcome", "Room Hero OR [95% CI]", "p", "Descriptive OR [95% CI]", "p", "Interaction OR [95% CI]", "p"]]
    for key, nm in [("open", "Open"), ("click", "Click"), ("book", "Booking"), ("click_given_open", "Click | open")]:
        r = [nm]
        for t in ["visual_room", "copy_descriptive", "visual_room:copy_descriptive"]:
            c = lg[key][t]
            r += [f"{c['odds_ratio']:.2f} ({math.exp(c['ci'][0]):.2f}-{math.exp(c['ci'][1]):.2f})", P(c["p_value"])]
        rows.append(r)
    sl = content_slide(k + " · 2a", "2a Factorial logit: main effects and interaction odds ratios")
    table(sl, rows, 0.6, 1.6, 12.1, [1.5, 2.3, 0.9, 2.3, 0.9, 2.3, 0.9], row_h=0.5, size=11, bold_first_col=True)
    bullets(sl, [("Copy drives opens:", f"descriptive copy OR {lg['open']['copy_descriptive']['odds_ratio']:.2f}; hero imagery has no effect on opening (OR 1.00) - the subject line is seen before the image."),
                 ("Image and copy both drive clicks and bookings;", f"the click-through-given-open interaction is significant (p {P(lg['click_given_open']['visual_room:copy_descriptive']['p_value'])})."),
                 ("Booking interaction", f"is not significant (p {P(lg['book']['visual_room:copy_descriptive']['p_value'])}): booking is sparse and low-powered.")], 0.7, 4.4, 11.9, 2.3, size=13.5)
    notes(sl, "Logistic regression with visual_room, copy_descriptive and their interaction on four binary outcomes; odds ratios with 95% intervals.")

    # 2a cells vs control: chart + table
    cv = S2f["cells_vs_control"]
    sl = content_slide(k + " · 2a", "2a Cell vs control: relative lifts, with the C3 vs C0 detail")
    mets = [("open", "Open"), ("ctr", "CTR"), ("ctor", "CTOR"), ("cvr", "Booking CVR"), ("rpe", "RPE")]
    colbar(sl, [m[1] for m in mets], [(CN[c], [cv[str(c)][m]["rel_lift"] * 100 for m, _ in mets]) for c in (1, 2, 3)], 0.6, 1.45, 12.1, 2.7, [CELL_RGB[1], CELL_RGB[2], CELL_RGB[3]], fmt="0")
    text(sl, "Relative lift vs C0 (%)", 0.6, 4.1, 4, 0.25, 11, False, MUTED, italic=True)
    rows = [["C3 vs C0", "C0", "C3", "Diff", "Rel. lift [95% CI]", "p"]]
    for m, nm in mets:
        c = cv["3"][m]
        f = (lambda v: f"${v:.2f}") if m == "rpe" else (lambda v: f"{v * 100:.2f}%")
        rows.append([nm, f(c["est0"]), f(c["est1"]), (f"${c['diff']:.2f}" if m == "rpe" else f"{c['diff'] * 100:+.2f} pp"), f"{c['rel_lift'] * 100:+.0f}% {CI([x * 100 for x in c['rel_lift_ci']], 0)}", P(c["p_value"])])
    table(sl, rows, 0.6, 4.4, 12.1, [1.6, 1.2, 1.2, 1.4, 3.0, 1.2], row_h=0.36, size=11, bold_first_col=True)
    notes(sl, "Two-proportion z-tests (delta method for CTOR, Welch for revenue). Cells 2 and 3 are derived assumptions.")

    # 2a main effects + ANOVA
    me = S2f["main_effects"]
    sl = content_slide(k + " · 2a", "2a Main effects and the revenue ANOVA")
    rows = [["Metric", "Room Hero vs Lifestyle: rel. lift [CI]", "p", "Descriptive vs Vague: rel. lift [CI]", "p"]]
    for m, nm in mets:
        a, b = me["visual_room"][m], me["copy_descriptive"][m]
        rows.append([nm, f"{a['rel_lift'] * 100:+.1f}% {CI([x * 100 for x in a['rel_lift_ci']], 1)}", P(a["p_value"]), f"{b['rel_lift'] * 100:+.1f}% {CI([x * 100 for x in b['rel_lift_ci']], 1)}", P(b["p_value"])])
    table(sl, rows, 0.6, 1.5, 12.1, [1.4, 3.6, 1.0, 3.6, 1.0], row_h=0.36, size=11, bold_first_col=True)
    an = S2f["revenue"]["anova_type2"]
    rows = [["Revenue ANOVA (type II)", "Sum sq.", "F", "p"]]
    for t, nm in [("C(visual_room)", "Hero imagery"), ("C(copy_descriptive)", "Subject-line copy"), ("C(visual_room):C(copy_descriptive)", "Imagery x copy")]:
        rows.append([nm, f"{an[t]['sum_sq']:,.0f}", f"{an[t]['F']:.1f}", P(an[t]["p_value"])])
    table(sl, rows, 0.6, 4.0, 6.2, [2.6, 1.4, 0.8, 1.2], row_h=0.36, size=11, bold_first_col=True)
    ols = S2f["revenue"]["ols"]["visual_room"]
    bullets(sl, [f"Room Hero main effect on RPE (OLS): {usd(ols['coef'])} per email {CI(ols['ci'], 2, usd)}, p {P(ols['p_value'])}.",
                 "Opening is untouched by imagery (0.0 pp) - by construction of the generator, not a finding about real guests.",
                 "CTOR conditions on opening, a post-treatment variable that copy changes (a caveat)."], 7.1, 4.0, 5.6, 2.6, size=12.5)
    notes(sl, "Pooled main effects; imagery lifts CTR and CTOR, copy lifts opens and CTR. Revenue is a heavy-tailed hurdle variable so the ANOVA is a large-sample result.")

    # 2a interaction
    it = S2f["interaction"]
    sl = content_slide(k + " · 2a", "2a Interaction: Room Hero and descriptive copy reinforce each other")
    rows = [["Metric", "Additive contrast [95% CI]", "p", "Ratio of ratios [95% CI]", "Mult. p", "Verdict"]]
    for m, nm in mets:
        c = it[m]
        sc = 1 if m == "rpe" else 100
        rows.append([nm, f"{c['additive'] * sc:+.2f}{'' if m == 'rpe' else ' pp'} {CI([x * sc for x in c['additive_ci']])}", P(c["additive_p"]), f"{c['ratio_of_ratios']:.2f} {CI(c['ratio_ci'])}", P(c["multiplicative_p"]), c["synergy"]])
    table(sl, rows, 0.6, 1.6, 12.1, [1.3, 3.0, 0.9, 2.4, 0.9, 1.5], row_h=0.5, size=11, bold_first_col=True)
    bullets(sl, [("Additive contrast", "= (C3 - C2) - (C1 - C0): the extra benefit of imagery when copy is descriptive."),
                 ("CTR:", f"+{it['ctr']['additive'] * 100:.2f} pp and ratio {it['ctr']['ratio_of_ratios']:.2f} - super-additive; open rate shows no interaction."),
                 ("Caveat:", "the interaction in Cells 2/3 is partly a consequence of how those cells were derived.")], 0.7, 4.9, 11.9, 1.9, size=13.5)
    notes(sl, "Both an additive and a multiplicative interaction contrast are reported because the interpretation differs for rates.")

    img_slide(k + " · 2a", "Plot: CTR and open-rate interaction", PLOTS / "02_interaction.png",
              "CTR lines diverge (imagery helps more under descriptive copy); open-rate lines are flat in imagery and separated by copy only.", h=4.55,
              notes_txt="Existing plot 02. Non-parallel lines on the left are the CTR interaction.")

    # 2a per property / campaign
    sl = content_slide(k + " · 2a", "2a C3 vs C0 by property and campaign: consistent direction")
    rows = [["Property | campaign", "n", "CTR lift [95% CI]", "p", "CVR lift", "RPE diff"]]
    for key, v in S2f["by_property_campaign"].items():
        a = v["full_vs_control"]
        pn, cn = key.split("|")
        rows.append([f"{pn.replace('_', ' ')} | {cn.replace('_', ' ')}", f"{v['n']:,}", f"{a['ctr']['rel_lift'] * 100:+.0f}% {CI([x * 100 for x in a['ctr']['rel_lift_ci']], 0)}", P(a["ctr"]["p_value"]),
                     f"{a['cvr']['rel_lift'] * 100:+.0f}%", usd(a["rpe"]["diff"])])
    table(sl, rows, 0.6, 1.6, 12.1, [3.6, 0.9, 2.6, 0.9, 1.1, 1.1], row_h=0.5, size=11, bold_first_col=True)
    callout(sl, f"room_beats_lifestyle_everywhere = {S2f['headline']['room_beats_lifestyle_everywhere']}; descriptive_beats_vague_open_everywhere = {S2f['headline']['descriptive_beats_vague_open_everywhere']}. Per-slice tests are exploratory (adjusted in 2d).", 0.6, 4.75, 12.1, 0.8, size=12.5)
    bullets(sl, ["Each slice holds roughly a quarter of the sends, so intervals are wider than the pooled ones.", DERIVED], 0.7, 5.75, 11.9, 1.1, size=12.5)
    notes(sl, "Slice-level full-versus-control tests across the four property x campaign combinations.")

    img_slide(k + " · 2a", "Plot: CTR by cell and property", PLOTS / "03_property_ctr.png",
              "Cell 3 leads at both hotels; Hotel Woodstock gains slightly more from the Room Hero + descriptive creative.", h=4.55,
              notes_txt="Existing plot 03: CTR by cell, split by property.")

    # 2b CUPED / CUPAC
    hv = S2v["headline_full_vs_control"]
    res = S2v["results"]
    sl = content_slide(k + " · 2b", "2b CUPED and CUPAC: variance reduction (C3 vs C0)")
    rows = [["Outcome", "Naive SE", "CUPED var. red.", "CUPAC var. red.", "CUPAC+CUPED var. red.", "Best"]]
    for m, nm in [("ctr", "CTR"), ("cvr", "Booking CVR"), ("rpe", "RPE")]:
        r = res[m]["full_vs_control"]
        f = (lambda v: f"${v:.3f}") if m == "rpe" else (lambda v: f"{v * 100:.3f} pp")
        rows.append([nm, f(r["naive"]["se"]), f"{hv[m]['cuped']['variance_reduction_pct']:.1f}%", f"{hv[m]['cupac']['variance_reduction_pct']:.1f}%", f"{hv[m]['cupac_cuped']['variance_reduction_pct']:.1f}%", hv[m]["best_method"]])
    table(sl, rows, 0.6, 1.6, 12.1, [1.5, 1.5, 1.6, 1.6, 2.0, 1.4], row_h=0.5, size=11.5, bold_first_col=True)
    bullets(sl, [("CUPED:", f"OLS y ~ arm + (x - mean x), x = {', '.join(c.replace('_', ' ') for c in S2v['covariates'])}."),
                 ("CUPAC:", "one control variate = 5-fold cross-fitted GPU XGBoost prediction of the outcome from pre-campaign covariates, trained without the arm label so it stays pre-treatment."),
                 ("Reported:", "variance reduction = 1 - SE_adj^2 / SE_naive^2 from robust (HC1) SEs; estimates remain unbiased.")], 0.7, 3.8, 11.9, 2.2, size=13)
    callout(sl, "Honest read: only a few percent. The pre-campaign covariates are weakly predictive of a rare outcome - CUPED/CUPAC are cheap but not transformative here.", 0.6, 6.1, 12.1, 0.75, size=12.5)
    notes(sl, "Variance reduction is bounded by how predictive pre-campaign covariates are of the outcome.")

    sl = content_slide(k + " · 2b", "2b Variance reduction by contrast, and how predictive CUPAC is")
    cats, ser = [], {"CUPED": [], "CUPAC": [], "CUPAC+CUPED": []}
    for m, nm in [("ctr", "CTR"), ("cvr", "CVR"), ("rpe", "RPE")]:
        for c, cn in [("room_vs_lifestyle", "Room"), ("descriptive_vs_vague", "Copy"), ("full_vs_control", "C3 vs C0")]:
            cats.append(f"{nm} {cn}")
            r = res[m][c]
            for a, b in [("CUPED", "cuped"), ("CUPAC", "cupac"), ("CUPAC+CUPED", "cupac_cuped")]:
                ser[a].append(r[b]["variance_reduction_pct"])
    text(sl, "Variance reduction in the effect SE (%)", 0.6, 1.5, 8, 0.3, 13, True, NAVY)
    colbar(sl, cats, list(ser.items()), 0.6, 1.8, 12.1, 3.1, [GREY, BLUE, TEAL], fmt="0.0", size=10)
    cm = S2v["cupac_model"]
    rows = [["CUPAC model (5 folds)", "CTR", "CVR", "RPE"], ["Out-of-fold R2"] + [f"{cm[m]['oof_r2']:.3f}" for m in ("ctr", "cvr", "rpe")], ["Out-of-fold correlation"] + [f"{cm[m]['oof_corr']:.3f}" for m in ("ctr", "cvr", "rpe")]]
    table(sl, rows, 0.6, 5.2, 6.3, [2.6, 1, 1, 1], row_h=0.4, size=11.5, bold_first_col=True)
    bullets(sl, ["Out-of-fold R2 of 1.5-3.2% explains the small gains.", "Adding CUPED to CUPAC does not help further."], 7.2, 5.2, 5.5, 1.5, size=12.5)
    notes(sl, "Nine contrast-by-outcome combinations; CUPAC mostly beats CUPED because it uses non-linear covariate structure, but R2 is low.")

    # 2c sequential
    sq = S2s["tests"]
    sl = content_slide(k + " · 2c", "2c Sequential monitoring: mSPRT stops early, O'Brien-Fleming agrees")
    rows = [["Test", "mSPRT stop look", "Stop n", "Stop fraction", "Always-valid p", "OBF stop look", "Final effect"]]
    nm = {"room_vs_lifestyle_ctor": "Room vs Lifestyle, CTOR", "descriptive_vs_vague_open": "Descriptive vs Vague, open", "room_vs_lifestyle_cvr_hard_case": "Room vs Lifestyle, CVR (hard case)"}
    for key, v in sq.items():
        m = v["msprt"]
        rows.append([nm[key], str(m["stop_look"]), f"{m['stop_n']:,}", pc(m["stop_fraction"], 1), P(m["final_always_valid_p"]), str(v["obrien_fleming"]["stopping_look"]), f"{m['final_effect'] * 100:+.2f} pp"])
    table(sl, rows, 0.6, 1.6, 12.1, [3.0, 1.3, 1.1, 1.3, 1.6, 1.3, 1.4], row_h=0.5, size=11, bold_first_col=True)
    bullets(sl, [("mSPRT:", f"normal-mixture likelihood ratio, mixing sd tau = 0.25 x control rate; always-valid p = min(1, 1 / max Lambda); {sq['room_vs_lifestyle_ctor']['msprt']['n_mix_looks']} looks."),
                 ("O'Brien-Fleming:", "Lan-DeMets alpha-spending with 5 equal looks; bounds " + ", ".join(f"{z:.2f}" for z in S2s["obf_plan"]["z_bounds"]) + "."),
                 ("The hard case:", f"the low-power CVR test needs {pc(sq['room_vs_lifestyle_cvr_hard_case']['msprt']['stop_fraction'], 0)} of traffic (look {sq['room_vs_lifestyle_cvr_hard_case']['msprt']['stop_look']}) versus 1.5-4% for the large effects.")], 0.7, 4.3, 11.9, 2.5, size=13)
    notes(sl, "Seeded random arrival order. With effects this large the first look already crosses; the CVR case shows a slower decision.")

    aa = S2s["aa_type1"]
    sl = content_slide(k + " · 2c", "2c Peeking inflates false positives; mSPRT does not")
    text(sl, f"A/A type-I error ({aa['reps']} reps, {aa['looks']} looks, nominal {pc(aa['alpha'], 0)})", 0.6, 1.5, 7, 0.3, 13, True, NAVY)
    hbar(sl, ["mSPRT (always-valid)", "Single look", "Naive peeking"], [aa["msprt_false_positive_rate"] * 100, aa["single_look_false_positive_rate"] * 100, aa["naive_peeking_false_positive_rate"] * 100], 0.6, 1.85, 6.2, 3.0, [TEAL, GREY, RED], fmt='0.0"%"', size=12)
    pl = S2s["obf_plan"]
    rows = [["Look", "Info frac.", "z bound", "Cum. alpha"]] + [[str(i + 1), f"{pl['info_fraction'][i]:.1f}", f"{pl['z_bounds'][i]:.2f}", f"{pl['cumulative_alpha_spent'][i]:.4f}"] for i in range(5)]
    table(sl, rows, 7.3, 1.85, 5.4, [0.8, 1.2, 1.2, 1.4], row_h=0.4, size=11.5)
    bullets(sl, [f"Naive peeking at 40 looks inflates the false-positive rate to {pc(aa['naive_peeking_false_positive_rate'], 1)} against a nominal 5%.",
                 f"mSPRT stays at {pc(aa['msprt_false_positive_rate'], 1)} (conservative) - the price is later stopping on subtle effects."], 0.7, 5.15, 11.9, 1.6, size=13.5)
    notes(sl, "A/A simulation with shuffled arm labels checks type-I error. OBF plan: early looks need very large z.")

    # 2d multiplicity
    sl = content_slide(k + " · 2d", "2d Multiplicity: 60 tests, BH keeps 39 and Holm keeps 29")
    bm = S2m["by_metric"]
    text(sl, "Rejections by metric (12 tests each)", 0.6, 1.5, 6, 0.3, 13, True, NAVY)
    mm = [("open", "Open"), ("ctr", "CTR"), ("ctor", "CTOR"), ("cvr", "CVR"), ("rpe", "RPE")]
    colbar(sl, [n for _, n in mm], [("Raw p < 0.05", [bm[m]["raw_rejections"] for m, _ in mm]), ("BH q < 0.05", [bm[m]["bh_rejections"] for m, _ in mm]), ("Holm", [bm[m]["holm_rejections"] for m, _ in mm])], 0.6, 1.85, 7.4, 3.2, [GREY, BLUE, AMBER], fmt="0", size=11)
    bc = S2m["by_cell"]
    rows = [["Cell vs C0", "Tests", "Raw", "BH", "Holm"]] + [[CN[int(c)], str(bc[c]["n_tests"]), str(bc[c]["raw_rejections"]), str(bc[c]["bh_rejections"]), str(bc[c]["holm_rejections"])] for c in ("1", "2", "3")]
    table(sl, rows, 8.3, 1.85, 4.4, [2.2, 0.7, 0.7, 0.7, 0.7], row_h=0.4, size=11, bold_first_col=True)
    bullets(sl, [f"All 20 Cell-3 comparisons survive even Holm; the {S2m['raw_rejections'] - S2m['holm_rejections']} lost after Holm are mostly Cell 1/2 slices at Hotel Woodstock.",
                 f"Uncorrected, {S2m['expected_false_rejections_uncorrected_if_all_null']:.0f} false rejections would be expected if all nulls were true."], 8.3, 3.7, 4.4, 2.6, size=12)
    callout(sl, "Most true effects are non-zero by construction, so rejection counts are not a false-discovery check. RPE/CVR slices are low-powered: non-rejection is absence of evidence.", 0.6, 5.3, 7.4, 1.3, size=12)
    notes(sl, "Family: 2 properties x 2 campaigns x 3 cells x 5 metrics. BH valid under positive dependence, Holm universally.")

    # ================================================================== STAGE 3
    k = kick(3, "Bayesian")
    sl = content_slide(k, "Stage 3: Bayesian read-out and hierarchical pooling")
    flow_row(sl, [
        ("3a Beta-Binomial per cell", "Beta(1,1) priors for open, CTR, CTOR and booking CVR; independent cells; 200,000 joint GPU draws per cell."),
        ("3a Hurdle-lognormal RPE", "RPE = P(book) x E[booking value]; P(book) ~ Beta, log value ~ normal (normal-inverse-chi-squared, weak prior)."),
        ("3a Decision outputs", "Posterior mean, 95% CrI, P(best), P(beats control), expected loss, relative lift, CTR interaction."),
        ("3b Hierarchical pooling", "Pyro SVI on aggregated counts: room effect on CTOR logit and copy effect on open logit, partially pooled across the two hotels."),
    ], 0.6, 1.6, 12.1, 3.1, size=12)
    bullets(sl, [("Comparators for 3b:", "no pooling (raw per-property estimates) and complete pooling (tau = 0); judged on held-out log-likelihood and error against the simulator's ground truth."),
                 ("Runtime:", f"3a {T['stage3_bayesian']:.2f} s on GPU; 3b {T['stage3_hierarchical']:.1f} s (400 SVI steps)."),
                 ("Result preview:", "3a is decisive for Cell 3; 3b is a SHORTFALL - pooling did not beat raw per-property estimates.")], 0.7, 4.95, 11.9, 1.9, size=13.5)
    notes(sl, "Two modules: creative_bayesian.py and hierarchical_hotels.py.")

    bm = S3["metrics"]
    sl = content_slide(k + " · 3a", "3a Posterior means and 95% credible intervals by cell")
    rows = [["Cell", "Open rate [95% CrI]", "CTR [95% CrI]", "Booking CVR [95% CrI]", "RPE [95% CrI]"]]
    for c in range(4):
        kk = str(c)
        r = [CN[c]]
        for m, f in [("open_rate", lambda v: f"{v * 100:.1f}%"), ("ctr", lambda v: f"{v * 100:.2f}%"), ("booking_cvr", lambda v: f"{v * 100:.2f}%"), ("rpe_usd", lambda v: f"${v:.2f}")]:
            x = bm[m][kk]
            r.append(f"{f(x['mean'])} {CI(x['ci95'], f=f)}")
        rows.append(r)
    table(sl, rows, 0.6, 1.6, 12.1, [2.2, 2.4, 2.4, 2.5, 2.6], row_h=0.55, size=11, bold_first_col=True, highlight=[4])
    bullets(sl, [f"{S3['n_draws']:,} posterior draws per cell and metric, run on the GPU in {T['stage3_bayesian']:.2f} s.",
                 f"Cell 3 RPE {usd(bm['rpe_usd']['3']['mean'])} against {usd(bm['rpe_usd']['0']['mean'])} for the control: median relative lift {bm['rpe_usd']['3']['rel_lift_vs_control']['median'] * 100:+.0f}% {CI([x * 100 for x in bm['rpe_usd']['3']['rel_lift_vs_control']['ci95']], 0)}.",
                 "Open rate is identical for cells 0/2 and 1/3 by construction (copy alone moves opens)."], 0.7, 4.65, 11.9, 2.2, size=13.5)
    notes(sl, "Conjugate Beta-Binomial posteriors; RPE is a hurdle-lognormal approximation so heavy-tailed real booking values would widen intervals.")

    img_slide(k + " · 3a", "Plot: posterior mean and 95% CrI for CTR and RPE", PLOTS / "04_bayes_posteriors.png",
              "Cell 3 stands clear of the other three cells on both CTR and RPE; the RPE intervals are much wider because bookings are rare.", h=4.55,
              notes_txt="Existing plot 04. Intervals for C1 and C2 overlap; C3 does not overlap any other cell.")

    sl = content_slide(k + " · 3a", "3a Decision metrics: P(best), expected loss and interaction")
    rows = [["Cell", "P(best) CTR", "Exp. loss CTR", "P(best) RPE", "Exp. loss RPE", "P(beats C0) RPE"]]
    for c in range(4):
        a, b = bm["ctr"][str(c)], bm["rpe_usd"][str(c)]
        rows.append([CN[c], f"{a['p_best']:.3f}", f"{a['expected_loss'] * 100:.3f} pp", f"{b['p_best']:.3f}", usd(b["expected_loss"]), "-" if b["p_beats_control"] is None else f"{b['p_beats_control']:.3f}"])
    table(sl, rows, 0.6, 1.6, 12.1, [2.4, 1.4, 1.6, 1.4, 1.6, 1.8], row_h=0.5, size=11.5, bold_first_col=True, highlight=[4])
    fb = S3["full_vs_best_other"]
    bullets(sl, [("Cell 3 vs the best other cell:", f"CTR gap {fb['ctr']['mean_gap'] * 100:+.2f} pp {CI([x * 100 for x in fb['ctr']['ci95']])}; RPE gap {usd(fb['rpe_usd']['mean_gap'])} {CI(fb['rpe_usd']['ci95'], 2, usd)}."),
                 ("CTR interaction:", f"{S3['interaction']['ctr_additive_mean'] * 100:+.2f} pp {CI([x * 100 for x in S3['interaction']['ctr_additive_ci95']])}; P(super-additive) = {S3['interaction']['p_super_additive']:.2f}."),
                 ("Booking value", f"per booking is not lifted by the creative: Cell 3 vs C0 median {bm['booking_value_usd']['3']['rel_lift_vs_control']['median'] * 100:+.1f}% (CrI spans zero) - the RPE gain comes from more bookings.")], 0.7, 4.5, 11.9, 2.4, size=13)
    notes(sl, "P(best) saturates near 1 because effects are large and each cell has 25,000 sends. Expected loss of choosing Cell 3 is about zero.")

    sl = content_slide(k + " · 3b", "3b Hierarchical pooling: SHORTFALL against raw per-property estimates")
    rm = S3h["rmse_vs_truth"]
    text(sl, "RMSE of effect estimates vs simulator truth (lower is better)", 0.6, 1.5, 6.3, 0.3, 13, True, NAVY)
    hbar(sl, ["No pooling (raw)", "Hierarchical", "Complete pooling"], [rm["no_pooling"], rm["hierarchical"], rm["complete_pooling"]], 0.6, 1.85, 6.2, 2.7, [TEAL, AMBER, RED], fmt="0.000", size=12)
    bullets(sl, ["Model: open logit = a_p + gamma_p x copy; CTOR logit = b_p + beta_p x room + ...; beta_p, gamma_p = mu + tau x z_p with tau ~ HalfNormal(0.25).",
                 f"Posterior tau_beta {S3h['hyper']['tau_beta_mean']:.2f} {CI(S3h['hyper']['tau_beta_ci95'])}; shrinkage factors {S3h['shrinkage_factor_beta']['The_Papandayan']:.3f} and {S3h['shrinkage_factor_beta']['Hotel_Woodstock']:.3f} (almost no pooling)."], 7.1, 1.6, 5.6, 3.0, size=12.5)
    callout(sl, f"Hierarchical beats_baseline = {S3h['beats_baseline']}. RMSE {rm['hierarchical']:.3f} vs {rm['no_pooling']:.3f} for raw estimates; held-out log-likelihood is no better. Pyro SVI was cut to 400 steps (mean-field guide).", 0.6, 4.85, 12.1, 0.9, size=12.5, fill=RGBColor(0xFD, 0xE8, 0xD7))
    bullets(sl, ["With only two hotels and 25k+ sends per cell, raw estimates are already precise; pooling has nothing to borrow."], 0.7, 5.95, 11.9, 0.8, size=12.5)
    notes(sl, "Honest shortfall: the hierarchical model did not beat no pooling. Do not present pooling as an improvement.")

    sl = content_slide(k + " · 3b", "3b Held-out likelihood and per-property estimates against truth")
    ho = S3h["heldout"]
    rows = [["Held-out setting", "Reps", "Hier. mean LL", "No-pool mean LL", "Hier. - no-pool [95% CI]", "Hier. better"]]
    for key, nmz in [("full_data_50_50", "Full data, 50/50 split"), ("small_data_2pct", "Small data, 2% train")]:
        h = ho[key]
        rows.append([nmz, str(h["reps"]), f"{h['mean_ll']['hierarchical']:.4f}", f"{h['mean_ll']['no_pooling']:.4f}", f"{h['diff_hier_minus_nopool']:+.5f} {CI(h['diff_ci95'], 5)}", f"{h['hier_better_in_reps']}/{h['reps']}"])
    table(sl, rows, 0.6, 1.6, 12.1, [2.4, 0.7, 1.4, 1.5, 3.6, 1.2], row_h=0.5, size=11, bold_first_col=True)
    rows = [["Room effect beta (CTOR logit)", "Truth", "No pooling", "Hierarchical"]]
    for p in ("The_Papandayan", "Hotel_Woodstock"):
        rows.append([p.replace("_", " "), f"{S3h['ground_truth'][p]['beta']:.3f}", f"{S3h['estimates']['no_pooling'][p]['beta_room_ctor_logit']:.3f}", f"{S3h['estimates']['hierarchical'][p]['beta_room_ctor_logit']:.3f}"])
    d = S3h["woodstock_minus_papandayan_room_effect"]
    rows.append(["Woodstock - Papandayan gap", f"{d['truth']:.3f}", f"{d['raw']:.3f}", f"{d['pooled']:.3f}"])
    table(sl, rows, 0.6, 3.5, 7.4, [3.0, 1.0, 1.2, 1.3], row_h=0.42, size=11, bold_first_col=True)
    bullets(sl, ["Pooling pulls the true Woodstock > Papandayan room-effect gap toward zero.", "Only 4 and 6 random splits; log-likelihood uses posterior-mean parameters.", "Campaign and segment heterogeneity are ignored (aggregated model)."], 8.3, 3.5, 4.4, 2.8, size=12)
    notes(sl, "Paired held-out log-likelihood difference; hierarchical is slightly worse at full data and not reliably better with small data.")

    # ================================================================== STAGE 4
    k = kick(4, "Bandits")
    pol = S4["policies"]
    bn = S4["benchmarks"]
    sl = content_slide(k, "Stage 4: creative routing as a four-armed contextual bandit")
    flow_row(sl, [
        ("Thompson Sampling (Beta)", "Non-contextual: one Beta posterior per cell, sample and pick the best. Cheap and stable."),
        ("LinUCB", "Disjoint-arm ridge regression with an upper-confidence bonus over standardised pre-campaign covariates."),
        ("Neural contextual bandit", "Bootstrap ensemble of MLPs with dropout; Thompson = follow one random member each round."),
        ("Offline replay", f"{S4['n_rounds']:,} rounds, batches of {S4['batch']}, {S4['replicates']} seed replicates; reward = click, from the generator's potential outcomes."),
    ], 0.6, 1.6, 12.1, 3.0, size=12)
    bullets(sl, [("Benchmarks on the same guests:", "uniform random, best fixed cell (hindsight), group oracle (best cell per segment x device x property) and per-guest oracle (clairvoyant, unreachable)."),
                 ("Serving:", "select_creative uses a ridge router fitted on the randomised logged data (numpy, CPU), not the replay-trained neural model."),
                 ("Runtime:", f"{T['stage4_bandits']:.1f} s on GPU. One module: contextual_bandits.py.")], 0.7, 4.85, 11.9, 2.0, size=13.5)
    notes(sl, "Each round draws a guest from the logged population; truth columns are the environment only, never features.")

    sl = content_slide(k, "Total clicks over 60,000 rounds: no bandit reaches always-Cell-3")
    cats = ["Uniform random", "Neural TS", "LinUCB", "Thompson (Beta)", "Best fixed (always C3)", "Group oracle", "Per-guest oracle"]
    vals = [bn["random_clicks"], pol["neural_ts"]["clicks"], pol["linucb"]["clicks"], pol["thompson_beta"]["clicks"], bn["best_fixed_clicks"], bn["group_oracle_clicks"], bn["oracle_per_guest_clicks"]]
    hbar(sl, cats, vals, 0.6, 1.5, 7.6, 4.6, [GREY, PURPLE, ORANGE, BLUE, CELL_RGB[3], NAVY, NAVY], fmt="#,##0", size=12)
    bullets(sl, [f"Best fixed cell = {bn['best_fixed_cell_name']} ({pc(bn['best_fixed_ctr'])} CTR); random sending gets {pc(bn['random_ctr'])}.",
                 "Every bandit beats random by 690-920 clicks, so learning works - but exploring costs clicks that a pre-made fixed choice does not lose.",
                 "Group oracle equals best fixed: Cell 3 wins in every segment, so contextual headroom is nil."], 8.5, 1.6, 4.2, 4.4, size=12.5)
    callout(sl, f"any_beats_baseline = {S4['any_beats_baseline']}: no bandit beats always sending Cell 3. Hindsight best-fixed is an optimistic baseline.", 0.6, 6.2, 12.1, 0.7, size=12.5, fill=RGBColor(0xFD, 0xE8, 0xD7))
    notes(sl, "Means over four seed replicates on the same 60,000-guest replay.")

    sl = content_slide(k, "Policy scorecard: clicks, revenue and regret against the best fixed cell")
    rows = [["Policy", "Clicks", "CTR", "Bookings", "Revenue / send", "vs best fixed [95% CI]", "Beats?"]]
    for key, nmz in [("thompson_beta", "Thompson (Beta)"), ("linucb", "LinUCB"), ("neural_ts", "Neural TS")]:
        p = pol[key]
        rows.append([nmz, f"{p['clicks']:,.0f}", pc(p["ctr"]), f"{p['bookings']:,.0f}", usd(p["revenue_per_send"]), f"{p['reward_vs_best_fixed']:+.0f} {CI(p['reward_vs_best_fixed_ci95'], 0) if 'reward_vs_best_fixed_ci95' in p else ''}", str(p["beats_baseline"])])
    rows.append(["Best fixed (C3)", f"{bn['best_fixed_clicks']:,.0f}", pc(bn["best_fixed_ctr"]), f"{pol['thompson_beta']['best_fixed_bookings']:,.0f}", usd(pol["thompson_beta"]["best_fixed_revenue_usd"] / S4["n_rounds"]), "0", "-"])
    table(sl, rows, 0.6, 1.6, 12.1, [2.0, 1.0, 0.9, 1.1, 1.5, 2.8, 0.9], row_h=0.5, size=11.5, bold_first_col=True, highlight=[4])
    bullets(sl, ["Regret = clicks lost against always-Cell-3; Thompson loses the least because its non-contextual posterior quickly concentrates on Cell 3.",
                 "LinUCB and the neural bandit pay for contextual exploration with no contextual signal to repay it (heterogeneity is modest).",
                 f"All three seed-replicate intervals ({S4['replicates']} seeds) sit wholly below zero; Thompson's gap is the smallest at {pol['thompson_beta']['reward_vs_best_fixed']:+.0f} clicks."], 0.7, 4.3, 11.9, 2.5, size=13)
    notes(sl, "beats_baseline is True only if the whole seed-replicate interval of (bandit - best fixed) total clicks is above zero.")

    img_slide(k, "Plot: cumulative regret versus the best fixed cell", PLOTS / "06_bandit_regret.png",
              "A positive curve means the bandit loses clicks to always-Cell-3 (one replicate shown). Thompson flattens early; LinUCB and neural TS keep paying.", h=4.55,
              notes_txt="Existing plot 06: regret curves, last-seed replicate.")

    sl = content_slide(k, "What the contextual bandits learned: Room Hero share by segment")
    hbar_multi(sl, [SEGN[s] for s in SEG], [("LinUCB", [S4["room_hero_share_by_segment_linucb"][s] * 100 for s in SEG]), ("Neural TS", [S4["room_hero_share_by_segment_neural"][s] * 100 for s in SEG])], 0.6, 1.5, 7.2, 4.5, [ORANGE, PURPLE], fmt='0"%"', size=11)
    dv = S4["room_hero_share_by_device_linucb"]
    bullets(sl, ["Both learners correctly send Room Hero least to Family Vacationers (the weak-effect segment), but the share of other cells that remains is exploration cost.",
                 f"LinUCB by device: mobile app {pc(dv['Mobile_Mail_App'], 0)}, desktop webmail {pc(dv['Desktop_Webmail'], 0)}, tablet {pc(dv['Tablet'], 0)}.",
                 f"Neural-arm share in the second half: Cell 3 = {pc(S4['neural_collapse_check']['arm_share_second_half'][3], 0)}."], 8.1, 1.6, 4.6, 4.5, size=12.5)
    callout(sl, "Segment-level contrasts are real in the simulator, but C3 still beats C0-C2 in every segment, so personalising the creative adds little.", 0.6, 6.2, 12.1, 0.7, size=12.5)
    notes(sl, "Room-hero share of pulls by guest segment in the replay.")

    nc = S4["neural_collapse_check"]
    sl = content_slide(k, "Neural bandit health check, and the serving router")
    stat(sl, 0.6, 1.6, 2.9, 1.3, f"{nc['max_arm_share'] * 100:.1f}%", "Max single-arm share", TEAL, "collapse flag at >99.5%")
    stat(sl, 3.7, 1.6, 2.9, 1.3, f"{nc['pred_std_across_guests']:.3f}", "Prediction sd across guests", TEAL, "near-constant = collapse")
    stat(sl, 6.8, 1.6, 2.9, 1.3, f"{nc['ensemble_member_sd']:.4f}", "Ensemble member sd", TEAL, "exploration signal")
    stat(sl, 9.8, 1.6, 2.9, 1.3, str(nc["collapsed"]), "Collapsed?", GREEN)
    rt = S4["router"]
    rows = [["Router (ridge, serving)", "C0", "C1", "C2", "C3"], ["Mean predicted CTR"] + [pc(v) for v in rt["mean_pred_ctr_by_cell"]], ["Share of guests routed"] + [pc(v, 1) for v in rt["share_by_cell"]]]
    table(sl, rows, 0.6, 3.25, 7.6, [2.6, 1, 1, 1, 1], row_h=0.42, size=11.5, bold_first_col=True)
    bullets(sl, [f"The router sends {pc(rt['share_room_hero'], 1)} of guests Room Hero - effectively 'send Cell 3 to almost everyone'.",
                 "Caveats: offline replay of single Bernoulli draws; Cells 2/3 derived; bandits optimise clicks (booking is under 1.5% of sends)."], 8.5, 3.25, 4.2, 3.4, size=12)
    callout(sl, "SHORTFALL: contextual routing did not beat the always-Cell-3 baseline. Recommendation stays: ship Cell 3.", 0.6, 4.9, 7.6, 0.8, size=12.5, fill=RGBColor(0xFD, 0xE8, 0xD7))
    notes(sl, "The neural bandit did not collapse to a single arm but still lost to the fixed choice.")

    # ================================================================== STAGE 5
    k = kick(5, "Click-velocity hazard")
    sl = content_slide(k, "Stage 5: how fast do creatives get clicked? Discrete-time hazard")
    flow_row(sl, [
        ("Discrete-time cloglog model", f"PyTorch (GPU): h = 1 - exp(-exp(g_t + x'b)); {S5['horizon_hours']} hourly baseline effects (smoothed) + cell dummies + covariates. exp(b) = hazard ratio."),
        ("Efficient likelihood", "Evaluated on an N x 72 matrix without person-period expansion; SEs from the penalised Hessian."),
        ("Cross-checks", f"lifelines CoxPH on the same data; a Cox model on CLICKERS ONLY (pure speed, free of the click-propensity effect)."),
        ("Censoring", f"Non-clickers censored at {S5['horizon_hours']} h; click times exist only for the {S5['n_clickers']:,} clickers of {S5['n']:,} sends."),
    ], 0.6, 1.6, 12.1, 3.0, size=12)
    bullets(sl, [("Why:", "an email that is clicked within 2 hours supports same-day follow-up (a pre-arrival upgrade offer expires)."),
                 ("Runtime:", f"{T['stage5_survival']:.1f} s on GPU; one module: click_velocity_hazard.py."),
                 ("Limit:", "no booking timestamp exists, so time-to-booking is not estimable.")], 0.7, 4.85, 11.9, 1.9, size=13.5)
    notes(sl, "The all-sends hazard ratio mostly reflects click propensity; the clickers-only Cox isolates speed.")

    dt, cx, sp = S5["hazard_ratio_vs_control_discrete_time"], S5["hazard_ratio_vs_control_cox"], S5["speed_among_clickers"]["hr_vs_control"]
    sl = content_slide(k, "Hazard ratios versus control: discrete-time, Cox and clickers-only")
    rows = [["Cell vs C0", "Discrete-time HR [95% CI]", "Cox HR [95% CI]", "Cox p", "Clickers-only (speed) HR [95% CI]", "p"]]
    for c in ("1", "2", "3"):
        rows.append([CN[int(c)], f"{dt[c]['hr']:.2f} {CI(dt[c]['ci95'])}", f"{cx[c]['hr']:.2f} {CI(cx[c]['ci95'])}", P(cx[c]["p"]), f"{sp[c]['hr']:.2f} {CI(sp[c]['ci95'])}", P(sp[c]["p"])])
    table(sl, rows, 0.6, 1.6, 12.1, [1.9, 2.3, 2.1, 1.0, 3.0, 1.0], row_h=0.55, size=11, bold_first_col=True, highlight=[3])
    bullets(sl, [f"Two independent fits agree: discrete-time HR {dt['3']['hr']:.2f} vs Cox {cx['3']['hr']:.2f} for Cell 3; Cox concordance {S5['cox_concordance']:.3f}.",
                 "All-sends HRs mix 'more people click' and 'they click sooner'. The clickers-only HR separates speed: Cell 3 clicks arrive about " + f"{sp['3']['hr']:.1f}x sooner.",
                 f"Time-varying baseline vs proportional hazards: negative log-likelihood {S5['neg_loglik_time_varying']:,.0f} vs {S5['neg_loglik_ph']:,.0f} (cell-specific baselines fit better; the HRs come from the PH fit)."], 0.7, 4.0, 11.9, 2.8, size=13)
    notes(sl, "HR > 1 means a higher click hazard than the control cell. Cells 2/3 timing is a derived assumption.")

    img_slide(k, "Plot: cumulative click incidence by hour after send", PLOTS / "05_click_velocity.png",
              "Observed curves (solid) and the hazard model (dashed) coincide: the model reproduces click timing for all four cells. Cell 3 front-loads its clicks.", h=4.55,
              notes_txt="Existing plot 05. The dotted vertical line marks 2 hours.")

    sl = content_slide(k, "Share of clicks within 2 hours and median time to click")
    bc = S5["by_cell"]
    text(sl, "Click-within-2h share (of clickers): observed vs model", 0.6, 1.5, 7, 0.3, 13, True, NAVY)
    colbar(sl, [CSH[i] for i in range(4)], [("Observed", [bc[str(i)]["click_within_2h_share_observed"] * 100 for i in range(4)]), ("Hazard model", [bc[str(i)]["click_within_2h_share_model"] * 100 for i in range(4)])], 0.6, 1.85, 6.4, 3.3, [NAVY, TEAL], fmt='0"%"', size=11)
    rows = [["Cell", "Clicks", "Median h obs. [95% CI]", "Median h model"]]
    for i in range(4):
        b = bc[str(i)]
        rows.append([CN[i], f"{b['n_clicks']:,}", f"{b['median_hours_to_click_observed']:.2f} {CI(b['median_hours_to_click_observed_ci95'])}", f"{b['median_hours_to_click_model']:.2f}"])
    table(sl, rows, 7.3, 1.85, 5.4, [2.0, 0.8, 2.3, 1.1], row_h=0.5, size=10.5, bold_first_col=True, highlight=[4])
    callout(sl, f"Maximum model error on the 2-hour share = {S5['max_abs_error_share_within_2h'] * 100:.2f} pp. Cell 3: median click arrives {bc['3']['median_hours_to_click_observed']:.1f} h after send versus {bc['0']['median_hours_to_click_observed']:.1f} h for the control.", 0.6, 5.4, 12.1, 0.8, size=12.5)
    notes(sl, "Observed vs model within-2-hour share, per cell.")

    tb = S5["time_to_booking"]
    sl = content_slide(k, "What stage 5 cannot do: time-to-booking is not estimable")
    bullets(sl, [("Why not:", f"{tb['reason']}."),
                 ("Proxy only:", f"median click time of the {tb['n_bookers']:,} bookers = {tb['proxy_median_hours_to_click_bookers']:.2f} h vs {tb['proxy_median_hours_to_click_nonbooking_clickers']:.2f} h for non-booking clickers - essentially the same."),
                 ("Click times are simulated", "and exist only for clickers; Cells 2/3 timing (2-hour shares of 46% and 58%) is a derived assumption."),
                 ("Interpretation:", "a faster click means a more engaging creative in this simulator; it is not evidence that booking itself happens faster."),
                 ("To close the gap:", "log a booking timestamp in production and refit the same hazard model with booking as the event.")], 0.7, 1.6, 11.9, 4.0, size=14.5)
    callout(sl, "SHORTFALL: the brief asked about time-to-booking; the data cannot answer it. Click velocity is the honest substitute.", 0.6, 5.9, 12.1, 0.8, size=13, fill=RGBColor(0xFD, 0xE8, 0xD7))
    notes(sl, "Bookings are per-send flags; booked implies clicked.")

    # ================================================================== STAGE 6
    k = kick(6, "Causal ML")
    sl = content_slide(k, "Stage 6: four causal-ML modules for who benefits from Room Hero")
    flow_row(sl, [
        ("6a Meta-learners", "S, T, X, R learners on XGBoost (CUDA), LightGBM T/X, CatBoost T, plus a ridge S baseline; 3-fold cross-fitted CATEs for click and revenue."),
        ("6b DML and forests", "EconML LinearDML and CausalForestDML with known propensity 0.5; ATE with CIs and group CATEs; copy-on-open variant."),
        ("6c Deep uplift", "PyTorch TARNet (two outcome heads) and DragonNet (adds propensity head + targeted regularisation); 3-fold cross-fit."),
        ("6d Creative policy", "Room Hero where estimated CATE > 0, else Lifestyle; fatigue guardrail suppresses heavy-contact guests; ground-truth and IPW value."),
    ], 0.6, 1.6, 12.1, 3.1, size=11.5)
    bullets(sl, [("Treatment:", "visual_room (Room Hero vs Lifestyle, randomised, propensity 0.5); copy is a covariate and CATEs are marginalised over copy."),
                 ("Honesty:", "truth is known only because potential outcomes were generated; click is a ~3% event, so row-level CATE is mostly noise - judge by group-level recovery."),
                 ("Runtime:", f"6a {T['stage6_meta_learners']:.0f} s, 6b {T['stage6_dml']:.0f} s, 6c {T['stage6_deep_uplift']:.0f} s, 6d {T['stage6_policy']:.0f} s.")], 0.7, 4.95, 11.9, 1.9, size=13)
    notes(sl, "Four modules: meta_learners.py, dml_and_forests.py, deep_uplift.py, creative_policy.py.")

    def learner_rows(d, outcome, keys):
        rows = [["Learner", "Row Spearman", "Group Spearman", "PEHE RMSE", "Bias", "ATE est.", "Qini"]]
        for kk in keys:
            v = d[f"{outcome}/{kk}"]
            f = (lambda x: f"{x:+.4f}") if outcome == "click" else (lambda x: f"{x:+.2f}")
            rows.append([kk, f"{v['spearman']:.3f}", f"{v['group_spearman']:.3f}", f"{v['pehe_rmse']:.4f}" if outcome == "click" else f"{v['pehe_rmse']:.1f}", f(v["bias"]), f(v["ate_est"]) if outcome == "click" else usd(v["ate_est"]), f"{v['qini_coef']:.4f}" if outcome == "click" else f"{v['qini_coef']:.3f}"])
        return rows

    lk = ["xgb_S", "xgb_T", "xgb_X", "xgb_R", "lgb_T", "lgb_X", "cat_T", "ridge_S"]
    L = S6m["learners"]
    sl = content_slide(k + " · 6a", "6a Meta-learners on click: good group-level recovery, weak row-level")
    table(sl, learner_rows(L, "click", lk), 0.6, 1.5, 12.1, [1.6, 1.3, 1.4, 1.3, 1.1, 1.2, 1.1], row_h=0.38, size=11, bold_first_col=True)
    callout(sl, f"True ATE on click = {L['click/xgb_S']['ate_true'] * 100:.2f} pp. Best by group Spearman: {S6m['best']['click']['by_spearman']} ({S6m['best']['click']['group_spearman']:.2f}). Row-level Spearman is only about 0.11 because the truth is a realised binary draw - use group-level.", 0.6, 5.1, 12.1, 0.95, size=12)
    bullets(sl, ["S = one model with treatment as a feature; T = separate models per arm; X = T plus imputed effects; R = residual-on-residual (Robinson).", "Ridge S-learner is the simple baseline: it ties the tree learners on Qini and row-level rank."], 0.7, 6.1, 11.9, 0.9, size=11.5, gap=3)
    notes(sl, "Click CATE: ATE estimates are close to truth for every learner; ranking individuals is hard.")

    sl = content_slide(k + " · 6a", "6a Meta-learners on revenue: the CATE is biased and rank is near zero")
    table(sl, learner_rows(L, "rev", lk), 0.6, 1.5, 12.1, [1.6, 1.3, 1.4, 1.3, 1.1, 1.2, 1.1], row_h=0.38, size=11, bold_first_col=True)
    callout(sl, f"SHORTFALL: true revenue ATE = {usd(L['rev/xgb_S']['ate_true'])} per email, but T/X/R learners estimate about {usd(L['rev/xgb_T']['ate_est'])}-{usd(L['rev/xgb_R']['ate_est'])} (bias about +$1). Row-level Spearman is about 0.01; best group Spearman {S6m['best']['rev']['group_spearman']:.2f} ({S6m['best']['rev']['by_spearman']}).", 0.6, 5.1, 12.1, 0.95, size=12, fill=RGBColor(0xFD, 0xE8, 0xD7))
    bullets(sl, ["Revenue is a heavy-tailed hurdle outcome (PEHE RMSE about $51) - use revenue CATEs for direction only, never for per-guest decisions."], 0.7, 6.2, 11.9, 0.7, size=12)
    notes(sl, "Observed Qini on revenue is noisy; ridge_S scores highest on Qini but not on rank recovery.")

    img_slide(k + " · 6a", "Plot: CATE recovery by learner (group-level Spearman vs truth)", PLOTS / "08_learner_recovery.png",
              "Click learners recover the segment ordering well (about 0.81-0.89); revenue learners much less (0.28-0.62), with the S-learner worst on revenue.", h=4.55,
              notes_txt="Existing plot 08, all 16 outcome x learner combinations.")

    # 6b DML
    EA = S6d["econml_ate"]
    sl = content_slide(k + " · 6b", "6b EconML DML: ATE with confidence intervals against truth")
    rows = [["Model", "Pooled ATE [95% CI]", "Truth", "Covers", "Copy = vague", "Copy = descriptive"]]
    for key in ["click/dml_linear", "click/dml_forest", "rev/dml_linear", "rev/dml_forest"]:
        e = EA[key]
        f = (lambda v: f"{v * 100:+.2f} pp") if key.startswith("click") else usd
        g = (lambda v: CI([x * 100 for x in v])) if key.startswith("click") else (lambda v: CI(v, 1, usd))
        rows.append([key, f"{f(e['pooled']['ate'])} {g(e['pooled']['ci95'])}", f(e["pooled"]["ate_true"]), str(e["pooled"]["covers_true"]),
                     f"{f(e['copy_vague']['ate'])} ({'covers' if e['copy_vague']['covers_true'] else 'misses'})", f"{f(e['copy_descriptive']['ate'])} ({'covers' if e['copy_descriptive']['covers_true'] else 'misses'})"])
    table(sl, rows, 0.6, 1.5, 12.1, [1.7, 3.6, 1.2, 0.9, 2.0, 2.2], row_h=0.5, size=10.5, bold_first_col=True)
    co = S6d["copy_on_open"]
    bullets(sl, [("LinearDML:", "CATE linear in standardised features + copy; tight, valid CIs. CausalForestDML: honest forest on orthogonalised residuals; subsampled so its CIs are very wide."),
                 ("Copy variant:", f"effect of descriptive copy on OPEN: LinearDML {co['dml_linear']['ate'] * 100:+.2f} pp {CI([x * 100 for x in co['dml_linear']['ci95']])} vs truth {co['dml_linear']['ate_true'] * 100:+.2f} pp (observed {co['observed_ate'] * 100:+.2f} pp)."),
                 ("Caveat:", "revenue LinearDML misses the truth for the vague-copy group; EconML CIs ignore cross-fitting variance.")], 0.7, 4.3, 11.9, 2.6, size=12.5)
    notes(sl, "Known propensity 0.5; nuisance models are shallow XGBoost on CPU.")

    gt = S6d["group_tables"]["click"]["guest_segment"]
    sl = content_slide(k + " · 6b", "6b Group-level CATE by guest segment: truth vs estimates (click, pp)")
    rows = [["Guest segment", "n", "Truth", "Observed [SE]", "LinearDML", "CausalForestDML"]]
    for r in gt:
        rows.append([SEGN[r["guest_segment"]], f"{r['n']:,}", f"{r['true_cate'] * 100:.2f}", f"{r['observed_uplift'] * 100:.2f} [{r['observed_se'] * 100:.2f}]", f"{r['models']['dml_linear'] * 100:.2f}", f"{r['models']['dml_forest'] * 100:.2f}"])
    table(sl, rows, 0.6, 1.6, 12.1, [3.0, 1.0, 1.1, 1.9, 1.5, 1.9], row_h=0.5, size=11.5, bold_first_col=True)
    bullets(sl, ["Family Vacationers have the smallest room effect (truth about 0.3 pp) while Solo Design Travelers have the largest (about 2.3 pp): both tables and the DML estimates agree on the ordering.",
                 f"LinearDML group Spearman {S6d['models']['click/dml_linear']['group_spearman']:.2f} vs forest {S6d['models']['click/dml_forest']['group_spearman']:.2f}: the simpler model recovers segments better; the forest over-states Family and Repeat guests.",
                 "Even the weakest segment has a non-negative effect - Room Hero never hurts, so personalising it gains little."], 0.7, 4.7, 11.9, 2.2, size=13)
    notes(sl, "Group-level CATEs are the usable output; this table backs plot 07.")

    img_slide(k + " · 6b", "Plot: effect of Room Hero on CTR by guest segment", PLOTS / "07_cate_segment.png",
              "Truth (blue), the raw observed uplift and the two DML estimates by segment. LinearDML tracks the truth; the forest is noisier.", h=4.55,
              notes_txt="Existing plot 07.")

    # 6c deep
    sl = content_slide(k + " · 6c", "6c TARNet and DragonNet versus the ridge baseline")
    vr = S6u["vs_ridge_baseline"]
    rows = [["Outcome / model", "Row Spearman", "Group Spearman", "Qini", "ATE est.", "Beats ridge?"]]
    for o, nmo in [("click", "Click"), ("rev", "Revenue")]:
        rows.append([f"{nmo}: ridge_S", f"{vr[o]['ridge_S']['spearman']:.3f}", f"{vr[o]['ridge_S']['group_spearman']:.3f}", f"{vr[o]['ridge_S']['qini_coef']:.4f}" if o == "click" else f"{vr[o]['ridge_S']['qini_coef']:.3f}", "-", "-"])
        for mname in ("tarnet", "dragonnet"):
            m = S6u["models"][f"{o}/{mname}"]
            rows.append([f"{nmo}: {mname}", f"{m['spearman']:.3f}", f"{m['group_spearman']:.3f}", f"{m['qini_coef']:.4f}" if o == "click" else f"{m['qini_coef']:.3f}", f"{m['ate_est'] * 100:+.2f} pp" if o == "click" else usd(m["ate_est"]), str(vr[o]["beats_ridge"][mname])])
    table(sl, rows, 0.6, 1.5, 12.1, [2.4, 1.4, 1.5, 1.2, 1.4, 1.3], row_h=0.42, size=11, bold_first_col=True)
    bullets(sl, ["'Beats ridge' = group Spearman and Qini together; DragonNet edges the ridge on click, TARNet does not - the margins are within seed noise (3 folds x 1 seed).",
                 "Propensity is the known constant 0.5, so DragonNet's propensity head and targeted regularisation add almost nothing.",
                 f"A ~3% click rate leaves little signal for a neural net; peak GPU memory {S6u['peak_gpu_mb']:.0f} MB, {T['stage6_deep_uplift']:.0f} s."], 0.7, 4.7, 11.9, 2.2, size=12.5)
    notes(sl, "Shared representation then two outcome heads; early stopping on factual loss with best-checkpoint restore.")

    # 6d policy
    pn, pg, pr = S6p["policy_no_guardrail"], S6p["policy_with_fatigue_guardrail"], S6p["policy_rpe_rule"]
    sl = content_slide(k + " · 6d", "6d Personalised creative policy: no gain over Room Hero to everyone")
    rows = [["Policy", "CTR value", "vs Room-Hero-all [95% CI], pp", "RPE value", "vs Room-Hero-all [95% CI]", "IPW CTR gap"]]
    for nmz, pp_ in [("CATE policy, no guardrail", pn), ("CATE policy + fatigue guardrail", pg), ("RPE rule", pr)]:
        c, r = pp_["click"], pp_["rev"]
        rows.append([nmz, pc(c["policy_value"]), f"{c['vs_room_hero_all']['diff'] * 100:+.2f} {CI([x * 100 for x in c['vs_room_hero_all']['ci95']])}", usd(r["policy_value"]), f"{usd(r['vs_room_hero_all']['diff'])} {CI(r['vs_room_hero_all']['ci95'], 2, usd)}", f"{c['ipw_vs_room_hero_all']['diff'] * 100:+.2f} pp"])
    c = pn["click"]
    rows.append(["Room Hero to everyone", pc(c["room_hero_all_value"]), "0", usd(pn["rev"]["room_hero_all_value"]), "0", "0"])
    rows.append(["Lifestyle to everyone", pc(c["lifestyle_all_value"]), f"{-c['vs_lifestyle_all']['diff'] * 100:+.2f}", usd(pn["rev"]["lifestyle_all_value"]), f"{-pn['rev']['vs_lifestyle_all']['diff']:+.2f}", "-"])
    rows.append(["Oracle (ground truth)", pc(c["oracle_value"]), "-", usd(pn["rev"]["oracle_value"]), "-", "-"])
    table(sl, rows, 0.6, 1.5, 12.1, [2.6, 1.0, 2.7, 1.1, 2.7, 1.2], row_h=0.42, size=10.5, bold_first_col=True)
    callout(sl, f"beats_baseline = {S6p['beats_baseline']}: the CATE policy's click value is {S6p['beats_baseline_detail']['diff'] * 100:+.2f} pp vs Room-Hero-to-everyone, interval wholly below zero. The fatigue guardrail costs a further {abs(S6p['guardrail_cost_click']) * 100:.2f} pp of CTR.", 0.6, 5.1, 12.1, 0.9, size=12, fill=RGBColor(0xFD, 0xE8, 0xD7))
    bullets(sl, [f"CATEs are out-of-fold (cate_source: {S6p['cate_source']}); IPW value is the model-free off-policy estimate (propensity 0.5)."], 0.7, 6.15, 11.9, 0.8, size=11.5)
    notes(sl, "Policy: send Room Hero when estimated CATE exceeds 0 for the guest's copy level; guardrail suppresses guests above the 30-day contact cap.")

    sl = content_slide(k + " · 6d", "6d Policy behaviour: who gets Room Hero, and what the guardrail does")
    rh = S6p["room_hero_share_by_segment"]
    text(sl, "Share sent Room Hero by segment (%)", 0.6, 1.5, 6, 0.3, 13, True, NAVY)
    hbar(sl, [SEGN[s] for s in SEG], [rh[s] * 100 for s in SEG], 0.6, 1.85, 6.8, 3.6, [BLUE] * 5, fmt='0"%"', size=11.5)
    bullets(sl, [f"Overall {pc(S6p['share_room_hero'], 1)} get Room Hero; {pc(S6p['share_suppressed'], 1)} are suppressed by the guardrail (contacts in 30 days >= {S6p['fatigue_cap_contacts_30d']}).",
                 f"Suppressed guests' observed unsubscribe rate {pc(S6p['unsub_rate_of_suppressed_observed'])} vs {pc(S6p['unsub_rate_overall_observed'])} overall - a hint of fatigue risk, but the unsubscribe benefit is NOT identifiable here.",
                 "Only Family Vacationers are held back materially, which is the weak-effect segment."], 7.7, 1.6, 5.0, 4.0, size=12.5)
    callout(sl, "SHORTFALL: personalisation does not beat Room-Hero-to-everyone; the guardrail costs CTR; its unsubscribe benefit is not measured. Recommend simple Cell 3 with a contact cap.", 0.6, 5.75, 12.1, 0.95, size=12.5, fill=RGBColor(0xFD, 0xE8, 0xD7))
    notes(sl, "Cells 2/3 are derived assumptions, so the Room Hero effect itself is an assumption.")
