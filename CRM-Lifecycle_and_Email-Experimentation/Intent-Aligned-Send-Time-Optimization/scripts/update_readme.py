"""Inject metrics tables from outputs/results_summary.json into README.md (idempotent; markers are <!-- TAG_START --> ... <!-- TAG_END -->).

    python scripts/update_readme.py

Every number in the injected tables comes from the results file, so the README cannot drift from the data.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
README, OUT = ROOT / "README.md", ROOT / "outputs"
L, F, T = "Leisure_Stay_Offer", "FnB_Spa_Local_Offer", "Booking_Recovery_Trigger"
STREAMS = [L, F, T]
SN = {L: "Leisure Stay Offers", F: "F&B and Spa local offers", T: "Booking-recovery trigger"}
PEAK = {L: "Wednesday", F: "Tuesday + Wednesday", T: "trigger 15 + 60 min"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    if not pat.search(text):
        print(f"  (marker {tag} not found - skipped)")
        return text
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pc(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in v)
    return str(v)


def ci(v, d=3, scale=1.0, suffix="") -> str:
    return "" if not v else f"{v[0] * scale:.{d}f}{suffix} - {v[1] * scale:.{d}f}{suffix}"


def bullets(items) -> str:
    return "\n".join(f"* {n}" for n in (items or []))


def safe(fn):
    def w(s):
        try:
            return fn(s)
        except Exception as e:                                                   # noqa: BLE001
            return f"*(section unavailable: {type(e).__name__}: {e})*"
    return w


# ---------------------------------------------------------------------------------------------------------------
# headline
# ---------------------------------------------------------------------------------------------------------------
@safe
def kpis_md(s):
    out = []
    ft = s["frequentist_tests"]["streams"]
    for st in STREAMS:
        a = s["arms"][st]
        c, p, t = a["control"], a["peak"], a["treated_all"]
        m = ft[st]["comparisons"]["peak"]["metrics"]
        rows = [["Open rate", pc(c["open_rate"]), pc(p["open_rate"]), f"x{p['open_rate'] / c['open_rate']:.2f}", f"{m['open_rate']['p_value']:.1e}", pc(t["open_rate"])],
                ["CTOR (clicks / opens)", pc(c["ctor"]), pc(p["ctor"]), f"x{p['ctor'] / c['ctor']:.2f}", f"{m['ctor']['p_value']:.1e}", pc(t["ctor"])],
                ["Conversion rate", pc(c["conversion_rate"]), pc(p["conversion_rate"]), f"x{p['conversion_rate'] / c['conversion_rate']:.2f}", f"{m['conversion_rate']['p_value']:.1e}",
                 pc(t["conversion_rate"])],
                ["Revenue per email", f"${c['rpe_usd']:.2f}", f"${p['rpe_usd']:.2f}", f"x{p['rpe_usd'] / c['rpe_usd']:.2f}", f"{m['rpe']['p_value']:.1e}", f"${t['rpe_usd']:.2f}"],
                ["Unsubscribe rate", pc(c["unsub_rate"]), pc(p["unsub_rate"]), f"**-{100 * a['unsub_reduction_peak']:.0f}%**", f"{m['unsub_rate']['p_value']:.1e}", pc(t["unsub_rate"])]]
        iv = s["incremental_value"][st]
        out += [f"**{SN[st]}** - aligned window: {PEAK[st]}; SRM p = {a['srm']['p_value']:.2f}", "",
                md_table(["KPI", "Thursday 10:00 batch", "Aligned window", "Change", "p-value", "Whole randomised arm"], rows), "",
                f"Per 1,000 emails sent in the aligned window instead of the batch: **{iv['incremental_bookings_per_1000']:.1f}** extra bookings, "
                f"**${iv['incremental_revenue_per_1000_usd']:,.0f}** revenue, **{iv['unsubscribes_avoided_per_1000']:.1f}** unsubscribes avoided.", ""]
    pu = s["pooled_unsub"]
    out.append(f"Pooled across the three aligned cells the unsubscribe rate falls from {pc(pu['control_rate'], 3)} to {pc(pu['peak_rate'], 3)} "
               f"(**-{100 * pu['reduction']:.1f}%**) - but that rests on only {pu['n_unsub_peak']} unsubscribes in {pu['n_peak']:,} aligned emails, so its 95% interval is wide "
               f"(see Stage 2).")
    return "\n".join(out)


@safe
def claims_md(s):
    rows = []
    for c in s["claims_check"]:
        tag = {"PASS": "PASS", "FAIL": "**FAIL**", "SHORTFALL": "**SHORTFALL**"}[c["status"]]
        rows.append([tag, c["claim"], fmt(c["target"]), fmt(c["observed"]), ci(c.get("ci")), c["note"]])
    n = {k: sum(1 for c in s["claims_check"] if c["status"] == k) for k in ("PASS", "FAIL", "SHORTFALL")}
    return f"**{n['PASS']} pass, {n['SHORTFALL']} shortfall, {n['FAIL']} fail** of {len(s['claims_check'])}.\n\n" + md_table(["", "Claim", "Target", "Observed", "95% interval", "Note"], rows)


@safe
def calibration_md(s):
    rows = [[SN.get(r["stream"], r["stream"]), r["cell"], r["metric"], fmt(r["observed"]), fmt(r["target"]), f"{r['tolerance']:.5f}", "assumed" if r["assumed"] else "", "yes" if r["passed"] else "**NO**"]
            for r in s["calibration"]]
    return f"All {sum(r['passed'] for r in s['calibration'])} / {len(s['calibration'])} calibration cells hit their targets to within half an integer count.\n\n" + md_table(
        ["Stream", "Cell", "Metric", "Observed", "Target", "Tolerance (half a count)", "", "Passed"], rows)


@safe
def assumed_md(s):
    c = s["config"]
    tg = c["targets"]
    return bullets([
        f"F&B Thursday-batch open rate {pc(tg[F]['control']['open'], 1)} and conversion {pc(tg[F]['control']['conv'], 2)} (its CTOR 7.40% and RPE $3.15 are from the brief)",
        f"Trigger-stream Thursday-batch control: open {pc(tg[T]['control']['open'], 1)}, CTOR {pc(tg[T]['control']['ctor'], 1)}, conversion {pc(tg[T]['control']['conv'], 2)}, "
        f"RPE ${tg[T]['control']['rpe']:.2f}",
        "Unsubscribe baselines of the Thursday batch: " + ", ".join(f"{SN[k]} {pc(v, 2)}" for k, v in c["unsub"]["control_rate"].items()) + f"; the -{100 * c['unsub']['reduction']:.0f}% is applied to the aligned cells",
        "The shape of the non-peak days and dayparts (Thursday the trough, weekends low, Monday / Tuesday / Sunday in between) and the trigger-lag decay (a 4-hour delay keeps 60% "
        "of the effect, a 24-hour delay 25%)",
        "The F&B Tuesday / Wednesday CTORs are calibrated to the objective's 12.6% / 12.9% (the data-spec figure of 12.85% is the pooled value to within 0.1 pt)",
        "Segment affinities for streams a guest is not natively in, the size of the guest-specific tilt of the best slot, the fatigue harm and the economics (margin, unsubscribe LTV)"])


@safe
def accel_md(s):
    a = s["acceleration"]
    hw = (f"CUDA **{'ON' if a.get('cuda') else 'OFF'}**" + (f" - {a.get('gpu_name')} ({a.get('gpu_mem_gb')} GB)" if a.get("cuda") else "") + f"; torch {a.get('torch')}; "
          + ", ".join(f"{k}={'yes' if a.get(k) else 'no'}" for k in ("cupy", "cuml", "xgboost", "lightgbm", "catboost")))
    t = s["timings_s"]
    return hw + "\n\nPer-stage wall-clock on the run that produced this README (seconds): " + ", ".join(f"{k} {v:g}" for k, v in t.items())


# ---------------------------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------------------------
@safe
def stage2_md(s):
    out = []
    ft = s["frequentist_tests"]
    for st in STREAMS:
        m = ft["streams"][st]["comparisons"]["peak"]["metrics"]
        rows = []
        for key, lab, f_ in (("open_rate", "Open rate", "{:.4f}"), ("ctor", "CTOR (delta method)", "{:.4f}"), ("conversion_rate", "Conversion rate", "{:.4f}"),
                             ("unsub_rate", "Unsubscribe rate", "{:.4f}"), ("rpe", "RPE ($, bootstrap CI)", "{:.2f}")):
            x = m[key]
            if key == "rpe":
                c_, t_, d_ci = x["mean_control"], x["mean_treated"], x["diff_ci_bootstrap"]
            elif key == "ctor":
                c_, t_, d_ci = x["control"]["ratio"], x["treated"]["ratio"], x["diff_ci"]
            else:
                c_, t_, d_ci = x["control"]["rate"], x["treated"]["rate"], x["diff_ci"]
            rows.append([lab, f_.format(c_), f_.format(t_), f_.format(x["diff"]), f"{f_.format(d_ci[0])} to {f_.format(d_ci[1])}", f"{100 * x['rel_lift']:+.1f}%", f"{x['p_value']:.1e}"])
        out += [f"**{SN[st]}** (aligned window vs Thursday batch)", "", md_table(["Metric", "Batch", "Aligned", "Difference", "95% CI of difference", "Relative lift", "p-value"], rows), ""]
    fc = ft["streams"][F]["claims"]
    out += ["**F&B CTOR above 12% - a point estimate, not an established claim:**", "",
            md_table(["Cell", "CTOR", "95% CI", "one-sided p vs 12%", "lower bound > 12%", "opens"],
                     [[k.replace("_", " "), f"{fc[k]['ratio']:.4f}", ci(fc[k]["ci_two_sided"]), f"{fc[k]['p_one_sided_gt_threshold']:.2f}", fc[k]["lower_bound_exceeds_threshold"], fc[k]["n_opens"]]
                      for k in ("Tuesday", "Wednesday", "Tue_Wed_pooled")]), "",
            bullets(ft.get("notes")), ""]
    vr = s["variance_reduction"]["streams"]
    out += ["**Variance reduction of the RPE effect estimate (peak cell vs control):**", "",
            md_table(["Stream", "Naive CI width ($)", "CUPED", "CUPAC", "CUPAC + CUPED", "CUPAC out-of-fold R2"],
                     [[SN[st], f"{vr[st]['peak']['naive']['ci_width']:.2f}", f"{vr[st]['peak']['cuped']['variance_reduction_pct']:.1f}%", f"{vr[st]['peak']['cupac']['variance_reduction_pct']:.1f}%",
                       f"{vr[st]['peak']['cupac_cuped']['variance_reduction_pct']:.1f}%", f"{vr[st]['cupac_model']['oof_r2']:.3f}"] for st in STREAMS]), "",
            bullets(s["variance_reduction"].get("notes")), ""]
    sq = s["sequential"]
    aa = sq["aa_pooled"]
    out += ["**Sequential testing over 21 days** - the day each rule would first have stopped on the RPE difference, and a 1,000-replicate A/A peeking study:", "",
            md_table(["Stream", "Naive daily z-test", "mSPRT", "O'Brien-Fleming"], [[SN[st], sq["streams"][st]["stop_day"]["naive"], sq["streams"][st]["stop_day"]["msprt"], sq["streams"][st]["stop_day"]["obf"]]
                                                                                for st in STREAMS]), "",
            md_table(["A/A Type-I error at the last look", "Fixed horizon", "Naive daily peeking", "mSPRT", "O'Brien-Fleming"],
                     [["Rate (nominal 5%)", pc(aa["fixed_horizon_fpr"], 1), pc(aa["naive_peeking_fpr"], 1), pc(aa["msprt_fpr"], 1), pc(aa["obf_fpr"], 1)]]), "", bullets(sq.get("notes")), ""]
    mt = s["multiple_testing"]
    pr = mt["families"]["two_sided"]["procedures"]
    ns = mt["null_study"]["procedures"]
    out += [f"**Multiple testing over {mt['n_hypotheses']} (stream x day x daypart) open-rate hypotheses** ({mt['families']['two_sided']['n_true_effect_cells']} are true-effect cells by the simulator):", "",
            md_table(["Procedure", "Discoveries", "False discoveries", "FDP", "Power", "False rejections in a permutation null"],
                     [[n, pr[k]["n_discoveries"], pr[k]["false_discoveries"], f"{pr[k]['fdp']:.3f}", f"{pr[k]['power']:.2f}", f"{ns[k]['mean_false_rejections']:.2f}"]
                      for k, n in (("none", "No correction"), ("bonferroni", "Bonferroni"), ("holm", "Holm"), ("bh", "Benjamini-Hochberg"))]), "", bullets(mt.get("notes"))]
    return "\n".join(out)


@safe
def stage3_md(s):
    bz = s["bayesian"]
    out = []
    rows = []
    for st in STREAMS:
        mm = bz["streams"][st]["peak"]["metrics"]
        rpe = mm["rpe"]
        rows.append([SN[st], f"{mm['open_rate']['p_treatment_better']:.4f}", f"{mm['ctor']['p_treatment_better']:.4f}", f"{mm['conversion_rate']['p_treatment_better']:.4f}",
                     f"{mm['unsub_rate']['p_treatment_better']:.4f}", f"{rpe['p_treatment_better']:.4f}", f"${rpe['control']['rpe']['mean']:.2f}" if isinstance(rpe["control"].get("rpe"), dict) else "",
                     f"${rpe['treated']['rpe']['mean']:.2f}" if isinstance(rpe["treated"].get("rpe"), dict) else ""])
    out += ["**Posterior P(aligned window better than the Thursday batch)** (Beta-Binomial; RPE from the hurdle-LogNormal model):", "",
            md_table(["Stream", "open", "CTOR", "conversion", "unsubscribe lower", "RPE", "RPE posterior mean, batch", "RPE posterior mean, aligned"], rows), ""]
    mu = bz["multiples"]["trigger_peak_vs_leisure_peak"]
    mb = bz["multiples"]["trigger_peak_vs_trigger_control"]
    out += [md_table(["Trigger (<= 1h) multiple", "Posterior mean", "95% HDI", "P(> 3.3x)", "P(> 3.2x)"],
                     [[f"{n} vs {lab}", f"{d[k]['mean']:.2f}x", ci(d[k]["hdi"], 2), f"{d[k]['p_gt']['3.3']:.2f}", f"{d[k]['p_gt']['3.2']:.2f}"]
                      for lab, d in (("Leisure Wednesday", mu), ("its own batch", mb)) for n, k in (("RPE", "rpe"), ("conversion", "conversion"))]), "",
            f"Pooled unsubscribe reduction in the aligned cells: posterior mean {pc(bz['pooled_unsub']['mean'], 1)}, 95% HDI {ci(bz['pooled_unsub']['hdi'], 0, 100, '%')}, "
            f"P(>= 58%) = {bz['pooled_unsub']['p_reduction_ge_claim']:.2f}.", "", bullets(bz.get("notes")), ""]
    h = s["bayesian_hierarchical"]["fits"]
    rmse = h["open"]["rmse_vs_truth"]["all"]
    out += [f"**Hierarchical pooling over stream x day x segment ({s['bayesian_hierarchical']['n_cells']} cells), RMSE vs the realised cell rate (percentage points):**", "",
            md_table(["Model", "Open rate RMSE", "Conversion RMSE"], [[lab, f"{100 * h['open']['rmse_vs_truth']['all'][k]:.2f}", f"{100 * h['conv']['rmse_vs_truth']['all'][k]:.2f}"]
                                                                  for k, lab in (("no_pooling", "No pooling (raw cell)"), ("hierarchical", "Hierarchical (partial pooling)"),
                                                                                 ("complete_pooling_stream", "Complete pooling within stream"), ("complete_pooling_global", "Complete pooling, everything"))]), "",
            "Partial pooling beats complete pooling by a wide margin but **not** the raw cell rates (cells hold 860-2,700 emails each, so the raw rate is already precise).", "",
            md_table(["Stream", "P(best day) - open", "P(best day) - conversion"],
                     [[SN[st], ", ".join(f"{DAYS[i][:3]} {p:.2f}" for i, p in sorted(enumerate(h["open"]["best_day"][st]["p_best"]), key=lambda x: -x[1])[:2]),
                       ", ".join(f"{DAYS[i][:3]} {p:.2f}" for i, p in sorted(enumerate(h["conv"]["best_day"][st]["p_best"]), key=lambda x: -x[1])[:2])] for st in STREAMS]), "",
            bullets(s["bayesian_hierarchical"].get("notes"))]
    return "\n".join(out)


@safe
def stage4_md(s):
    b = s["bandits"]
    v = b["holdout"]["value"]
    names = {"thursday_batch": "Thursday 10:00 batch (arm 12)", "random_eligible": "Random eligible action", "wednesday_for_all": "Best fixed window per stream (hindsight, no personalisation)",
             "linucb": "LinUCB", "linear_ts": "Linear Thompson", "linucb_shared": "LinUCB (shared parameters)", "linear_ts_shared": "Linear Thompson (shared parameters)",
             "neural_ts": "Neural bandit (MC-dropout)", "oracle": "Oracle (true best action per guest)"}
    rows = []
    for k in ("thursday_batch", "random_eligible", "linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "oracle"):
        p = b["policies"].get(k, {})
        rows.append([names[k], f"${v[k]:.2f}", f"{p.get('pct_gap_oracle_vs_thursday_captured', float('nan')):.0f}%", f"{p.get('pct_headroom_vs_wednesday_captured', float('nan')):.0f}%",
                     f"${p['mean_regret']:.2f}" if "mean_regret" in p else ""])
    out = [f"Holdout of {b['holdout']['n']:,} guests; {b['n_rounds']:,} simulated sends to learn from; expected revenue per email of each policy's greedy decision:", "",
           md_table(["Policy", "Holdout value / email", "% of oracle-vs-Thursday gap", "% of headroom over the best fixed window", "Mean regret / email"], rows), "",
           f"The learner is chosen by online performance over the last 20% of rounds, not by the holdout. Per-guest headroom over the best fixed window is only "
           f"${b['holdout']['oracle_vs_wednesday_headroom_usd']:.2f} per email, against ${b['holdout']['wednesday_vs_thursday_gap_usd']:.2f} for the population move off Thursday."]
    lr = b.get("long_run")
    if lr and lr.get("holdout_value"):
        out += ["", f"**Learning-budget sensitivity** ({lr.get('n_rounds', 'long run'):,} simulated sends):", "",
                md_table(["Policy", "Holdout value at the headline budget", "Holdout value, long run"],
                         [[names.get(k, k), f"${v.get(k, float('nan')):.2f}", f"${x:.2f}"] for k, x in lr["holdout_value"].items() if k in names])]
    ipw = b["ipw"]["all_treated_rows"]
    out += ["", f"Off-policy cross-check on the logged randomised emails: self-normalised IPW value ${ipw['snipw_value']['value']:.2f} (95% CI ${ipw['snipw_value']['ci_low']:.2f}-"
            f"${ipw['snipw_value']['ci_high']:.2f}) vs the truth-surface value ${ipw['truth_surface_value']:.2f}.", "", bullets(b.get("notes"))]
    return "\n".join(out)


@safe
def stage5_md(s):
    sv = s["survival"]
    od, ar = sv["open_decay"], sv["abandonment_recovery"]
    rows = [[SN[g["stream"]], g["group"], f"{g['open_rate']:.3f}", f"{g['median_time_to_open_h']:.1f}", f"{g['share_of_opens_within_1h']:.2f}", f"{g['share_of_opens_within_4h']:.2f}",
             f"{g['share_of_opens_within_24h']:.2f}"] for g in od["groups"]]
    hr = od["cox"]["key_hazard_ratios"]
    out = ["**Inbox open-decay** (time to open, right-censored at 72 h; the median is among the emails that were opened):", "",
           md_table(["Stream", "Group", "Open rate", "Median hours to open", "Opens within 1h", "within 4h", "within 24h"], rows), "",
           f"GPU Cox PH held-out C-index {od['cox']['c_index_test']:.3f}; discrete-time hazard network {od['discrete_time']['c_index_test']:.3f}. Hazard ratio of opening, STO vs batch: "
           f"{hr['deployment_mode']['hazard_ratio']:.2f} (95% CI {hr['deployment_mode']['hr_lo']:.2f}-{hr['deployment_mode']['hr_hi']:.2f}); night sends have a hazard ratio of "
           f"{hr['send_daypart=Night']['hazard_ratio']:.2f} (the email waits for the morning).", ""]
    head = ar["headline"]
    out += [f"**Abandonment-recovery windows** - pooled <= 1 hour trigger conversion **{pc(head['pooled_le_1h_conv_rate'])}** (95% CI {ci(head['pooled_ci'], 1, 100, '%')}) vs "
            f"{pc(head['batch_conv_rate'])} for the Thursday batch = {head['pooled_vs_batch_multiple']:.1f}x; the trigger effect halves after about "
            f"{head['effect_half_life_lag_min'] / 60:.1f} hours of delay.", "",
            md_table(["Trigger lag", "Conversion", "95% CI", "Open rate", "CTOR", "RPE", "x Thursday batch", "Simulator truth (conversion)"],
                     [[f"{d['lag_min']} min", pc(d["conv_rate"]), ci(d["ci"], 3), pc(d["open_rate"], 1), pc(d["ctor"], 1), f"${d['rpe_usd']:.2f}", f"{d['multiple_of_batch']:.2f}",
                       pc(d["truth_conv_rate"])] for d in ar["decay"]]), "", "Recommended trigger lag by decision-horizon band (model vs the simulator's truth):", "",
            md_table(["Band", "Guests", "Model-recommended lag (min)", "Truth-best lag (min)"],
                     [[b["label"], f"{b['n_guests']:,}", b.get("recommended_lag_model"), b.get("truth_best_lag_conv")] for b in ar["bands"].values()]), "", bullets(sv.get("notes"))]
    return "\n".join(out)


# the two sections below are filled in by the functions at the end of this file
def stage1_md(s):
    return _stage1(s)


def stage6_md(s):
    return _stage6(s)


@safe
def _stage1(s):
    tc, sw = s["temporal_clusters"], s["send_window_scorer"]
    m = tc["methods"][tc["best_method"]]
    out = [f"**Decision-horizon clusters** - production method `{tc['best_method']}` (k = {tc['k']}, silhouette {m['silhouette']:.3f}); agreement with the CRM segment the clusterer never saw: "
           f"ARI {m.get('ari_vs_segment', float('nan')):.2f}, NMI {m.get('nmi_vs_segment', float('nan')):.2f}.", "",
           md_table(["Cluster", "Guests", "Mean horizon (d)", "Mean distance (mi)", "Usually opens", "Open rate: batch", "Open rate: randomised STO", "RPE: batch", "RPE: STO"],
                    [[p["label"], f"{p['n']:,}", f"{p['mean_decision_horizon_days']:.1f}", f"{p['mean_distance_miles']:.0f}", f"{p.get('preferred_day', '')} {str(p.get('preferred_daypart', '')).lower()}",
                      pc(p["open_control"], 1), pc(p["open_treated"], 1), f"${p['rpe_control']:.2f}", f"${p['rpe_treated']:.2f}"] for p in tc["profile"]]), ""]
    out += ["Clustering methods compared (silhouette in the common standardised space):", "",
            md_table(["Method", "k", "Silhouette", "ARI vs segment", "NMI vs tilt-day*", "NMI vs tilt-daypart*"],
                     [[k, v.get("k"), f"{v.get('silhouette_common', v.get('silhouette', float('nan'))):.3f}", f"{v.get('ari_vs_segment', float('nan')):.3f}", f"{v.get('nmi_vs_tilt_day', float('nan')):.3f}",
                       f"{v.get('nmi_vs_tilt_part', float('nan')):.3f}"] for k, v in tc["methods"].items()]), "", "\\* evaluation only: the simulator's hidden best-day / best-daypart tilt.", "",
            bullets(tc.get("notes")), ""]
    tim = tc.get("timing_clusters")
    if tim and tim.get("profile"):
        out += [f"**Timing clusters** (a separate clustering of the open-timing history; k = {tim.get('k')}):", "",
                md_table(["Cluster", "Guests", "Usually opens", "Open rate: batch", "Open rate: randomised STO"],
                         [[p.get("name", p.get("label")), f"{p['n']:,}", f"{p.get('preferred_day', '')} {str(p.get('preferred_daypart', '')).lower()}", pc(p.get("open_control"), 1), pc(p.get("open_treated"), 1)]
                          for p in tim["profile"]]), ""]
    ev = sw["surface_eval"]
    rows = []
    for st in (L, F):
        e = ev[st]["open"]["treated_oof"]
        for k, lab in (("personalised", "Per-guest model"), ("global_stream_mean", "One best slot for every guest"), ("random_slot", "Random slot"), ("control_thursday_10", "Thursday 10:00")):
            rows.append([SN[st], lab, f"{e[k].get('top1_hit', float('nan')):.3f}", f"{e[k].get('top3_hit', float('nan')):.3f}", f"{100 * e[k]['regret_abs']:.2f}"])
    out += [f"**Send-window surface** (out-of-fold, scored against the simulator's truth for all 28 slots of every guest; best learner per target: open = {sw['models']['open']['chosen']}, "
            f"CTOR = {sw['models']['ctor']['chosen']}):", "", md_table(["Stream", "Policy", "Top-1 slot hit rate", "Top-3 hit rate", "Open-rate regret vs best slot (pts)"], rows), "",
            bullets(sw.get("notes"))]
    return "\n".join(out)


@safe
def _stage6(s):
    ml, dm, du, fp = s["meta_learners"], s["dml_forests"], s["deep_uplift"], s["fatigue_policy"]
    tr = ml["truth"]
    names = {"linear_s": "Ridge S-learner", "s_xgb": "S-learner (XGBoost GPU)", "t_xgb": "T-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)", "r_xgb": "R-learner (XGBoost GPU)",
             "t_cat": "T-learner (CatBoost GPU)", "t_lgbm": "T-learner (LightGBM)", "x_lgbm": "X-learner (LightGBM)", "dml_linear": "EconML LinearDML", "dml_forest": "EconML CausalForestDML",
             "tarnet": "TARNet (PyTorch GPU)", "dragonnet": "DragonNet (PyTorch GPU)"}
    blocks = {k: {"pooled": v["pooled"], **v["streams"]} for k, v in ml["learners"].items()}
    for grp in (dm, du):
        for k, v in grp["models"].items():
            blocks[k] = {"pooled": v["pooled"], **v["streams"]}
    rows = [[names.get(k, k), f"{b['pooled']['qini_coef']:.3f}", f"{b['pooled']['spearman']:.2f}", f"{b[L]['spearman']:.2f}", f"{b[F]['spearman']:.2f}", f"{b[T]['spearman']:.2f}",
             f"${b['pooled']['ate_dr']:.2f} [{b['pooled']['ate_dr_ci95'][0]:.2f}, {b['pooled']['ate_dr_ci95'][1]:.2f}]" if "ate_dr_ci95" in b["pooled"] else "", b["pooled"].get("covers_true")]
            for k, b in sorted(blocks.items(), key=lambda kv: -kv[1]["pooled"]["qini_coef"])]
    out = [f"True average effect of the randomised STO policy per email: pooled **${tr['pooled']['ate_true']:.2f}** (trigger ${tr[T]['ate_true']:.2f}, F&B ${tr[F]['ate_true']:.2f}, "
           f"Leisure ${tr[L]['ate_true']:.2f}); positive for {100 * tr['pooled']['share_positive']:.0f}% of guests. True ATE of the observed difference in means: "
           f"${ml['observed']['pooled']['ate_diff_in_means']:.2f} (SE {ml['observed']['pooled']['se']:.2f}).", "",
           md_table(["Model", "Qini (observed revenue)", "Spearman pooled", "Spearman Leisure", "Spearman F&B", "Spearman trigger", "Doubly-robust ATE [95% CI]", "CI covers truth"], rows), "",
           "The streams differ ~15x in revenue scale, so the pooled correlations are inflated by between-stream differences; judge ranking skill by the within-stream Spearman and Qini.", "",
           bullets(ml.get("notes")), "", bullets(dm.get("notes")), "", bullets(du.get("notes")), ""]
    out += ["**EconML average effects** (the packages' own intervals - not the doubly-robust ones above):", "",
            md_table(["Model", "Scope", "ATE", "95% CI", "True ATE", "Covers"],
                     [[names[k], sc, f"${v['ate']:.2f}", ci(v["ci95"], 2), f"${v['ate_true']:.2f}", v["covers_true"]] for k, d in dm["econml_ate"].items() for sc, v in d.items()]), ""]
    prow = []
    for k, p in fp["policies"].items():
        pl = p["pooled"]
        prow.append([k, pc(pl["share_sent"], 1), f"{pl['truth']['gain_vs_send_all_per_1000']:.1f}", f"{pl['ipw']['gain_vs_send_all_per_1000']:.1f} [{pl['ipw']['gain_ci95'][0]:.0f}, {pl['ipw']['gain_ci95'][1]:.0f}]",
                     f"{pl['truth']['unsubs_avoided_vs_send_all_per_1000']:.2f}"])
    sd = fp["sleeping_dogs"]
    det = sd["detection"]["pooled"]["vs_true_sleeping_dog"]
    ec = fp["economics"]
    out += [f"**Net-RPE policy** - net value of an STO send vs holding to the batch = margin ({ec.get('margin_rate')}) x incremental RPE - unsubscribe CATE x LTV loss (${ec.get('unsub_ltv_loss_usd')}) - "
            f"send cost; value per 1,000 emails relative to sending everyone (truth-based, and from held-out randomised data by IPW):", "",
            md_table(["Policy", "Share sent", "Gain vs send-everyone, truth ($ / 1,000)", "Gain, held-out IPW ($ / 1,000) [95% CI]", "Unsubscribes avoided / 1,000"], prow), "",
            f"**Sleeping dogs** (guests whose unsubscribe risk an STO send raises): {pc(sd['true_share']['pooled'], 1)} of guests, {pc(sd['economic_share']['pooled'], 1)} of them net-negative to send to. "
            "Detection against the true sleeping dogs:", "",
            md_table(["Rule", "Flagged share", "Precision", "Recall", "F1"],
                     [[nm, pc(det[k]["flagged_share"], 1), f"{det[k]['precision']:.2f}", f"{det[k]['recall']:.2f}", f"{det[k]['f1']:.2f}"] for k, nm in
                      (("fatigue_flag", "Model fatigue flag"), ("top_decile_tau_unsub", "Top decile of unsubscribe CATE"), ("naive_tau_unsub_positive", "Unsubscribe CATE > 0"),
                       ("contacts_ge_6_rule", "Reference only: contacts >= 6 (knows the simulator's threshold)"))]), "", bullets(fp.get("notes"))]
    return "\n".join(out)


@safe
def flow_md(s):
    """End-to-end flows rebuilt from src/flow.py, so the README and the Streamlit tab always show the same numbers."""
    import pandas as pd
    from src import flow as FL
    df = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    cell = lambda v: str(v).replace("|", "\\|")                                                     # noqa: E731
    tbl = lambda h, rows: md_table(h, [[cell(c) for c in r] for r in rows])                          # noqa: E731
    img = lambda f: f'<img src="outputs/screenshots/{f}" width="900">'                                # noqa: E731
    yn = {True: "yes", False: "no", None: "n/a"}
    gm, sm = FL.global_metrics(s), FL.stage_metrics(s)
    out = ["### Overall experiment metrics", "",
           tbl(["Metric", "Thursday 10:00 batch", "Aligned window", "Whole randomised arm", "Change"],
               [[r["Metric"], r["Thursday 10:00 batch"], r["Aligned window"], r["Whole randomised arm"], r["Change"]] for r in gm]), "",
           "### Metrics produced at each analysis stage (whole experiment)", "",
           tbl(["Stage", FL.SN[L], FL.SN[F], FL.SN[T], "Verdict"], [[r["Stage"], r[FL.SN[L]], r[FL.SN[F]], r[FL.SN[T]], r["Verdict"]] for r in sm]), "",
           img("08a_streamlit_flow_overview.png"), "",
           "### Flow A: email journeys (6 real simulated emails, 2 per stream)", "",
           "Each box carries the step and this email's value; the table gives the detail beside the population rate of the same cell (same stream, arm and send day or trigger lag). "
           "Green = healthy / reached, red = no outcome, an unsubscribe, or a send that is not at the model's best slot, grey = not applicable. The emails are drawn at random "
           "(fixed seed) from the emails matching each path, so the red steps are real misses, not staged ones.", ""]
    shots_a = {1: "08b_streamlit_flow_a_leisure.png", 3: "08c_streamlit_flow_a_fnb.png", 5: "08d_streamlit_flow_a_trigger.png"}
    for i, (lbl, row) in enumerate(FL.pick_journeys(df, s)):
        steps = FL.journey_steps(df, row, s)
        arm = "intent-aligned" if row.deployment_mode else "Thursday batch"
        out += [f"**{lbl}**  ", f"*email #{int(row.guest_id)} - {arm} - {FL.SN[row.campaign_stream]} - {row.guest_segment.replace('_', ' ')}*", "",
                FL.mermaid_chain([(f"{x['step']}\n{x['short']}", x["ok"]) for x in steps]), "",
                tbl(["Stage", "OK", "This email", "Population rate (same cell)"], [[x["step"], yn[x["ok"]], x["detail"], x["population"]] for x in steps]), ""]
        if i in shots_a:
            out += [img(shots_a[i]), ""]
    out += ["### Flow B: analysis pipeline (6 scenarios, 2 per stream)", "",
            "A whole send window goes through thirteen analysis stages - the six pipeline stages and their sub-methods - and every box carries the headline metric its method "
            "produced (green = supports shipping, red = does not, grey = not applicable). Window-level numbers are computed on that window and its own Thursday-batch control with the "
            "same estimators as the benchmark; stream-level reference rows sit beside them. Each stream has an aligned window and a contrasting one.", ""]
    traces = [FL.trace_scenario(n, c, df, s) for n, c in FL.SCENARIOS.items()]
    shots_b = {1: "08e_streamlit_flow_b_leisure.png", 3: "08f_streamlit_flow_b_fnb.png"}
    for i, tr in enumerate(traces):
        out += [f"**{tr['name']}**  ", f"*{FL.SN[tr['ctx']['stream']]} - window: {tr['window']}*", "",
                FL.mermaid_chain([(f"{x['stage']}\n{x['headline']}", x["ok"]) for x in tr["stages"]]), "",
                tbl(["Stage", "Metric", "Value"], [[x["stage"], k, v] for x in tr["stages"] for k, v in x["metrics"].items()]), ""]
        if i in shots_b:
            out += [img(shots_b[i]), ""]
    sc = [t["scorecard"] for t in traces]
    out += ["**Scenario scorecard**", "", tbl(list(sc[0]), [list(r.values()) for r in sc]), "",
            "Pred uplift is the serving model's mean estimate of the *randomised-policy* effect - it cannot see which slot an email used - while 'True window effect' is the simulator's "
            "expected effect of that window (audit only). A Thursday or Friday slot is held because nothing in the data separates it from the batch; the 24-hour trigger is shipped "
            "because it still beats the batch, but it leaves most of the value of a trigger within the hour on the table.", "",
            img("08g_streamlit_flow_b_trigger_scorecard.png")]
    return "\n".join(out)


def main() -> None:
    s = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    text = README.read_text(encoding="utf-8")
    for tag, fn in (("KPIS", kpis_md), ("CLAIMS", claims_md), ("CALIBRATION", calibration_md), ("ASSUMED", assumed_md), ("ACCEL", accel_md), ("STAGE1", stage1_md),
                    ("STAGE2", stage2_md), ("STAGE3", stage3_md), ("STAGE4", stage4_md), ("STAGE5", stage5_md), ("STAGE6", stage6_md), ("FLOW", flow_md)):
        text = inject(text, tag, fn(s))
    README.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
