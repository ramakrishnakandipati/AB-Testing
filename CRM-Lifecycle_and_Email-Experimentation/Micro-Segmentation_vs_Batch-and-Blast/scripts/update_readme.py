"""Inject metrics tables, Mermaid diagrams, the end-to-end flows, plots and screenshots into README.md (idempotent; markers are <!-- TAG_START/END -->).

    python scripts/update_readme.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
README, OUT = ROOT / "README.md", ROOT / "outputs"
WL, RV = "Hotel_Wailea_Luxury", "Revinate_Hospitality_Benchmark"
NAME = {WL: "Hotel Wailea", RV: "Revinate benchmark"}

MERMAID_ARCH = """```mermaid
flowchart LR
  G["data/synthetic_generator.py<br/>120,000 CRM records on CUDA<br/>integer-count calibration, potential outcomes"] --> S1["Stage 1: micro-segmentation<br/>GPU K-Means / GMM, HDBSCAN, DEC autoencoder<br/>hard cap: every segment < 5,000"]
  S1 --> S2["Stage 2: frequentist<br/>Z / Fisher / Fieller ratio CI, CUPED + CUPAC,<br/>mSPRT + OBF, BH / Holm / e-BH"]
  S1 --> S3["Stage 3: Bayesian<br/>Beta-Binomial on GPU,<br/>hierarchical pooling (torch SVI + Pyro check)"]
  S1 --> S4["Stage 4: contextual bandits<br/>LinUCB / Thompson / neural,<br/>offer x send slot x subject (36 arms)"]
  S1 --> S5["Stage 5: survival<br/>GPU CoxPH + discrete-time hazard,<br/>optimal send day"]
  S1 --> S6["Stage 6: causal ML<br/>S/T/X/R, EconML DML + forest, TARNet / DragonNet,<br/>persuasion quadrants + fatigue policy"]
  S2 --> R[("outputs/results_summary.json<br/>+ 18 plots, serving bundle")]
  S3 --> R
  S4 --> R
  S5 --> R
  S6 --> R
  R --> A["FastAPI<br/>/analyze-campaign /assign-microsegment<br/>/predict-uplift /health"]
  R --> D["Streamlit dashboard<br/>7 tabs: CRM Campaign Builder, end-to-end flow"]
```"""

MERMAID_FLOW = """```mermaid
flowchart TD
  g["Guest CRM profile<br/>RFM, ancillary spend, lead time, engagement, contact pressure"] --> seg["Nearest micro-segment centroid<br/>(< 5,000 guests, named + explainable)"]
  g --> u["Uplift models<br/>p(blast), p(micro), unsubscribe uplift"]
  u --> net{"net value =<br/>uplift x margin - offer cost<br/>- unsubscribe uplift x LTV  > 0 ?"}
  net -->|"no: Sleeping Dog"| hold["Default / hold<br/>protects the list"]
  net -->|"yes"| q{"Persuasion quadrant"}
  q -->|"Persuadable / Sure Thing"| send["Send the segment's personalised offer"]
  q -->|"Lost Cause (still net-positive)"| send
  seg --> send
  g --> t["Discrete-time hazard network<br/>(Hotel Wailea)"]
  t --> day["Optimal send day =<br/>predicted booking-window peak - 14 days"]
  day --> send
```"""


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pc(x, d=2):
    return f"{100 * x:.{d}f}%"


def fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, list):
        return ", ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in v)
    return str(v)


# ---------------------------------------------------------------------------------------------------------------
def claims_md(s):
    return md_table(["", "Claim", "Target", "Observed", "Note"], [["PASS" if c["passed"] else "**FAIL**", c["claim"], fmt(c["target"]), fmt(c["observed"]), c["note"]] for c in s["claims_check"]])


def kpis_md(s):
    out = []
    for t in (RV, WL):
        a, f = s["arms"][t], s["frequentist_tests"]["tiers"][t]["metrics"]
        pk = "conversion_rate" if t == RV else "repeat_rate"
        rows = [["Open rate", pc(a["control"]["open_rate"]), pc(a["treatment"]["open_rate"]), f"x{a['treatment']['open_rate'] / a['control']['open_rate']:.2f}", f"{f['open_rate']['p_value']:.1e}"],
                ["Click-through rate", pc(a["control"]["ctr"]), pc(a["treatment"]["ctr"]), f"x{a['treatment']['ctr'] / a['control']['ctr']:.2f}", f"{f['ctr']['p_value']:.1e}"],
                ["Email conversion" if t == RV else "Repeat-guest rate", pc(a["control"][pk]), pc(a["treatment"][pk]),
                 f"**x{a['multiplier']:.2f}**" + ("" if t == RV else f" (+{100 * (a['multiplier'] - 1):.1f}%)"), f"{f[pk]['p_value']:.1e}"],
                ["Unsubscribe rate", pc(a["control"]["unsub_rate"]), pc(a["treatment"]["unsub_rate"]), f"**-{100 * a['unsub_reduction']:.0f}%**", f"{f['unsub_rate']['p_value']:.1e}"],
                ["ADR of bookers", f"${a['control']['adr_usd']:,.2f}", f"${a['treatment']['adr_usd']:,.2f}", f"{a['lift']['adr_usd']['abs']:+.2f} USD", f"TOST non-inferior: {s['frequentist_tests']['tiers'][t]['adr_tost']['noninferior']}"],
                ["Net revenue / contact", f"${a['control']['net_revenue_per_contact']:.2f}", f"${a['treatment']['net_revenue_per_contact']:.2f}", f"{a['lift']['net_revenue_per_contact']['abs']:+.2f} USD", ""]]
        iv = s["incremental_value"][t]
        out += [f"**{s['config']['tier_label'][t]}** - SRM p = {a['srm']['p_value']:.2f}", "", md_table(["KPI", "Batch-and-blast", "Micro-segment", "Change", "p-value"], rows), "",
                f"Incremental per 1,000 contacts: **{iv['incremental_bookings_per_1000']:.1f}** extra {'conversions' if t == RV else 'repeat guests'}, **{iv['unsubscribes_avoided_per_1000']:.1f}** unsubscribes avoided, "
                f"**${iv['incremental_net_revenue_per_1000_usd']:,.0f}** net revenue (after offer cost" + (" and OTA commission)" if t == WL else ")"), ""]
    return "\n".join(out)


def calibration_md(s):
    rows = [[NAME[r["tier"]], r["metric"], fmt(r["control"]), fmt(r["target_control"]), r["n_control_events"], fmt(r["treatment"]), fmt(r["target_treatment"]), r["n_treatment_events"], f"{r['rel_lift_realised']:+.4f}"] for r in s["calibration"]]
    return md_table(["Tier", "Metric", "Control", "Target", "Events", "Treatment", "Target", "Events", "Rel. lift"], rows)


def stage1_md(s):
    out = []
    for t, v in s["segmentation"]["tiers"].items():
        rows = [[m + (" **(selected)**" if m == v["best_method"] else ""), x["n_segments_raw"], f"{x['max_size_raw']:,}", x["n_segments"], f"{x['max_size']:,}", f"{x['silhouette']:.3f}", f"{x['davies_bouldin']:.2f}",
                 f"{x.get('archetype_purity', float('nan')):.2f}", f"{x.get('ari_vs_archetype', float('nan')):.2f}"] for m, x in v["methods"].items()]
        out += [f"**{NAME[t]}** ({v['n_guests']:,} guests; k from silhouette grid = {v['k_star']}; naming accuracy vs hidden archetypes {v['naming_accuracy_vs_archetype']['row_accuracy']:.0%}; serving reproduces labels for {v['centroid_assignment_agreement']:.0%})", "",
                md_table(["Method", "Segments (raw)", "Largest (raw)", "Segments (capped)", "Largest (capped)", "Silhouette", "Davies-Bouldin", "Purity*", "ARI*"], rows), ""]
    w = s["segmentation"]["tiers"][WL]["segments"]
    out += ["**Hotel Wailea micro-segments** (every one below the 5,000 cap):", "", md_table(["Segment", "Guests", "Name", "Offer", "Defining behaviour"], [[x["segment_id"], f"{x['size']:,}", x["name"], x["recommended_offer"].replace("_", " "), x["rule"]] for x in w]),
            "", "\\* purity and ARI use the generator's hidden archetype labels and are an audit only - they never choose the segmenter."]
    return "\n".join(out)


def stage2_md(s):
    fq, vr, sq, mt = s["frequentist_tests"]["tiers"], s["variance_reduction"]["tiers"], s["sequential"]["tiers"], s["multiple_testing"]["tiers"]
    rows = []
    for t in (RV, WL):
        for k, m in fq[t]["metrics"].items():
            ci = m.get("ratio_ci_fieller")
            rows.append([NAME[t], k, pc(m["rate_control"]), pc(m["rate_treatment"]), f"{m.get('ratio', float('nan')):.3f}", "-" if not ci else f"{ci[0]:.2f} - {ci[1]:.2f}", f"{m['p_value']:.1e}", f"{m['fisher_p']:.1e}"])
    out = [md_table(["Tier", "Metric", "Blast", "Micro", "Ratio", "Fieller 95% CI", "z-test p", "Fisher p"], rows), ""]
    rows = [[NAME[t], m, f"{x['cuped']['variance_reduction_pct']:.1f}%", f"{x['cupac']['variance_reduction_pct']:.1f}%", f"{x['cupac_plus_cuped']['variance_reduction_pct']:.1f}%", f"{x['corr_cupac_with_y_control']:.2f}"] for t in (RV, WL) for m, x in vr[t].items()]
    out += ["**Variance reduction** (vs the unadjusted estimator; rare outcomes gain little, engagement-driven ones gain a lot):", "", md_table(["Tier", "Metric", "CUPED", "CUPAC", "Both", "corr(CUPAC, y)"], rows), ""]
    rows = [[NAME[t], k, m["stop_day_msprt"], m["stop_day_obf"], m["stop_day_naive_peek"]] for t in (RV, WL) for k, m in sq[t]["monitor"].items()]
    out += ["**Sequential monitoring** - first send-day at which each rule would stop (21 daily looks):", "", md_table(["Tier", "Metric", "mSPRT", "O'Brien-Fleming", "Naive 1.96"], rows), ""]
    rows = [[NAME[t], k, pc(a["fixed_horizon_fpr"], 1), pc(a["naive_peeking_fpr"], 1), pc(a["obf_fpr"], 1), pc(a["msprt_fpr"], 1)] for t in (RV, WL) for k, a in sq[t]["aa"].items()]
    out += ["**A/A false-positive rate** when peeking every day (600 random splits of the control arm):", "", md_table(["Tier", "Metric", "Fixed horizon", "Naive peeking", "O'Brien-Fleming", "mSPRT"], rows), ""]
    rows = [[NAME[t], k, v["n_tests"], v["raw"], v["bonferroni"], v["holm"], v["bh"], v["e_bh"], f"{mt[t]['null_study'][k]['raw']['mean_false_rejections']:.2f} / {mt[t]['null_study'][k]['bh']['mean_false_rejections']:.3f}"] for t in (RV, WL) for k, v in mt[t]["summary"].items()]
    out += ["**Multiplicity across micro-campaigns** - discoveries by procedure, and mean false rejections under a permutation null (raw / BH):", "",
            md_table(["Tier", "Metric", "Tests", "Raw", "Bonferroni", "Holm", "BH-FDR", "e-BH", "Null: raw / BH"], rows)]
    return "\n".join(out)


def stage3_md(s):
    bb, hc = s["bayesian"]["tiers"], s["bayesian_hierarchical"]["tiers"]
    rows = []
    for t in (RV, WL):
        for k, m in bb[t]["metrics"].items():
            thr = m["p_reduction_ge"] if k == "unsub_rate" else m["p_ratio_ge"]
            rows.append([NAME[t], k, f"{m['p_treatment_gt_control']:.4f}", f"{m['ratio_mean']:.2f} [{m['ratio_hdi'][0]:.2f}, {m['ratio_hdi'][1]:.2f}]",
                         ("P(reduction >= 50 / 65 / 75%) = " + " / ".join(f"{thr[a]:.2f}" for a in ("0.5", "0.65", "0.75"))) if k == "unsub_rate" else ("P(ratio >= 2 / 5 / 8 / 10x) = " + " / ".join(f"{thr[a]:.2f}" for a in ("2.0", "5.0", "8.0", "10.0")))])
    out = [md_table(["Tier", "Metric", "P(micro better)", "Ratio mean [95% HDI]", "Threshold probabilities"], rows), ""]
    rows = []
    for t in (RV, WL):
        for k in ("open_rate", "primary_rate", "unsub_rate"):
            r = hc[t][k]["rmse_vs_truth"]
            rows.append([NAME[t], k, f"{r['all']['no_pooling']:.3f}", f"{r['all']['complete_pooling']:.3f}", f"{r['all']['hierarchical']:.3f}", f"{r['small_cohorts']['no_pooling']:.3f}", f"{r['small_cohorts']['complete_pooling']:.3f}", f"**{r['small_cohorts']['hierarchical']:.3f}**"])
    out += ["**Hierarchical pooling** - RMSE of the per-cohort log ratio against the simulator's true cohort effect:", "",
            md_table(["Tier", "Metric", "All: no pool", "All: complete", "All: hier.", "Smallest 1/3: no pool", "Smallest 1/3: complete", "Smallest 1/3: hier."], rows), ""]
    py = hc[RV]["pyro_crosscheck_ctr"]
    out += [f"Pyro `AutoMultivariateNormal` cross-check of the global CTR lift (log-odds, Revinate): hand-written SVI {py['hand_written']['mu_d']:.3f} vs Pyro {py['pyro']['mu_d_mean']:.3f}."]
    return "\n".join(out)


def stage4_md(s):
    rows = []
    for t, b in s["bandits"]["tiers"].items():
        for n, p in b["policies"].items():
            rows.append([NAME[t], n, f"{p['cumulative_regret']:.0f}", f"{p['holdout_greedy_value']:.4f}", f"x{p['holdout_value_vs_blast']:.2f}", pc(p["holdout_value_capture"], 0), f"{p['pct_oracle_offer_last20pct']:.0f}%", f"{p['pct_oracle_arm_last20pct']:.0f}%"])
    return md_table(["Tier", "Policy", "Cumulative regret", "Holdout value", "vs blast", "Oracle value captured", "Oracle offer (last 20%)", "Oracle arm (last 20%)"], rows)


def stage5_md(s):
    sv = s["survival"]
    t = sv["timing"]
    h = t["hit_rate"]["all"]
    rows = [["Cox PH (GPU) held-out C-index", f"{sv['cox_gpu']['c_index_test']:.3f}"], ["lifelines CoxPHFitter C-index / coefficient correlation", f"{sv['lifelines_check'].get('c_index_test', float('nan')):.3f} / {sv['lifelines_check'].get('coef_correlation_with_gpu_cox', float('nan')):.4f}"],
            ["Micro-segment hazard ratio (all guests; bootstrap 95% CI)", f"{sv['cox_gpu']['arm_hazard_ratio_all']:.2f} [{sv['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][0]:.2f}, {sv['cox_gpu']['arm_hazard_ratio_ci_bootstrap'][1]:.2f}]"],
            ["Discrete-time hazard network held-out C-index", f"{sv['discrete_time']['c_index_test']:.3f}"],
            ["Calibration MAE across risk deciles at 90 / 180 / 365 days", " / ".join(f"{sv['discrete_time']['calibration'][k]['mae']:.3f}" for k in ("90", "180", "365"))],
            ["Micro-segment guests re-book earlier by (RMST, 365d)", f"{sv['rmst_365']['diff_days_earlier']:.1f} days"],
            [f"Re-bookings inside the {t['response_window_days']}-day window: model-timed / fixed day-30 / random / oracle", f"**{pc(h['model_timed'], 1)}** / {pc(h['fixed_day_30'], 1)} / {pc(h['random'], 1)} / {pc(h['oracle'], 1)}"],
            ["Send-day error vs the true window (MAE, days): model / median variant / fixed", f"{t['mae_days_vs_true_window']['model']:.1f} / {t['mae_days_vs_true_window']['median_variant']:.1f} / {t['mae_days_vs_true_window']['fixed_day_30']:.1f}"]]
    return md_table(["Measure", "Value"], rows)


def stage6_md(s):
    out = []
    for t in (RV, WL):
        merged = {**s["meta_learners"]["tiers"][t]["learners"], **{k: v for k, v in s["dml_forests"]["tiers"][t].items() if k.startswith("dml_")}, **s["deep_uplift"]["tiers"][t]}
        rows = [[k, f"{v['qini_coef']:.5f}", f"{v['rmse']:.4f}", f"{v['spearman']:.3f}", f"{v['ate_hat']:.4f}", f"{v.get('top30_value_capture', float('nan')):.2f}"] for k, v in sorted(merged.items(), key=lambda kv: -kv[1]["qini_coef"])]
        out += [f"**{NAME[t]}** - true ATE {next(iter(merged.values()))['ate_true']:.4f}, observed ATE {s['dml_forests']['tiers'][t]['ate_observed']:.4f}, LinearDML ATE {s['dml_forests']['tiers'][t]['linear_dml_ate']['ate']:.4f} "
                f"(95% CI {s['dml_forests']['tiers'][t]['linear_dml_ate']['ci95'][0]:.4f} to {s['dml_forests']['tiers'][t]['linear_dml_ate']['ci95'][1]:.4f})", "",
                md_table(["Model", "Qini coef", "CATE RMSE", "Spearman vs truth", "Mean CATE", "Top-30% value capture"], rows), ""]
    for t in (RV, WL):
        f = s["fatigue_policy"]["tiers"][t]
        rows = [[n, pc(p["contact_share"], 0), f"{p['incremental_primary_per_1000']:.1f}", f"{p['unsub_change_per_1000']:+.2f}", f"{p['net_value_per_1000_usd']:,.0f}", pc(p["value_capture_vs_oracle"], 1)] for n, p in f["policies"].items()]
        out += [f"**{NAME[t]} policies** (value per booking ${f['value_per_booking_usd']:,.0f}; quadrant accuracy {f['quadrant_confusion']['accuracy']:.0%}; true sleeping dogs {pc(f['sleeping_dog_summary']['true_share'], 1)}; guests with >= 8 contacts {pc(f['sleeping_dog_summary']['share_with_contacts_ge_8'], 1)})", "",
                md_table(["Policy", "Contacted", "Incremental outcomes / 1,000", "Unsub change / 1,000", "Net value / 1,000 $", "Value vs oracle"], rows), "",
                md_table(["Unsubscribe cost (x LTV)", "LTV $", "Suppressed (estimated)", "Suppressed (oracle)", "Gain vs send-all $/1,000 (estimated)", "Gain (oracle)"],
                         [[f"{r['ltv_multiplier']}x", f"{r['ltv_usd']:,.0f}", pc(r["suppressed_share"], 1), pc(r["oracle_suppressed_share"], 1), f"{r['gain_vs_send_all_per_1000']:+.1f}", f"{r['oracle_gain_vs_send_all_per_1000']:+.1f}"] for r in f["ltv_sensitivity"]]), ""]
    return "\n".join(out)


def runtime_md(s):
    tm = s["timings_s"]
    return (f"Hardware: **{s['acceleration'].get('gpu_name', 'CPU')}** ({s['acceleration'].get('gpu_mem_gb', '?')} GB), torch {s['acceleration'].get('torch')}, "
            f"cuML={s['acceleration'].get('cuml')}, CuPy={s['acceleration'].get('cupy')}.  Stage wall-clock (s): " + ", ".join(f"{k} {v}" for k, v in tm.items()) + f".  Total {sum(tm.values()):.0f} s.")


CAPTIONS = {"01": "Engagement funnel, both tiers", "02": "Within-cohort CTR vs the blast look-alikes, by audience size", "03": "Ratio claims with Fieller and Bayesian intervals",
            "04": "Beta-Binomial posteriors", "05": "Segment sizes vs the 5,000 cap", "06": "Segmentation methods compared", "07": "Hotel Wailea segment profiles",
            "08": "CUPED / CUPAC variance reduction", "09": "Sequential monitoring and A/A false positives", "10": "Multiplicity across micro-campaigns",
            "11": "Hierarchical pooling of small cohorts", "12": "Bandit regret", "13": "Predicted repeat-booking hazard by cohort", "14": "Survival and send timing",
            "15": "Qini curves", "16": "CATE model comparison", "17": "Persuasion quadrants (predicted vs true)", "18": "Fatigue policy and LTV sensitivity"}


def plots_md(s):
    items = sorted((OUT / "plots").glob("[0-9][0-9]_*.png"))
    return "\n\n".join(f"**{CAPTIONS.get(f.name[:2], f.stem)}**\n\n<img src=\"outputs/plots/{f.name}\" width=\"900\">" for f in items)


def flow_md(s) -> str:
    """End-to-end flows rebuilt from src/flow.py, so the README and the Streamlit tab always show the same numbers."""
    import pandas as pd
    from src import flow as FL
    df = pd.read_parquet(ROOT / "data" / "crm_sends.parquet")
    cell = lambda v: str(v).replace("|", "\\|")                                                     # noqa: E731
    tbl = lambda h, rows: md_table(h, [[cell(c) for c in r] for r in rows])                          # noqa: E731
    gm, sm = FL.global_metrics(s), FL.stage_metrics(s)
    img = lambda f: f'<img src="outputs/screenshots/{f}" width="900">'                                # noqa: E731
    out = ["### Overall experiment metrics", "",
           tbl(["Metric", "Blast (control)", "Micro-segment", "Change"], [[r["Metric"], r["Blast (control)"], r["Micro-segment"], r["Change"]] for r in gm]), "",
           "### Metrics produced at each analysis stage (whole experiment)", "",
           tbl(["Stage", "Revinate benchmark", "Hotel Wailea", "Verdict"], [[r["Stage"], r["Revinate benchmark"], r["Hotel Wailea"], r["Verdict"]] for r in sm]), "",
           img("08a_streamlit_flow_overview.png"), "",
           "### Flow A: contact journeys (6 real simulated contacts)", "",
           "Each box carries the step and this contact's value; the table gives the detail beside the population rate for the same cohort and arm. "
           "Green = healthy / reached, red = no outcome, unsubscribe, a misfit offer or a wasted send, grey = not applicable. "
           f"Hotel Wailea contacts are drawn with a send-day error no larger than the model's mean ({s['survival']['timing']['mae_days_vs_true_window']['model']:.0f} days) and the Sure Thing example is one the serving model also "
           f"classifies that way (quadrant accuracy {s['fatigue_policy']['tiers'][WL]['quadrant_confusion']['accuracy']:.0%}), so the walk-throughs show the typical case; the disagreements between model and ground truth that remain are real.", ""]
    for lbl, row in FL.pick_journeys(df, s):
        steps = FL.journey_steps(df, row, s)
        arm = "micro-segment" if row.campaign_type else "batch-and-blast"
        out += [f"**{lbl}**  ", f"*contact #{int(row.guest_id)} - {arm} - {FL.BL[row.property_cohort]} - cohort {row.cohort_id}*", "",
                FL.mermaid_chain([(f"{x['step']}\n{x['short']}", x["ok"]) for x in steps]), "",
                tbl(["Stage", "OK", "This contact", "Population rate (same cohort-arm)"],
                    [[x["step"], {True: "yes", False: "no", None: "n/a"}[x["ok"]], x["detail"], x["population"]] for x in steps]), ""]
    out += [img("08b_streamlit_flow_a_journeys.png"), "",
            "### Flow B: analysis pipeline (6 micro-segment cohorts)", "",
            "A whole cohort goes through eleven analysis stages - the six pipeline stages and their sub-methods - and every box carries the headline metric its method produced "
            "(green = supports shipping, red = does not, grey = not applicable). Cohort-level numbers use the same estimators as the benchmark; tier-level reference rows sit beside them.", ""]
    traces = [FL.trace_scenario(n, c, df, s) for n, c in FL.SCENARIOS.items()]
    for tr in traces:
        out += [f"**{tr['name']}**  ", f"*{FL.BL[tr['ctx']['tier']]} - cohort {tr['ctx']['cohort_id']}: {tr['cohort_name']}*", "",
                FL.mermaid_chain([(f"{x['stage']}\n{x['headline']}", x["ok"]) for x in tr["stages"]]), "",
                tbl(["Stage", "Metric", "Value"], [[x["stage"], k, v] for x in tr["stages"] for k, v in x["metrics"].items()]), ""]
    sc = [t["scorecard"] for t in traces]
    out += ["**Scenario scorecard**", "", tbl(list(sc[0]), [list(r.values()) for r in sc]), "",
            "Predicted uplift is the serving model's mean over the cohort; truth is the generator's average individual effect (audit only). The deal-hunter cohort has no conversions "
            "in either arm, so it is held - the pipeline declines to claim a lift it cannot see. Cohorts with a zero or tiny control count show huge or undefined raw ratios; "
            "read the absolute lift and the hierarchical estimate instead.", "",
            img("08c_streamlit_flow_b_hotel_wailea.png"), "", img("08d_streamlit_flow_b_revinate_scorecard.png")]
    return "\n".join(out)


SHOT = {"01_fastapi_swagger_overview": "FastAPI Swagger UI - endpoints", "01b_swagger_analyze_campaign": "POST /analyze-campaign (live response)", "01c_swagger_assign_microsegment": "POST /assign-microsegment (live response)",
        "01d_swagger_predict_uplift": "POST /predict-uplift (live response)", "02_streamlit_executive_readout": "Dashboard 1 - Executive Readout",
        "03a_builder_anniversary_fine_dining": "Dashboard 2 - CRM Campaign Builder: Anniversary Fine-Dining Repeater", "03b_builder_oceanview_loyalist": "Dashboard 2 - CRM Campaign Builder: 90-Day Oceanview Suite Loyalist",
        "03c_builder_weekend_couple": "Dashboard 2 - CRM Campaign Builder: High-Ancillary Weekend Couple", "03d_builder_overmailed_deal_hunter": "Dashboard 2 - CRM Campaign Builder: over-mailed Deal Hunter (Sleeping Dog)",
        "04_streamlit_segmentation_explorer": "Dashboard 3 - Segmentation Explorer", "05_streamlit_statistics_deep_dive": "Dashboard 4 - Statistics Deep-Dive",
        "06_streamlit_bandits_survival": "Dashboard 5 - Bandits & Survival", "07_streamlit_causal_ml_fatigue_policy": "Dashboard 6 - Causal ML & Fatigue Policy",
        "08a_streamlit_flow_overview": "Dashboard 7 - End-to-End Flow: overall and per-stage metrics", "08b_streamlit_flow_a_journeys": "Dashboard 7 - End-to-End Flow A: six contact journeys",
        "08c_streamlit_flow_b_hotel_wailea": "Dashboard 7 - End-to-End Flow B: Hotel Wailea cohort pipelines", "08d_streamlit_flow_b_revinate_scorecard": "Dashboard 7 - End-to-End Flow B: Revinate cohort pipelines and scorecard"}


def screenshots_md(s):
    d = OUT / "screenshots"
    return "\n\n".join(f"**{SHOT[k]}**\n\n<img src=\"outputs/screenshots/{k}.png\" width=\"900\">" for k in SHOT if (d / f"{k}.png").exists())


def main() -> None:
    s = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    text = README.read_text(encoding="utf-8")
    for tag, body in (("CLAIMS", claims_md(s)), ("KPIS", kpis_md(s)), ("CALIBRATION", calibration_md(s)), ("STAGE1", stage1_md(s)), ("STAGE2", stage2_md(s)), ("STAGE3", stage3_md(s)),
                      ("STAGE4", stage4_md(s)), ("STAGE5", stage5_md(s)), ("STAGE6", stage6_md(s)), ("RUNTIME", runtime_md(s)), ("FLOW", flow_md(s)), ("PLOTS", plots_md(s)),
                      ("SCREENSHOTS", screenshots_md(s)), ("MERMAID_ARCH", MERMAID_ARCH), ("MERMAID_FLOW", MERMAID_FLOW)):
        text = inject(text, tag, body)
    README.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
