"""Inject metrics tables, Mermaid diagrams, plots and screenshots into README.md (idempotent)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
README, OUT = ROOT / "README.md", ROOT / "outputs"
BL = {"Abigails_Hotel": "Abigail's Hotel", "SENTIDO_Resorts": "SENTIDO Resorts"}

MERMAID = """```mermaid
flowchart LR
  G["synthetic_generator.py<br/>120k sessions, CUDA, potential outcomes"] --> P["Stage 1: bounce propensity<br/>GPU XGBoost / CatBoost / LightGBM / Deep MLP<br/>Platt + isotonic, ADR-safe tau*"]
  P --> F["Stage 2: Frequentist<br/>SRM, z / Fieller, ADR TOST,<br/>CUPED + CUPAC, mSPRT + OBF, BH-Holm"]
  P --> B["Stage 3: Bayesian<br/>Beta-Binomial + Normal-Normal ADR,<br/>hierarchical brand x channel x decile"]
  P --> K["Stage 4: Contextual bandits<br/>TS / LinUCB / neural, 4 actions"]
  P --> C["Stage 5: Causal ML<br/>S/T/X/R, DML, forest, TARNet, DragonNet<br/>2D propensity x uplift policy"]
  F --> R[("results_summary.json + plots")]
  B --> R
  K --> R
  C --> R
  R --> A["FastAPI<br/>/score-intent /predict-uplift /analyze-experiment /health"]
  R --> D["Streamlit dashboard + intent simulator"]
```

```mermaid
flowchart LR
  v["Visitor session telemetry<br/>hovers, date changes, idle, up-scroll"] --> s["p_bounce (calibrated XGBoost)"]
  s --> t{"p_bounce >= tau* ?"}
  t -->|"no: likely books organically"| h["Holdout: no message<br/>protects ADR and perk margin"]
  t -->|"yes"| u{"Causal uplift tau_CVR > threshold?"}
  u -->|"no: Lost Cause / Do-Not-Disturb"| h
  u -->|"yes: Persuadable"| m{"Signal router"}
  m -->|"price comparison"| pm["OTA Price-Match widget"]
  m -->|"hesitation"| pk["Complimentary direct perk"]
  m -->|"date shopping"| fx["Free-cancellation assurance"]
```"""


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def metrics_md() -> str:
    s = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    F, V, Bay = s["frequentist_tests"], s["variance_reduction"], s["bayesian"]["brands"]
    out = [f"**{s['n_sessions']:,} sessions** · hardware: {s['acceleration'].get('gpu_name', 'CPU')} · "
           f"SRM (pooled) p = {F['srm']['p_value']:.3f}", ""]
    rows = []
    for b in ("Abigails_Hotel", "SENTIDO_Resorts"):
        a, f = s["brands"][b], F["brands"][b]
        z, fie, t = f["booking"]["z_test"], f["booking"]["fieller_ci"], f["adr"]["tost"]
        rows += [[f"**{BL[b]}**", "Direct booking CVR", f"{a['control']['booking_cvr']:.2%}", f"{a['treatment']['booking_cvr']:.2%}",
                  f"**{a['lift']['booking_cvr']['rel']:+.1%}**", f"{z['p_value']:.1e}"],
                 ["", "Realised ADR", f"${a['control']['adr_usd']:.2f}", f"${a['treatment']['adr_usd']:.2f}",
                  f"{a['lift']['adr_usd']['abs']:+.2f} USD", f"NI p={t['p_noninferiority']:.1e}"],
                 ["", "Bounce rate", f"{a['control']['bounce_rate']:.1%}", f"{a['treatment']['bounce_rate']:.1%}",
                  f"{100 * a['lift']['bounce_rate']['abs']:+.1f} pp", f"{f['bounce']['p_value']:.1e}"],
                 ["", "Direct share of bookings", f"{a['control']['direct_share']:.1%}", f"{a['treatment']['direct_share']:.1%}",
                  f"{100 * a['lift']['direct_share']['abs']:+.1f} pp", ""],
                 ["", "Net revenue / visitor", f"${a['control']['net_revenue_per_visitor']:.2f}",
                  f"${a['treatment']['net_revenue_per_visitor']:.2f}", f"{a['lift']['net_revenue_per_visitor']['rel']:+.0%}",
                  f"{f['net_revenue']['p_value']:.1e}"],
                 ["", "Messages shown", "0%", f"{a['treatment']['message_shown_rate']:.1%}", "", ""]]
    out += [md_table(["Brand", "KPI", "Control", "Treatment", "Change", "p-value"], rows), ""]
    rows = []
    for b in ("Abigails_Hotel", "SENTIDO_Resorts"):
        f, v, bay, sq = F["brands"][b], V[b]["booked"], Bay[b], s["sequential"][b]["booked"]
        t, fie, dl = f["adr"]["tost"], f["booking"]["fieller_ci"], f["booking"]["delta_ci"]
        rows += [[BL[b], f"{f['srm']['p_value']:.3f}", f"{fie['low']:+.1%} to {fie['high']:+.1%}",
                  f"{dl['naive_low']:+.1%} to {dl['naive_high']:+.1%}", f"[{t['ci90_low']:+.2f}, {t['ci90_high']:+.2f}]",
                  "yes" if t["noninferior"] else "NO", f"-{v['cuped']['ci_width_reduction_pct']:.1f}% / "
                  f"-{v['cupac_xgboost']['ci_width_reduction_pct']:.1f}%",
                  f"{bay['booking']['prob_treatment_better']:.4f}", f"{bay['booking']['rel_lift_hdi95'][0]:+.0%} to "
                  f"{bay['booking']['rel_lift_hdi95'][1]:+.0%}", f"{bay['adr']['prob_adr_preserved']:.3f}",
                  f"{sq['msprt_stop_day']} / {sq['obf_stop_day']}"]]
    out += [md_table(["Brand", "SRM p", "Fieller 95% CI (lift)", "Naive CI", "ADR dADR 90% CI", "ADR non-inferior (-$2)",
                      "CI shrink CUPED / CUPAC", "P(T>C)", "Lift 95% HDI", "P(ADR preserved)", "mSPRT / OBF stop day"], rows), ""]
    mt, aa = s["multiple_testing"], s["sequential"]["aa_type1"]
    hb = s["bayesian_hierarchical"]
    out += [f"Multiple testing across {mt['n_tests']} brand/channel/loyalty/device slices: raw {mt['n_reject_raw']} rejections, "
            f"BH-FDR {mt['n_reject_bh']}, Holm {mt['n_reject_holm']}. A/A false-positive rate: naive daily peeking "
            f"{aa['naive_peeking']:.1%}, mSPRT {aa['msprt']:.1%}, O'Brien-Fleming {aa['obf']:.1%}. Hierarchical model "
            f"({hb['n_cells']} brand x channel x decile cells, GPU SVI): treatment odds ratio {hb['global_logit_effect']['implied_odds_ratio']:.2f}.", ""]
    P = s["propensity"]
    out += ["**Stage 1 - bounce propensity** (control sessions, held-out test fold)", "",
            md_table(["Model", "ROC-AUC", "PR-AUC", "Log-loss", "ECE raw", "ECE Platt", "ECE isotonic"],
                     [[m, f"{v['raw']['roc_auc']:.4f}", f"{v['raw']['pr_auc']:.4f}", f"{v['raw']['log_loss']:.4f}",
                       f"{v['raw']['ece']:.4f}", f"{v['platt']['ece']:.4f}", f"{v['isotonic']['ece']:.4f}"]
                      for m, v in P["models"].items()]), ""]
    h = P["threshold"]["holdout_at_tau_star"]
    out += [f"ADR-safe threshold **tau\\* = {P['threshold']['tau_star']:.3f}**: gates {h['share']:.0%} of traffic, "
            f"+{h['inc_bookings_per_1000_visitors']:.1f} incremental direct bookings per 1,000 visitors on the held-out half, "
            f"dADR {h['d_adr']:+.2f} USD, perk cost ${h['perk_cost_per_treated']:.2f} vs OTA commission saved "
            f"${h['commission_saved_per_treated']:.2f} per treated visitor.", ""]
    bd = s["bandits"]
    rows = [[k, f"{x['policy_value_ev_per_visitor']:.2f}", f"{x['final_cumulative_regret']:,.0f}"]
            for k, x in bd["algorithms"].items()]
    rows += [[k, f"{v:.2f}", "-"] for k, v in bd["baselines_ev_per_visitor"].items()]
    out += ["**Stage 4 - contextual bandits** (expected net margin per visitor, 4 actions)", "",
            md_table(["Policy", "Margin / visitor ($)", "Cumulative regret"], rows), ""]
    cm = [(k, m) for k, m in s["meta_learners"].items() if isinstance(m, dict) and "corr_true_cate" in m]
    cm += [(k, m) for k, m in s["dml_forests"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m]
    cm += [(k, m) for k, m in s["deep_uplift"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m]
    out += ["**Stage 5 - causal ML** (CVR CATE vs known truth)", "",
            md_table(["Model", "Corr with true CATE", "PEHE"], [[k, f"{m['corr_true_cate']:.3f}", f"{m['pehe']:.4f}"]
                                                                for k, m in sorted(cm, key=lambda kv: -kv[1]["corr_true_cate"])]), ""]
    am = s["dml_forests"].get("adr_metrics", {})
    if am:
        out += ["ADR CATE (dollars per booking; fitted on bookers): " + ", ".join(
            f"`{k}` mean {m['mean_pred_adr_cate_bookers']:+.2f}, corr with truth {m.get('corr_true_adr_cate_bookers', float('nan')):.2f}"
            for k, m in am.items() if isinstance(m, dict)) + f"; observed pooled dADR among bookers {am.get('_observed_adr_delta', float('nan')):+.2f}.", ""]
    pol = s["adr_policy"]["policies"]
    names = {"control_no_messages": "Control (no messages)", "show_to_all": "Show to everyone",
             "deployed_trigger_rule": "Deployed trigger rule", "propensity_only": "Propensity only (p >= tau*)",
             "uplift_only": "Uplift only", "joint_propensity_uplift": "Joint propensity x uplift (ADR-protected)",
             "oracle": "Oracle (true effects)"}
    out += [f"**2D propensity x uplift policy** (learner `{s['adr_policy']['learner']}`)", "",
            md_table(["Policy", "Messaged", "Margin / visitor ($)", "dADR vs control", "Incremental bookings / 1,000"],
                     [[names[k], f"{pol[k]['show_rate']:.0%}", f"{pol[k]['margin_per_visitor']:.2f}",
                       f"{pol[k]['delta_adr_vs_control']:+.2f}", f"{pol[k]['incremental_bookings_per_1000']:.1f}"] for k in names]), ""]
    return "\n".join(out)


def _mm(nodes: list[tuple[str, bool]]) -> str:
    """Mermaid left-to-right chain; green = healthy / reached, red = miss, OTA leakage or wasted message."""
    lines = ["```mermaid", "flowchart LR"]
    for i, (lbl, ok) in enumerate(nodes):
        lines.append(f'  n{i}["{lbl.replace(chr(34), chr(39))}"]:::{"ok" if ok else "bad"}')
        if i:
            lines.append(f"  n{i - 1} --> n{i}")
    lines += ["  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20", "  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b", "```"]
    return "\n".join(lines)


def flow_md() -> str:
    """End-to-end flows rebuilt from src/flow.py so the README and the Streamlit tab stay in sync."""
    import pandas as pd
    from src import flow
    S = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    out = ["### Overall experiment metrics", "",
           md_table(["Metric", "Control", "Treatment", "Change"], [[r["Metric"], r["Control"], r["Treatment"], r["Change"]] for r in flow.global_metrics(S)]), "",
           "### Metrics produced at each analysis stage (whole experiment)", "",
           md_table(["Stage", "Key metric", "Verdict"], [[r["Stage"], r["Key metric"], r["Verdict"]] for r in flow.stage_metrics(S)]), "",
           "![overall flow](outputs/screenshots/07a_streamlit_flow_overview.png)", "",
           "### Flow A: visitor journeys (6 real simulated sessions)", "",
           "Each stage shows the session's outcome (green = healthy / reached, red = no conversion, OTA leakage or a message wasted "
           "on a non-persuadable visitor) beside the population rate for the same brand x channel and arm.", ""]
    for lbl, row in flow.pick_journeys(df):
        steps = flow.journey_steps(df, row, S)
        out += [f"**{lbl}** (session #{int(row.session_id)}, {'treatment' if row.variant else 'control'})", "",
                _mm([(f"{s['step']}<br/>{s['population']}", s["ok"]) for s in steps]), "",
                md_table(["Stage", "OK", "This session", "Population rate (same slice)"], [[s["step"], "yes" if s["ok"] else "no", s["detail"], s["population"]] for s in steps]), ""]
    out += ["![flow A](outputs/screenshots/07b_streamlit_flow_a_journeys.png)", "",
            "### Flow B: analysis pipeline (4 brand x channel scenarios)", "",
            "A brand x channel slice goes through nine analysis stages; every stage box carries the headline metric its method produced.", ""]
    traces = [flow.trace_scenario(n, c, df, S) for n, c in flow.SCENARIOS.items()]
    for tr in traces:
        c = tr["ctx"]
        out += [f"**{tr['name']}** ({flow.BL[c['brand']]} · {c['referrer_channel'].replace('_', ' ')})", "",
                _mm([(f"{s['stage']}<br/>{s['headline']}", s["ok"]) for s in tr["stages"]]), "",
                md_table(["Stage", "Metric", "Value"], [[s["stage"], k, v] for s in tr["stages"] for k, v in s["metrics"].items()]), ""]
    sc = [t["scorecard"] for t in traces]
    out += ["**Scenario scorecard**", "", md_table(list(sc[0]), [list(map(str, r.values())) for r in sc]), "",
            "Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual effect. "
            "Organic direct bookers show no significant lift, so the layer correctly leaves them alone.", "",
            "![flow B](outputs/screenshots/07c_streamlit_flow_b_pipeline.png)"]
    return "\n".join(out)


def gallery(folder: str, pattern: str, width: int = 480) -> str:
    files = sorted((OUT / folder).glob(pattern))
    return "\n".join(f'<img src="outputs/{folder}/{f.name}" width="{width}" alt="{f.stem}"/>' for f in files)


def main() -> None:
    text = README.read_text(encoding="utf-8")
    text = inject(text, "METRICS", metrics_md())
    text = inject(text, "MERMAID", MERMAID)
    text = inject(text, "FLOW", flow_md())
    text = inject(text, "PLOTS", gallery("plots", "*.png", 480))
    shots = [f"#### {f.stem.replace('_', ' ')}\n\n![{f.stem}](outputs/screenshots/{f.name})\n"
             for f in sorted((OUT / "screenshots").glob("*.png"))]
    text = inject(text, "SCREENSHOTS", "\n".join(shots))
    README.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
