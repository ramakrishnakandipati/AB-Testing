"""Inject metrics tables, Mermaid diagrams, plots and screenshots into README.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README, OUT = ROOT / "README.md", ROOT / "outputs"

MERMAID = """```mermaid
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
```"""


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def metrics_md() -> str:
    s = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    a, L, f = s["arms"], s["arms"]["lift"], s["frequentist_tests"]
    c, t = a["control"], a["treatment"]
    b = f["booking"]
    v, bb, hb = s["variance_reduction"]["booked"], s["bayesian"]["overall"], s["bayesian_hierarchical"]
    G, im = s["guardrails"], s["incremental_margin"]
    out = [f"**{s['n_sessions']:,} sessions** · SRM p = {f['srm']['p_value']:.3f} "
           f"({'ALERT' if f['srm']['srm_alert'] else 'pass'}) · hardware: {s['acceleration'].get('gpu_name', 'CPU')}", "",
           md_table(["KPI", "Control (blanket modal)", "Treatment (segmented)", "Change", "p-value"], [
               ["**Booking CVR (primary)**", f"{c['booking_cvr']:.2%}", f"{t['booking_cvr']:.2%}",
                f"{L['booking_cvr']['rel']:+.1%} ({a['multiplier']:.2f}x)", f"{b['z_test']['p_value']:.1e}"],
               ["Modal shown", f"{c['modal_shown_rate']:.1%}", f"{t['modal_shown_rate']:.1%}",
                f"{100 * L['modal_shown_rate']['abs']:+.1f} pp", f"{f['modal_shown']['p_value']:.1e}"],
               ["Dismissed immediately (of shown) - guardrail", f"{c['dismissed_given_shown']:.1%}",
                f"{t['dismissed_given_shown']:.1%}", f"{100 * L['dismissed_given_shown']['abs']:+.1f} pp",
                f"{f['dismissal']['p_value']:.1e}"],
               ["Immediate bounce - guardrail", f"{c['immediate_bounce_rate']:.1%}", f"{t['immediate_bounce_rate']:.1%}",
                f"{100 * L['immediate_bounce_rate']['abs']:+.1f} pp", f"{f['bounce']['p_value']:.1e}"],
               ["Net margin / visitor", f"${c['net_margin_per_visitor']:.2f}", f"${t['net_margin_per_visitor']:.2f}",
                f"{L['net_margin_per_visitor']['rel']:+.0%}", f"{f['net_margin']['p_value']:.1e}"]]), ""]
    seg = s["segments"]
    out += [md_table(["Segment", "CVR control", "CVR treatment", "Relative lift", "Shown (T)", "Margin/visitor C → T"],
                     [[r["audience_segment"], f"{r['cvr_control']:.2%}", f"{r['cvr_treatment']:.2%}",
                       f"{r['rel_lift']:+.0%}", f"{r['shown_treatment']:.0%}",
                       f"${r['margin_control']:.2f} → ${r['margin_treatment']:.2f}"] for r in seg]), ""]
    out += [md_table(["Method", "Result"], [
        ["Fieller 95% CI for relative lift", f"{b['fieller_ci']['low']:+.1%} to {b['fieller_ci']['high']:+.1%}"],
        ["Delta-method (log ratio) CI", f"{b['delta_ci']['delta_log_low']:+.1%} to {b['delta_ci']['delta_log_high']:+.1%}"],
        ["Naive normal CI on the ratio (symmetric)", f"{b['delta_ci']['naive_low']:+.1%} to {b['delta_ci']['naive_high']:+.1%}"],
        ["GPU bootstrap CI", f"{b['bootstrap']['rel_lift_ci'][0]:+.1%} to {b['bootstrap']['rel_lift_ci'][1]:+.1%}"],
        ["Fisher exact p", f"{b['fisher']['p_value']:.1e}"],
        ["CI shrink: CUPED / CUPAC-XGB / CUPAC-LGBM", f"{v['cuped']['ci_width_reduction_pct']:.1f}% / "
         f"{v['cupac_xgboost']['ci_width_reduction_pct']:.1f}% / {v['cupac_lightgbm']['ci_width_reduction_pct']:.1f}%"],
        ["mSPRT / OBF stop day", f"{s['sequential']['booked']['msprt_stop_day']} / {s['sequential']['booked']['obf_stop_day']}"],
        ["A/A false positives (naive peek / mSPRT / OBF)", f"{s['sequential']['aa_type1']['naive_peeking']:.1%} / "
         f"{s['sequential']['aa_type1']['msprt']:.1%} / {s['sequential']['aa_type1']['obf']:.1%}"],
        ["Bayes P(segmented > blanket), expected loss", f"{bb['prob_treatment_better']:.4f}, {bb['expected_loss_choose_treatment']:.2e}"],
        ["Bayes lift 95% CrI", f"{bb['rel_lift_ci95'][0]:+.1%} to {bb['rel_lift_ci95'][1]:+.1%}"],
        ["Hierarchical odds ratio (30 cells, GPU SVI)", f"{hb['global_logit_effect']['implied_odds_ratio']:.2f}"],
        ["Multiple testing (BH / Holm rejections)", f"{s['multiple_testing']['n_reject_bh']} / {s['multiple_testing']['n_reject_holm']} of {s['multiple_testing']['n_tests']}"],
        ["Net incremental margin / visitor", f"${im['incremental_margin_per_visitor']:.2f}"]]), ""]
    sg, sv = s["segmentation"], s["survival"]["by_segment"]
    out += [f"**Persona classifier**: accuracy {sg['classifier']['accuracy']:.1%}, macro-F1 {sg['classifier']['macro_f1']:.3f}, "
            f"{sg['latency']['mean_ms']:.1f} ms / prediction.", "",
            md_table(["Segment", "Recommended trigger delay (s)", "Trigger value", "3 s blanket", "35 s rule"],
                     [[k, f"{x['recommended_delay_sec']:.0f}", f"{x['value_at_recommended']:.3f}",
                       f"{x['value_blanket_3s']:.3f}", f"{x['value_rule_35s']:.3f}"] for k, x in sv.items()]), ""]
    bd = s["bandits"]
    rows = [[k, f"{x['policy_value_ev_per_visitor']:.2f}", f"{x['final_cumulative_regret']:,.0f}"]
            for k, x in bd["algorithms"].items()]
    rows += [[k, f"{v_:.2f}", "-"] for k, v_ in bd["baselines_ev_per_visitor"].items()]
    out += ["**Bandits** (simulated expected net margin per visitor)", "",
            md_table(["Policy", "Margin / visitor ($)", "Cumulative regret"], rows), ""]
    cm = [(k, m) for k, m in s["meta_learners"].items() if isinstance(m, dict) and "corr_true_cate" in m]
    cm += [(k, m) for k, m in s["dml_forests"]["metrics"].items() if k[0] != "_"]
    cm += [(k, m) for k, m in s["deep_uplift"]["metrics"].items() if isinstance(m, dict) and "corr_true_cate" in m]
    out += ["**Causal ML** (CATE vs known truth; probability scale)", "",
            md_table(["Model", "Corr with true CATE", "PEHE"], [[k, f"{m['corr_true_cate']:.3f}", f"{m['pehe']:.4f}"]
                                                                for k, m in sorted(cm, key=lambda kv: -kv[1]["corr_true_cate"])]), ""]
    q = s["quadrants"]
    pv = q["policy_value_usd_per_visitor"]
    out += [f"**Persuasion quadrants** (learner `{q['learner']}`): accuracy {q['confusion']['accuracy']:.1%}; recall "
            + ", ".join(f"{k} {v_:.0%}" for k, v_ in q["confusion"]["recall"].items()), "",
            md_table(["Targeting policy", "Expected net margin / visitor ($)"],
                     [["Blanket modal", f"{pv['blanket_modal']:.2f}"], ["Segmented rules (as shipped)", f"{pv['segmented_rules']:.2f}"],
                      ["Model-targeted (uplift)", f"{pv['model_targeted']:.2f}"], ["Oracle (true effects)", f"{pv['oracle']:.2f}"]])]
    return "\n".join(out)


def _mm(nodes: list[tuple[str, bool]]) -> str:
    """Mermaid left-to-right chain; green = healthy/reached, red = miss or guardrail trip."""
    lines = ["```mermaid", "flowchart LR"]
    for i, (lbl, ok) in enumerate(nodes):
        lines.append(f'  n{i}["{lbl.replace(chr(34), chr(39))}"]:::{"ok" if ok else "bad"}')
        if i:
            lines.append(f"  n{i - 1} --> n{i}")
    lines += ["  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20", "  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b", "```"]
    return "\n".join(lines)


def flow_md() -> str:
    """End-to-end flows rebuilt from src/flow.py so the README and the Streamlit tab stay in sync."""
    import sys
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from src import flow
    S = json.loads((OUT / "results_summary.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    out = ["### Overall experiment metrics", "",
           md_table(["Metric", "Control", "Treatment", "Change"], [[r["Metric"], r["Control"], r["Treatment"], r["Change"]] for r in flow.global_metrics(S)]), "",
           "### Metrics produced at each analysis stage (whole experiment)", "",
           md_table(["Stage", "Key metric", "Verdict"], [[r["Stage"], r["Key metric"], r["Verdict"]] for r in flow.stage_metrics(S)]), "",
           "![overall flow](outputs/screenshots/streamlit_flow_overview.png)", "",
           "### Flow A: visitor journeys (6 real simulated sessions)", "",
           "Each stage shows the session's outcome (green = reached / healthy, red = missed or guardrail trip) beside the arm's population rate for the same audience segment.", ""]
    for lbl, row in flow.pick_journeys(df):
        steps = flow.journey_steps(df, row)
        out += [f"**{lbl}** (session #{int(row.session_id)}, {'treatment' if row.variant else 'control'})", "",
                _mm([(f"{s['step']}<br/>{s['population']}", s["ok"]) for s in steps]), "",
                md_table(["Stage", "OK", "This session", "Arm population rate"], [[s["step"], "yes" if s["ok"] else "no", s["detail"], s["population"]] for s in steps]), ""]
    out += ["![flow A](outputs/screenshots/streamlit_flow_a_journeys.png)", "",
            "### Flow B: analysis pipeline (4 audience x device scenarios)", "",
            "An audience x device slice goes through nine analysis stages; every stage box carries the headline metric its method produced.", ""]
    traces = [flow.trace_scenario(n, c, df, S) for n, c in flow.SCENARIOS.items()]
    for tr in traces:
        c = tr["ctx"]
        out += [f"**{tr['name']}** ({c['audience_segment'].replace('_', ' ')} · {c['device_type'].replace('_', ' ')})", "",
                _mm([(f"{s['stage']}<br/>{s['headline']}", s["ok"]) for s in tr["stages"]]), "",
                md_table(["Stage", "Metric", "Value"], [[s["stage"], k, v] for s in tr["stages"] for k, v in s["metrics"].items()]), ""]
    sc = [t["scorecard"] for t in traces]
    out += ["**Scenario scorecard**", "", md_table(list(sc[0]), [list(map(str, r.values())) for r in sc]), "",
            "Predicted uplift is the serving T-learner's mean over the slice; truth is the generator's average individual effect.", "",
            "![flow B](outputs/screenshots/streamlit_flow_b_pipeline.png)"]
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
