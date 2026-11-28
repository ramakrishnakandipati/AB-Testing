"""Inject metrics tables, Mermaid diagrams, plots and screenshots into README.md (idempotent)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

README = ROOT / "README.md"
MET, PLOTS, SHOTS = ROOT / "output/metrics", ROOT / "output/plots", ROOT / "output/screenshots"

MERMAID = """```mermaid
flowchart LR
  G[generator.py<br/>75k sessions + true CATE] --> F[Frequentist<br/>Z / CUPED / mSPRT]
  G --> B[Bayesian<br/>Beta-Binomial + GPU hierarchical SVI]
  G --> M[Meta-learners S/T/X/R/DR<br/>XGB-GPU / LGBM / CatBoost-GPU]
  G --> C[CausalForestDML + AIPW]
  G --> D[TARNet / DragonNet<br/>PyTorch CUDA]
  M --> E[Consensus CATE]
  C --> E
  D --> E
  E --> P[Policy evaluator<br/>PEHE / Qini / OPE]
  F --> O[(output/metrics + models)]
  B --> O
  P --> O
  O --> A[FastAPI /recommend-layout]
  O --> S[Streamlit dashboard]
```

```mermaid
flowchart LR
  s0[session_start] --> s1[date_selected] --> s2[room_viewed] --> s3[checkout_initiated] --> s4[booking_confirmed]
  s1 -.abandon.-> x[cognitive_abandonment_step]
  s2 -.abandon.-> x
  s3 -.abandon.-> x
```"""


def inject(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def fmt(x, nd=5):
    return "—" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def metrics_md():
    s = json.loads((MET / "evaluation_summary.json").read_text())
    comp = pd.read_csv(MET / "model_comparison.csv")
    z, bb = s["frequentist"]["z_test"], s["bayesian"]["beta_binomial"]
    cu = s["frequentist"]["cuped_conversion"]
    ms = s["frequentist"]["msprt"]
    out = [f"**{s['n_sessions']:,} sessions** · control CVR **{s['control_cvr']:.3%}** · treatment CVR **{s['treatment_cvr']:.3%}** · "
           f"relative lift **{s['treatment_cvr'] / s['control_cvr'] - 1:+.1%}** · true (DGP) ATE {s['true_ate'] * 100:.3f} pp"
           + (" · _fast smoke run_" if s.get("fast") else ""), "",
           "| Test | Estimate | 95 % interval | p / probability |", "|---|---|---|---|",
           f"| Z-test | {z['ate'] * 100:.3f} pp | [{z['ci_low'] * 100:.3f}, {z['ci_high'] * 100:.3f}] | p = {z['p_value']:.4f} |",
           f"| CUPED | {cu['adjusted']['ate'] * 100:.3f} pp | [{cu['adjusted']['ci_low'] * 100:.3f}, {cu['adjusted']['ci_high'] * 100:.3f}] | variance -{cu['variance_reduction']:.1%} |",
           f"| Beta-Binomial | {bb['diff_mean'] * 100:.3f} pp | [{bb['diff_ci'][0] * 100:.3f}, {bb['diff_ci'][1] * 100:.3f}] | P(V>H) = {bb['prob_treatment_better']:.2%} |",
           f"| mSPRT | first significant at n = {ms['msprt_first_significant_n']} | — | final p = {ms['final_p_always_valid']:.4f} |",
           "", "### Model benchmark (`output/metrics/model_comparison.csv`)", "",
           "| Model | Family | ATE | Rel. lift % | Bias | PEHE | corr(tau_hat, tau) | Qini | AUUC | Uplift@20% (true) | Uplift@30% (true) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        out.append(f"| {r['model']} | {r['family']} | {fmt(r['ate_est'])} | {fmt(r['rel_lift_pct'], 1)} | {fmt(r['ate_bias'])} | {fmt(r['pehe'])} | "
                   f"{fmt(r.get('corr_true_cate'), 3)} | {fmt(r['qini'])} | {fmt(r['auuc'])} | {fmt(r.get('uplift_top20_true'))} | {fmt(r.get('uplift_top30_true'))} |")
    pol = s["policy_consensus"]
    out += ["", "### Policy comparison (consensus CATE, per 1,000 sessions vs 100 % Horizontal)", "",
            "| Policy | % Vertical | Revenue delta, DR-OPE ($) | Revenue delta, ground truth ($) | Bookings delta, DR-OPE |", "|---|---|---|---|---|"]
    for k, lbl in (("all_horizontal", "100 % Horizontal"), ("all_vertical", "100 % Vertical"), ("personalized", "Personalised routing")):
        p = pol[k]
        out.append(f"| {lbl} | {p['share_vertical']:.0%} | {p['incremental_revenue_per_1k_sessions_DR']:.0f} | "
                   f"{p['incremental_revenue_per_1k_sessions_true']:.0f} | {p['incremental_conversion_per_1k_sessions_DR']:.2f} |")
    return "\n".join(out)


def flow_md():
    """Worked end-to-end examples (same logic as the Streamlit 'End-to-End Flow' tab)."""
    from src.flow import STAGES, global_metrics, scorecard, trace_example
    from src.inference import SCENARIOS, Predictor

    df = pd.read_parquet(ROOT / "output/data/sessions.parquet")
    cells = pd.read_csv(MET / "bayes_segment_posteriors.csv")
    comp = pd.read_csv(MET / "model_comparison.csv")
    s = json.loads((MET / "evaluation_summary.json").read_text())
    pr = Predictor()
    names = list(SCENARIOS)
    traces = [trace_example(n, SCENARIOS[n], df, cells, pr) for n in names]
    g = global_metrics(s, comp, df)
    sc = scorecard(traces, g)
    cols = list(sc.columns)
    out = ["Each example below is pushed through the same six stages (the **End-to-End Flow** tab in the Streamlit app). "
           "Segment = same device × traveler type; *truth* comes from the data-generating process.", "",
           "```mermaid", "flowchart LR"]
    for i, (t, d) in enumerate(STAGES, 1):
        out.append(f'  n{i}["{t}<br/>{d}"]' + (f" --> n{i + 1}" if i < len(STAGES) else ""))
    out += ["```", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in sc.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    out += ["", "_Reading the scorecard:_ the segment-level z-tests (stage 2) are mostly not significant on their own; hierarchical Bayes (stage 3) "
            "pools them and is directionally right; stage-4 per-segment uplift errors are of the same size as the effect itself, so the "
            "decision/policy values (stages 5–6) are indicative, not precise."]
    return "\n".join(out)


def gallery(folder):
    files = sorted(folder.glob("*.png"))
    return "\n\n".join(f"**{f.stem.replace('_', ' ').title()}**\n\n![{f.stem}](output/{folder.name}/{f.name})" for f in files) or "_not generated yet_"


def main():
    t = README.read_text(encoding="utf-8")
    t = inject(t, "MERMAID", MERMAID)
    if (MET / "evaluation_summary.json").exists():
        t = inject(t, "METRICS", metrics_md())
    if (ROOT / "output/data/sessions.parquet").exists() and (MET / "bayes_segment_posteriors.csv").exists():
        t = inject(t, "FLOW", flow_md())
    t = inject(t, "PLOTS", gallery(PLOTS))
    t = inject(t, "SCREENSHOTS", gallery(SHOTS))
    README.write_text(t, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
