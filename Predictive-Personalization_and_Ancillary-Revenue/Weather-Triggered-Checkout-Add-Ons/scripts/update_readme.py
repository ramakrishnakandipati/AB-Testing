"""Inject metrics tables, Mermaid diagrams, plots and screenshots into README.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README, OUT = ROOT / "README.md", ROOT / "outputs"

MERMAID = """```mermaid
flowchart LR
  G[synthetic_generator.py<br/>100k sessions, CUDA] --> F[Frequentist<br/>Welch / MWU / GPU bootstrap<br/>CUPED + CUPAC / mSPRT + OBF / BH-Holm]
  G --> B[Bayesian<br/>hurdle LogNormal MC + Pyro hierarchical]
  G --> K[Bandits + Ranker<br/>TS / LinUCB / Neural, LambdaMART, Two-Tower]
  G --> C[Causal ML<br/>S/T/X/R, DML, Forest, TARNet, DragonNet]
  F --> R[(results_summary.json + plots)]
  B --> R
  K --> R
  C --> R
  R --> A[FastAPI<br/>/recommend-addons /predict-uplift /analyze-experiment]
  R --> D[Streamlit dashboard + live checkout simulator]
```

```mermaid
flowchart LR
  v[Guest reaches checkout] --> w[Fetch check-in window forecast] --> r{Arm}
  r -->|control| s[Static top-3: Spa, Dining, Cabana]
  r -->|treatment| t[Weather-triggered top-3<br/>ranker + bandit, under 15 ms]
  s --> o[Attach / pay / complete / refund]
  t --> o
```"""


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def metrics_md() -> str:
    s = json.loads((OUT / "results_summary.json").read_text())
    a, L = s["arms"], s["arms"]["lift"]
    f, v, bay = s["frequentist_tests"], s["variance_reduction"]["aov"], s["bayesian"]
    rows = [
        ["**AOV (primary)**", f"${a['control']['aov']:.2f}", f"${a['treatment']['aov']:.2f}", f"{L['aov']['rel']:+.1%}",
         f"{f['aov']['welch']['p_value']:.1e}"],
        ["Ancillary attach rate", f"{a['control']['attach_rate']:.1%}", f"{a['treatment']['attach_rate']:.1%}",
         f"{L['attach_rate']['rel']:+.1%}", f"{f['ancillary_attach']['p_value']:.1e}"],
        ["Ancillary revenue / order", f"${a['control']['ancillary_revenue_per_order']:.2f}", f"${a['treatment']['ancillary_revenue_per_order']:.2f}",
         f"{L['ancillary_revenue_per_order']['rel']:+.0%}", f"{f['ancillary_revenue']['welch']['p_value']:.1e}"],
        ["Checkout completion (guardrail)", f"{a['control']['checkout_completion_rate']:.1%}", f"{a['treatment']['checkout_completion_rate']:.1%}",
         f"{L['checkout_completion_rate']['abs'] * 100:+.2f} pp", f"{f['checkout_completion']['p_value']:.2f}"],
        ["On-site refund rate of attached (guardrail)", f"{a['control']['refund_rate_of_attached']:.1%}", f"{a['treatment']['refund_rate_of_attached']:.1%}",
         f"{L['refund_rate_of_attached']['abs'] * 100:+.1f} pp", f"{f['refund_rate']['p_value']:.1e}"],
    ]
    out = [f"**{s['n_sessions']:,} sessions** · SRM p = {s['srm']['p_value']:.3f} ({'ALERT' if s['srm']['srm_alert'] else 'pass'}) · "
           f"hardware: {s['hardware'].get('gpu_name', 'CPU')}", "",
           md_table(["KPI", "Control (static)", "Treatment (weather)", "Lift", "p-value"], rows), ""]
    b = f["aov"]["bootstrap"]
    out += [md_table(["Method", "Result"], [
        ["Welch t AOV diff", f"${f['aov']['welch']['diff']:.2f} (95% CI {f['aov']['welch']['ci_low']:.2f} to {f['aov']['welch']['ci_high']:.2f})"],
        [f"GPU bootstrap ({b['n_resamples']:,}) rel. lift CI", f"{b['rel_lift_ci'][0]:.1%} to {b['rel_lift_ci'][1]:.1%}"],
        ["CUPED / CUPAC-XGB / CUPAC-LGBM CI shrink", f"{v['cuped']['ci_width_reduction_pct']:.1f}% / {v['cupac_xgboost']['ci_width_reduction_pct']:.1f}% / {v['cupac_lightgbm']['ci_width_reduction_pct']:.1f}%"],
        ["mSPRT / OBF stop day", f"{s['sequential']['aov']['msprt_stop_day']} / {s['sequential']['aov']['obf_stop_day']}"],
        ["Bayes P(T>C), E[gain], HDI95", f"{bay['p_treatment_better']:.4f}, ${bay['expected_aov_gain_usd']:.2f}, [{bay['hdi95_gain_usd'][0]:.1f}, {bay['hdi95_gain_usd'][1]:.1f}]"],
        ["Expected loss if shipped", f"${bay['expected_loss_ship_treatment_usd']:.4f}"],
        ["Multiple testing (BH / Holm rejections)", f"{s['multiple_testing']['n_reject_bh']} / {s['multiple_testing']['n_reject_holm']} of {s['multiple_testing']['n_tests']}"]]), ""]
    bd = s["bandits"]
    out += ["**Bandits** (expected net revenue per checkout, last 20% of rounds)", "",
            md_table(["Policy", "Reward ($)", "Lift vs static"], [[k, f"{v_['mean_expected_reward_last20pct']:.2f}", f"{v_['lift_vs_static_pct']:+.0f}%"]
                                                                    for k, v_ in bd.items() if k != "learned_slate_by_weather"]), ""]
    rk = s["ranking"]
    out += [f"**Ranker** (serving p95 = {rk['latency_ms']['p95']:.1f} ms)", "",
            md_table(["Model", "NDCG@3", "Slate value ($)"], [[k, f"{m['ndcg@3']:.3f}", f"{m['expected_slate_value_usd']:.2f}"] for k, m in rk["metrics"].items()]), ""]
    cm = {}
    for sect in ("meta_learners", "dml_forests", "deep_uplift"):
        cm.update(s[sect]["aov"]["metrics"])
    out += ["**Causal ML** (AOV CATE vs known truth)", "",
            md_table(["Model", "Rank corr", "RMSE ($)", "Qini coef."], [[k, f"{m['rank_corr_vs_true_cate']:.3f}", f"{m['rmse_vs_true_cate']:.1f}", f"{m['qini_coefficient']:,.0f}"] for k, m in cm.items()])]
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
    """End-to-end flows rebuilt from src/flow.py so README and Streamlit stay in sync."""
    import sys
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    import torch
    from src import flow
    from src.bandits.contextual_bandits import MODEL_PATH
    from src.causal_ml.meta_learners import load_model
    from src.ranking import checkout_ranker as rk
    S = json.loads((OUT / "results_summary.json").read_text())
    df = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    out = ["### Overall experiment metrics", "",
           md_table(["Metric", "Control", "Treatment", "Lift"], [[r["Metric"], r["Control"], r["Treatment"], r["Lift"]] for r in flow.global_metrics(S)]), "",
           "### Metrics produced at each analysis stage (whole experiment)", "",
           md_table(["Stage", "Key metric", "Verdict"], [[r["Stage"], r["Key metric"], r["Verdict"]] for r in flow.stage_metrics(S)]), "",
           "![overall flow](outputs/screenshots/streamlit_flow_overview.png)", "",
           "### Flow A: guest checkout journeys (5 real simulated sessions)", "",
           "Each stage shows the session's outcome (green = reached / healthy, red = missed or guardrail trip) beside the arm's population rate for the same forecast.", ""]
    for lbl, row in flow.pick_journeys(df):
        steps = flow.journey_steps(df, row)
        out += [f"**{lbl}** (session #{int(row.session_id)}, {'treatment' if row.variant else 'control'})", "",
                _mm([(f"{s['step']}<br/>{s['population']}", s["ok"]) for s in steps]), "",
                md_table(["Stage", "OK", "This session", "Arm population rate"], [[s["step"], "yes" if s["ok"] else "no", s["detail"], s["population"]] for s in steps]), ""]
    out += ["![flow A](outputs/screenshots/streamlit_flow_a_journeys.png)", "",
            "### Flow B: analysis pipeline (4 booking scenarios)", "",
            "A booking scenario (forecast × property × guest segment) goes through seven stages; every stage box carries the headline metric its method produced.", ""]
    rb, cb, bs = rk.load(), load_model(), torch.load(MODEL_PATH, map_location="cpu")
    traces = [flow.trace_scenario(n, c, df, S, rb, cb, bs) for n, c in flow.SCENARIOS.items()]
    for tr in traces:
        c = tr["ctx"]
        out += [f"**{tr['name']}** ({c['forecast_condition'].replace('_', ' ')} · {c['property_type']} · {c['guest_segment']})", "",
                _mm([(f"{s['stage']}<br/>{s['headline']}", s["ok"]) for s in tr["stages"]]), "",
                md_table(["Stage", "Metric", "Value"], [[s["stage"], k, v] for s in tr["stages"] for k, v in s["metrics"].items()]), ""]
    sc = [t["scorecard"] for t in traces]
    out += ["**Scenario scorecard**", "", md_table(list(sc[0]), [list(map(str, r.values())) for r in sc]), "",
            "CATE is the X-learner prediction at the segment's median covariates; truth is the generator's average individual effect, so gaps show model shrinkage.", "",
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
    shots = []
    for f in sorted((OUT / "screenshots").glob("*.png")):
        if f.stem.startswith("streamlit_flow"):
            continue
        shots.append(f"#### {f.stem.replace('_', ' ')}\n\n![{f.stem}](outputs/screenshots/{f.name})\n")
    text = inject(text, "SCREENSHOTS", "\n".join(shots))
    README.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
