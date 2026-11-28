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


def gallery(folder: str, pattern: str, width: int = 480) -> str:
    files = sorted((OUT / folder).glob(pattern))
    return "\n".join(f'<img src="outputs/{folder}/{f.name}" width="{width}" alt="{f.stem}"/>' for f in files)


def main() -> None:
    text = README.read_text(encoding="utf-8")
    text = inject(text, "METRICS", metrics_md())
    text = inject(text, "MERMAID", MERMAID)
    text = inject(text, "PLOTS", gallery("plots", "*.png", 480))
    shots = []
    for f in sorted((OUT / "screenshots").glob("*.png")):
        shots.append(f"#### {f.stem.replace('_', ' ')}\n\n![{f.stem}](outputs/screenshots/{f.name})\n")
    text = inject(text, "SCREENSHOTS", "\n".join(shots))
    README.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
