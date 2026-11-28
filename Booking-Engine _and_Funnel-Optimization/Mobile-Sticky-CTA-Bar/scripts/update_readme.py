"""Inject metrics tables, Mermaid diagrams, plots and screenshots into README.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README, OUT = ROOT / "README.md", ROOT / "outputs"

MERMAID = """```mermaid
flowchart LR
  G[synthetic_generator.py<br/>95k sessions, GPU] --> F[Frequentist<br/>Z / Welch / delta-method<br/>CUPED + CUPAC / mSPRT / OBF / BH-Holm]
  G --> B[Bayesian<br/>Beta-Binomial + Pyro hierarchical]
  G --> S[Survival<br/>discrete-time hazard + Cox]
  G --> C[Causal ML<br/>S/T/X/R, DML, Forest, TARNet, DragonNet]
  G --> K[Contextual bandits<br/>Thompson / LinUCB / Neural]
  F --> R[(results_summary.json + plots)]
  B --> R
  S --> R
  C --> R
  K --> R
  R --> A[FastAPI<br/>/analyze-funnel /predict-uplift /bandit-policy]
  R --> D[Streamlit dashboard]
```

```mermaid
flowchart LR
  v[Landing page view] --> s25[Scroll 25%] --> s50[Scroll 50%] --> s75[Scroll 75%] --> s100[Scroll 100%]
  v --> cta[CTA click] --> reg[Registration start] --> det[Property details] --> done[Onboarding completed]
```"""


def inject(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}_START -->)(.*?)(<!-- {tag}_END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def metrics_md() -> str:
    s = json.loads((OUT / "results_summary.json").read_text())
    f = s["frequentist_tests"]["proportions"]
    bay = s["bayesian"]
    names = {"cta_clicked": "CTA click", "registration_started": "Registration start",
             "property_details_step": "Property details step", "lower_funnel_completed": "Onboarding completed"}
    rows = []
    for k, lbl in names.items():
        z = f[k]
        b = bay.get(k)
        rows.append([lbl, f"{z['p_control']:.2%}", f"{z['p_treatment']:.2%}", f"{z['rel_lift']:+.1%}",
                     f"[{z['ci_low'] * 100:+.2f}, {z['ci_high'] * 100:+.2f}] pp", f"{z['p_value']:.1e}",
                     f"{b['prob_treatment_beats_control']:.4f}" if b else "-"])
    out = [f"**{s['n_sessions']:,} sessions** · SRM p = {s['srm']['p_value']:.3f} "
           f"({'ALERT' if s['srm']['srm_alert'] else 'pass'}) · hardware: {s['hardware'].get('gpu_name', 'CPU')}", "",
           md_table(["KPI", "Control", "Treatment", "Rel. lift", "95% CI (abs)", "z-test p", "P(T>C) Bayes"], rows), ""]
    dm = s["frequentist_tests"]["delta_method"]["reg_to_complete"]
    out += [f"Delta-method registration to completion ratio: control {dm['ratio_control']:.3f} vs treatment "
            f"{dm['ratio_treatment']:.3f} (p = {dm['p_value']:.2f}) - the lift comes from *more* registrations, "
            "not better step quality.", ""]
    vr = s["variance_reduction"]
    out += ["**Variance reduction (CI width reduction)**", "", md_table(
        ["KPI", "CUPED", "CUPED + leads", "CUPAC (GPU XGBoost, 5-fold OOF)"],
        [[k, f"{v['cuped']['ci_width_reduction_pct']:.1f}%", f"{v['cuped_multi']['ci_width_reduction_pct']:.1f}%",
          f"{v['cupac']['ci_width_reduction_pct']:.1f}%"] for k, v in vr.items()]), ""]
    sq, aa = s["sequential"], s["sequential"]["aa_type1"]
    out += ["**Sequential monitoring** (first significant day)", "", md_table(
        ["KPI", "mSPRT", "O'Brien-Fleming"],
        [[k, sq[k]["msprt_stop_day"], sq[k]["obf_stop_day"]]
         for k in ("cta_clicked", "registration_started", "lower_funnel_completed")]),
        "", f"A/A false-positive rate with daily peeking: naive {aa['naive_peeking']:.1%} · "
            f"mSPRT {aa['msprt']:.1%} · OBF {aa['obf']:.1%}", ""]
    mt = s["multiple_testing"]
    out += [f"**Multiple testing**: {mt['n_tests']} tests (stages x device/segment slices) -> raw {mt['n_reject_raw']}, "
            f"BH {mt['n_reject_bh']}, Holm {mt['n_reject_holm']} rejections.", ""]
    sv = s["survival"]
    out += [f"**Survival**: control click hazard falls from {sv['control_hazard_0_50']:.4f} (0-50% scroll) to "
            f"{sv['control_hazard_50_85']:.4f} (50-85%); the sticky bar keeps {sv['treatment_vs_control_late_hazard_ratio']:.1f}x "
            f"the control hazard there. Cox HR = {sv['cox']['treatment_hr']:.2f}.", ""]
    rows = []
    for grp in ("meta_learners", "dml_forests", "deep_uplift"):
        for n, m in s[grp]["registration_started"]["metrics"].items():
            rows.append([n, f"{m['rmse_vs_true_cate']:.4f}", f"{m['rank_corr_vs_true_cate']:.2f}",
                         f"{m['compact_sign_accuracy']:.2f}", f"{m['qini_coefficient']:.0f}"])
    out += ["**CATE model comparison (registration start, out-of-fold)**", "",
            md_table(["Model", "RMSE vs true CATE", "Rank corr", "Compact-viewport sign acc.", "Qini"], rows), ""]
    pol = s["bandits"]["policies"]
    out += ["**Contextual bandits (40k replay rounds)**", "", md_table(
        ["Policy", "Total regret", "Mean reward", "Arm share on compact (0/1/2)"],
        [[k, f"{v['total_regret']:.0f}", f"{v['mean_reward']:.4f}", [round(x, 2) for x in v["arm_share_compact"]]]
         for k, v in pol.items() if "total_regret" in v])]
    return "\n".join(out)


def flow_md() -> str:
    import sys
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from src.bandits.contextual_bandits import choose_arm, load_policy
    from src.causal_ml.meta_learners import load_model, predict_cate
    from src.flow import PIPELINE, SCENARIOS, global_metrics, journey_steps, pick_journeys, trace_scenario

    S = json.loads((OUT / "results_summary.json").read_text())
    df = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    m, pol = load_model(), load_policy()
    out = ["Two flows, each with worked examples (same logic as the dashboard's **End-to-End Flow** tab).", "",
           "**Overall experiment metrics**", "",
           md_table(["Metric", "Control", "Treatment", "Lift"],
                    [[r["Metric"], r["Control"], r["Treatment"], r["Lift"]] for r in global_metrics(S)]),
           "", "### Flow A - visitor journey (4 real sessions)", ""]
    for lbl, row in pick_journeys(df):
        steps = journey_steps(df, row)
        out += [f"**{lbl}** (session #{int(row.session_id)}, {'treatment' if row.variant else 'control'})", "",
                "```mermaid", "flowchart LR"]
        for i, sp in enumerate(steps):
            cls = "ok" if sp["ok"] else "no"
            nxt = f" --> a{i + 1}" if i < len(steps) - 1 else ""
            out.append(f'  a{i}["{sp["step"]}<br/>{sp["population"].split(" / ")[0]}"]:::{cls}{nxt}')
        out += ["  classDef ok fill:#c7f0d2,stroke:#2f9e44", "  classDef no fill:#f8c9c9,stroke:#c92a2a", "```", "",
                md_table(["Stage", "Reached", "This session", "Arm population rate"],
                         [[sp["step"], "yes" if sp["ok"] else "no", sp["detail"], sp["population"]] for sp in steps]), ""]
    out += ["### Flow B - analysis pipeline (3 scenarios x 7 stages)", "", "```mermaid", "flowchart LR"]
    out += [f'  p{i}["{t}<br/>{d}"]' + (f" --> p{i + 1}" if i < len(PIPELINE) - 1 else "") for i, (t, d) in enumerate(PIPELINE)]
    out += ["```", ""]
    traces = [trace_scenario(n, c, df, S, lambda x: predict_cate(m, [x])[0], lambda x: choose_arm(pol, x))
              for n, c in SCENARIOS.items()]
    for tr in traces:
        out += [f"**{tr['name']}**", "", md_table(["Stage", "Headline", "Metrics"],
                [[x["stage"], x["headline"], "; ".join(f"{k}: {v}" for k, v in x["metrics"].items())]
                 for x in tr["stages"]]), ""]
    cols = list(traces[0]["scorecard"])
    out += ["**Overall scorecard across examples**", "", md_table(cols, [[t["scorecard"][c] for c in cols] for t in traces]), "",
            "_Reading it:_ segment-level tests are noisy (1.9k-5k sessions), so decisions should rest on the pooled Bayesian, "
            "CATE and bandit stages. Per-segment CATE predictions can overshoot ground truth, and the bandit does not always "
            "match the oracle arm."]
    return "\n".join(out)


def gallery(folder: Path) -> str:
    files = sorted(folder.glob("*.png"))
    return "\n\n".join(f"**{f.stem.replace('_', ' ').title()}**\n\n![{f.stem}](outputs/{folder.name}/{f.name})"
                       for f in files) or "_not generated yet_"


def main() -> None:
    t = README.read_text(encoding="utf-8")
    t = inject(t, "MERMAID", MERMAID)
    if (OUT / "results_summary.json").exists():
        t = inject(t, "METRICS", metrics_md())
    if (OUT / "results_summary.json").exists() and (ROOT / "data" / "sessions.parquet").exists():
        t = inject(t, "FLOW", flow_md())
    t = inject(t, "PLOTS", gallery(OUT / "plots"))
    t = inject(t, "SCREENSHOTS", gallery(OUT / "screenshots"))
    README.write_text(t, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
