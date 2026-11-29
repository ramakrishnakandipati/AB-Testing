"""Rebuild README.md: static text + results injected between <!-- X_START --> / <!-- X_END --> markers from outputs/results_summary.json.

    python scripts/update_readme.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import domain as D  # noqa: E402
from src import flow as FL  # noqa: E402

README = ROOT / "README.md"
NL, FENCE = chr(10), "`" * 3
R = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
SHOT = ROOT / "outputs" / "screenshots"


def pc(x, d=2):
    return f"{100 * x:.{d}f}%"


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def img(rel: str, alt: str) -> str:
    return f"![{alt}]({rel})" if (ROOT / rel).exists() else f"*(missing {rel})*"


def sec_cells() -> str:
    ct = R["overview"]["cell_table"]
    rows = [[D.CELL_NAMES[r["cell"]] + (" *" if r["cell"] in R["overview"]["derived_cells"] else ""), f"{r['n_sends']:,}", pc(r["open_rate"]), pc(r["ctr"]),
             pc(r["ctor"]), pc(r["booking_cvr"]), f"${r['rpe_usd']:.2f}", pc(r["unsub_rate"])] for r in ct]
    me = R["overview"]["main_effects"]
    return (table(["Cell", "Sends", "Open", "CTR", "CTOR", "Booking CVR", "RPE", "Unsub"], rows) +
            "\n\n\\* Derived assumption - the brief quoted only Cells 0 and 1 (and the 18.4% / 25.9% open rates). Cells 2 and 3 were set by a logit-additive "
            "model with a positive interaction (see `config/experiment_config.yaml`).\n\n"
            f"- Descriptive vs vague: **{me['copy_descriptive']['open_rate']['rel']:+.1%} open rate** (target +40.8%).\n"
            f"- Room Hero vs Lifestyle: **{me['visual_room']['ctr']['rel']:+.1%} CTR**, **{me['visual_room']['ctor']['rel']:+.1%} CTOR** (open rate unchanged "
            f"{me['visual_room']['open_rate']['rel']:+.1%}).\n"
            f"- CTR additive interaction: **{R['overview']['interaction']['ctr']['additive_interaction'] * 100:+.2f} pp**; 4-cell SRM p = {R['overview']['srm']['p_value']:.2f}.\n\n"
            + img("outputs/plots/01_cell_funnel.png", "cell funnel") + "\n\n" + img("outputs/plots/02_interaction.png", "interaction") + "\n\n"
            + img("outputs/plots/03_property_ctr.png", "property split"))


def sec_property() -> str:
    rows = []
    for r in R["overview"]["by_property"]:
        rows.append([D.PROPERTY_SHORT[r["property_name"]], D.CELL_SHORT[r["cell"]], pc(r["open_rate"]), pc(r["ctr"]), pc(r["ctor"]), pc(r["booking_cvr"]), f"${r['rpe_usd']:.2f}"])
    return table(["Property", "Cell", "Open", "CTR", "CTOR", "CVR", "RPE"], rows)


def sec_stats() -> str:
    h = R["stage2_variance_reduction"]["headline_full_vs_control"]
    mt = R["stage2_multiple_testing"]
    sq = R["stage2_sequential"]
    return (f"- Hypotheses tested: {mt['n_hypotheses']}; rejected raw / BH-FDR / Holm = **{mt['raw_rejections']} / {mt['bh_rejections']} / {mt['holm_rejections']}**.\n"
            f"- mSPRT A/A false-positive rate vs naive peeking: `{json.dumps(sq['aa_type1'])}`\n"
            f"- Variance reduction (Cell 3 vs control): `{json.dumps(h)}`\n"
            "- Variance reduction is small (out-of-fold R-squared 0.02-0.03): the pre-campaign covariates are only weakly predictive in this simulation.\n\n"
            + "\n".join("- " + c for c in R["stage2_factorial"].get("caveats", [])))


def sec_bayes() -> str:
    m = R["stage3_bayesian"]["metrics"]["rpe_usd"]
    rows = [[D.CELL_NAMES[k], f"${m[str(k)]['mean']:.2f}", f"${m[str(k)]['ci95'][0]:.2f} - ${m[str(k)]['ci95'][1]:.2f}", f"{m[str(k)]['p_best']:.3f}"] for k in range(4)]
    h = R["stage3_hierarchical"]
    return (table(["Cell", "RPE posterior mean", "95% CrI", "P(best)"], rows) + "\n\n" + img("outputs/plots/04_bayes_posteriors.png", "posteriors") +
            f"\n\n**Hierarchical pooling across the two hotels beats raw per-property estimates: {'yes' if h['beats_baseline'] else 'NO - shortfall'}.** "
            f"RMSE vs ground truth `{json.dumps(h['rmse_vs_truth'])}`.\n\n" + "\n".join("- " + c for c in h.get("caveats", [])))


def sec_bandit_surv() -> str:
    b, s = R["stage4_bandits"], R["stage5_survival"]
    rows = [[D.CELL_NAMES[int(k)], pc(v["click_within_2h_share_observed"], 1), f"{v['median_hours_to_click_observed']:.2f} h",
             f"{s['hazard_ratio_vs_control_cox'].get(k, {}).get('hr', 1.0):.2f}"] for k, v in s["by_cell"].items()]
    return (f"**Bandits vs always sending Cell 3: {'a bandit wins' if b['any_beats_baseline'] else 'NO bandit beats the best fixed cell - shortfall'}.** "
            f"Benchmarks (clicks in 60,000 rounds): `{json.dumps(b['benchmarks'])}`. Cell 3 wins in every segment, so contextual routing has no headroom here.\n\n"
            + img("outputs/plots/06_bandit_regret.png", "bandit regret") + "\n\n" +
            table(["Cell", "Clicks within 2 h", "Median hours to click", "Cox HR vs control"], rows) + "\n\n" + img("outputs/plots/05_click_velocity.png", "click velocity") +
            "\n\n" + "\n".join("- " + c for c in b.get("caveats", []) + s.get("caveats", [])))


def sec_causal() -> str:
    g = R["stage6_dml"]["group_tables"]["click"]["guest_segment"]
    rows = [[r["guest_segment"], f"{r['n']:,}", f"{r['true_cate'] * 100:+.2f}", f"{r['models']['dml_linear'] * 100:+.2f}", f"{r['models']['dml_forest'] * 100:+.2f}"] for r in g]
    p = R["stage6_policy"]
    return (table(["Segment", "n", "True effect (pp)", "LinearDML (pp)", "CausalForestDML (pp)"], rows) + "\n\n" + img("outputs/plots/07_cate_segment.png", "CATE by segment") +
            "\n\n" + img("outputs/plots/08_learner_recovery.png", "learner recovery") +
            f"\n\n**Personalised creative policy beats Room-Hero-to-everyone: {'yes' if p['beats_baseline'] else 'NO - shortfall'}** "
            f"(sends Room Hero to {pc(p['share_room_hero'], 1)}; fatigue guardrail suppresses {pc(p['share_suppressed'], 1)}).\n\n"
            + "\n".join("- " + c for c in R["stage6_meta_learners"].get("caveats", []) + R["stage6_dml"].get("caveats", []) + p.get("caveats", [])))


def _esc(x) -> str:
    return str(x).replace("|", "&#124;")


def _steps_md(steps: list[dict]) -> str:
    rows = ["| Step | Result | Metrics |", "|---|---|---|"]
    for st in steps:
        mark = {True: "OK", False: "STOP", None: "info"}[st["ok"]]
        met = "<br>".join(f"**{k}**: {_esc(v)}" for k, v in st["metrics"].items())
        rows.append(f"| {st['stage']} | [{mark}] {_esc(st['headline'])} | {met} |")
    return NL.join(rows)


def _mm(nodes) -> str:
    return FENCE + "mermaid" + NL + FL.mermaid_chain([(s["stage"].split(" ", 1)[1], s["ok"]) for s in nodes]) + NL + FENCE


def sec_flow() -> str:
    df, S = FL._df(), R
    out = ["Two flows, **two examples for each of the four property x campaign combinations** (8 per flow), all on SIMULATED data. In the chains green = the "
           "step succeeded / passed its gate, orange = drop-off or failed gate, grey = informational. Built from `src/flow.py`, the same module the "
           "dashboard tab *7 End-to-End Flow* uses.",
           "### Overall experiment metrics", table(["Area", "Metric", "Value", "Note"], [[g["group"], g["metric"], _esc(g["value"]), _esc(g["note"])] for g in FL.global_metrics(S)]),
           "### Metrics at each pipeline stage", table(["Stage", "Metric", "Value"], [[g["stage"], g["metric"], _esc(g["value"])] for g in FL.stage_metrics(S)]),
           "### Flow A - email journeys (one real send each)",
           "Each journey traces one send: profile, randomised cell, creative encoder, router, open, click and click speed, booking, revenue, unsubscribe guardrail, "
           "causal uplift, the ground-truth counterfactual of all four cells, and the outcome - each next to the population rate of its cell. "
           "Caveat: the booking value is scaled per cell so each cell hits its RPE target to the cent, so the same booking is worth a different amount under "
           "different cells in the counterfactual table (the 'revenue left on the table' figure partly reflects that calibration, not just the creative)."]
    for i, (lab, row) in enumerate(FL.pick_journeys(df), 1):
        steps = FL.journey_steps(df, row, S)
        out += [f"#### A{i}. {lab}", _mm(steps), _steps_md(steps)]
    out += ["### Flow B - analysis pipeline (one scenario each, 12 stages)",
            "Each scenario is a cell contrast inside a property x campaign slice (sometimes a segment or device), pushed through the 12 analysis stages and ending in "
            "SHIP / HOLD. SHIP needs the CTR gain to survive BH, a positive RPE gain, and no significant unsubscribe breach (>10% worse and Fisher p < 0.05). "
            "Small slices (Family Vacationers, desktop) are expected to HOLD."]
    sc = FL.all_scenarios()
    out.append(table(["Scenario", "Treated / control sends", "Decision"], [[s["name"], f"{s['n_t']:,} / {s['n_c']:,}", "SHIP" if s["ship"] else "HOLD - " + s["stages"][-1]["headline"].split(": ", 1)[-1]] for s in sc]))
    for i, s in enumerate(sc, 1):
        out += [f"#### B{i}. {s['name']} - {'SHIP' if s['ship'] else 'HOLD'}", _mm(s["stages"]), _steps_md(s["stages"])]
    return (NL + NL).join(out)


def sec_shots() -> str:
    out = []
    for f in sorted(SHOT.glob("*.png")):
        out.append(f"### {f.stem}\n\n![{f.stem}](outputs/screenshots/{f.name})")
    return "\n\n".join(out)


def sec_timing() -> str:
    t = R["timing_s"]
    return table(["Stage", "Seconds"], [[k, v] for k, v in t.items()])


SECTIONS = {"CELLS": sec_cells, "PROPERTY": sec_property, "STATS": sec_stats, "BAYES": sec_bayes, "BANDIT": sec_bandit_surv, "CAUSAL": sec_causal, "FLOW": sec_flow,
            "SHOTS": sec_shots, "TIMING": sec_timing}

TEMPLATE = """# Visual Subject Framing & Descriptive Copy Experiment - The Papandayan and Hotel Woodstock

> **All data is SIMULATED**, generated on GPU and calibrated to the quoted benchmark figures. Nothing here is real guest or campaign data. Cells 0 and 1
> are the quoted figures; **Cells 2 and 3 are derived assumptions** (the brief was cut off after Cell 1). Results that came out weaker than the headline are
> reported as shortfalls below.

A 2x2 factorial - **hero imagery** (Lifestyle people-shots vs Room-Hero architectural photography) x **subject-line specificity** (vague curiosity vs
specific descriptive) - across 100,000 pre-arrival upgrade and promotional emails: 55,000 for The Papandayan (5-star urban luxury, Bandung) and 45,000 for
Hotel Woodstock (boutique design and nature retreat). Balanced 25% allocation (25,000 per cell), calibrated to the integer count.

```mermaid
flowchart LR
  G[GPU generator<br/>100k sends, 4 cells] --> S1[1 Multimodal creative encoder]
  S1 --> S2[2 Factorial ANOVA / CUPED / mSPRT / FDR]
  S2 --> S3[3 Bayesian + hierarchical hotels]
  S3 --> S4[4 Bandits: TS / LinUCB / neural]
  S4 --> S5[5 Click-velocity hazard]
  S5 --> S6[6 Causal ML: S/T/X/R, DML, TARNet, DragonNet]
  S6 --> API[FastAPI] --> UI[Streamlit + Playwright screenshots]
```

## 1. Results: the four creative cells

<!-- CELLS_START -->
<!-- CELLS_END -->

## 2. By property

<!-- PROPERTY_START -->
<!-- PROPERTY_END -->

## 3. Stage 2 - frequentist factorial, variance reduction, sequential, multiple testing

<!-- STATS_START -->
<!-- STATS_END -->

## 4. Stage 3 - Bayesian and hierarchical hotel pooling

<!-- BAYES_START -->
<!-- BAYES_END -->

## 5. Stages 4 and 5 - bandits and click velocity

<!-- BANDIT_START -->
<!-- BANDIT_END -->

## 6. Stage 6 - causal ML and the creative policy

<!-- CAUSAL_START -->
<!-- CAUSAL_END -->

## 7. End-to-end flow (two examples per property x campaign)

<!-- FLOW_START -->
<!-- FLOW_END -->

## 8. Live API and dashboard screenshots

<!-- SHOTS_START -->
<!-- SHOTS_END -->

## 9. Run time

<!-- TIMING_START -->
<!-- TIMING_END -->

## Quick start

```bash
pip install -r requirements.txt && playwright install chromium
python run_all.py                       # generate -> 6 stages -> tests -> screenshots -> README
uvicorn api.main:app --port 8000        # Swagger UI at /docs
streamlit run app/streamlit_app.py
```

Layout: `config/` (calibration targets), `data/synthetic_generator.py`, `src/` (stages 1-6, `evaluation/`), `api/`, `app/`, `scripts/`, `tests/`, `outputs/`.
On Windows cuML and CuPy are not installable, so PyTorch is the GPU backend; the API process never initialises CUDA.
"""


def inject(text: str, key: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {key}_START -->)(.*?)(<!-- {key}_END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {key} missing in README")
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def main() -> None:
    text = README.read_text(encoding="utf-8") if README.exists() else TEMPLATE
    if "<!-- FLOW_START -->" not in text:
        new = NL.join(["## 7. End-to-end flow (two examples per property x campaign)", "", "<!-- FLOW_START -->", "<!-- FLOW_END -->", "",
                       "## 8. Live API and dashboard screenshots"])
        text = text.replace("## 7. Live API and dashboard screenshots", new, 1)
        text = text.replace("## 8. Run time", "## 9. Run time", 1)
    for k, fn in SECTIONS.items():
        text = inject(text, k, fn())
    README.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
