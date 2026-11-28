"""Inject metric tables, plots and screenshots into README.md between <!-- BEGIN:x --> / <!-- END:x --> markers."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_no data_"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def _e2e(R: dict) -> str:
    sys.path.insert(0, str(ROOT))
    from data.synthetic_generator import load_background_tests, load_sessions
    from src.evaluation import e2e_flow
    return e2e_flow.markdown(e2e_flow.build(R, load_sessions(), load_background_tests(), e2e_flow.load_models()))


def sections(R: dict) -> dict[str, str]:
    s = {}
    rows = []
    for name, label in [("hero_visual", "Hero visual"), ("risk_transparency", "Risk-removal copy"), ("scarcity_cue", "Scarcity cue")]:
        f = R["frequentist"][name]
        z = f["ztest"]
        b = R["bayesian"][name]
        rows.append({"Experiment": label, "Metric": f["metric"], "Control": pct(z["p_control"]), "Treatment": pct(z["p_treatment"]),
                     "Rel. lift": f"{z['relative_lift'] * 100:+.1f}%", "p-value": f"{z['p_value']:.1e}",
                     "P(T>C)": f"{b['prob_treatment_beats_control']:.3f}", "SRM": f["srm"]["status"]})
    s["readout"] = md_table(rows)

    s["calibration"] = md_table([{k: ("" if v != v else (round(v, 4) if isinstance(v, float) else v)) for k, v in r.items()}
                                 for r in R["calibration"]])

    rows = []
    for name, tag, label in [("hero_visual", "cuped", "Hero CTR"), ("risk_transparency", "cuped", "Risk CVR"),
                             ("risk_transparency", "cuped_net_revenue", "Net revenue / session")]:
        c = R["frequentist"][name][tag]
        rows.append({"Metric": label, "theta": round(c["theta"], 3), "Variance reduction": pct(c["variance_reduction"]),
                     "CI width ratio": round(c["ci_width_ratio"], 3)})
    s["cuped"] = md_table(rows)

    ps = R["sequential"]["peeking_simulation"]
    s["sequential"] = md_table([{"Procedure": "Naive repeated z-test", "False-positive rate (A/A)": pct(ps["naive_peeking_fpr"], 1)},
                                {"Procedure": "mSPRT (always-valid)", "False-positive rate (A/A)": pct(ps["msprt_fpr"], 1)}]) + \
        f"\n\nNominal alpha {pct(ps['nominal_alpha'], 0)} with {ps['n_peeks']} peeks. A/B stops at {R['sequential']['msprt_ab']['stop_n']} sessions per arm; A/A stopped: {R['sequential']['msprt_aa']['stopped']}."

    s["multiple_testing"] = md_table([{"Method": r["method"], "Rejections": r["rejections"], "True": r["true_positives"],
                                       "False": r["false_positives"], "Empirical FDR": pct(r["empirical_fdr"], 1),
                                       "Power": pct(r["power"], 1)} for r in R["multiple_testing"]["table"]])

    bd = R["bandits"]
    s["bandits"] = md_table([{"Policy": k, "Expected conversion": pct(v["expected_conversion"], 3), "Cumulative regret": round(v["final_regret"], 1)}
                             for k, v in bd["policies"].items()]) + \
        f"\n\nOracle {pct(bd['oracle_conversion'], 3)}, uniform {pct(bd['uniform_conversion'], 3)}."

    parts = []
    for task, title in [("risk", "Risk removal"), ("risk_plus_scarcity", "Risk removal + Scarcity")]:
        cz = R["causal"][task]
        rows = [{"Model": k, "Corr. w/ true effect": round(v["corr_with_true_tau"], 3), "PEHE": round(v["pehe"], 4),
                 "AUUC (true tau)": round(v["auuc_true_tau"], 1), "AUUC (observed)": round(v["auuc"], 1),
                 "Qini": round(v["qini_coefficient"], 1), "Uplift@20%": pct(v["uplift_at_20"]), "Uplift@30%": pct(v["uplift_at_30"])}
                for k, v in cz.items() if not k.startswith("_") and "pehe" in v]
        rows.sort(key=lambda r: -r["Corr. w/ true effect"])
        parts.append(f"**{title}** (best by correlation: {cz['_best_model']}; random AUUC {cz['_random_baseline']['auuc']:.1f}, oracle {cz['_oracle']['auuc']:.1f})\n\n" + md_table(rows))
    s["uplift"] = "\n\n".join(parts)

    ia = R["interaction"]
    ad, gd = ia["additivity"], ia["guardrail"]
    lo, hi = ad["interaction_ratio_ci"]
    s["interaction"] = md_table([{"Cell": k, "Conversion": pct(v, 3)} for k, v in
                                 zip(["Neither", "Risk only", "Scarcity only", "Both"], [ad["cvr"][x] for x in ("neither", "risk_only", "scarcity_only", "both")])]) + \
        (f"\n\nMultiplicative interaction ratio (both x neither / risk-only x scarcity-only) = **{ad['interaction_ratio']:.2f}** "
         f"(95% CI {lo:.2f} to {hi:.2f}): {'a significant synergy' if lo > 1 else 'no statistically significant synergy beyond independent multiplicative effects'}. "
         f"Against a purely *additive* expectation ({pct(ad['predicted_both_additive'], 3)}), the combined cell is "
         f"{'higher' if ad['super_additive'] else 'not higher'}, which multiplicative effects produce on their own.\n\n"
         f"Guardrails (both vs neither): cancellation {pct(gd['cancel_rate_none'], 1)} to {pct(gd['cancel_rate_both'], 1)} "
         f"({gd['cancel_delta'] * 100:+.1f} pp, limit 6 pp: {'pass' if gd['cancel_guardrail_ok'] else 'FAIL'}); "
         f"net revenue per session {gd['net_revenue_delta']:+.2f} USD ({'positive' if gd['net_revenue_positive'] else 'NEGATIVE'}).")

    plots = sorted((ROOT / "outputs" / "plots").glob("*.png"))
    s["plots"] = "\n\n".join(f"![{p.stem}](outputs/plots/{p.name})" for p in plots)

    shots = sorted((ROOT / "outputs" / "screenshots").glob("*.png"))
    api = [p for p in shots if p.name.startswith("api_")]
    ui = [p for p in shots if p.name.startswith("ui_")]
    e2e = sorted((p for p in ui if p.name.startswith("ui_e2e_")), key=lambda p: (p.name != "ui_e2e_flow_overview.png", p.name))
    ui = [p for p in ui if not p.name.startswith("ui_e2e_")]
    block = ["### API (Swagger UI, live calls)"] + [f"![{p.stem}](outputs/screenshots/{p.name})" for p in api]
    block += ["### Streamlit dashboard: end-to-end flow tab (one screenshot per stage)"] + [f"![{p.stem}](outputs/screenshots/{p.name})" for p in e2e]
    block += ["### Streamlit dashboard: analysis tabs"] + [f"![{p.stem}](outputs/screenshots/{p.name})" for p in ui]
    s["screenshots"] = "\n\n".join(block)
    s["e2e"] = _e2e(R)
    g = R["gpu"]
    s["hardware"] = f"Last run: device `{g['device']}` ({g['device_name']}), torch {g['torch']}, {R['n_sessions']:,} sessions, pipeline {R['runtime_seconds']:.0f}s."
    return s


def main() -> None:
    R = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    text = README.read_text(encoding="utf-8")
    for key, body in sections(R).items():
        pat = re.compile(rf"(<!-- BEGIN:{key} -->)(.*?)(<!-- END:{key} -->)", re.S)
        if not pat.search(text):
            print(f"warning: marker '{key}' not found in README")
            continue
        text = pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)
    README.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
