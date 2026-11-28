"""End-to-end flow tracing: follow a worked example session through every pipeline stage with metrics.

Stages: 1 Data -> 2 Frequentist -> 3 Bayesian -> 4 Causal CATE -> 5 Decision -> 6 Policy value
Used by the Streamlit "End-to-End Flow" tab and by scripts/update_readme.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.frequentist_cuped import cuped, two_proportion_ztest

STAGES = [
    ("1 · Data", "Sessions that look like this visitor"),
    ("2 · Frequentist", "Z-test + CUPED inside the segment"),
    ("3 · Bayesian", "Hierarchical partial pooling (Device × Traveler)"),
    ("4 · Causal CATE", "19 learners → consensus uplift vs ground truth"),
    ("5 · Decision", "Layout recommendation + expected conversion"),
    ("6 · Policy value", "Business impact of acting on the decision"),
]


def global_metrics(S: dict, comp: pd.DataFrame, df: pd.DataFrame | None, latency_ms: float | None = None) -> dict:
    """Experiment-wide metrics per stage (the 'overall' column)."""
    f, b = S["frequentist"], S["bayesian"]
    cons = comp[comp["model"] == "Consensus (mean)"].iloc[0]
    base_pehe = float(np.sqrt(np.mean((df["true_cate"] - df["true_cate"].mean()) ** 2))) if df is not None else np.nan
    pol = S["policy_consensus"]
    return {
        1: {"Sessions": f"{S['n_sessions']:,}", "Control CVR": f"{S['control_cvr']:.3%}", "Treatment CVR": f"{S['treatment_cvr']:.3%}",
            "Relative lift": f"{S['treatment_cvr'] / S['control_cvr'] - 1:+.1%}"},
        2: {"Z-test p": f"{f['z_test']['p_value']:.4f}", "Δ CVR": f"{f['z_test']['ate'] * 100:.3f} pp",
            "CUPED var. reduction": f"{f['cuped_conversion']['variance_reduction']:.1%}",
            "mSPRT first sig. n": str(f["msprt"]["msprt_first_significant_n"])},
        3: {"P(Vertical > Horizontal)": f"{b['beta_binomial']['prob_treatment_better']:.2%}",
            "Median rel. lift": f"{b['beta_binomial']['rel_lift_median']:+.1%}",
            "Global log-odds effect": f"{b['hierarchical']['global_logodds_effect_mean']:+.2f}",
            "P(effect > 0)": f"{b['hierarchical']['prob_global_effect_positive']:.1%}"},
        4: {"Consensus PEHE": f"{cons['pehe']:.5f}", "Constant-ATE PEHE": f"{base_pehe:.5f}",
            "corr(τ̂, τ)": f"{cons['corr_true_cate']:.3f}", "Qini": f"{cons['qini']:.5f}"},
        5: {"Mean uplift (consensus)": f"{cons['ate_est'] * 100:+.3f} pp", "ATE bias": f"{cons['ate_bias'] * 100:+.4f} pp",
            "Share → Vertical": f"{pol['personalized']['share_vertical']:.0%}",
            "Inference latency": "—" if latency_ms is None else f"{latency_ms:.0f} ms"},
        6: {"Δ rev/1k, 100% Vertical (DR)": f"${pol['all_vertical']['incremental_revenue_per_1k_sessions_DR']:,.0f}",
            "Δ rev/1k, personalised (DR)": f"${pol['personalized']['incremental_revenue_per_1k_sessions_DR']:,.0f}",
            "Δ rev/1k, personalised (truth)": f"${pol['personalized']['incremental_revenue_per_1k_sessions_true']:,.0f}",
            "Incremental revenue (test)": f"${S['incremental_revenue']:,.0f}"},
    }


def trace_example(name: str, sc: dict, df: pd.DataFrame, cells: pd.DataFrame, predictor) -> dict:
    """Run one scenario through all six stages and return the metrics of each stage."""
    m = (df["device_type"] == sc["device_type"]) & (df["traveler_segment"] == sc["traveler_segment"])
    sub = df[m]
    c, t = sub[sub.layout_variant == 0], sub[sub.layout_variant == 1]

    s1 = dict(n=len(sub), share=len(sub) / len(df), n_ctrl=len(c), n_treat=len(t),
              conv_ctrl=int(c.converted.sum()), conv_treat=int(t.converted.sum()),
              cvr_ctrl=float(c.converted.mean()), cvr_treat=float(t.converted.mean()),
              date_ctrl=float(c.step1_date_selected.mean()), date_treat=float(t.step1_date_selected.mean()),
              checkout_ctrl=float(c.step3_checkout_started.mean()), checkout_treat=float(t.step3_checkout_started.mean()))

    z = two_proportion_ztest(sub.converted.values, sub.layout_variant.values)
    cov = np.column_stack([sub.pre_session_pageviews, np.log1p(sub.pre_session_pageviews), sub.is_returning_guest])
    cu = cuped(sub.converted.values, sub.layout_variant.values, cov)
    # funnel step with the clearest signal (step 1 is far more frequent than bookings)
    z_date = two_proportion_ztest(sub.step1_date_selected.values, sub.layout_variant.values)
    s2 = dict(ate=z["ate"], ci_low=z["ci_low"], ci_high=z["ci_high"], p=z["p_value"], rel_lift=z["rel_lift"],
              cuped_ate=cu["adjusted"]["ate"], cuped_vr=cu["variance_reduction"],
              date_ate=z_date["ate"], date_p=z_date["p_value"])

    cell = cells[(cells.device_type == sc["device_type"]) & (cells.traveler_segment == sc["traveler_segment"])].iloc[0]
    s3 = dict(raw_diff=z["ate"], pooled_diff=float(cell.diff_mean), lo=float(cell.diff_lo), hi=float(cell.diff_hi),
              rel_lift=float(cell.rel_lift_median), p_better=float(cell.prob_vertical_better),
              cvr_ctrl=float(cell.cvr_control), cvr_treat=float(cell.cvr_treatment))

    up = predictor.predict_uplift([sc])[0]
    true_cell = float(sub.true_cate.mean())
    models = pd.Series(up["cate_by_model"])
    fam = pd.Series(predictor.family)
    s4 = dict(consensus=up["consensus_cate_mean"], median=up["consensus_cate_median"], agree=up["model_agreement_positive"],
              true_cell=true_cell, abs_err=abs(up["consensus_cate_mean"] - true_cell),
              by_family=models.groupby(fam.reindex(models.index)).mean().to_dict(),
              by_model=models.to_dict(), best_model=(models - true_cell).abs().idxmin(),
              best_model_err=float((models - true_cell).abs().min()))

    rec = predictor.recommend([sc])[0]
    s5 = dict(layout=rec["recommended_layout"], p_h=rec["p_conversion_horizontal"], p_v=rec["p_conversion_vertical"],
              cate=rec["consensus_cate"], value=rec["expected_booking_value_usd"], latency=rec["latency_ms"],
              truth_says_vertical=true_cell > 0, correct=(rec["consensus_cate"] > 0) == (true_cell > 0),
              verdict=("✅ matches ground truth" if (rec["consensus_cate"] > 0) == (true_cell > 0) and abs(true_cell) >= 0.0003 or (rec["consensus_cate"] <= 0 and true_cell <= 0.0003)
                       else "⚠️ gain overstated (true effect ≈ 0)" if rec["consensus_cate"] > 0 else "❌ missed a real gain"))

    true_rev_1k = float(1000 * (sub.true_cate * sub.potential_value_usd).mean())
    s6 = dict(rev_1k_est=rec["incremental_revenue_per_1k_sessions_usd"], rev_1k_true=true_rev_1k,
              bookings_1k_est=1000 * rec["consensus_cate"], bookings_1k_true=1000 * true_cell,
              rev_error=rec["incremental_revenue_per_1k_sessions_usd"] - true_rev_1k)
    return dict(name=name, scenario=sc, stages={1: s1, 2: s2, 3: s3, 4: s4, 5: s5, 6: s6})


def scorecard(traces: list[dict], glob: dict) -> pd.DataFrame:
    """Overall metrics table: one row per stage-metric, one column per example plus the experiment-wide value."""
    rows = []

    def add(stage, metric, fn, g):
        r = {"Stage": stage, "Metric": metric}
        for tr in traces:
            r[tr["name"]] = fn(tr["stages"])
        r["Experiment-wide"] = g
        rows.append(r)

    g = glob
    add("1 · Data", "Segment sessions", lambda s: f"{s[1]['n']:,}", g[1]["Sessions"])
    add("1 · Data", "CVR Horizontal → Vertical", lambda s: f"{s[1]['cvr_ctrl']:.3%} → {s[1]['cvr_treat']:.3%}",
        f"{g[1]['Control CVR']} → {g[1]['Treatment CVR']}")
    add("2 · Frequentist", "Z-test Δ CVR (p)", lambda s: f"{s[2]['ate'] * 100:+.3f} pp (p={s[2]['p']:.2f})",
        f"{g[2]['Δ CVR']} (p={g[2]['Z-test p']})")
    add("2 · Frequentist", "CUPED variance reduction", lambda s: f"{s[2]['cuped_vr']:.1%}", g[2]["CUPED var. reduction"])
    add("3 · Bayesian", "P(Vertical > Horizontal)", lambda s: f"{s[3]['p_better']:.1%}", g[3]["P(Vertical > Horizontal)"])
    add("3 · Bayesian", "Pooled Δ CVR", lambda s: f"{s[3]['pooled_diff'] * 100:+.3f} pp", g[2]["Δ CVR"])
    add("4 · Causal CATE", "Consensus uplift", lambda s: f"{s[4]['consensus'] * 100:+.3f} pp", g[5]["Mean uplift (consensus)"])
    add("4 · Causal CATE", "True segment uplift (DGP)", lambda s: f"{s[4]['true_cell'] * 100:+.3f} pp", "—")
    add("4 · Causal CATE", "|error| vs truth", lambda s: f"{s[4]['abs_err'] * 100:.3f} pp", f"PEHE {g[4]['Consensus PEHE']}")
    add("5 · Decision", "Recommended layout", lambda s: s[5]["layout"].replace("_", " "), f"{g[5]['Share → Vertical']} → Vertical")
    add("5 · Decision", "Matches ground truth?", lambda s: s[5]["verdict"], "—")
    add("6 · Policy value", "Δ revenue / 1k sessions (est)", lambda s: f"${s[6]['rev_1k_est']:,.0f}", g[6]["Δ rev/1k, personalised (DR)"])
    add("6 · Policy value", "Δ revenue / 1k sessions (truth)", lambda s: f"${s[6]['rev_1k_true']:,.0f}", g[6]["Δ rev/1k, personalised (truth)"])
    return pd.DataFrame(rows)
