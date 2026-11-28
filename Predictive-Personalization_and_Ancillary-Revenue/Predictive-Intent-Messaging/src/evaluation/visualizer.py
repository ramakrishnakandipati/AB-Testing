"""300 DPI Matplotlib/Seaborn plots: brand lift, ADR non-inferiority (TOST), propensity ROC/PR, calibration, threshold
optimiser, variance reduction, sequential boundaries, posteriors, bandit regret, Qini, CATE comparison, the 2D
propensity x uplift matrix, policy comparison and OTA shift."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("evaluation.visualizer")
PLOTS = Path(__file__).resolve().parents[2] / "outputs" / "plots"
C_CTRL, C_TREAT, C_ACC, C_RED = "#94a3b8", "#0d9488", "#f59e0b", "#dc2626"
MODEL_COL = {"xgboost_gpu": "#0d9488", "catboost_gpu": "#f59e0b", "lightgbm": "#6366f1", "deep_tabular_mlp": "#dc2626"}
sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
BL = D.BRAND_LABEL


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def brand_lift(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, b in zip(axes, D.BRANDS):
        a, f = res["brands"][b], res["frequentist_tests"]["brands"][b]["booking"]["fieller_ci"]
        c, t = 100 * a["control"]["booking_cvr"], 100 * a["treatment"]["booking_cvr"]
        ax.bar([0, 1], [c, t], color=[C_CTRL, C_TREAT], width=0.55)
        ax.text(0, c + 0.05, f"{c:.2f}%", ha="center")
        ax.text(1, t + 0.05, f"{t:.2f}%", ha="center")
        ax.set_xticks([0, 1], ["Control", "THN Predictive Intent"])
        ax.set_title(f"{BL[b]}: {t / c - 1:+.1%} direct bookings\nFieller 95% CI [{f['low']:+.0%}, {f['high']:+.0%}]")
        ax.set_ylabel("Direct booking CVR (%)")
        ax.set_ylim(0, 1.25 * t)
    _save(fig, "01_brand_lift")


def adr_noninferiority(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for i, b in enumerate(D.BRANDS):
        a = res["brands"][b]
        ax.bar(i - 0.2, a["control"]["adr_usd"], 0.4, color=C_CTRL, label="Control" if i == 0 else None)
        ax.bar(i + 0.2, a["treatment"]["adr_usd"], 0.4, color=C_TREAT, label="Treatment" if i == 0 else None)
        ax.text(i - 0.2, a["control"]["adr_usd"] + 2, f"${a['control']['adr_usd']:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, a["treatment"]["adr_usd"] + 2, f"${a['treatment']['adr_usd']:.2f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], [BL[b] for b in D.BRANDS])
    ax.set_ylabel("Realised ADR ($/night)")
    ax.set_ylim(0, 290)
    ax.legend(loc="lower right")
    ax.set_title("ADR is preserved (no rate erosion)")
    ax = axes[1]
    for i, b in enumerate(D.BRANDS):
        t = res["frequentist_tests"]["brands"][b]["adr"]["tost"]
        ax.errorbar(t["diff"], i, xerr=[[t["diff"] - t["ci90_low"]], [t["ci90_high"] - t["diff"]]], fmt="o", color=C_TREAT,
                    capsize=6, markersize=9)
        ax.text(t["ci90_high"] + 0.25, i, f"d={t['diff']:+.2f}  p(NI)={t['p_noninferiority']:.1e}", va="center", fontsize=9)
    m = res["config"]["adr"]["tost_margin_usd"]
    ax.axvline(-m, color=C_RED, ls="--", label=f"non-inferiority margin -${m:.2f}")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-m, ax.get_xlim()[1] + 8, color=C_TREAT, alpha=0.06)
    ax.set_yticks([0, 1], [BL[b] for b in D.BRANDS])
    ax.set_xlim(-m - 1.5, 8.5)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("ADR difference, Treatment - Control ($), 90% CI")
    ax.set_title("TOST ADR non-inferiority")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, "02_adr_tost_noninferiority")


def propensity_curves(res: dict) -> None:
    pm = res["propensity"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for k, v in pm.items():
        r, p = v["raw"]["roc_curve"], v["raw"]["pr_curve"]
        axes[0].plot(r["fpr"], r["tpr"], color=MODEL_COL[k], label=f"{k} (AUC {v['raw']['roc_auc']:.3f})")
        axes[1].plot(p["recall"], p["precision"], color=MODEL_COL[k], label=f"{k} (AP {v['raw']['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Bounce propensity ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Bounce propensity precision-recall")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right")
    _save(fig, "03_propensity_roc_pr")


def calibration(res: dict) -> None:
    pm = res["propensity"]["models"]
    names = ["xgboost_gpu", "deep_tabular_mlp"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, k in zip(axes, names):
        rel = pm[k]["reliability"]
        for mode, col in (("raw", C_CTRL), ("platt", C_ACC), ("isotonic", C_TREAT)):
            ax.plot(rel[mode]["mean_pred"], rel[mode]["frac_pos"], "o-", color=col,
                    label=f"{mode} (ECE {pm[k][mode]['ece']:.4f})")
        ax.plot([0.4, 1], [0.4, 1], "k:", lw=1)
        ax.set(xlabel="Mean predicted bounce probability", ylabel="Observed bounce rate", title=f"Reliability: {k}")
        ax.legend(fontsize=9)
    _save(fig, "04_calibration_reliability")


def threshold_optimizer(res: dict) -> None:
    th = res["propensity"]["threshold"]
    g = pd.DataFrame(th["grid"])
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(g.tau, g.inc_bookings_per_1000_visitors, color=C_TREAT, lw=2, label="incremental bookings / 1000 visitors")
    ax.scatter(g[~g.feasible].tau, g[~g.feasible].inc_bookings_per_1000_visitors, color=C_RED, s=18, label="infeasible (guardrail)")
    ax.axvline(th["tau_star"], color=C_ACC, ls="--", lw=2, label=f"tau* = {th['tau_star']:.2f}")
    ax.set(xlabel="Bounce-propensity threshold tau", ylabel="Incremental direct bookings / 1000 visitors",
           title="ADR-safe, cost-sensitive threshold optimiser")
    ax2 = ax.twinx()
    ax2.plot(g.tau, 100 * g.share, color=C_CTRL, lw=1.5, ls=":", label="share of traffic gated")
    ax2.set_ylabel("Traffic gated (%)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower left")
    _save(fig, "05_threshold_optimizer")


def variance_reduction(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, b in zip(axes, D.BRANDS):
        r = res["variance_reduction"][b]["booked"]
        names = ["naive", "cuped", "cupac_xgboost", "cupac_lightgbm"]
        w = [100 * r[k]["ci_width"] for k in names]
        ax.bar(range(4), w, color=[C_CTRL, C_ACC, C_TREAT, "#6366f1"])
        for i, k in enumerate(names):
            if k != "naive":
                ax.text(i, w[i] + 0.01, f"-{r[k]['ci_width_reduction_pct']:.1f}%", ha="center", fontsize=9)
        ax.set_xticks(range(4), ["Naive", "CUPED", "CUPAC\nXGB", "CUPAC\nLGBM"])
        ax.set_ylabel("95% CI width of CVR lift (pp)")
        ax.set_title(f"{BL[b]}: variance reduction")
    _save(fig, "06_variance_reduction")


def sequential(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, b in zip(axes, D.BRANDS):
        lk = pd.DataFrame(res["sequential"][b]["booked"]["looks"])
        ax.plot(lk.day, lk.z.abs(), color=C_TREAT, marker="o", label="|z| (cumulative)")
        ax.plot(lk.day, lk.obf_boundary, color=C_RED, ls="--", label="O'Brien-Fleming boundary")
        ax.axhline(1.96, color=C_CTRL, ls=":", label="naive 1.96")
        ax.set_yscale("log")
        ax.set(xlabel="Experiment day", ylabel="|z|", title=f"{BL[b]}: sequential monitoring")
        ax.legend(fontsize=8)
    _save(fig, "07_sequential")


def bayesian_posteriors(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, b in zip(axes, D.BRANDS):
        bb = res["bayesian"]["brands"][b]
        c = bb["curves"]
        ax.fill_between(c["grid"], c["pdf_control"], color=C_CTRL, alpha=0.6, label="Control")
        ax.fill_between(c["grid"], c["pdf_treatment"], color=C_TREAT, alpha=0.6, label="Treatment")
        k = bb["booking"]
        ax.set_title(f"{BL[b]}: P(T>C)={k['prob_treatment_better']:.4f}\nlift {k['rel_lift_mean']:+.0%}, "
                     f"P(ADR preserved)={bb['adr']['prob_adr_preserved']:.3f}", fontsize=11)
        ax.set_xlabel("Direct booking rate")
        ax.legend()
    _save(fig, "08_bayesian_posteriors")


def bandit_regret(res: dict) -> None:
    bd = res["bandits"]
    x = bd["rounds_axis"]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for k, v in bd["algorithms"].items():
        ax.plot(x, v["cumulative_regret"], label=k)
    for k, v in bd["static_regret_curves"].items():
        ax.plot(x, v, ls="--", label=f"static: {k}")
    ax.set(xlabel="Visitors (rounds)", ylabel="Cumulative net-margin regret ($)", title="Contextual bandit regret (4 actions)")
    ax.legend(fontsize=8)
    _save(fig, "09_bandit_regret")


def qini(res: dict) -> None:
    ml = res["meta_learners"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    first = True
    for k, v in ml.items():
        if not isinstance(v, dict) or "qini_curve" not in v:
            continue
        q = v["qini_curve"]
        ax.plot(q["frac"], q["qini"], label=f"{k} (AUUC {v['auuc']:.4f})")
        if first:
            ax.plot(q["frac"], q["random"], "k:", label="random targeting")
            first = False
    ax.set(xlabel="Share of visitors targeted (by predicted uplift)", ylabel="Incremental bookings per visitor",
           title="Qini curves: causal meta-learners")
    ax.legend(fontsize=8)
    _save(fig, "10_qini")


def cate_comparison(res: dict) -> None:
    rows = []
    for k, v in res["meta_learners"].items():
        if isinstance(v, dict) and "corr_true_cate" in v:
            rows.append((k, v["corr_true_cate"], v["pehe"]))
    for k, v in res["dml_forests"]["metrics"].items():
        if isinstance(v, dict):
            rows.append((k, v["corr_true_cate"], v["pehe"]))
    for k, v in res["deep_uplift"]["metrics"].items():
        if isinstance(v, dict):
            rows.append((k, v["corr_true_cate"], v["pehe"]))
    d = pd.DataFrame(rows, columns=["model", "corr", "pehe"]).sort_values("corr")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(d.model, d["corr"], color=C_TREAT)
    for i, (c, p) in enumerate(zip(d["corr"], d.pehe)):
        ax.text(c + 0.005, i, f"{c:.3f} (PEHE {p:.3f})", va="center", fontsize=8)
    ax.set(xlabel="Correlation of predicted vs true CVR CATE", title="CATE recovery across learners")
    ax.set_xlim(0, d["corr"].max() * 1.35)
    _save(fig, "11_cate_comparison")


def matrix_2d(res: dict) -> None:
    m = res["adr_policy"]["matrix_2d"]
    cnt, true = np.array(m["count"]), np.array(m["mean_true_cate"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(100 * np.where(cnt > 0, true, np.nan), ax=axes[0], cmap="RdYlGn", center=0, annot=True, fmt=".1f",
                annot_kws={"size": 7}, cbar_kws={"label": "mean true uplift (pp)"})
    axes[0].set(xlabel="Predicted-uplift decile (low -> high)", ylabel="Bounce-propensity decile (low -> high)",
                title="True CVR uplift (pp) by propensity x uplift")
    sns.heatmap(cnt, ax=axes[1], cmap="Blues", annot=True, fmt=".0f", annot_kws={"size": 7}, cbar_kws={"label": "visitors"})
    axes[1].set(xlabel="Predicted-uplift decile", ylabel="Bounce-propensity decile", title="Visitors per cell")
    for ax in axes:
        ax.invert_yaxis()
    _save(fig, "12_propensity_uplift_matrix")


def policy_comparison(res: dict) -> None:
    pol = res["adr_policy"]["policies"]
    names = ["control_no_messages", "show_to_all", "deployed_trigger_rule", "propensity_only", "uplift_only",
             "joint_propensity_uplift", "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    mg = [pol[k]["margin_per_visitor"] for k in names]
    axes[0].barh(names, mg, color=[C_CTRL, C_CTRL, C_ACC, C_ACC, C_ACC, C_TREAT, "#6366f1"])
    for i, v in enumerate(mg):
        axes[0].text(v + 0.1, i, f"${v:.2f}", va="center", fontsize=9)
    axes[0].set(xlabel="Expected net margin per visitor ($)", title="Targeting policies: margin")
    sr = [100 * pol[k]["show_rate"] for k in names]
    axes[1].barh(names, sr, color=C_CTRL)
    for i, (s, k) in enumerate(zip(sr, names)):
        axes[1].text(s + 1, i, f"{s:.0f}% shown | dADR {pol[k]['delta_adr_vs_control']:+.2f}", va="center", fontsize=9)
    axes[1].set(xlabel="Visitors receiving a message (%)", title="Message exposure and ADR delta")
    axes[1].set_yticklabels([])
    axes[1].set_xlim(0, 160)
    _save(fig, "13_policy_comparison")


def ota_shift(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, b in enumerate(D.BRANDS):
        a = res["brands"][b]
        axes[0].bar(i - 0.2, 100 * a["control"]["direct_share"], 0.4, color=C_CTRL, label="Control" if i == 0 else None)
        axes[0].bar(i + 0.2, 100 * a["treatment"]["direct_share"], 0.4, color=C_TREAT, label="Treatment" if i == 0 else None)
        axes[1].bar(i, res["incremental_value"][b]["commission_saved_total_usd"] / 1000, color=C_TREAT)
        axes[1].text(i, res["incremental_value"][b]["commission_saved_total_usd"] / 1000 + 0.5,
                     f"${res['incremental_value'][b]['commission_saved_total_usd'] / 1000:.1f}k", ha="center")
    axes[0].set_xticks([0, 1], [BL[b] for b in D.BRANDS])
    axes[0].set(ylabel="Direct share of (direct + OTA) bookings (%)", title="Direct vs OTA channel share")
    axes[0].legend()
    axes[1].set_xticks([0, 1], [BL[b] for b in D.BRANDS])
    axes[1].set(ylabel="OTA commission avoided ($k)", title="Commission saved on recaptured bookings")
    _save(fig, "14_ota_shift")


PLOT_FUNCS = [brand_lift, adr_noninferiority, propensity_curves, calibration, threshold_optimizer, variance_reduction,
              sequential, bayesian_posteriors, bandit_regret, qini, cate_comparison, matrix_2d, policy_comparison, ota_shift]


def make_all(df: pd.DataFrame, res: dict) -> None:
    for f in PLOT_FUNCS:
        try:
            f(res)
        except Exception as e:                                         # one broken plot must not stop the rest
            log.error("plot %s failed: %s", f.__name__, e)
    log.info("plots written to %s", PLOTS)
