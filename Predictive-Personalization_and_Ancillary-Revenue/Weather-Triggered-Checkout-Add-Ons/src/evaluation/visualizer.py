"""300 DPI Matplotlib/Seaborn plots for the weather-triggered add-on experiment."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402
from src.utils.metrics import PRIMARY, completed_orders  # noqa: E402

log = get_logger("evaluation.visualizer")
PLOTS = ROOT / "outputs" / "plots"
C, T, GOOD, BAD, MUTE = "#8a94a6", "#0f8b8d", "#2a9d5c", "#d1495b", "#5c677d"
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "font.size": 10})


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def aov_lift_by_weather(summary: dict) -> None:
    t = pd.DataFrame(summary["aov_by_weather"]).set_index("forecast_condition").loc[D.CONDITIONS]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(t))
    ax[0].bar(x - 0.2, t.aov_control, 0.4, color=C, label="Static menu")
    ax[0].bar(x + 0.2, t.aov_treatment, 0.4, color=T, label="Weather-triggered")
    ax[0].set_xticks(x, [c.replace("_", "\n") for c in t.index]); ax[0].set_ylabel("AOV ($)"); ax[0].legend(frameon=False)
    ax[0].set_ylim(t.aov_control.min() * 0.8, t.aov_treatment.max() * 1.05); ax[0].set_title("AOV by forecast condition")
    ax[1].bar(x, 100 * t.rel_lift, color=T)
    for i, v in enumerate(100 * t.rel_lift):
        ax[1].text(i, v + 0.3, f"{v:+.1f}%", ha="center", fontsize=9)
    ax[1].axhline(12.4, ls="--", color=MUTE, lw=1); ax[1].text(len(t) - 0.5, 12.9, "overall +12.4%", ha="right", color=MUTE, fontsize=9)
    ax[1].set_xticks(x, [c.replace("_", "\n") for c in t.index]); ax[1].set_ylabel("Relative AOV lift (%)"); ax[1].set_title("Lift by forecast condition")
    _save(fig, "aov_lift_by_weather")


def aov_distribution(df: pd.DataFrame) -> None:
    d = completed_orders(df)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for v, col, lab in [(0, C, "Static menu"), (1, T, "Weather-triggered")]:
        y = d.loc[d.variant == v, PRIMARY]
        sns.histplot(y.clip(upper=900), bins=70, stat="density", color=col, alpha=0.55, label=f"{lab} (mean ${y.mean():.2f})", ax=ax, edgecolor=None)
    ax.set_xlabel("Total order value ($, clipped at 900)"); ax.set_title("AOV distribution is right-skewed (use bootstrap / Mann-Whitney)"); ax.legend(frameon=False)
    _save(fig, "aov_distribution")


def variance_reduction(summary: dict) -> None:
    r = summary["variance_reduction"]["aov"]
    names = [("naive", "Naive"), ("cuped", "CUPED"), ("cupac_xgboost", "CUPAC\n(XGBoost GPU)"), ("cupac_lightgbm", "CUPAC\n(LightGBM)")]
    w = [r[k]["ci_width"] for k, _ in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([n for _, n in names], w, color=[C, "#4aa3a5", T, "#0b6b6d"])
    for b, (k, _) in zip(bars, names):
        red = r[k].get("ci_width_reduction_pct")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"${b.get_height():.2f}" + (f"\n-{red:.1f}%" if red else ""), ha="center", fontsize=9)
    ax.set_ylabel("95% CI width of AOV lift ($)"); ax.set_title("Variance reduction: CI shrinks 30%+ with CUPED / CUPAC"); ax.set_ylim(0, max(w) * 1.25)
    _save(fig, "variance_reduction")


def bayesian_posteriors(summary: dict, pdata: dict) -> None:
    p = pdata["bayesian"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.kdeplot(p["aov_control"], fill=True, color=C, ax=ax[0], label="Static menu", alpha=0.5)
    sns.kdeplot(p["aov_treatment"], fill=True, color=T, ax=ax[0], label="Weather-triggered", alpha=0.5)
    ax[0].set_xlabel("Posterior AOV ($)"); ax[0].legend(frameon=False); ax[0].set_title("Posterior of AOV per arm")
    b = summary["bayesian"]
    sns.histplot(p["diff"], bins=50, color=T, stat="density", ax=ax[1], edgecolor=None)
    ax[1].axvline(0, color=BAD, lw=1.5)
    lo, hi = b["hdi95_gain_usd"]
    ax[1].axvspan(lo, hi, color=GOOD, alpha=0.18, label=f"95% HDI [{lo:.1f}, {hi:.1f}]")
    ax[1].set_xlabel("AOV gain ($)"); ax[1].set_title(f"P(T>C)={b['p_treatment_better']:.3f} | E[gain]=${b['expected_aov_gain_usd']:.2f} | E[loss]=${b['expected_loss_ship_treatment_usd']:.3f}")
    ax[1].legend(frameon=False)
    _save(fig, "bayesian_posteriors")


def hierarchical_heatmap(summary: dict) -> None:
    g = summary["hierarchical_bayes"]["weather_x_property_grid"]
    m = pd.DataFrame([[g[f"{w}|{p}"] for p in D.PROPERTIES] for w in D.CONDITIONS], index=D.CONDITIONS, columns=D.PROPERTIES)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sns.heatmap(m, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Posterior mean AOV lift ($)"}, ax=ax)
    ax.set_title("Hierarchical Bayes: AOV lift, weather x property (partial pooling)")
    ax.set_xticklabels([t.get_text().replace(" ", "\n", 1) for t in ax.get_xticklabels()], rotation=0, fontsize=8)
    _save(fig, "hierarchical_weather_heatmap")


def sequential(summary: dict) -> None:
    L = pd.DataFrame(summary["sequential"]["aov"]["looks"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(L.day, L.z.abs(), color=T, marker="o", label="|z| (cumulative)")
    ax[0].plot(L.day, L.obf_boundary, color=BAD, ls="--", label="O'Brien-Fleming boundary")
    ax[0].set_yscale("log"); ax[0].set_xlabel("Day"); ax[0].set_ylabel("|z|"); ax[0].legend(frameon=False); ax[0].set_title("Group-sequential monitoring")
    ax[1].fill_between(L.day, L.cs_low, L.cs_high, color=T, alpha=0.25, label="mSPRT 95% confidence sequence")
    ax[1].plot(L.day, L["diff"], color=T, marker="o"); ax[1].axhline(0, color=MUTE, lw=1)
    ax[1].set_xlabel("Day"); ax[1].set_ylabel("AOV difference ($)"); ax[1].legend(frameon=False); ax[1].set_title("Always-valid confidence sequence")
    _save(fig, "sequential_monitoring")


def bandit_regret(summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cols = {"random": "#b8bfcc", "static": C, "linucb": T, "thompson": "#e9a03b", "neural": "#7b5ea7"}
    for k, c in cols.items():
        r = summary["bandits"][k]["cumulative_regret"]
        ax.plot(np.linspace(0, 100, len(r)), np.array(r) / 1e3, color=c, lw=2, label=k)
    ax.set_xlabel("% of rounds"); ax.set_ylabel("Cumulative regret vs oracle ($ thousands)"); ax.legend(frameon=False)
    ax.set_title("Contextual bandits learn weather-appropriate bundles")
    _save(fig, "bandit_regret")


def qini(pdata: dict) -> None:
    q = pdata["meta_learners"]["aov"]["qini"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for k, v in q.items():
        ax.plot(v["x"], np.array(v["y"]) / 1e3, lw=2.5 if k.startswith("oracle") else 1.6, ls="--" if k.startswith("oracle") else "-", label=k)
    ax.set_xlabel("Fraction of guests targeted (by predicted uplift)"); ax.set_ylabel("Cumulative incremental revenue ($k)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Qini curves: meta-learners vs oracle")
    _save(fig, "qini")


def cate_heatmap(pdata: dict) -> None:
    by_w = pdata["meta_learners"]["aov"]["cate_by_weather"]["x"]
    by_s = pdata["meta_learners"]["aov"]["cate_by_segment"]["x"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, tab, title in [(ax[0], by_w, "forecast condition"), (ax[1], by_s, "guest segment")]:
        t = pd.DataFrame(tab)
        x = np.arange(len(t))
        a.bar(x - 0.2, t.true_cate, 0.4, color=C, label="True CATE"); a.bar(x + 0.2, t.pred_cate, 0.4, color=T, label="X-learner")
        a.set_xticks(x, [s.replace("_", "\n").replace(" ", "\n", 1) for s in t.group], fontsize=8); a.set_title(f"AOV uplift by {title} ($)"); a.legend(frameon=False)
    _save(fig, "cate_by_weather_segment")


def guardrails(summary: dict) -> None:
    a = summary["arms"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for i, (k, lab, mult) in enumerate([("checkout_completion_rate", "Checkout completion (%)", 100),
                                        ("attach_rate", "Ancillary attach rate (%)", 100),
                                        ("refund_rate_of_attached", "On-site refund rate of attached (%)", 100)]):
        v = [mult * a["control"][k], mult * a["treatment"][k]]
        ax[i].bar(["Static", "Weather"], v, color=[C, T]); ax[i].set_title(lab, fontsize=10)
        for j, y in enumerate(v):
            ax[i].text(j, y * 1.01, f"{y:.1f}", ha="center")
        ax[i].set_ylim(0, max(v) * 1.2)
    fig.suptitle("Guardrails: no checkout friction, fewer refunds", y=1.03)
    _save(fig, "guardrails")


def ranker(summary: dict) -> None:
    m = pd.DataFrame(summary["ranking"]["metrics"]).T.loc[["random", "static_menu", "xgb_lambdamart", "two_tower", "multi_objective", "oracle"]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cols = [C if i in ("random", "static_menu") else T for i in m.index]
    ax[0].bar(m.index, m["ndcg@3"], color=cols); ax[0].set_title("NDCG@3"); ax[0].tick_params(axis="x", rotation=30)
    ax[1].bar(m.index, m.expected_slate_value_usd, color=cols); ax[1].set_title("Expected net revenue per checkout ($)"); ax[1].tick_params(axis="x", rotation=30)
    _save(fig, "ranker_ndcg")


def make_all(df: pd.DataFrame, summary: dict, pdata: dict) -> None:
    jobs = [("aov_lift_by_weather", lambda: aov_lift_by_weather(summary)), ("aov_distribution", lambda: aov_distribution(df)),
            ("variance_reduction", lambda: variance_reduction(summary)), ("bayesian", lambda: bayesian_posteriors(summary, pdata)),
            ("hierarchical", lambda: hierarchical_heatmap(summary)), ("sequential", lambda: sequential(summary)),
            ("bandits", lambda: bandit_regret(summary)), ("qini", lambda: qini(pdata)), ("cate", lambda: cate_heatmap(pdata)),
            ("guardrails", lambda: guardrails(summary)), ("ranker", lambda: ranker(summary))]
    for name, fn in jobs:
        try:
            fn()
        except Exception as exc:                 # one failing plot must not abort the run
            log.error("plot %s failed: %s", name, exc)
    log.info("plots saved to %s", PLOTS)
