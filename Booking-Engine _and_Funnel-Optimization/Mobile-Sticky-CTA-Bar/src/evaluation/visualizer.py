"""300 DPI Matplotlib/Seaborn plots. Each plot is isolated so one failure never blocks the rest."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("evaluation.visualizer")
PLOTS = Path(__file__).resolve().parents[2] / "outputs" / "plots"
C0, C1, C2 = "#6b7280", "#0b6bcb", "#e8590c"
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def scroll_dropoff(df, **_):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(0, 101, 5)
    for v, lbl, c in [(0, "Control (static CTAs)", C0), (1, "Treatment (sticky bar)", C1)]:
        d = df[df.variant == v].max_scroll_depth_pct.to_numpy()
        ax.plot(xs, [(d >= x).mean() for x in xs], label=lbl, color=c, lw=2)
    ax.axvspan(50, 85, color=C2, alpha=0.1, label="CTA scroll-back friction zone")
    ax.set(xlabel="Scroll depth (% of 8-10k px page)", ylabel="Share of sessions reaching depth",
           title="Scroll drop-off on the long Partner Hub landing page")
    ax.legend()
    _save(fig, "scroll_dropoff")


def funnel(df, **_):
    stages = ["cta_clicked", "registration_started", "property_details_step", "lower_funnel_completed"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.38
    for i, (v, c, l) in enumerate([(0, C0, "Control"), (1, C1, "Treatment")]):
        r = [df[df.variant == v][s].mean() * 100 for s in stages]
        b = ax.bar(np.arange(4) + (i - .5) * w, r, w, color=c, label=l)
        ax.bar_label(b, fmt="%.2f%%", fontsize=8)
    ax.set_xticks(range(4), ["CTA click", "Registration start", "Property details", "Onboarding complete"])
    ax.set(ylabel="% of sessions", title="Partner acquisition funnel by variant")
    ax.legend()
    _save(fig, "funnel")


def cta_depth(df, **_):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for v, c, l in [(0, C0, "Control"), (1, C1, "Treatment")]:
        d = df[(df.variant == v) & (df.cta_clicked == 1)].cta_click_depth_pct.dropna()
        sns.kdeplot(d, ax=ax, color=c, label=l, fill=True, alpha=.25, clip=(0, 100))
    ax.set(xlabel="Scroll depth at CTA click (%)", title="Where partners click the CTA")
    ax.legend()
    _save(fig, "cta_click_depth")


def sequential(summary, **_):
    s = summary["sequential"]["registration_started"]["looks"]
    d = pd.DataFrame(s)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    axs[0].plot(d.day, d.z.abs(), "o-", color=C1, label="|z| observed")
    axs[0].plot(d.day, d.obf_boundary, "--", color=C2, label="O'Brien-Fleming boundary")
    axs[0].set(xlabel="Day", ylabel="|z|", title="Group-sequential (alpha spending)", ylim=(0, 25))
    axs[0].legend()
    axs[1].semilogy(d.day, d.p_always_valid, "o-", color=C1, label="mSPRT always-valid p")
    axs[1].semilogy(d.day, d.naive_p.clip(lower=1e-300), "s--", color=C0, label="naive p (peeking)")
    axs[1].axhline(0.05, color=C2, ls=":", label="alpha = 0.05")
    axs[1].set(xlabel="Day", title="Always-valid p-value, registration start")
    axs[1].legend()
    _save(fig, "sequential_monitoring")


def variance_reduction(summary, **_):
    vr = summary["variance_reduction"]
    rows = [{"metric": m, "method": k, "ci_width_reduction_pct": v[k]["ci_width_reduction_pct"]}
            for m, v in vr.items() for k in ("cuped", "cuped_multi", "cupac")]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    sns.barplot(pd.DataFrame(rows), x="metric", y="ci_width_reduction_pct", hue="method", ax=ax)
    ax.set(ylabel="CI width reduction (%)", title="CUPED vs CUPAC variance reduction")
    _save(fig, "variance_reduction")


def cate_by_viewport(df, **_):
    g = df.groupby(["viewport_height_px", "partner_segment"]).true_cate_reg.mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.heatmap(g, annot=True, fmt=".2f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "true lift in reg. start (pp)"})
    ax.set(title="Heterogeneous effect: sticky bar hurts compact (667px) viewports", ylabel="Viewport height (px)", xlabel="")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "cate_heatmap_viewport_segment")


def guardrail(df, **_):
    g = df.groupby(["viewport_height_px", "variant"]).accidental_misclick.mean().mul(100).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(g, x="viewport_height_px", y="accidental_misclick", hue="variant", palette=[C0, C1], ax=ax)
    ax.set(ylabel="Accidental mis-tap rate (%)", title="Mis-tap guardrail by viewport height")
    _save(fig, "guardrail_misclick")


def posteriors(plot_data, **_):
    d = plot_data["bayesian"]
    fig, axs = plt.subplots(1, len(d), figsize=(5.5 * len(d), 4))
    for ax, (k, v) in zip(np.atleast_1d(axs), d.items()):
        e = np.array(v["edges"])
        mid = 0.5 * (e[:-1] + e[1:]) * 100
        ax.fill_between(mid, v["control_counts"], step="mid", alpha=.4, color=C0, label="Control")
        ax.fill_between(mid, v["treatment_counts"], step="mid", alpha=.4, color=C1, label="Treatment")
        ax.set(title=f"Posterior of {k}", xlabel="Conversion rate (%)", yticks=[])
        ax.legend()
    _save(fig, "bayesian_posteriors")


def hazards(plot_data, **_):
    d = plot_data["survival"]
    x = d["bin_centers_pct"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for key, val in d.items():
        if key.startswith("model_hazard"):
            ax.plot(x, val, "o-", label=key.replace("model_hazard_", "model: "),
                    color=C0 if "control" in key else C1)
        elif key.startswith("empirical_hazard"):
            ax.plot(x, val, ":", label=key.replace("empirical_hazard_", "empirical: "),
                    color=C0 if "control" in key else C1, alpha=.6)
    ax.set(xlabel="Scroll depth (%)", ylabel="Click hazard per 5% bin", title="Scroll-depth conversion hazard")
    ax.legend()
    _save(fig, "survival_hazard")


def bandit_regret(plot_data, **_):
    d = plot_data["bandits"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for k, v in d["cumulative_regret"].items():
        ax.plot(d["rounds"][:len(v)], v, label=k)
    ax.set(xlabel="Round", ylabel="Cumulative regret", title="Contextual bandit regret")
    ax.legend()
    _save(fig, "bandit_regret")


def qini(plot_data, **_):
    q = plot_data["meta_learners"]["registration_started"]["qini"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, v in q.items():
        ax.plot(v["x"], v["y"], label=name, ls="--" if "oracle" in name else "-")
    ax.set(xlabel="Share of sessions targeted (ranked by CATE)", ylabel="Cumulative incremental registrations",
           title="Qini curves (meta-learners)")
    ax.legend()
    _save(fig, "qini")


def make_all(df: pd.DataFrame, summary: dict, plot_data: dict) -> None:
    for fn in (scroll_dropoff, funnel, cta_depth, sequential, variance_reduction, cate_by_viewport, guardrail,
               posteriors, hazards, bandit_regret, qini):
        try:
            fn(df=df, summary=summary, plot_data=plot_data)
        except Exception as exc:
            log.warning("plot %s skipped: %s: %s", fn.__name__, type(exc).__name__, exc)
    log.info("Plots written to %s", PLOTS)
