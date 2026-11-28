"""300-DPI Matplotlib/Seaborn plots for the benchmark results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

PLOTS = Path(__file__).resolve().parents[2] / "outputs" / "plots"
C = {"ctrl": "#8a94a6", "trt": "#0b6bcb", "good": "#1a9850", "bad": "#d73027", "warn": "#f1a340"}
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)


def _save(fig, name: str) -> str:
    PLOTS.mkdir(parents=True, exist_ok=True)
    p = PLOTS / name
    fig.tight_layout()
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return str(p)


def plot_cuped(res):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels, y = [], 0
    for name, key, tag in [("Hero CTR", "hero_visual", "cuped"), ("Risk CVR", "risk_transparency", "cuped"),
                           ("Scarcity CVR", "scarcity_cue", "cuped"), ("Risk net rev/session", "risk_transparency", "cuped_net_revenue")]:
        r = res["frequentist"][key][tag]
        for lab, d, col in [("raw", r["raw"], C["ctrl"]), ("CUPED", r["cuped"], C["trt"])]:
            ax.plot([d["ci_low"] / abs(d["diff"]), d["ci_high"] / abs(d["diff"])], [y, y], color=col, lw=5, solid_capstyle="round")
            y += 1
        labels.append((y - 1.5, f"{name}  (var. -{r['variance_reduction']*100:.1f}%)"))
        y += 0.6
    ax.axvline(1, color="k", lw=0.8, ls=":")
    ax.set_yticks([p for p, _ in labels], [l for _, l in labels])
    ax.set_xlabel("95% CI of the effect, relative to the point estimate (1 = estimate)")
    ax.set_title("CUPED narrows confidence intervals (grey = raw, blue = CUPED)")
    return _save(fig, "cuped_ci.png")


def plot_posteriors(res):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title) in zip(axes, [("hero_visual", "Hero CTR"), ("risk_transparency", "Risk-removal CVR"), ("scarcity_cue", "Scarcity CVR")]):
        b = res["bayesian"][key]
        for arm, col in [("control", C["ctrl"]), ("treatment", C["trt"])]:
            ax.fill_between(b["density"][arm]["x"], b["density"][arm]["y"], color=col, alpha=0.45, label=arm)
        ax.set_title(f"{title}\nP(T>C)={b['prob_treatment_beats_control']:.3f}, loss={b['expected_loss_choose_treatment']:.5f}", fontsize=9)
        ax.set_xlabel("conversion rate")
        ax.legend(frameon=False)
    return _save(fig, "bayesian_posteriors.png")


def plot_fdr(res):
    mt = res["multiple_testing"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [r["method"] for r in mt["table"]]
    x = np.arange(len(names))
    a1.bar(x, [r["true_positives"] for r in mt["table"]], color=C["good"], label="true discoveries")
    a1.bar(x, [r["false_positives"] for r in mt["table"]], bottom=[r["true_positives"] for r in mt["table"]], color=C["bad"], label="false discoveries")
    a1.axhline(mt["n_true_effects"], color="k", ls=":", lw=1)
    a1.text(len(names) - 0.5, mt["n_true_effects"] + 1, f"{mt['n_true_effects']} real effects", ha="right", fontsize=8)
    a1.set_xticks(x, names, rotation=15, ha="right")
    a1.set_title(f"Discoveries across {mt['n_tests']:,} concurrent tests")
    a1.legend(frameon=False)
    p, truth = np.array(mt["p_values"]), np.array(mt["is_true_effect"])
    a2.hist([p[~truth], p[truth]], bins=30, stacked=True, color=[C["ctrl"], C["trt"]], label=["true null", "true effect"])
    a2.set_title("p-value distribution"); a2.set_xlabel("p-value"); a2.legend(frameon=False)
    return _save(fig, "fdr_multiple_testing.png")


def plot_sequential(res):
    s = res["sequential"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, lab, col in [("msprt_ab", "A/B: risk-removal", C["trt"]), ("msprt_aa", "A/A (labels shuffled)", C["ctrl"])]:
        a1.plot(s[key]["n"], s[key]["always_valid_p"], label=lab, color=col, lw=2)
    a1.axhline(0.05, color=C["bad"], ls="--", lw=1)
    a1.set_yscale("log"); a1.set_xlabel("sessions per arm"); a1.set_ylabel("always-valid p-value")
    a1.set_title("mSPRT: safe to peek at any time"); a1.legend(frameon=False)
    ps = s["peeking_simulation"]
    a2.bar(["Naive repeated z-test", "mSPRT"], [ps["naive_peeking_fpr"], ps["msprt_fpr"]], color=[C["bad"], C["good"]])
    a2.axhline(ps["nominal_alpha"], color="k", ls=":"); a2.set_ylabel("false-positive rate (A/A)")
    a2.set_title(f"Type-I error with {ps['n_peeks']} peeks")
    return _save(fig, "sequential_testing.png")


def plot_bandits(res):
    b = res["bandits"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (name, v), col in zip(b["policies"].items(), [C["ctrl"], C["warn"], C["trt"], C["good"]]):
        ax.plot(b["rounds"], v["cumulative_regret"], label=f"{name} ({v['final_regret']:.0f})", lw=2, color=col)
    ax.set_xlabel("sessions routed"); ax.set_ylabel("cumulative pseudo-regret (expected bookings lost)")
    ax.set_title("Hero + copy routing: bandit regret"); ax.legend(frameon=False)
    return _save(fig, "bandit_regret.png")


def plot_uplift(res):
    out = []
    for task, title in [("risk", "Risk transparency"), ("risk_plus_scarcity", "Risk + Scarcity")]:
        r = {k: v for k, v in res["causal"][task].items() if not k.startswith("_") and "curve" in v}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
        for (name, v), col in zip(r.items(), sns.color_palette("tab10", len(r))):
            a1.plot(v["curve"]["x"], v["curve"]["qini"], label=name, color=col, lw=1.5)
        a1.plot([0, 1], [0, r[next(iter(r))]["curve"]["qini"][-1]], "k:", lw=1)
        a1.set_xlabel("fraction of users targeted"); a1.set_ylabel("Qini (incremental bookings)")
        a1.set_title(f"{title}: Qini curves (noisy: ~3% conversion)"); a1.legend(frameon=False, fontsize=7)
        names = list(r)
        a2.barh(names, [r[n]["corr_with_true_tau"] for n in names], color=C["trt"])
        a2.set_xlabel("correlation of predicted CATE with ground-truth effect"); a2.set_title("Recovery of true heterogeneity")
        out.append(_save(fig, f"uplift_{task}.png"))
    return out


def plot_interaction(res):
    cells = res["interaction"]["cells"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels, vals, cols = [], [], []
    for r in cells:
        if r["exp_hero_visual"] == 1:
            continue
    ad = res["interaction"]["additivity"]
    names = ["Neither", "Risk only", "Scarcity only", "Both"]
    obs = [ad["cvr"][k] * 100 for k in ("neither", "risk_only", "scarcity_only", "both")]
    ax.bar(names, obs, color=[C["ctrl"], C["trt"], C["warn"], C["good"]])
    ax.axhline(ad["predicted_both_additive"] * 100, color="k", ls="--", lw=1)
    ax.text(3.45, ad["predicted_both_additive"] * 100, "additive prediction", ha="right", va="bottom", fontsize=8)
    lo, hi = ad["interaction_ratio_ci"]
    ax.set_title(f"Risk x Scarcity: interaction ratio {ad['interaction_ratio']:.2f} (95% CI {lo:.2f}-{hi:.2f})")
    ax.set_ylabel("conversion rate (%)")
    return _save(fig, "interaction.png")


def plot_hierarchical(res):
    h = res["bayesian"]["hierarchical_risk"]
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(h["segments"]))
    for i, s in enumerate(h["segments"]):
        ax.plot([s["pooled_ci_low"], s["pooled_ci_high"]], [i + 0.12] * 2, color=C["trt"], lw=4)
        ax.plot(s["pooled_mean"], i + 0.12, "o", color="white", mec=C["trt"])
        ax.errorbar(s["unpooled_estimate"], i - 0.12, xerr=1.96 * s["unpooled_se"], fmt="s", color=C["ctrl"], capsize=3, ms=5)
    ax.axvline(h["global_effect_mean"], color="k", ls=":")
    ax.set_yticks(y, [s["segment"] for s in h["segments"]])
    ax.set_xlabel("risk-removal effect on booking (log-odds)")
    ax.set_title("Partial pooling (blue) shrinks noisy per-segment estimates (grey)")
    return _save(fig, "hierarchical_segments.png")


def plot_heterogeneity(res):
    task = res["causal"]["risk"]
    best = task["_best_model"]
    seg = task[best]["by_segment"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(seg))
    ax.bar(x - 0.2, [s["true"] * 100 for s in seg], 0.4, label="ground-truth effect", color=C["ctrl"])
    ax.bar(x + 0.2, [s["pred"] * 100 for s in seg], 0.4, label=f"{best} estimate", color=C["trt"])
    ax.set_xticks(x, [s["segment"] for s in seg], rotation=15, ha="right")
    ax.set_ylabel("lift in booking probability (pp)"); ax.set_title("Risk-removal effect by traveler segment"); ax.legend(frameon=False)
    return _save(fig, "cate_by_segment.png")


def make_all_plots(res) -> list:
    fns = [plot_cuped, plot_posteriors, plot_fdr, plot_sequential, plot_bandits, plot_uplift, plot_interaction,
           plot_hierarchical, plot_heterogeneity]
    paths = []
    for f in fns:
        r = f(res)
        paths.extend(r if isinstance(r, list) else [r])
    return paths
