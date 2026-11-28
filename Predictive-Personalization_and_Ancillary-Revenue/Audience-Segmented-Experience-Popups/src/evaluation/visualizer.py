"""300 DPI Matplotlib/Seaborn plots: lift breakdown, funnel guardrails, Fieller vs naive CI, variance reduction,
sequential boundaries, posteriors, hazard curves, bandit regret, Qini and persuasion quadrants."""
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
C_CTRL, C_TREAT, C_ACC = "#94a3b8", "#0d9488", "#f59e0b"
QCOL = {"Persuadable": "#0d9488", "Sure_Thing": "#f59e0b", "Lost_Cause": "#94a3b8", "Do_Not_Disturb": "#dc2626"}
sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)


def lift_breakdown(res: dict) -> None:
    seg = pd.DataFrame(res["segments"])
    rows = [("All visitors", res["arms"]["control"]["booking_cvr"], res["arms"]["treatment"]["booking_cvr"])]
    rows += [(r["audience_segment"].replace("_", " "), r["cvr_control"], r["cvr_treatment"]) for _, r in seg.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [100 * r[1] for r in rows], 0.4, color=C_CTRL, label="Control: blanket modal")
    ax.bar(x + 0.2, [100 * r[2] for r in rows], 0.4, color=C_TREAT, label="Treatment: segmented popups")
    for i, r in enumerate(rows):
        ax.text(i + 0.2, 100 * r[2] + 0.12, f"{r[2] / r[1]:.2f}x\n({r[2] / r[1] - 1:+.0%})", ha="center", fontsize=10)
        ax.text(i - 0.2, 100 * r[1] + 0.12, f"{100 * r[1]:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("Booking conversion rate (%)")
    ax.set_title("Same offer, different trigger: booking CVR lift (+213% overall)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(100 * r[2] for r in rows) * 1.25)
    _save(fig, "01_lift_breakdown")


def funnel_guardrails(res: dict) -> None:
    a = res["arms"]
    items = [("Modal shown", "modal_shown_rate"), ("Dismissed | shown", "dismissed_given_shown"),
             ("Immediate bounce", "immediate_bounce_rate"), ("Booked", "booking_cvr")]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(items))
    for off, arm, col, lab in ((-0.2, "control", C_CTRL, "Control"), (0.2, "treatment", C_TREAT, "Treatment")):
        v = [100 * a[arm][k] for _, k in items]
        ax.bar(x + off, v, 0.4, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + off, vi + 1, f"{vi:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [i[0] for i in items])
    ax.set_ylabel("%")
    ax.set_title("Funnel and friction guardrails")
    ax.legend()
    _save(fig, "02_funnel_guardrails")


def fieller_vs_naive(res: dict) -> None:
    b = res["frequentist_tests"]["booking"]
    segs = res["frequentist_tests"]["by_segment"]
    rows = [("Overall", b["fieller_ci"], b["delta_ci"], b["z_test"]["rel_lift"])]
    rows += [(k.replace("_", " "), v["fieller_ci"], v["delta_ci"], v["z_test"]["rel_lift"]) for k, v in segs.items()]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, f, d, pt) in enumerate(rows):
        ax.plot([100 * f["low"], 100 * f["high"]], [i + 0.12] * 2, color=C_TREAT, lw=5, solid_capstyle="round",
                label="Fieller" if i == 0 else None)
        ax.plot([100 * d["naive_low"], 100 * d["naive_high"]], [i - 0.12] * 2, color=C_ACC, lw=5,
                solid_capstyle="round", label="Naive normal on ratio" if i == 0 else None)
        ax.plot([100 * pt], [i], "ko", ms=6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel("Relative lift (%) with 95% CI")
    ax.set_title("Fieller vs naive CI for large relative lifts (skew visible)")
    ax.legend()
    _save(fig, "03_fieller_vs_naive_ci")


def variance_reduction(res: dict) -> None:
    v = res["variance_reduction"]["booked"]
    names = ["naive", "cuped", "cupac_xgboost", "cupac_lightgbm"]
    w = [v[n]["ci_width"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(["Naive", "CUPED", "CUPAC-XGB (GPU)", "CUPAC-LGBM"], w, color=[C_CTRL, C_ACC, C_TREAT, "#0f766e"])
    for i, wi in enumerate(w):
        ax.text(i, wi + 0.003, f"{wi:.3f}pp" + ("" if i == 0 else f"\n(-{v[names[i]]['ci_width_reduction_pct']:.1f}%)"),
                ha="center", fontsize=10)
    ax.set_ylabel("95% CI width of CVR diff (pp)")
    ax.set_title("Variance reduction on booking CVR")
    ax.set_ylim(0, max(w) * 1.25)
    _save(fig, "04_variance_reduction")


def sequential(res: dict) -> None:
    looks = pd.DataFrame(res["sequential"]["booked"]["looks"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(looks.day, 100 * looks["diff"], color=C_TREAT, marker="o", label="CVR diff (pp)")
    ax[0].fill_between(looks.day, 100 * looks.cs_low, 100 * looks.cs_high, color=C_TREAT, alpha=0.2,
                       label="mSPRT confidence sequence")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xlabel("Day"); ax[0].set_ylabel("Treatment - control CVR (pp)"); ax[0].legend()
    ax[0].set_title("Always-valid confidence sequence")
    ax[1].plot(looks.day, looks.z.abs(), color=C_TREAT, marker="o", label="|z|")
    ax[1].plot(looks.day, looks.obf_boundary, color="#dc2626", ls="--", label="O'Brien-Fleming boundary")
    ax[1].set_yscale("log"); ax[1].set_xlabel("Day"); ax[1].legend(); ax[1].set_title("Group-sequential boundary")
    _save(fig, "05_sequential")


def quadrants_truth(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    s = df.sample(min(len(df), 12000), random_state=0)
    for q, c in QCOL.items():
        m = s.quadrant_true == q
        ax[0].scatter(100 * s[m].p0, 100 * s[m].true_cate, s=6, color=c, alpha=0.5, label=q.replace("_", " "))
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlim(0, 100); ax[0].set_xlabel("Baseline booking prob p0 (%)")
    ax[0].set_ylabel("True uplift (pp)"); ax[0].legend(markerscale=3, fontsize=9)
    ax[0].set_title("Ground-truth persuasion quadrants")
    mm = df[df.variant == 1].groupby("quadrant_true").agg(margin=("net_margin_usd", "mean"))
    c0 = df[df.variant == 0].groupby("quadrant_true").agg(margin=("net_margin_usd", "mean"))
    d = (mm.margin - c0.margin).reindex(D.QUADRANTS)
    ax[1].bar([q.replace("_", " ") for q in D.QUADRANTS], d, color=[QCOL[q] for q in D.QUADRANTS])
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("Net margin / visitor: treatment - control ($)")
    ax[1].set_title("Margin impact by quadrant")
    _save(fig, "06_quadrants_truth")


def segment_device_heatmap(res: dict) -> None:
    t = pd.DataFrame(res["segment_device"])
    p = t.pivot(index="audience_segment", columns="device_type", values="rel_lift") * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(p, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Relative lift (%)"})
    ax.set_title("Booking lift by audience x device")
    _save(fig, "07_segment_device_heatmap")


def posteriors(res: dict) -> None:
    g = res["bayesian"]["curves"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(100 * np.array(g["grid"]), g["pdf_control"], color=C_CTRL, label="Blanket modal")
    ax.plot(100 * np.array(g["grid"]), g["pdf_treatment"], color=C_TREAT, label="Segmented popups")
    ax.set_xlabel("Booking CVR (%)"); ax.set_ylabel("Posterior density"); ax.legend()
    ax.set_title("Beta-Binomial posteriors (GPU Monte Carlo, 2M draws)")
    _save(fig, "08_bayesian_posteriors")


def survival(res: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for seg, cv in res["survival"]["by_segment"].items():
        ln, = ax[0].plot(cv["curve_t"], cv["curve_survival"], label=seg.replace("_", " "))
        ax[1].plot(cv["curve_t"], cv["curve_value"], color=ln.get_color())
        ax[1].axvline(cv["recommended_delay_sec"], color=ln.get_color(), ls="--", lw=1)
    ax[0].axvline(35, color="k", ls=":", lw=1); ax[0].legend()
    ax[0].set_xlabel("Seconds on site"); ax[0].set_ylabel("P(still browsing)")
    ax[0].set_title("Discrete-time hazard: survival curves")
    ax[1].set_xlabel("Trigger delay (s)"); ax[1].set_ylabel("Trigger value S(t) x readiness(t)")
    ax[1].set_title("Optimal trigger delay (dashed)")
    _save(fig, "09_survival_trigger_timing")


def bandits(res: dict) -> None:
    b = res["bandits"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name, a in b["algorithms"].items():
        ax.plot(b["rounds_axis"], a["cumulative_regret"], label=name)
    for name, cv in b["static_regret_curves"].items():
        ax.plot(b["rounds_axis"], cv, ls="--", label=name)
    ax.set_xlabel("Round"); ax.set_ylabel("Cumulative regret ($ margin)"); ax.legend(fontsize=8)
    ax.set_title("Contextual bandits: regret vs oracle trigger policy")
    _save(fig, "10_bandit_regret")


def qini(res: dict) -> None:
    ml = res["meta_learners"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name in ("s_xgboost", "t_lightgbm", "x_xgboost", "r_xgboost"):
        ax.plot(ml[name]["qini_curve"]["frac"], ml[name]["qini_curve"]["qini"], label=name)
    ax.plot(ml["s_xgboost"]["qini_curve"]["frac"], ml["s_xgboost"]["qini_curve"]["random"], "k:", label="random")
    ax.set_xlabel("Fraction of visitors targeted"); ax.set_ylabel("Cumulative incremental bookings (per visitor)")
    ax.legend(fontsize=8); ax.set_title("Qini curves (meta-learners, cross-fitted)")
    _save(fig, "11_qini")


def cate_comparison(res: dict) -> None:
    rows = [(k, v["corr_true_cate"], v["pehe"]) for k, v in res["meta_learners"].items()
            if isinstance(v, dict) and "corr_true_cate" in v]
    rows += [(k, v["corr_true_cate"], v["pehe"]) for k, v in res["dml_forests"]["metrics"].items() if k[0] != "_"]
    rows += [(k, v["corr_true_cate"], v["pehe"]) for k, v in res["deep_uplift"].get("metrics", {}).items()
             if isinstance(v, dict) and "corr_true_cate" in v]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([r[0] for r in rows], [r[1] for r in rows], color=C_TREAT)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.005, i, f"{r[1]:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Correlation of predicted vs true CATE"); ax.set_xlim(0, 0.9)
    ax.set_title("Causal ML model comparison")
    _save(fig, "12_cate_comparison")


def quadrant_confusion(res: dict) -> None:
    m = res["quadrants"]["confusion"]["matrix"]
    df = pd.DataFrame(m).T.reindex(index=D.QUADRANTS, columns=D.QUADRANTS)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(df.div(df.sum(1), axis=0) * 100, annot=True, fmt=".0f", cmap="Blues", ax=ax,
                cbar_kws={"label": "% of true class"})
    ax.set_xlabel("Predicted"); ax.set_ylabel("True quadrant")
    ax.set_title("Persuasion quadrants: model vs ground truth")
    _save(fig, "13_quadrant_confusion")


def make_all(df: pd.DataFrame, res: dict) -> None:
    for fn in (lift_breakdown, funnel_guardrails, fieller_vs_naive, variance_reduction, sequential,
               segment_device_heatmap, posteriors, survival, bandits, qini, cate_comparison, quadrant_confusion):
        try:
            fn(res)
        except Exception as e:                                        # plots must not break the benchmark
            log.warning("plot %s skipped: %s", fn.__name__, e)
    if "true_cate" in df:
        quadrants_truth(df)
    log.info("plots written to %s", PLOTS)
