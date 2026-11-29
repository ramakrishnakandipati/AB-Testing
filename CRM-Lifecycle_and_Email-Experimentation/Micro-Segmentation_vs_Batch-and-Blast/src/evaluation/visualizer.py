"""300 DPI analytical plots for the README and dashboard (outputs/plots/NN_*.png).

Design rules (validated palette, see the dataviz skill): one fixed hue per entity everywhere - micro-segment = blue,
batch-and-blast = orange; further series take the next slots in order (aqua, yellow, magenta); hairline solid grid; thin marks;
no dual axes; legends or direct labels on every multi-series chart; every plotted number is also in the README tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("evaluation.visualizer")
PLOTS = ROOT / "outputs" / "plots"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8b8b8"
MICRO, BLAST = BLUE, ORANGE
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#257de0", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647"])
TIER_NAME = {D.WAILEA: "Hotel Wailea (20,000 guests)", D.REVINATE: "Revinate benchmark (100,000 sends)"}
POLICY_COLOR = {"random": MUTED, "blast_generic": BLAST, "linucb": BLUE, "linear_ts": AQUA, "neural": MAGENTA}
POLICY_LABEL = {"random": "Random", "blast_generic": "Blast (generic offer)", "linucb": "LinUCB", "linear_ts": "Linear Thompson",
                "neural": "Neural bandit"}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 9,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-", "axes.titlesize": 10, "axes.titleweight": "semibold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 1.8, "lines.markersize": 5.5})


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("plot %s", name)


def _pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


def _bar_labels(ax, bars, fmt, pad_frac=0.012, fontsize=8) -> None:
    top = ax.get_ylim()[1]
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad_frac * top, fmt(b.get_height()), ha="center", va="bottom",
                fontsize=fontsize, color=INK)


def _short(name: str, n: int = 34) -> str:
    return (name.split(" [")[0])[:n]


# ---------------------------------------------------------------------------------------------------------------
# 01 funnel rates
# ---------------------------------------------------------------------------------------------------------------
def p01_funnel(df, res):
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    for r, tier in enumerate([D.REVINATE, D.WAILEA]):
        a = res["arms"][tier]
        pk = "conversion_rate" if tier == D.REVINATE else "repeat_rate"
        items = [("Open rate", "open_rate", 2), ("Click-through rate", "ctr", 2),
                 ("Conversion rate" if tier == D.REVINATE else "Repeat-guest rate", pk, 2), ("Unsubscribe rate", "unsub_rate", 2)]
        for c, (title, key, dec) in enumerate(items):
            ax = axes[r, c]
            vals = [a["control"][key], a["treatment"][key]]
            bars = ax.bar([0, 1], vals, width=0.58, color=[BLAST, MICRO], edgecolor="white", linewidth=1.5)
            ax.set_ylim(0, max(vals) * 1.28)
            ax.set_xticks([0, 1], ["Batch-and-\nblast", "Micro-\nsegment"], fontsize=8.5)
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            _bar_labels(ax, bars, lambda v, d=dec: _pct(v, d), fontsize=9)
            ratio = vals[1] / vals[0]
            ax.set_title(f"{title}\n", fontsize=9.5)
            ax.text(0.0, 1.0, f"{ratio:.2f}x" if ratio >= 1 else f"{(1 - ratio) * 100:.0f}% lower", transform=ax.transAxes, fontsize=8.5,
                    color=INK2, va="bottom")
        axes[r, 0].set_ylabel(TIER_NAME[tier], fontsize=8.5, labelpad=8)
    fig.legend(handles=[Patch(color=BLAST, label="Batch-and-blast (50,000+ recipients)"), Patch(color=MICRO, label="Behavioural micro-segment (<5,000 contacts)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=2.2)
    _save(fig, "01_engagement_funnel.png")


# ---------------------------------------------------------------------------------------------------------------
# 02 audience size vs CTR
# ---------------------------------------------------------------------------------------------------------------
def p02_size_vs_ctr(df, res):
    """Paired view: each cohort's micro-campaign CTR next to the CTR of ITS OWN look-alike guests who got the blast.  Comparing
    inside a cohort removes cohort composition, which confounds any raw 'CTR vs audience size' comparison."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    coh = pd.DataFrame(res["cohorts"])
    cap = res["config"]["micro_cap"]
    ax.axvspan(300, cap, color=BLUE, alpha=0.05, lw=0)
    ax.axvline(cap, color=INK2, lw=0.9)
    ymax = float(max(coh.ctr_treatment.max(), coh.ctr_control.max())) * 1.10
    ax.text(cap * 1.05, ymax * 0.985, "5,000-contact cap", color=INK2, fontsize=8.5, va="top")
    mk = {D.REVINATE: "o", D.WAILEA: "s"}
    for _, r in coh.iterrows():
        ax.plot([r.audience_size] * 2, [r.ctr_control, r.ctr_treatment], color=AXIS, lw=1.0, zorder=1)
    for tier in (D.REVINATE, D.WAILEA):
        c = coh[coh.property_cohort == tier]
        ax.scatter(c.audience_size, c.ctr_control, s=30, marker=mk[tier], color=BLAST, edgecolor="white", linewidth=1.2, zorder=3)
        ax.scatter(c.audience_size, c.ctr_treatment, s=46, marker=mk[tier], color=MICRO, edgecolor="white", linewidth=1.5, zorder=4)
    sb = pd.DataFrame(res["size_bands"])
    for tier in (D.REVINATE, D.WAILEA):
        b = sb[(sb.property_cohort == tier) & sb.size_band.isin(["50k-75k", "75k+"])]
        ax.scatter(b.mean_audience_size, b.ctr, s=80, marker=mk[tier], color=BLAST, edgecolor=INK, linewidth=0.9, zorder=3)
    ax.text(70000, ymax * 0.2, "Blast arm,\n50,000+ audiences\n(all archetypes)", ha="center", fontsize=8.3, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(300, 200000)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("Micro-campaign audience size (contacts, log scale)")
    ax.set_ylabel("Click-through rate")
    wins, ties = int((coh.ctr_treatment > coh.ctr_control).sum()), int((coh.ctr_treatment == coh.ctr_control).sum())
    ax.set_title(f"Within every cohort the personalised send out-clicks its own blast look-alikes ({wins} of {len(coh)}; {ties} tie)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MICRO, label="Micro-segment campaign"),
                       Line2D([], [], marker="o", ls="", color=BLAST, label="Same cohort's look-alikes who got the blast"),
                       Line2D([], [], marker="o", ls="", color=INK2, markerfacecolor="white", label="circle = Revinate"),
                       Line2D([], [], marker="s", ls="", color=INK2, markerfacecolor="white", label="square = Hotel Wailea")],
              loc="upper right", fontsize=8.5, bbox_to_anchor=(1.0, 0.93))
    fig.text(0.5, -0.02, "Bottom dots are Lapsed Value Seekers / Deal Hunters cohorts: personalisation helps them, but they remain poor click targets.",
             ha="center", fontsize=8, color=INK2)
    _save(fig, "02_audience_size_vs_ctr.png")


# ---------------------------------------------------------------------------------------------------------------
# 03 ratio intervals ; 04 posteriors
# ---------------------------------------------------------------------------------------------------------------
def p03_ratio_intervals(df, res):
    fq, bb = res["frequentist_tests"]["tiers"], res["bayesian"]["tiers"]
    rows = [("Revinate open rate", D.REVINATE, "open_rate", "open_rate", None), ("Revinate CTR", D.REVINATE, "ctr", "ctr", None),
            ("Revinate conversion (claim: 10x)", D.REVINATE, "conversion_rate", "primary_rate", 10.0),
            ("Wailea open rate", D.WAILEA, "open_rate", "open_rate", None), ("Wailea CTR", D.WAILEA, "ctr", "ctr", None),
            ("Wailea repeat guests (claim: 2x)", D.WAILEA, "repeat_rate", "primary_rate", 2.0)]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for i, (lab, tier, fk, bk, claim) in enumerate(rows[::-1]):
        f, b = fq[tier]["metrics"][fk], bb[tier]["metrics"][bk]
        ax.plot(f["ratio_ci_fieller"], [i + 0.14] * 2, color=BLUE, lw=3.2, solid_capstyle="round")
        ax.plot(b["ratio_hdi"], [i - 0.14] * 2, color=AQUA, lw=3.2, solid_capstyle="round")
        ax.scatter([f["ratio"]], [i + 0.14], color=BLUE, s=34, zorder=3, edgecolor="white", linewidth=1.2)
        ax.scatter([b["ratio_mean"]], [i - 0.14], color=AQUA, s=34, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(f["ratio_ci_fieller"][1] * 1.06, i + 0.14, f"{f['ratio']:.2f}x  [{f['ratio_ci_fieller'][0]:.2f}, {f['ratio_ci_fieller'][1]:.2f}]",
                va="center", fontsize=8.3, color=INK)
        if claim:
            ax.plot([claim, claim], [i - 0.42, i + 0.42], color=INK2, lw=1.0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xscale("log")
    ax.set_xlim(1.5, 40)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}x")
    ax.set_xticks([2, 3, 5, 8, 10, 15, 25])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}x")
    ax.xaxis.set_minor_formatter(lambda v, _: "")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Treatment / control ratio (log scale); vertical rules mark the benchmark claims")
    ax.set_title("How well the ratio claims are pinned down")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=3, label="Frequentist 95% Fieller CI"),
                       Line2D([], [], color=AQUA, lw=3, label="Bayesian 95% HDI (Beta-Binomial)")], loc="lower right")
    _save(fig, "03_ratio_intervals.png")


def p04_posteriors(df, res):
    bb = res["bayesian"]["tiers"]
    panels = [("Revinate CTR", D.REVINATE, "ctr"), ("Revinate conversion", D.REVINATE, "primary_rate"), ("Wailea repeat-guest rate", D.WAILEA, "primary_rate")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, (title, tier, key) in zip(axes, panels):
        m = bb[tier]["metrics"][key]
        x = np.array(m["curve"]["x"])
        for k, col in (("control", BLAST), ("treatment", MICRO)):
            y = np.array(m["curve"][k])
            ax.fill_between(x, y, color=col, alpha=0.18, lw=0)
            ax.plot(x, y, color=col)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.1f}%")
        ax.set_title(title)
        ax.text(0.98, 0.95, f"P(treatment > blast) = {m['p_treatment_gt_control']:.3f}\nratio {m['ratio_mean']:.2f}x, 95% HDI [{m['ratio_hdi'][0]:.2f}, {m['ratio_hdi'][1]:.2f}]",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    fig.legend(handles=[Patch(color=BLAST, alpha=0.8, label="Batch-and-blast posterior"), Patch(color=MICRO, alpha=0.8, label="Micro-segment posterior")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "04_beta_binomial_posteriors.png")


# ---------------------------------------------------------------------------------------------------------------
# 05-07 segmentation
# ---------------------------------------------------------------------------------------------------------------
def p05_segment_sizes(df, res):
    seg, cap = res["segmentation"]["tiers"], res["config"]["micro_cap"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [8, 28]})
    for ax, tier in zip(axes, [D.WAILEA, D.REVINATE]):
        s = sorted(seg[tier]["segments"], key=lambda r: -r["size"])
        ax.bar(range(len(s)), [r["size"] for r in s], width=0.7, color=BLUE, edgecolor="white", linewidth=1.2)
        ax.axhline(cap, color=INK2, lw=1.0)
        ax.text(len(s) - 0.5, cap + 80, "5,000 cap", ha="right", fontsize=8.5, color=INK2)
        ax.set_ylim(0, 5600)
        ax.set_xticks(range(len(s)), [r["segment_id"].split("-")[1] for r in s], rotation=90, fontsize=7.5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{TIER_NAME[tier]}: {len(s)} segments, largest {max(r['size'] for r in s):,}")
    axes[0].set_ylabel("Guests per segment")
    fig.tight_layout()
    _save(fig, "05_segment_sizes_vs_cap.png")


def p06_segmentation_methods(df, res):
    seg = res["segmentation"]["tiers"]
    names = {"kmeans_gpu": "K-Means\n(GPU)", "gmm_gpu": "GMM\n(GPU)", "hdbscan": "HDBSCAN", "dec_autoencoder": "Deep embedded\nclustering"}
    metrics = [("silhouette", "Silhouette (higher = better)"), ("davies_bouldin", "Davies-Bouldin (lower = better)"),
               ("archetype_purity", "Purity vs latent archetype (audit only)")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for r, tier in enumerate([D.WAILEA, D.REVINATE]):
        best = seg[tier]["best_method"]
        for c, (key, title) in enumerate(metrics):
            ax = axes[r, c]
            ms = list(names)
            vals = [seg[tier]["methods"][m][key] for m in ms]
            bars = ax.bar(range(4), vals, width=0.6, color=[BLUE if m == best else MUTED for m in ms], edgecolor="white", linewidth=1.5)
            ax.set_ylim(0, max(vals) * 1.25)
            ax.set_xticks(range(4), [names[m] for m in ms], fontsize=7.8)
            ax.grid(axis="x", visible=False)
            _bar_labels(ax, bars, lambda v: f"{v:.2f}", fontsize=8.3)
            ax.set_title(title if r == 0 else "", fontsize=9)
        axes[r, 0].set_ylabel(TIER_NAME[tier].split(" (")[0], fontsize=9)
    fig.legend(handles=[Patch(color=BLUE, label="Selected segmenter (unsupervised criteria; ties go to K-Means)"), Patch(color=MUTED, label="Other methods")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=2.0)
    _save(fig, "06_segmentation_methods.png")


def p07_segment_profiles(df, res):
    seg = pd.DataFrame(res["segmentation"]["tiers"][D.WAILEA]["segments"]).sort_values("size", ascending=False)
    cols = [("recency_days", "Days since\nlast stay"), ("past_stays", "Past\nstays"), ("room_spend_usd", "Room\nspend $"), ("spa_share", "Spa\nshare"),
            ("dining_share", "Dining\nshare"), ("cabana_share", "Cabana\nshare"), ("lead_time_days", "Lead time\n(days)"),
            ("engagement", "Engage-\nment"), ("contacts_30d", "Contacts\n30d")]
    raw = seg[[c for c, _ in cols]].to_numpy(float)
    z = (raw - raw.mean(0)) / np.where(raw.std(0) < 1e-9, 1, raw.std(0))
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    im = ax.imshow(z, cmap=DIV, vmin=-2.2, vmax=2.2, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = raw[i, j]
            txt = f"{v:,.0f}" if cols[j][0] in ("recency_days", "room_spend_usd", "lead_time_days") else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, color=INK)
    ax.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=8)
    ax.set_yticks(range(len(seg)), [f"{r.segment_id}  {_short(r['name'], 46)}  (n={r['size']:,})" for _, r in seg.iterrows()], fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("z-score across segments", fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Hotel Wailea micro-segments: behavioural profile (cell = raw value, colour = z-score)")
    _save(fig, "07_segment_profiles.png")


# ---------------------------------------------------------------------------------------------------------------
# 08 variance reduction ; 09 sequential ; 10 multiplicity
# ---------------------------------------------------------------------------------------------------------------
def p08_variance_reduction(df, res):
    vr = res["variance_reduction"]["tiers"]
    names = [("opened", "Open"), ("clicked", "Click"), ("primary", "Conversion /\nrepeat"), ("unsubscribed", "Unsubscribe"), ("net_revenue_per_contact", "Net revenue\nper contact")]
    meth = [("cuped", "CUPED (engagement, prior repeat rate)", BLUE), ("cupac", "CUPAC (XGBoost-GPU control variate)", ORANGE), ("cupac_plus_cuped", "CUPAC + CUPED", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, tier in zip(axes, [D.WAILEA, D.REVINATE]):
        for k, (m, _, col) in enumerate(meth):
            v = [vr[tier][n][m]["variance_reduction_pct"] for n, _ in names]
            ax.bar(np.arange(len(names)) + (k - 1) * 0.27, v, width=0.25, color=col, edgecolor="white", linewidth=1.2)
        ax.set_xticks(range(len(names)), [n[1] for n in names], fontsize=8.3)
        ax.grid(axis="x", visible=False)
        ax.set_title(TIER_NAME[tier])
    axes[0].set_ylabel("Variance reduction vs unadjusted (%)")
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in meth], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "08_variance_reduction.png")


def p09_sequential(df, res):
    sq = res["sequential"]["tiers"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
    m = sq[D.REVINATE]["monitor"]["primary"]
    ax = axes[0]
    zabs = np.abs(m["z"])
    ax.plot(m["days"], zabs, color=BLUE, marker="o", ms=3.5)
    ax.plot(m["days"], m["obf_bound"], color=ORANGE)
    ax.axhline(1.96, color=INK2, lw=0.9)
    ax.set_yscale("log")
    ax.set_ylim(1.5, 45)
    ax.set_yticks([2, 3, 5, 10, 20, 40], ["2", "3", "5", "10", "20", "40"])
    ax.yaxis.set_minor_formatter(lambda v, _: "")
    ax.text(m["days"][-1], zabs[-1] * 1.12, "|z| (conversion)", ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.text(m["days"][9], m["obf_bound"][9] * 1.1, "O'Brien-Fleming boundary", ha="left", va="bottom", fontsize=8.5, color=INK)
    ax.text(m["days"][0], 1.75, "naive 1.96 (inflates false positives)", ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xlabel("Send day (look)")
    ax.set_title("Revinate conversion: z at each look")
    ax = axes[1]
    mon = sq[D.REVINATE]["monitor"]
    for (k, lab), col in zip([("open", "Open"), ("ctr", "CTR"), ("primary", "Conversion"), ("unsub", "Unsubscribe")], [BLUE, ORANGE, AQUA, YELLOW]):
        ev = np.minimum(-np.log10(np.clip(mon[k]["p_always_valid"], 1e-300, 1)), 300)   # exact p = 0 is drawn at the cap
        ax.plot(mon[k]["days"], ev, color=col, label=lab)
    ax.axhline(-np.log10(0.05), color=INK2, lw=0.9)
    ax.text(21, -np.log10(0.05) + 6, "alpha = 0.05", ha="right", fontsize=8, color=INK2)
    ax.set_ylim(0, 330)
    ax.set_xlabel("Send day (look)")
    ax.set_ylabel("Evidence: -log10 always-valid p (capped at 300)")
    ax.set_title("mSPRT evidence against 'no effect' (Revinate)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8)
    ax = axes[2]
    cats = [("Revinate open", D.REVINATE, "open"), ("Revinate CTR", D.REVINATE, "ctr"), ("Wailea open", D.WAILEA, "open"), ("Wailea CTR", D.WAILEA, "ctr")]
    meths = [("fixed_horizon_fpr", "Fixed horizon (one look)", MUTED), ("naive_peeking_fpr", "Naive peeking (every look)", ORANGE),
             ("obf_fpr", "O'Brien-Fleming", BLUE), ("msprt_fpr", "mSPRT", AQUA)]
    for k, (key, lab, col) in enumerate(meths):
        ax.bar(np.arange(len(cats)) + (k - 1.5) * 0.2, [sq[t]["aa"][mm][key] for _, t, mm in cats], width=0.18, color=col, edgecolor="white", linewidth=1.0)
    ax.axhline(0.05, color=INK2, lw=0.9)
    ax.set_xticks(range(len(cats)), [c[0] for c in cats], fontsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.grid(axis="x", visible=False)
    ax.set_title("A/A false-positive rate when monitored daily")
    ax.set_ylim(0, 0.37)
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in meths], loc="upper center", ncol=2, fontsize=7.6)
    fig.tight_layout()
    _save(fig, "09_sequential_monitoring.png")


def p10_multiplicity(df, res):
    mt = res["multiple_testing"]["tiers"][D.REVINATE]
    procs = [("raw", "Raw p < 0.05", MUTED), ("bonferroni", "Bonferroni", ORANGE), ("holm", "Holm", YELLOW), ("bh", "Benjamini-Hochberg", BLUE), ("e_bh", "e-BH (e-values)", AQUA)]
    mets = [("open", "Open"), ("ctr", "CTR"), ("primary", "Conversion"), ("unsub", "Unsubscribe")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    for k, (p, lab, col) in enumerate(procs):
        ax.bar(np.arange(len(mets)) + (k - 2) * 0.16, [mt["summary"][m][p] for m, _ in mets], width=0.15, color=col, edgecolor="white", linewidth=1.0)
    ax.axhline(mt["summary"]["open"]["n_tests"], color=INK2, lw=0.9)
    ax.text(3.45, mt["summary"]["open"]["n_tests"] + 0.4, f"{mt['summary']['open']['n_tests']} micro-campaigns", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(mets)), [m[1] for m in mets])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Micro-campaigns with a significant lift")
    ax.set_title("Revinate: discoveries by procedure")
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in procs], loc="lower left", fontsize=7.8, ncol=2)
    ax = axes[1]
    pany = [np.mean([mt["null_study"][m][p]["p_any_false_rejection"] for m, _ in mets]) for p, _, _ in procs]
    bars = ax.bar(range(len(procs)), pany, width=0.6, color=[c for _, _, c in procs], edgecolor="white", linewidth=1.2)
    ax.axhline(0.05, color=INK2, lw=0.9)
    ax.text(len(procs) - 0.5, 0.062, "alpha = 0.05", ha="right", fontsize=8, color=INK2)
    ax.set_ylim(0, max(pany) * 1.2)
    ax.set_xticks(range(len(procs)), ["Raw", "Bonf.", "Holm", "BH", "e-BH"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.grid(axis="x", visible=False)
    _bar_labels(ax, bars, lambda v: f"{100 * v:.1f}%", fontsize=8.3)
    ax.set_title("Null study: P(any false discovery)")
    fig.tight_layout()
    _save(fig, "10_multiple_testing.png")


# ---------------------------------------------------------------------------------------------------------------
# 11 hierarchical
# ---------------------------------------------------------------------------------------------------------------
def p11_hierarchical(df, res):
    hc = res["bayesian_hierarchical"]["tiers"][D.REVINATE]
    c = pd.DataFrame(hc["primary_rate"]["cohorts"]).sort_values("audience_size")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    for _, r in c.iterrows():
        ax.plot([r.audience_size] * 2, [r.ratio_no_pooling, r.ratio_hierarchical], color=AXIS, lw=0.9, zorder=1)
    ax.scatter(c.audience_size, c.ratio_no_pooling, color=BLAST, s=36, edgecolor="white", linewidth=1.2, zorder=3, label="No pooling (raw cohort ratio)")
    ax.scatter(c.audience_size, c.ratio_hierarchical, color=MICRO, s=36, edgecolor="white", linewidth=1.2, zorder=4, label="Hierarchical (partial pooling)")
    ax.scatter(c.audience_size, c.ratio_truth, color=INK, marker="D", s=20, zorder=5, label="True cohort ratio (simulator)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}x")
    ax.set_xticks([500, 1000, 2000, 4000])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_minor_formatter(lambda v, _: "")
    ax.set_xlabel("Micro-campaign audience size (contacts)")
    ax.set_ylabel("Conversion ratio vs blast (micro / blast)")
    ax.set_title("Revinate conversion: small cohorts are shrunk toward the global lift")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
    ax = axes[1]
    rm = [(k, lab) for k, lab in (("open_rate", "Open"), ("primary_rate", "Conversion"), ("unsub_rate", "Unsubscribe"))]
    meth = [("no_pooling", "No pooling", BLAST), ("complete_pooling", "Complete pooling", AQUA), ("hierarchical", "Hierarchical", BLUE)]
    for k, (mk, lab, col) in enumerate(meth):
        ax.bar(np.arange(len(rm)) + (k - 1) * 0.26, [hc[m]["rmse_vs_truth"]["small_cohorts"][mk] for m, _ in rm], width=0.24, color=col, edgecolor="white", linewidth=1.0)
    ax.set_xticks(range(len(rm)), [r[1] for r in rm])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("RMSE of log ratio (smallest third of cohorts)")
    ax.set_title("Error vs truth, small cohorts")
    ax.legend(handles=[Patch(color=col, label=lab) for _, lab, col in meth], loc="upper right", fontsize=8)
    fig.tight_layout()
    _save(fig, "11_hierarchical_pooling.png")


# ---------------------------------------------------------------------------------------------------------------
# 12 bandits ; 13 hazard ; 14 survival timing
# ---------------------------------------------------------------------------------------------------------------
def p12_bandits(df, res):
    bd = res["bandits"]["tiers"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, tier in zip(axes, [D.WAILEA, D.REVINATE]):
        for name, p in bd[tier]["policies"].items():
            x, y = p["regret_curve"]["round"], p["regret_curve"]["cumulative_regret"]
            ax.plot(x, y, color=POLICY_COLOR[name], label=POLICY_LABEL[name])
        ax.set_xlabel("Rounds (guests routed)")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
        ax.set_title(TIER_NAME[tier])
        hv = bd[tier]["holdout_value"]
        ax.text(0.02, 0.97, f"Holdout value capture: " + ", ".join(
            f"{POLICY_LABEL[n].split(' ')[0]} {bd[tier]['policies'][n]['holdout_value_capture']:.0%}" for n in ("linucb", "linear_ts", "neural")),
            transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    axes[0].set_ylabel("Cumulative expected regret")
    axes[0].legend(loc="center left", bbox_to_anchor=(0.02, 0.62), fontsize=8.3)
    fig.tight_layout()
    _save(fig, "12_bandit_regret.png")


def p13_hazards(df, res):
    sv = res["survival"]
    haz, ends = sv["cohort_hazard_curves"], np.array(sv["interval_ends"])
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17"]
    for (cid, h), col in zip(haz.items(), cols):
        ax.plot(ends - sv["interval_days"] / 2, np.array(h["hazard"]), color=col, label=_short(h["name"], 40))
    ax.set_xlabel("Days after campaign start")
    ax.set_ylabel("Predicted repeat-booking hazard per 15-day interval")
    ax.set_title("Each micro-segment re-books in its own window - the hazard peak sets the send day")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.01, 1.0))
    _save(fig, "13_cohort_hazard_curves.png")


def p14_survival_timing(df, res):
    sv = res["survival"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    km = sv["km_curves"]
    g = np.array(km["grid"])
    ax.plot(g, 1 - np.array(km["blast"]), color=BLAST, label="Batch-and-blast (observed)")
    ax.plot(g, 1 - np.array(km["micro_segment"]), color=MICRO, label="Micro-segment (observed)")
    ax.plot(km["pred_grid"], 1 - np.array(km["pred_blast"]), color=BLAST, lw=0.9, ls=(0, (1, 1.5)), label="Model prediction")
    ax.plot(km["pred_grid"], 1 - np.array(km["pred_micro_segment"]), color=MICRO, lw=0.9, ls=(0, (1, 1.5)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.set_xlabel("Days after campaign start")
    ax.set_ylabel("Share of guests who have re-booked")
    ax.set_title(f"Hotel Wailea cumulative repeat bookings (HR {sv['cox_gpu']['arm_hazard_ratio_all']:.2f}, C-index {sv['cox_gpu']['c_index_test']:.2f})")
    ax.legend(loc="upper left", fontsize=8.3)
    ax = axes[1]
    h = sv["timing"]["hit_rate"]["all"]
    order = [("model_timed", "Model-timed\n(hazard peak)", BLUE), ("fixed_day_30", "Fixed day-30\nschedule", BLAST), ("random", "Random\ntiming", MUTED), ("oracle", "Oracle\n(true window)", INK2)]
    bars = ax.bar(range(4), [h[k] for k, _, _ in order], width=0.6, color=[c for _, _, c in order], edgecolor="white", linewidth=1.5)
    ax.set_xticks(range(4), [o[1] for o in order], fontsize=8.2)
    ax.set_ylim(0, max(h[k] for k, _, _ in order) * 1.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.grid(axis="x", visible=False)
    _bar_labels(ax, bars, lambda v: f"{100 * v:.1f}%", fontsize=8.5)
    ax.set_title(f"Re-bookings inside the {sv['timing']['response_window_days']}-day window after the send")
    fig.tight_layout()
    _save(fig, "14_survival_timing.png")


# ---------------------------------------------------------------------------------------------------------------
# 15-18 causal ML
# ---------------------------------------------------------------------------------------------------------------
def p15_qini(df, res):
    ml = res["meta_learners"]["tiers"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    colors = {"s_xgb": BLUE, "t_xgb": ORANGE, "x_xgb": AQUA, "t_cat": MAGENTA, "x_lgbm": YELLOW, "r_xgb": "#008a17", "t_lgbm": "#6a4ce2"}
    labels = {"s_xgb": "S-learner (XGBoost GPU)", "t_xgb": "T-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)", "t_cat": "T-learner (CatBoost GPU)",
              "x_lgbm": "X-learner (LightGBM)", "r_xgb": "R-learner", "t_lgbm": "T-learner (LightGBM)"}
    for ax, tier in zip(axes, [D.WAILEA, D.REVINATE]):
        cur = ml[tier]["curves"]
        end = None
        for k, c in cur.items():
            ax.plot(np.array(c["frac"]) * 100, np.array(c["qini"]) * 1000, color=colors.get(k, INK2), label=labels.get(k, k) + (" (best)" if k == ml[tier]["best_by_qini"] else ""))
            end = (c["qini"][-1] * 1000)
        ax.plot([0, 100], [0, end], color=MUTED, lw=1.0, label="Random targeting")
        ax.set_xlabel("Share of guests targeted, highest predicted uplift first (%)")
        ax.set_title(TIER_NAME[tier])
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Incremental bookings per 1,000 guests (Qini)")
    fig.tight_layout()
    _save(fig, "15_qini_curves.png")


def p16_cate_comparison(df, res):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4))
    nice = {"s_xgb": "S-learner (XGB)", "t_xgb": "T-learner (XGB)", "x_xgb": "X-learner (XGB)", "r_xgb": "R-learner (XGB)", "t_cat": "T-learner (CatBoost)",
            "t_lgbm": "T-learner (LightGBM)", "x_lgbm": "X-learner (LightGBM)", "dml_linear": "LinearDML (EconML)", "dml_forest": "CausalForestDML (EconML)",
            "tarnet": "TARNet (PyTorch)", "dragonnet": "DragonNet (PyTorch)"}
    for r, tier in enumerate([D.WAILEA, D.REVINATE]):
        allm = {**res["meta_learners"]["tiers"][tier]["learners"], **res["dml_forests"]["tiers"][tier], **res["deep_uplift"]["tiers"][tier]}
        allm = {k: v for k, v in allm.items() if k in nice}
        for c, (key, title, asc) in enumerate([("qini_coef", "Qini coefficient (higher = better)", False), ("rmse", "CATE RMSE vs true effect (lower = better)", True)]):
            ax = axes[r, c]
            ks = sorted(allm, key=lambda k: allm[k][key], reverse=not asc)[::-1]
            vals = [allm[k][key] for k in ks]
            best = ks[-1]
            ax.barh(range(len(ks)), vals, height=0.62, color=[BLUE if k == best else "#8fbaf0" for k in ks], edgecolor="white", linewidth=1.2)
            ax.set_yticks(range(len(ks)), [nice[k] for k in ks], fontsize=8.3)
            for i, v in enumerate(vals):
                ax.text(v + max(vals) * 0.012, i, f"{v:.4f}", va="center", fontsize=7.8, color=INK)
            ax.set_xlim(0, max(vals) * 1.18)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{TIER_NAME[tier].split(' (')[0]} - {title}" if c == 0 else title, fontsize=9.3)
    fig.tight_layout(h_pad=2.0)
    _save(fig, "16_cate_model_comparison.png")


def p17_quadrants(df, res):
    fp = res["fatigue_policy"]["tiers"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    for ax, tier in zip(axes, [D.WAILEA, D.REVINATE]):
        cm = fp[tier]["quadrant_confusion"]
        m = np.array(cm["matrix"], float)
        share = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{int(m[i, j]):,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else INK)
        lab = [q.replace("_", " ") for q in cm["labels"]]
        ax.set_xticks(range(4), lab, fontsize=8, rotation=20)
        ax.set_yticks(range(4), lab, fontsize=8)
        ax.set_xlabel("Predicted quadrant")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{TIER_NAME[tier].split(' (')[0]}: accuracy {cm['accuracy']:.0%}")
    axes[0].set_ylabel("True quadrant (simulator)")
    fig.tight_layout()
    _save(fig, "17_persuasion_quadrants.png")


def p18_fatigue_policy(df, res):
    fp = res["fatigue_policy"]["tiers"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4), gridspec_kw={"width_ratios": [3, 2]})
    lab = {"micro_segment_for_all": "Micro-segment for everyone", "uplift_top30pct": "Top 30% by uplift", "uplift_positive": "Uplift > 0",
           "persuadables_only": "Persuadables only", "fatigue_aware_net_value": "Fatigue-aware (net value > 0)", "oracle_net_value": "Oracle (true effects)"}
    for r, tier in enumerate([D.WAILEA, D.REVINATE]):
        pol = fp[tier]["policies"]
        ax = axes[r, 0]
        ks = list(lab)[::-1]
        v = [pol[k]["value_capture_vs_oracle"] * 100 for k in ks]
        ax.barh(range(len(ks)), v, height=0.62, color=[BLUE if k == "fatigue_aware_net_value" else "#8fbaf0" for k in ks], edgecolor="white", linewidth=1.2)
        for i, (k, x) in enumerate(zip(ks, v)):
            ax.text(x + 1, i, f"{x:.1f}%  |  contacts {pol[k]['contact_share']:.0%}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(ks)), [lab[k] for k in ks], fontsize=8.3)
        ax.set_xlim(0, 150)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net value captured vs oracle (default blast = 0%)" if r == 1 else "")
        ax.set_title(TIER_NAME[tier])
        ax = axes[r, 1]
        s = pd.DataFrame(fp[tier]["ltv_sensitivity"])
        ax.plot(s.ltv_multiplier, s.gain_vs_send_all_per_1000, color=BLUE, marker="o", label="Fatigue-aware policy (estimated)")
        ax.plot(s.ltv_multiplier, s.oracle_gain_vs_send_all_per_1000, color=AQUA, marker="o", label="Oracle (true effects)")
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_xscale("log")
        ax.set_xticks(s.ltv_multiplier, [f"{m}x" for m in s.ltv_multiplier])
        ax.xaxis.set_minor_formatter(lambda v, _: "")
        ax.set_xlabel("Cost of an unsubscribe (x assumed LTV)" if r == 1 else "")
        ax.set_ylabel("USD per 1,000 guests vs send-all")
        ax.set_title("Does suppressing sleeping dogs pay?", fontsize=9.5)
        ax.legend(loc="center right" if tier == D.WAILEA else "upper left", fontsize=8)
        if tier == D.WAILEA:
            base = pol["micro_segment_for_all"]["net_value_per_1000_usd"]
            ax.text(0.98, 0.04, f"Oracle suppresses ~0% of guests; the estimated policy's\nloss is <0.5% of the ${base:,.0f} per 1,000 at stake", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.8, color=INK2)
    fig.tight_layout(h_pad=2.0)
    _save(fig, "18_fatigue_policy.png")


PLOT_FUNCS = [p01_funnel, p02_size_vs_ctr, p03_ratio_intervals, p04_posteriors, p05_segment_sizes, p06_segmentation_methods, p07_segment_profiles,
              p08_variance_reduction, p09_sequential, p10_multiplicity, p11_hierarchical, p12_bandits, p13_hazards, p14_survival_timing,
              p15_qini, p16_cate_comparison, p17_quadrants, p18_fatigue_policy]


def make_all(df: pd.DataFrame, res: dict) -> list[str]:
    style()
    ok = []
    for f in PLOT_FUNCS:
        try:
            f(df, res)
            ok.append(f.__name__)
        except Exception as e:                                                  # one bad plot must not stop the rest
            log.error("plot %s failed: %s", f.__name__, e)
            import traceback
            traceback.print_exc()
    return ok


if __name__ == "__main__":
    import json
    r = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    d = pd.read_parquet(ROOT / "data" / "crm_sends.parquet")
    print(len(make_all(d, r)), "of", len(PLOT_FUNCS), "plots written")
