"""300 DPI analytical plots for the README and dashboard (outputs/plots/NN_*.png).

Design rules (validated palette, see the dataviz skill): one fixed hue per entity everywhere - intent-aligned STO = blue, the Thursday-10:00
batch = orange, the behavioural trigger = aqua, randomised exploration slots = grey; hairline solid grid; thin marks; no dual axes; direct labels
on every multi-series chart; every plotted number is also in the README tables.  All data are SIMULATED.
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
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("evaluation.visualizer")
PLOTS = ROOT / "outputs" / "plots"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#b8b8b8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STO, BATCH, TRIG = BLUE, ORANGE, AQUA
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#e6f0fc", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#257de0", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647"])
SNAME = {D.LEISURE: "Leisure Stay Offers", D.FNB: "F&B and Spa local offers", D.TRIGGER: "Booking-recovery trigger"}
PEAK_LABEL = {D.LEISURE: "Wednesday", D.FNB: "Tue + Wed", D.TRIGGER: "Trigger <= 1h"}
SHORT_DAY = [d[:3] for d in D.DAYS]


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


def _bar_labels(ax, bars, fmt, fontsize=8) -> None:
    top = ax.get_ylim()[1]
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012 * top, fmt(b.get_height()), ha="center", va="bottom", fontsize=fontsize, color=INK)


def _day_df(res: dict, s: str) -> pd.DataFrame:
    return pd.DataFrame(res["day_tables"][s]).set_index("day").reindex(D.DAYS)


# ---------------------------------------------------------------------------------------------------------------
# 01-02 day-of-week surfaces
# ---------------------------------------------------------------------------------------------------------------
def p01_day_of_week(res: dict, s: str, name: str, ctor_line: float | None = None) -> None:
    dt = _day_df(res, s)
    c = res["arms"][s]["control"]
    best = dt.open_rate.idxmax() if s == D.LEISURE else None
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    for ax, (col, ttl, ctl, fmt) in zip(axes, (("open_rate", "Open rate", c["open_rate"], lambda v: _pct(v, 1)), ("ctor", "CTOR (clicks / opens)", c["ctor"], lambda v: _pct(v, 1)),
                                               ("rpe_usd", "Revenue per email (RPE)", c["rpe_usd"], lambda v: f"${v:.2f}"))):
        peak = dt[col].nlargest(2 if s == D.FNB else 1).index
        bars = ax.bar(range(7), dt[col].to_numpy(), width=0.64, color=[STO if d in peak else GREY for d in D.DAYS], edgecolor="white", linewidth=1.2)
        ax.axhline(ctl, color=BATCH, lw=1.4, ls="--")
        ax.text(6.45, ctl, f" Thu 10:00\n batch {fmt(ctl)}", color=BATCH, fontsize=8, va="center", ha="left")
        if col == "ctor" and ctor_line:
            ax.axhline(ctor_line, color=INK2, lw=0.9, ls=":")
            ax.text(-0.45, ctor_line, "12%", fontsize=7.5, color=INK2, va="bottom")
        ax.set_ylim(0, dt[col].max() * 1.24)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}") if col == "rpe_usd" else PercentFormatter(1.0, decimals=0))
        ax.set_xticks(range(7), SHORT_DAY)
        ax.set_title(ttl)
        _bar_labels(ax, bars, fmt, 7.5)
        ax.set_xlim(-0.6, 8.3)
    fig.suptitle(f"{SNAME[s]}: send day of week (randomised slots, all dayparts pooled; blue = aligned peak, orange line = uniform Thursday 10:00 batch)",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold", y=1.02)
    _save(fig, name)


def p03_daypart_heatmaps(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), gridspec_kw={"wspace": 0.28})
    im = None
    for ax, s in zip(axes, (D.LEISURE, D.FNB)):
        sl = pd.DataFrame(res["slot_tables"][s])
        m = sl.pivot(index="day", columns="daypart", values="open_rate").reindex(D.DAYS)[D.DAYPARTS]
        im = ax.imshow(m.to_numpy(), cmap=SEQ, aspect="auto", vmin=0.10, vmax=0.30)
        ax.set_xticks(range(4), [f"{p}\n{h}" for p, h in zip(D.DAYPARTS, ("06-10", "11-15", "16-20", "21-05"))])
        ax.set_yticks(range(7), D.DAYS)
        ax.grid(False)
        for i in range(7):
            for j in range(4):
                v = m.iloc[i, j]
                ax.text(j, i, _pct(v, 1), ha="center", va="center", fontsize=8, color="white" if v > 0.21 else INK)
        ax.add_patch(plt.Rectangle((-0.5, 3 - 0.5), 1, 1, fill=False, ec=BATCH, lw=2.2))                    # the Thursday 10:00 cell
        ax.set_title(f"{SNAME[s]}: open rate by slot (n = {int(sl.n_sends.mean())} per slot)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.text(0.01, -0.02, "Orange frame = the Thursday-morning cell the uniform batch uses. Slots were assigned uniformly at random, so every cell is an unbiased read.",
             fontsize=8, color=INK2)
    _save(fig, "03_daypart_heatmaps.png")


# ---------------------------------------------------------------------------------------------------------------
# 04 STO windows and the trigger vs the Thursday batches
# ---------------------------------------------------------------------------------------------------------------
def p04_trigger_vs_batch(res: dict) -> None:
    A = res["arms"]
    items = [("Leisure\nThu", A[D.LEISURE]["control"], BATCH), ("Leisure\nWed", A[D.LEISURE]["peak"], STO),
             ("F&B\nThu", A[D.FNB]["control"], BATCH), ("F&B\nTue+Wed", A[D.FNB]["peak"], STO),
             ("Recov.\nThu", A[D.TRIGGER]["control"], BATCH), ("Recov.\n<= 1h", A[D.TRIGGER]["peak"], TRIG)]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9))
    for ax, (key, ttl, fmt) in zip(axes, (("open_rate", "Open rate", lambda v: _pct(v, 1)), ("ctor", "CTOR", lambda v: _pct(v, 1)),
                                          ("conversion_rate", "Conversion rate", lambda v: _pct(v, 2)), ("rpe_usd", "Revenue per email", lambda v: f"${v:.2f}"))):
        vals = [it[1][key] for it in items]
        bars = ax.bar(range(6), vals, width=0.66, color=[it[2] for it in items], edgecolor="white", linewidth=1.2)
        ax.set_ylim(0, max(vals) * 1.22)
        _bar_labels(ax, bars, fmt, 7.5)
        ax.set_xticks(range(6), [it[0] for it in items], fontsize=7)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}") if key == "rpe_usd" else PercentFormatter(1.0, decimals=0))
        ax.set_title(ttl)
    ax.legend(handles=[Patch(color=BATCH, label="Uniform Thursday 10:00 batch"), Patch(color=STO, label="Intent-aligned window"), Patch(color=TRIG, label="Behavioural trigger")],
              loc="upper left", fontsize=7.5)
    _save(fig, "04_trigger_vs_batch.png")


def p05_trigger_lag(res: dict) -> None:
    lt = pd.DataFrame(res["lag_table"]).set_index("lag_minutes")
    c = res["arms"][D.TRIGGER]["control"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
    names = {15: "15 min", 60: "1 h", 240: "4 h", 1440: "24 h"}
    for ax, (key, ttl, fmt) in zip(axes, (("open_rate", "Open rate", lambda v: _pct(v, 1)), ("conversion_rate", "Conversion rate", lambda v: _pct(v, 2)),
                                          ("unsub_rate", "Unsubscribe rate", lambda v: _pct(v, 2)))):
        vals = [lt.loc[l, key] for l in D.LAGS]
        bars = ax.bar(range(4), vals, width=0.6, color=[TRIG if l in (15, 60) else GREY for l in D.LAGS], edgecolor="white", linewidth=1.2)
        ax.axhline(c[key], color=BATCH, lw=1.4, ls="--")
        ax.text(3.45, c[key], f" Thursday\n batch {fmt(c[key])}", color=BATCH, fontsize=8, va="center")
        ax.set_ylim(0, max(max(vals), c[key]) * 1.25)
        _bar_labels(ax, bars, fmt, 8)
        ax.set_xticks(range(4), [names[l] for l in D.LAGS])
        ax.set_xlim(-0.6, 4.4)
        ax.set_title(ttl)
        ax.set_xlabel("minutes after abandonment")
    _save(fig, "05_trigger_lag_decay.png")


def p06_unsubscribe(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    w = 0.26
    for j, (key, lab, col) in enumerate((("control", "Thursday 10:00 batch", BATCH), ("treated_all", "Randomised STO arm (all slots)", GREY), ("peak", "Aligned peak window", STO))):
        vals = [res["arms"][s][key]["unsub_rate"] for s in D.STREAMS]
        bars = ax.bar(np.arange(3) + (j - 1) * w, vals, width=w - 0.02, color=col, label=lab, edgecolor="white", linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.00012, _pct(v, 2), ha="center", fontsize=7.5)
    for i, s in enumerate(D.STREAMS):
        ax.text(i + w, res["arms"][s]["peak"]["unsub_rate"] + 0.0006, f"-{100 * res['arms'][s]['unsub_reduction_peak']:.0f}% vs batch", ha="center", color=STO, fontsize=8.5,
                fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xticks(range(3), [SNAME[s] for s in D.STREAMS])
    ax.set_ylim(0, max(res["arms"][s]["control"]["unsub_rate"] for s in D.STREAMS) * 1.25)
    ax.set_title("Unsubscribe rate (guardrail): aligned sends cut it by ~58%; random slots only partly")
    ax.legend(loc="upper right")
    _save(fig, "06_unsubscribe_guardrail.png")


def make_all(df: pd.DataFrame, res: dict) -> None:
    style()
    p01_day_of_week(res, D.LEISURE, "01_leisure_day_of_week.png")
    p01_day_of_week(res, D.FNB, "02_fnb_day_of_week.png", ctor_line=0.12)
    p03_daypart_heatmaps(res)
    p04_trigger_vs_batch(res)
    p05_trigger_lag(res)
    p06_unsubscribe(res)
    for fn in STAGE_PLOTS:                                                       # stage plots (added below) - skipped if their stage failed
        try:
            fn(res)
        except Exception as e:                                                   # noqa: BLE001
            log.warning("plot %s skipped: %s", fn.__name__, e)


# ---------------------------------------------------------------------------------------------------------------
# Stage 1 - send-window surface
# ---------------------------------------------------------------------------------------------------------------
def p07_scorer_surface(res: dict) -> None:
    sw = res["send_window_scorer"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), gridspec_kw={"wspace": 0.32, "hspace": 0.32})
    im = None
    for r, s in enumerate((D.LEISURE, D.FNB)):
        h = sw["heatmaps"][s]
        for c, (key, ttl) in enumerate((("true_open", "simulator truth"), ("open", "model prediction"))):
            ax = axes[r, c]
            m = np.array(h[key], float)
            im = ax.imshow(m, cmap=SEQ, aspect="auto", vmin=0.10, vmax=0.30)
            ax.set_xticks(range(4), D.DAYPARTS, fontsize=8)
            ax.set_yticks(range(7), SHORT_DAY, fontsize=8)
            ax.grid(False)
            for i in range(7):
                for j in range(4):
                    ax.text(j, i, _pct(m[i, j], 0), ha="center", va="center", fontsize=7.5, color="white" if m[i, j] > 0.21 else INK)
            ax.set_title(f"{SNAME[s]}: {ttl}", fontsize=9)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.text(0.01, 0.0, "Mean expected open rate per slot over every guest of the stream; the model was trained on the randomised-slot emails only.", fontsize=8, color=INK2)
    _save(fig, "07_send_window_surface.png")


def p08_scorer_hits(res: dict) -> None:
    ev = res["send_window_scorer"]["surface_eval"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    streams = (D.LEISURE, D.FNB)
    for ax, (key, ttl, base) in zip(axes[:2], (("top1_hit", "Top-1 slot hit rate", "top1_baseline"), ("top3_hit", "Top-3 slot hit rate", "top3_baseline"))):
        x = np.arange(2)
        pers = [ev[s]["open"]["treated_oof"]["personalised"][key] for s in streams]
        glob = [ev[s]["open"]["treated_oof"]["global_stream_mean"][key] for s in streams]
        rnd = [ev[s]["open"]["treated_oof"]["personalised"][base] for s in streams]
        for off, vals, col, lab in ((-0.27, rnd, GREY, "Random slot"), (0, glob, AQUA, "Same slot for every guest"), (0.27, pers, STO, "Per-guest model")):
            bars = ax.bar(x + off, vals, width=0.25, color=col, label=lab, edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, _pct(v, 0), ha="center", fontsize=7.5)
        ax.set_xticks(x, [SNAME[s].split(" ")[0] for s in streams])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, 1.0)
        ax.set_title(ttl)
    axes[0].legend(loc="upper left", fontsize=7.5)
    ax = axes[2]
    for j, (s, col) in enumerate(zip(streams, (STO, TRIG))):
        e = ev[s]["open"]["treated_oof"]
        vals = [e["personalised"]["regret_abs"], e["global_stream_mean"]["regret_abs"], e["random_slot"]["regret_abs"], e["control_thursday_10"]["regret_abs"]]
        bars = ax.bar(np.arange(4) + (j - 0.5) * 0.36, vals, width=0.34, color=col, label=SNAME[s].split(" ")[0], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{100 * v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(4), ["Per-guest\nmodel", "One slot\nfor all", "Random\nslot", "Thursday\n10:00"], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Open-rate regret vs the best slot (pts)")
    ax.legend(fontsize=7.5)
    _save(fig, "08_send_window_scorer_accuracy.png")


# ---------------------------------------------------------------------------------------------------------------
# Stage 4 - contextual bandits
# ---------------------------------------------------------------------------------------------------------------
BANDIT_COLOR = {"random_eligible": GREY, "thursday_batch": BATCH, "wednesday_for_all": INK2, "linucb": BLUE, "linear_ts": AQUA, "linucb_shared": MAGENTA,
                "linear_ts_shared": YELLOW, "neural_ts": "#8a63d2", "oracle": INK}
BANDIT_LABEL = {"random_eligible": "Random", "thursday_batch": "Thursday 10:00 batch", "wednesday_for_all": "Best fixed window (hindsight)", "linucb": "LinUCB",
                "linear_ts": "Linear Thompson", "linucb_shared": "LinUCB (shared)", "linear_ts_shared": "Linear Thompson (shared)", "neural_ts": "Neural bandit", "oracle": "Oracle"}


def p10_bandits(res: dict) -> None:
    b = res["bandits"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    ax = axes[0]
    names = ["thursday_batch", "random_eligible", "linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "oracle"]
    names = [n for n in names if n in b["holdout"]["value"]]
    vals = [b["holdout"]["value"][n] for n in names]
    bars = ax.barh(range(len(names)), vals, color=[BANDIT_COLOR[n] for n in names], edgecolor="white")
    for bb, v in zip(bars, vals):
        ax.text(v + 0.3, bb.get_y() + bb.get_height() / 2, f"${v:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), [BANDIT_LABEL[n] for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.15)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}"))
    ax.set_title("Holdout value: expected revenue per email\nof each policy's greedy choice", fontsize=9)
    ax = axes[1]
    for n in ("random_eligible", "linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "thursday_batch"):
        rc = b["policies"][n]["regret_curve"]
        ax.plot(np.array(rc["round"]) / 1000, np.array(rc["cumulative_regret"]) / 1e3, color=BANDIT_COLOR[n], lw=1.6 if n != "wednesday_for_all" else 1.2,
                ls="--" if n in ("wednesday_for_all", "thursday_batch") else "-", label=BANDIT_LABEL[n])
    ax.set_xlabel("emails sent (thousands)")
    ax.set_ylabel("cumulative regret vs oracle ($ thousands)")
    ax.set_title("Cumulative expected regret")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[2]
    cv = b["holdout_value_curve"]
    for n in ("linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"):
        if n in cv:
            ax.plot(np.array(cv["round"]) / 1000, cv[n], color=BANDIT_COLOR[n], label=BANDIT_LABEL[n])
    lr = b.get("long_run")
    if lr and "holdout_value_curve" in lr:
        for n in ("linucb_shared", "linear_ts_shared", "neural_ts"):
            c2 = lr["holdout_value_curve"]
            if n in c2:
                ax.plot(np.array(c2["round"]) / 1000, c2[n], color=BANDIT_COLOR[n], ls=":", lw=1.4)
    x1 = ax.get_xlim()[1]
    for n in ("wednesday_for_all", "oracle", "thursday_batch"):
        ax.axhline(b["holdout"]["value"][n], color=BANDIT_COLOR[n], ls="--", lw=1.2)
        ax.text(x1, b["holdout"]["value"][n], " " + BANDIT_LABEL[n].replace(" (hindsight)", ""), fontsize=7, va="center", color=BANDIT_COLOR[n])
    ax.set_xlabel("emails sent (thousands)" + ("; dotted = long run" if lr else ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}"))
    ax.set_title("Holdout value vs learning budget")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "10_bandit_policies.png")


def p11_bandit_choice(res: dict) -> None:
    lp = res["bandits"]["learned_policy"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"wspace": 0.3})
    vmax = max(np.max(lp["leisure_choice_heatmap"]), np.max(lp["oracle_leisure_choice_heatmap"]))
    im = None
    for ax, key, ttl in zip(axes, ("leisure_choice_heatmap", "oracle_leisure_choice_heatmap"), ("learned policy", "oracle (true best slot per guest)")):
        m = np.array(lp[key], float)
        im = ax.imshow(m, cmap=SEQ, aspect="auto", vmin=0, vmax=vmax)
        ax.set_xticks(range(4), D.DAYPARTS, fontsize=8)
        ax.set_yticks(range(7), SHORT_DAY, fontsize=8)
        ax.grid(False)
        for i in range(7):
            for j in range(4):
                ax.text(j, i, f"{100 * m[i, j]:.0f}%" if m[i, j] >= 0.005 else "", ha="center", va="center", fontsize=7.5, color="white" if m[i, j] > 0.5 * vmax else INK)
        ax.set_title(f"Leisure guests: {ttl}", fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02).ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _save(fig, "11_bandit_slot_choices.png")


# ---------------------------------------------------------------------------------------------------------------
# Stage 5 - survival
# ---------------------------------------------------------------------------------------------------------------
def p13_open_decay(res: dict) -> None:
    od = res["survival"]["open_decay"]
    grid = np.array(od["grid_h"], float)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.9), sharex=True)
    part_col = {"Morning": BLUE, "Midday": AQUA, "Evening": YELLOW, "Night": MAGENTA}
    for ax, s in zip(axes, D.STREAMS):
        for g in od["groups"]:
            if g["stream"] != s:
                continue
            cif = np.array(g["cif"], float)
            if g["deployment_mode"] == 0:
                ax.plot(grid, cif, color=BATCH, lw=2.2, ls="--", label="Thursday 10:00 batch")
            else:
                ax.plot(grid, cif, color=part_col[g["daypart"]], label=f"{g['daypart']} sends")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0, 1, 4, 24, 72], ["0", "1h", "4h", "24h", "72h"])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(SNAME[s])
        ax.set_xlabel("hours after delivery")
    axes[0].set_ylabel("cumulative open rate")
    axes[0].legend(fontsize=7.5, loc="upper left")
    _save(fig, "13_inbox_open_decay.png")


def p14_recovery(res: dict) -> None:
    ar = res["survival"]["abandonment_recovery"]
    wins = ["0.25h", "1h", "4h", "24h", "72h"]
    arms = ar["arms"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.1))
    ax = axes[0]
    cols = {"batch": BATCH, "lag_15": TRIG, "lag_60": "#0a8f72", "lag_240": YELLOW, "lag_1440": MAGENTA}
    for k, a in arms.items():
        est = [a["cum_recovery_since_abandon"][w]["est"] for w in wins]
        lo = [a["cum_recovery_since_abandon"][w]["lo"] for w in wins]
        hi = [a["cum_recovery_since_abandon"][w]["hi"] for w in wins]
        ax.plot(range(5), est, color=cols[k], marker="o", ms=4, label=a["label"], ls="--" if k == "batch" else "-")
        ax.fill_between(range(5), lo, hi, color=cols[k], alpha=0.12, lw=0)
    ax.set_xticks(range(5), ["15m", "1h", "4h", "24h", "72h"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("time since abandonment")
    ax.set_title("Cumulative recovery (bookings per abandoner)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    dec = ar["decay"]
    x = np.arange(len(dec))
    est = [d["conv_rate"] for d in dec]
    err = [[d["conv_rate"] - d["ci"][0] for d in dec], [d["ci"][1] - d["conv_rate"] for d in dec]]
    ax.bar(x, est, width=0.55, color=[TRIG, TRIG, GREY, GREY], yerr=err, ecolor=INK2, capsize=3, edgecolor="white", label="Simulated emails (95% CI)")
    ax.scatter(x, [d["truth_conv_rate"] for d in dec], color=INK, marker="D", s=22, zorder=5, label="Simulator truth")
    ax.axhline(ar["headline"]["batch_conv_rate"], color=BATCH, ls="--", lw=1.4)
    ax.text(3.4, ar["headline"]["batch_conv_rate"], " Thursday\n batch", color=BATCH, fontsize=8, va="center")
    for xi, v in zip(x, est):
        ax.text(xi - 0.18, v * 1.04 + 0.002, _pct(v, 1), ha="center", fontsize=8)
    ax.set_xticks(x, ["15 min", "1 h", "4 h", "24 h"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.6, 4.2)
    ax.set_title("Conversion by trigger lag: the recovery window closes", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[2]
    bands = ar["bands"]
    for j, (key, lab, col) in enumerate((("empirical_conv_by_lag", "Observed", GREY), ("model_pred_conv_by_lag", "Hazard-lag model", STO), ("truth_conv_by_lag", "Truth", INK))):
        for bi, bn in enumerate(("short", "medium", "long")):
            d = bands[bn][key]
            vals = [d[str(l)]["rate"] if isinstance(d[str(l)], dict) else d[str(l)] for l in D.LAGS]
            ax.plot(np.arange(4) + (bi - 1) * 0.05, vals, marker=["o", "s", "^"][bi], color=col, ls="-" if j == 1 else ":", lw=1.2, ms=4,
                    alpha=0.9 if j else 0.6, label=lab if bi == 0 else None)
    ax.set_xticks(range(4), ["15m", "1h", "4h", "24h"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("By decision horizon (o short <= 7d, square medium, ^ long)", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, "14_abandonment_recovery.png")


STAGE_PLOTS_B = [p07_scorer_surface, p08_scorer_hits, p10_bandits, p11_bandit_choice, p13_open_decay, p14_recovery]


# ---------------------------------------------------------------------------------------------------------------
# Stage 2 - frequentist
# ---------------------------------------------------------------------------------------------------------------
def p15_ratio_intervals(res: dict) -> None:
    f = res["frequentist_tests"]["streams"]
    rows = []
    for s, pk_lab in ((D.LEISURE, "Wed"), (D.FNB, "Tue+Wed"), (D.TRIGGER, "<= 1h")):
        m = f[s]["comparisons"]["peak"]["metrics"]["ctor"]
        rows.append((f"{SNAME[s].split(' ')[0]}  Thursday batch", m["control"]["ratio"], m["control"]["ci"], BATCH))
        if s == D.FNB:
            for d in ("Tuesday", "Wednesday"):
                c = f[s]["claims"][d]
                rows.append((f"{SNAME[s].split(' ')[0]}  {d[:3]}", c["ratio"], c["ci_two_sided"], STO))
        rows.append((f"{SNAME[s].split(' ')[0]}  {pk_lab}", m["treated"]["ratio"], m["treated"]["ci"], TRIG if s == D.TRIGGER else STO))
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    for i, (lab, est, ci, col) in enumerate(rows):
        ax.plot(ci, [i, i], color=col, lw=2.2, solid_capstyle="round")
        ax.scatter([est], [i], color=col, s=34, zorder=3)
        ax.text(max(ci) + 0.006, i, f"{100 * est:.1f}%", va="center", fontsize=8)
    ax.axvline(0.12, color=INK2, ls=":", lw=1.2)
    ax.text(0.12, 1.0, "12%", fontsize=8, color=INK2, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("CTOR (clicks / opens) with 95% delta-method intervals", fontsize=9, pad=16)
    ax.set_xlim(0.04, 0.36)
    ax = axes[1]
    cc = [c for c in res["claims_check"] if c["claim"].startswith("Trigger") and "strictly above 3.3x" in c["claim"]]
    for i, c in enumerate(cc):
        lab = c["claim"].replace("Trigger ", "").replace(" strictly above 3.3x the ", "\nvs ").replace(" cell", "")
        col = STO if c["status"] == "PASS" else BATCH
        ax.plot(c["ci"], [i, i], color=col, lw=2.2)
        ax.scatter([c["observed"]], [i], color=col, s=34, zorder=3)
        ax.text(c["ci"][1] * 1.06, i, f"{c['observed']:.2f}x", va="center", fontsize=8)
    ax.axvline(3.3, color=INK, ls="--", lw=1.2)
    ax.text(3.3, 1.0, "brief: > 3.3x", fontsize=8, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 3.3, 5, 8], ["2x", "3x", "3.3x", "5x", "8x"])
    ax.minorticks_off()
    ax.set_yticks(range(len(cc)), [c["claim"].replace("Trigger ", "").replace(" strictly above 3.3x the ", " vs ").replace(" cell", "") for c in cc], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(1.9, 11)
    ax.set_title("Trigger multiples vs scheduled windows (bootstrap 95%)\nblue clears 3.3x, orange does not", fontsize=9, pad=16)
    _save(fig, "15_ratio_intervals.png")


def p12_variance_reduction(res: dict) -> None:
    v = res["variance_reduction"]["streams"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7), sharey=True)
    for ax, cmp_, ttl in zip(axes, ("peak", "all_treated"), ("Aligned peak cell vs control", "All randomised treated emails vs control")):
        for j, (key, lab, col) in enumerate((("cuped", "CUPED", STO), ("cupac", "CUPAC (GPU XGBoost)", AQUA), ("cupac_cuped", "CUPAC + CUPED", MAGENTA))):
            vals = [v[s][cmp_][key]["variance_reduction_pct"] for s in D.STREAMS]
            bars = ax.bar(np.arange(3) + (j - 1) * 0.26, vals, width=0.24, color=col, label=lab, edgecolor="white")
            for b, x in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, x + 0.15, f"{x:.1f}%", ha="center", fontsize=7.5)
        ax.set_xticks(range(3), [SNAME[s].split(" ")[0] for s in D.STREAMS])
        ax.set_title(ttl, fontsize=9)
    axes[0].set_ylabel("variance reduction of the RPE effect estimate")
    axes[0].legend(fontsize=7.5)
    _save(fig, "12_variance_reduction.png")


def p16_sequential(res: dict) -> None:
    q = res["sequential"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.0))
    ax = axes[0]
    colors = {D.LEISURE: STO, D.FNB: AQUA, D.TRIGGER: MAGENTA}
    for s in D.STREAMS:
        lk = q["streams"][s]["looks"]
        ax.plot(lk["day"], np.clip(np.array(lk["z"], float), -1, 12), color=colors[s], label=SNAME[s].split(" ")[0])
    lk = q["streams"][D.LEISURE]["looks"]
    ax.plot(lk["day"], np.clip(np.array(lk["obf_bound"], float), 0, 6), color=INK, ls="--", lw=1.3, label="O'Brien-Fleming bound")
    ax.axhline(1.96, color=INK2, ls=":", lw=1)
    ax.text(21, 2.1, "1.96", fontsize=7.5, color=INK2, ha="right")
    ax.set_xlabel("day of the 21-day send window")
    ax.set_ylabel("z (RPE difference, aligned cell vs batch)")
    ax.set_ylim(-1, 9)
    ax.set_title("Sequential look statistic", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    for key, lab, col, ls in (("naive", "Naive daily peeking", BATCH, "-"), ("msprt", "mSPRT always-valid", STO, "-"), ("obf", "O'Brien-Fleming", AQUA, "-")):
        m = np.mean([q["aa"][s]["cumulative_fpr_by_day"][key] for s in D.STREAMS], axis=0)
        ax.plot(np.arange(1, len(m) + 1), m, color=col, ls=ls, label=lab)
    ax.axhline(q["alpha"], color=INK, ls="--", lw=1.1)
    ax.text(1, q["alpha"] + 0.004, "nominal 5%", fontsize=7.5)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("day")
    ax.set_title("A/A study: cumulative false-positive rate", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[2]
    pooled = q["aa_pooled"]
    vals = [pooled["fixed_horizon_fpr"], pooled["naive_peeking_fpr"], pooled["msprt_fpr"], pooled["obf_fpr"]]
    bars = ax.bar(range(4), vals, color=[GREY, BATCH, STO, AQUA], width=0.6, edgecolor="white")
    for b, x in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, x + 0.004, _pct(x, 1), ha="center", fontsize=8)
    ax.axhline(q["alpha"], color=INK, ls="--", lw=1.1)
    ax.set_xticks(range(4), ["Fixed\nhorizon", "Naive\npeeking", "mSPRT", "OBF"], fontsize=8)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title(f"Type-I error at the last look ({pooled['n_reps_per_stream']} A/A reps x 3 streams)", fontsize=9)
    _save(fig, "16_sequential_monitoring.png")


def p17_multiple_testing(res: dict) -> None:
    mt = res["multiple_testing"]
    fig = plt.figure(figsize=(15.0, 4.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.42)
    im = None
    for k, s in enumerate(D.STREAMS):
        ax = fig.add_subplot(gs[0, k])
        mx = mt["matrices"][s]
        lift = np.array(mx["open_lift_pp"], float)
        rej = np.array(mx["reject_bh"], float)
        im = ax.imshow(lift * (100 if np.nanmax(np.abs(lift)) < 1 else 1), cmap=DIV.reversed(), vmin=-15, vmax=15, aspect="auto")
        ax.set_xticks(range(4), [p[:3] for p in D.DAYPARTS], fontsize=8)
        ax.set_yticks(range(7), SHORT_DAY, fontsize=8)
        ax.grid(False)
        for i in range(7):
            for j in range(4):
                if np.isfinite(lift[i, j]):
                    v = lift[i, j] * (100 if np.nanmax(np.abs(lift)) < 1 else 1)
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 9 else INK)
                    if rej[i, j] > 0:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.3))
        ax.set_title(SNAME[s].split(" ")[0], fontsize=9)
    cb = fig.colorbar(im, ax=fig.axes[:3], fraction=0.02, pad=0.015)
    cb.set_label("open-rate lift vs Thursday batch (pts)", fontsize=8)
    ax = fig.add_subplot(gs[0, 3])
    procs = mt["families"]["two_sided"]["procedures"]
    names = ["none", "bonferroni", "holm", "bh"]
    labs = ["No correction", "Bonferroni", "Holm", "BH-FDR"]
    nd = [procs[n]["n_discoveries"] for n in names]
    bars = ax.bar(range(4), nd, color=[GREY, STO, AQUA, MAGENTA], width=0.6, edgecolor="white")
    for b, n, nm in zip(bars, nd, names):
        ax.text(b.get_x() + b.get_width() / 2, n + 1, f"{n}\nFDP {procs[nm]['fdp']:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), labs, fontsize=7.5)
    ax.set_ylim(0, 84)
    ax.axhline(84, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"Discoveries among {mt['n_hypotheses']} cells ({procs['none']['true_discoveries'] + procs['none']['false_discoveries'] and mt['families']['two_sided']['n_true_effect_cells']} true-effect)", fontsize=8.5)
    fig.text(0.01, -0.03, "Black frame = rejected by Benjamini-Hochberg at 5% FDR. Cell = (day, daypart) of the send vs that stream's Thursday-10:00 control, open rate.", fontsize=8, color=INK2)
    _save(fig, "17_multiple_testing.png")


# ---------------------------------------------------------------------------------------------------------------
# Stage 3 - Bayesian
# ---------------------------------------------------------------------------------------------------------------
def p18_hierarchical(res: dict) -> None:
    h = res["bayesian_hierarchical"]["fits"]["open"]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.0), gridspec_kw={"width_ratios": [0.9, 1.3, 1.0]})
    ax = axes[0]
    r = h["rmse_vs_truth"]["all"]
    names = [("no_pooling", "No pooling\n(raw cell)", GREY), ("hierarchical", "Hierarchical\n(partial pooling)", STO), ("complete_pooling_stream", "Pool within\nstream", AQUA),
             ("complete_pooling_global", "Pool\neverything", BATCH)]
    vals = [100 * r[k] for k, _, _ in names]
    bars = ax.bar(range(4), vals, color=[c for _, _, c in names], width=0.62, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(4), [n for _, n, _ in names], fontsize=7.5)
    ax.set_ylabel("RMSE vs realised cell open rate (pts)")
    ax.set_title(f"Pooling accuracy, {res['bayesian_hierarchical']['n_cells']} stream x day x segment cells", fontsize=9)
    ax = axes[1]
    sd = pd.DataFrame(h["shrinkage"]["by_stream_day"])
    for s, col, off in ((D.LEISURE, STO, 0), (D.FNB, AQUA, 8)):
        d = sd[sd.stream == s].reset_index(drop=True)
        x = np.arange(7) + off
        ax.plot(x, d.truth, color=INK, lw=1.2, marker="D", ms=3.5, label="Truth" if s == D.LEISURE else None)
        ax.scatter(x, d.raw, color=GREY, s=22, zorder=3, label="Raw" if s == D.LEISURE else None)
        ax.plot(x, d.hierarchical, color=col, lw=1.8, label=f"Hierarchical - {SNAME[s].split(' ')[0]}")
    ax.set_xticks(list(range(7)) + [8 + i for i in range(7)], SHORT_DAY + SHORT_DAY, fontsize=7)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Open rate by day: Leisure (left) and F&B (right)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[2]
    bd = res["bayesian_hierarchical"]["fits"]["open"]["best_day"]
    for j, (s, col) in enumerate(((D.LEISURE, STO), (D.FNB, AQUA))):
        ax.bar(np.arange(7) + (j - 0.5) * 0.38, bd[s]["p_best"], width=0.36, color=col, label=SNAME[s].split(" ")[0], edgecolor="white")
    ax.set_xticks(range(7), SHORT_DAY, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Posterior probability each day is the best day", fontsize=9)
    ax.legend(fontsize=7.5)
    _save(fig, "18_hierarchical_pooling.png")


def p19_rpe_posteriors(res: dict) -> None:
    b = res["bayesian"]["streams"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.6))
    for ax, s in zip(axes, D.STREAMS):
        m = b[s]["peak"]["metrics"]["rpe"]
        x = np.array(m["density"]["x"], float)
        ax.fill_between(x, m["density"]["control"], color=BATCH, alpha=0.35, lw=0)
        ax.plot(x, m["density"]["control"], color=BATCH, label="Thursday batch")
        ax.fill_between(x, m["density"]["treated"], color=TRIG if s == D.TRIGGER else STO, alpha=0.35, lw=0)
        ax.plot(x, m["density"]["treated"], color=TRIG if s == D.TRIGGER else STO, label="Aligned window")
        ax.set_xlabel("revenue per email ($)")
        ax.set_yticks([])
        ax.set_title(f"{SNAME[s]}: P(window better) = {m['p_treatment_better']:.3f}", fontsize=9)
    axes[0].legend(fontsize=7.5)
    _save(fig, "19_rpe_posteriors.png")


STAGE_PLOTS_A = [p15_ratio_intervals, p12_variance_reduction, p16_sequential, p17_multiple_testing, p18_hierarchical, p19_rpe_posteriors]


# ---------------------------------------------------------------------------------------------------------------
# Stage 1 - horizon clusters
# ---------------------------------------------------------------------------------------------------------------
SEG_COLOR = {"Destination_Leisure_Planner": BLUE, "Repeat_Resort_VIP": "#0e3d7e", "Local_Drive_Market_Guest": AQUA, "Spa_Wellness_Enthusiast": "#0a8f72",
             "High_Intent_Cart_Abandoner": MAGENTA}


def p09_horizon_clusters(res: dict) -> None:
    tc = res["temporal_clusters"]
    prof = pd.DataFrame(tc["profile"])
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35, 1.15]})
    lab = [f"{r.label}\n{int(r.n):,} guests" for r in prof.itertuples()]
    ax = axes[0]
    bars = ax.barh(range(len(prof)), prof.mean_decision_horizon_days, color=STO, height=0.6)
    for b, v in zip(bars, prof.mean_decision_horizon_days):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.0f} d", va="center", fontsize=8)
    ax.set_yticks(range(len(prof)), lab, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_title("Mean decision horizon", fontsize=9)
    ax = axes[1]
    bars = ax.barh(range(len(prof)), prof.mean_distance_miles, color=AQUA, height=0.6)
    for b, v in zip(bars, prof.mean_distance_miles):
        ax.text(v + 12, b.get_y() + b.get_height() / 2, f"{v:.0f} mi", va="center", fontsize=8)
    ax.set_yticks(range(len(prof)), [""] * len(prof))
    ax.invert_yaxis()
    ax.set_title("Mean distance to resort", fontsize=9)
    ax = axes[2]
    left = np.zeros(len(prof))
    segs = list(SEG_COLOR)
    for sg in segs:
        v = np.array([r.get(sg, 0.0) for r in prof.segment_mix])
        ax.barh(range(len(prof)), v, left=left, color=SEG_COLOR[sg], height=0.6, label=sg.replace("_", " "), edgecolor="white", linewidth=0.6)
        left += v
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_yticks(range(len(prof)), [""] * len(prof))
    ax.invert_yaxis()
    ax.set_title("Guest segments inside each cluster (unseen by the clusterer)", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax = axes[3]
    h = 0.34
    ax.barh(np.arange(len(prof)) - h / 2, prof.open_control, height=h, color=BATCH, label="Thursday batch")
    ax.barh(np.arange(len(prof)) + h / 2, prof.open_treated, height=h, color=STO, label="Randomised STO arm")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_yticks(range(len(prof)), [""] * len(prof))
    ax.invert_yaxis()
    ax.set_title("Open rate by cluster and arm", fontsize=9)
    ax.legend(fontsize=7.5)
    ari = tc["methods"][tc["best_method"]].get("ari_vs_segment")
    fig.text(0.01, -0.17, f"Clusters from intent features only (log horizon, log distance, engagement, contacts) with {tc['best_method']}; ARI vs guest segment = "
             f"{ari:.2f} (evaluation only). Cluster labels derive from the mean horizon and distance.", fontsize=8, color=INK2)
    _save(fig, "09_horizon_clusters.png")


# ---------------------------------------------------------------------------------------------------------------
# Stage 6 - causal ML
# ---------------------------------------------------------------------------------------------------------------
CATE_COLOR = {"linear_s": INK2, "s_xgb": BLUE, "x_xgb": AQUA, "x_lgbm": "#0a8f72", "t_xgb": YELLOW, "r_xgb": "#c98a00", "t_cat": "#d9b36a", "t_lgbm": "#e8cf9a",
              "dml_linear": "#8a63d2", "dml_forest": "#5d3fa3", "tarnet": MAGENTA, "dragonnet": "#c2447c"}
CATE_LABEL = {"linear_s": "Ridge S-learner", "s_xgb": "S-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)", "x_lgbm": "X-learner (LightGBM)", "t_xgb": "T-learner (XGBoost GPU)",
              "r_xgb": "R-learner (XGBoost GPU)", "t_cat": "T-learner (CatBoost GPU)", "t_lgbm": "T-learner (LightGBM)", "dml_linear": "EconML LinearDML", "dml_forest": "EconML CausalForestDML",
              "tarnet": "TARNet (PyTorch GPU)", "dragonnet": "DragonNet (PyTorch GPU)"}


def _all_blocks(res: dict) -> dict:
    """learner -> {'pooled': M-block, stream: M-block} across the meta-learners, DML / forest and the deep nets."""
    blocks = {k: {"pooled": v["pooled"], **v["streams"]} for k, v in res["meta_learners"]["learners"].items()}
    for grp in ("dml_forests", "deep_uplift"):
        for k, v in res.get(grp, {}).get("models", {}).items():
            blocks[k] = {"pooled": v["pooled"], **v["streams"]}
    return blocks


def p20_qini(res: dict) -> None:
    mc, dc = res["meta_learners"]["curves"], res["deep_uplift"]["curves"]
    show = ["linear_s", "s_xgb", "x_xgb", "t_xgb", "tarnet", "dragonnet"]
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.9))
    for ax, key in zip(axes, ["pooled"] + D.STREAMS):
        for n in show:
            c = (mc[key].get(n) or dc[key].get(n)) if n in mc[key] or n in dc[key] else None
            if c:
                ax.plot(c["frac"], c["qini"], color=CATE_COLOR[n], label=CATE_LABEL[n], lw=1.5)
        ax.plot([0, 1], [0, mc[key][show[0]]["qini"][-1]], color=INK, ls="--", lw=1, label="Random targeting")
        ax.set_xlabel("share of emails targeted (ranked by estimated uplift)")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title("All streams pooled" if key == "pooled" else SNAME[key].split(" ")[0], fontsize=9)
    axes[0].set_ylabel("cumulative observed incremental revenue (Qini)")
    axes[0].legend(fontsize=6.5, loc="upper left")
    _save(fig, "20_qini_curves.png")


def p21_cate_models(res: dict) -> None:
    blocks = _all_blocks(res)
    order = sorted(blocks, key=lambda k: -blocks[k]["pooled"]["qini_coef"])
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25, 1.05]})
    ax = axes[0]
    vals = [blocks[k]["pooled"]["qini_coef"] for k in order]
    bars = ax.barh(range(len(order)), vals, color=[CATE_COLOR[k] for k in order], height=0.66)
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(order)), [CATE_LABEL[k] for k in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_title("Qini coefficient on observed revenue (pooled)", fontsize=9)
    ax = axes[1]
    w = 0.26
    for j, s in enumerate(D.STREAMS):
        vals = [blocks[k][s]["spearman"] for k in order]
        ax.barh(np.arange(len(order)) + (j - 1) * w, vals, height=w - 0.02, color=[STO, AQUA, MAGENTA][j], label=SNAME[s].split(" ")[0])
    ax.set_yticks(range(len(order)), [""] * len(order))
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("Within-stream Spearman vs the true CATE", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    ax = axes[2]
    truth = res["meta_learners"]["truth"]
    best = res["meta_learners"]["best_by_qini"]["pooled"]
    rows = [("Pooled", "pooled")] + [(SNAME[s].split(" ")[0], s) for s in D.STREAMS]
    for i, (lab, key) in enumerate(rows):
        t = truth["pooled" if key == "pooled" else key]["ate_true"]
        m = res["meta_learners"]["learners"][best]["pooled" if key == "pooled" else "streams"]
        m = m if key == "pooled" else m[key]
        lo, hi = m["ate_dr_ci95"]
        ax.plot([lo / t, hi / t], [i - 0.15, i - 0.15], color=STO, lw=2.2)
        ax.scatter([m["ate_dr"] / t], [i - 0.15], color=STO, s=26, zorder=3, label=f"Doubly-robust ATE ({CATE_LABEL[best]})" if i == 0 else None)
        fm = res["dml_forests"]["econml_ate"]["dml_forest"][key]
        ax.plot([fm["ci95"][0] / t, fm["ci95"][1] / t], [i + 0.15, i + 0.15], color="#5d3fa3", lw=2.2)
        ax.scatter([fm["ate"] / t], [i + 0.15], color="#5d3fa3", s=26, zorder=3, label="EconML forest ATE" if i == 0 else None)
    ax.axvline(1, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("estimated ATE / true ATE (1 = truth)")
    ax.set_title("Average effect: 95% intervals vs the truth", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    _save(fig, "21_cate_model_comparison.png")


def p22_fatigue_policy(res: dict) -> None:
    fp = res["fatigue_policy"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    ax = axes[0]
    order = ["send_everyone", "top90_uplift", "top70_uplift", "net_value_optimal", "net_value_optimal_shrunk", "fatigue_aware", "fatigue_aware_shrunk", "oracle"]
    order = [k for k in order if k in fp["policies"]]
    lab = {"send_everyone": "Send everyone (STO)", "top90_uplift": "Top 90% by uplift", "top70_uplift": "Top 70% by uplift", "net_value_optimal": "Net-value optimal",
           "net_value_optimal_shrunk": "Net-value optimal (shrunk CATE)", "fatigue_aware": "Fatigue-aware", "fatigue_aware_shrunk": "Fatigue-aware (shrunk CATE)", "oracle": "Oracle (true effects)"}
    tv = [fp["policies"][k]["pooled"]["truth"]["gain_vs_send_all_per_1000"] for k in order]
    iv = [fp["policies"][k]["pooled"]["ipw"]["gain_vs_send_all_per_1000"] for k in order]
    ie = [1.96 * fp["policies"][k]["pooled"]["ipw"]["gain_se"] for k in order]
    y = np.arange(len(order))
    ax.barh(y - 0.18, tv, height=0.34, color=[INK if k == "oracle" else STO for k in order], label="Truth (true effects)")
    ax.barh(y + 0.18, iv, height=0.34, color=GREY, xerr=ie, ecolor=INK2, capsize=2, label="Held-out IPW, 95% CI")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, [lab[k] for k in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("net value vs send-everyone, USD per 1,000 emails")
    ax.set_title("No estimated policy beats sending to everyone", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    det = fp["sleeping_dogs"]["detection"]["pooled"]["vs_true_sleeping_dog"]
    names = [("fatigue_flag", "Model fatigue flag"), ("top_decile_tau_unsub", "Top decile of unsub CATE"), ("naive_tau_unsub_positive", "Unsub CATE > 0"), ("contacts_ge_6_rule", "Reference: contacts >= 6")]
    x = np.arange(len(names))
    ax.bar(x - 0.19, [det[k]["precision"] for k, _ in names], width=0.36, color=STO, label="Precision")
    ax.bar(x + 0.19, [det[k]["recall"] for k, _ in names], width=0.36, color=AQUA, label="Recall")
    for xi, (k, _) in zip(x, names):
        ax.text(xi - 0.19, det[k]["precision"] + 0.015, f"{det[k]['precision']:.2f}", ha="center", fontsize=7)
        ax.text(xi + 0.19, det[k]["recall"] + 0.015, f"{det[k]['recall']:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [n.replace(" of ", "\nof ").replace("Reference: ", "Ref: ") for _, n in names], fontsize=7)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Finding the 'sleeping dogs' ({100 * fp['sleeping_dogs']['true_share']['pooled']:.1f}% of guests)", fontsize=9)
    ax.legend(fontsize=7.5)
    ax = axes[2]
    sb = fp["suppression_budget"]["pooled"]
    ax.plot([b["suppressed_pct"] for b in sb], [b["truth_gain_vs_send_all_per_1000"] for b in sb], color=STO, marker="o", ms=3.5, label="Truth")
    ax.plot([b["suppressed_pct"] for b in sb], [b["ipw_gain_vs_send_all_per_1000"] for b in sb], color=GREY, marker="s", ms=3.5, label="Held-out IPW")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("% of emails held back (lowest estimated net value first)")
    ax.set_ylabel("net value vs send-everyone, USD / 1,000")
    ax.set_title("Holding back guests costs money at every budget", fontsize=9)
    ax.legend(fontsize=7.5)
    _save(fig, "22_fatigue_policy.png")


STAGE_PLOTS_C = [p09_horizon_clusters, p20_qini, p21_cate_models, p22_fatigue_policy]


STAGE_PLOTS: list = list(STAGE_PLOTS_A) + list(STAGE_PLOTS_B) + list(STAGE_PLOTS_C)
