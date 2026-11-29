"""300 DPI Matplotlib / Seaborn plots written to outputs/plots/.  All data is SIMULATED."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import domain as D
from src.utils import metrics as M
from src.utils.gpu_backend import get_logger

log = get_logger("visualizer")
PLOTS = Path(__file__).resolve().parents[2] / "outputs" / "plots"
CELL_COL = {0: "#8c8c8c", 1: "#e69f00", 2: "#0072b2", 3: "#009e73"}
sns.set_theme(style="whitegrid", context="talk")


def _save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=300)
    plt.close(fig)


def p01_funnel_cells(df, res):
    t = M.cell_table(df)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.5))
    for a, (col, ttl, pct) in zip(ax, [("open_rate", "Open rate", True), ("ctr", "CTR (clicks / sends)", True),
                                       ("ctor", "CTOR (clicks / opens)", True), ("rpe_usd", "Revenue per email ($)", False)]):
        v = t[col] * (100 if pct else 1)
        a.bar([D.CELL_SHORT[k].replace(" ", "\n", 1) for k in t.cell], v, color=[CELL_COL[k] for k in t.cell])
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.2f}" + ("%" if pct else ""), ha="center", va="bottom", fontsize=13)
        a.set_title(ttl)
        a.tick_params(axis="x", labelsize=10)
    fig.suptitle("2x2 factorial - four creative cells (cells 2 and 3 are derived assumptions)")
    _save(fig, "01_cell_funnel.png")


def p02_interaction(df, res):
    t = M.cell_table(df).set_index("cell")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, (col, ttl) in zip(ax, [("ctr", "CTR"), ("open_rate", "Open rate")]):
        for cp, lab, c in ((0, "Vague copy", "#8c8c8c"), (1, "Descriptive copy", "#009e73")):
            a.plot(["Lifestyle", "Room Hero"], [t.loc[cp, col] * 100, t.loc[2 + cp, col] * 100], marker="o", lw=3, color=c, label=lab)
        a.set_title(f"{ttl} interaction plot")
        a.set_ylabel("%")
        a.legend()
    _save(fig, "02_interaction.png")


def p03_property_split(df, res):
    t = M.cell_table(df, "property_name")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=t.assign(ctr=t.ctr * 100, cellname=t.cell.map(D.CELL_SHORT)), x="cellname", y="ctr", hue="property_name", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("CTR (%)")
    ax.set_title("CTR by cell and property")
    _save(fig, "03_property_ctr.png")


def p04_posteriors(df, res):
    b = res.get("stage3_bayesian", {}).get("metrics", {})
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, m, ttl in zip(ax, ("ctr", "rpe_usd"), ("CTR", "RPE ($)")):
        for k in range(4):
            c = b[m][str(k)]
            lo, hi = c["ci95"]
            a.errorbar(c["mean"], k, xerr=[[c["mean"] - lo], [hi - c["mean"]]], fmt="o", color=CELL_COL[k], capsize=6, ms=10, lw=3)
        a.set_yticks(range(4))
        a.set_yticklabels([D.CELL_SHORT[k] for k in range(4)])
        a.set_title(f"{ttl} posterior mean and 95% CrI")
    _save(fig, "04_bayes_posteriors.png")


def p05_hazard(df, res):
    s = res.get("stage5_survival", {})
    h = np.array(s["hours_axis"])
    fig, ax = plt.subplots(figsize=(11, 6))
    for k in range(4):
        c = s["by_cell"][str(k)]
        ax.plot(h, np.array(c["cum_incidence_observed"]) * 100, color=CELL_COL[k], lw=3, label=D.CELL_SHORT[k])
        ax.plot(h, np.array(c["cum_incidence_model"]) * 100, color=CELL_COL[k], lw=1.5, ls="--")
    ax.axvline(2, color="k", ls=":")
    ax.set_xlim(0, 24)
    ax.set_xlabel("hours after send")
    ax.set_ylabel("cumulative clicks per send (%)")
    ax.set_title("Click velocity (solid observed, dashed hazard model; dotted = 2 h)")
    ax.legend()
    _save(fig, "05_click_velocity.png")


def p06_bandits(df, res):
    pol = res.get("stage4_bandits", {}).get("policies", {})
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, p in pol.items():
        y = p["regret_curve_vs_best_fixed"]
        ax.plot(np.linspace(0, 60000, len(y)), y, lw=3, label=name)
    ax.axhline(0, color="k", ls=":")
    ax.set_xlabel("rounds")
    ax.set_ylabel("clicks lost vs always-Cell-3 (cumulative)")
    ax.set_title("Bandit regret vs the best fixed cell (a positive curve = loses)")
    ax.legend()
    _save(fig, "06_bandit_regret.png")


def p07_cate_by_segment(df, res):
    rows = res["stage6_dml"]["group_tables"]["click"]["guest_segment"]
    g = pd.DataFrame([{"guest_segment": r["guest_segment"], "truth": r["true_cate"], "observed": r["observed_uplift"], **r["models"]}
                      for r in rows])
    fig, ax = plt.subplots(figsize=(12, 6))
    g.set_index("guest_segment").mul(100).plot.bar(ax=ax)
    ax.set_ylabel("effect of Room Hero on CTR (pp)")
    ax.set_xlabel("")
    ax.set_title("Heterogeneous effect of room framing by guest segment (truth vs estimates)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "07_cate_segment.png")


def p08_learner_recovery(df, res):
    L = res["stage6_meta_learners"]["learners"]
    rows = []
    for name, v in L.items():
        m = v.get("click", v) if isinstance(v, dict) else {}
        gs = m.get("group_spearman") if isinstance(m, dict) else None
        if gs is not None:
            rows.append((name, gs))
    if not rows:
        return
    s = pd.DataFrame(rows, columns=["learner", "group_spearman"]).sort_values("group_spearman")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(s.learner, s.group_spearman, color="#0072b2")
    ax.set_xlabel("group-level Spearman vs true CATE (click)")
    ax.set_title("CATE recovery by learner")
    _save(fig, "08_learner_recovery.png")


def make_all(df: pd.DataFrame, res: dict) -> None:
    for fn in (p01_funnel_cells, p02_interaction, p03_property_split, p04_posteriors, p05_hazard, p06_bandits, p07_cate_by_segment,
               p08_learner_recovery):
        try:
            fn(df, res)
        except Exception as ex:                                  # one broken plot must not stop the rest
            log.error("%s failed: %s: %s", fn.__name__, type(ex).__name__, ex)
    log.info("plots written to %s", PLOTS)
