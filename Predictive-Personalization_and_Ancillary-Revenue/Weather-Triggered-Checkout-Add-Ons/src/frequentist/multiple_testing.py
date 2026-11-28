"""Multiple-testing correction (Benjamini-Hochberg FDR and Holm-Bonferroni) for AOV lift across
the 5 weather conditions and 5 property types (plus the 25 weather x property cells)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.frequentist.hypothesis_tests import welch_t
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status
from src.utils.metrics import PRIMARY, completed_orders

log = get_logger("frequentist.multiple_testing")


def correct(pvals: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    bh = multipletests(pvals, alpha=alpha, method="fdr_bh")
    holm = multipletests(pvals, alpha=alpha, method="holm")
    return pd.DataFrame({"p_raw": pvals, "p_bh": bh[1], "reject_bh": bh[0], "p_holm": holm[1], "reject_holm": holm[0]})


def _row(g: pd.DataFrame, family: str, label: str) -> dict | None:
    t, c = g[g.variant == 1][PRIMARY].to_numpy(), g[g.variant == 0][PRIMARY].to_numpy()
    if len(t) < 30 or len(c) < 30:
        return None
    r = welch_t(t, c)
    return {"family": family, "level": label, "n": len(g), "aov_control": r["mean_control"],
            "aov_treatment": r["mean_treatment"], "abs_lift": r["diff"], "rel_lift": r["rel_lift"],
            "p_value": r["p_value"]}


def slice_table(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    d = completed_orders(df)
    rows = []
    for fam, col in [("weather", "forecast_condition"), ("property", "property_type")]:
        for lvl, g in d.groupby(col):
            rows.append(_row(g, fam, str(lvl)))
    for (w, p), g in d.groupby(["forecast_condition", "property_type"]):
        rows.append(_row(g, "weather x property", f"{w} | {p}"))
    res = pd.DataFrame([r for r in rows if r])
    parts = []
    for _, grp in res.groupby("family", sort=False):          # correct within each family of tests
        adj = correct(grp["p_value"].to_numpy(), alpha)
        parts.append(pd.concat([grp.reset_index(drop=True), adj.drop(columns="p_raw")], axis=1))
    return pd.concat(parts, ignore_index=True)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.multiple_testing")
    tab = slice_table(df, cfg["experiment"]["alpha"])
    out = {"n_tests": int(len(tab)), "n_reject_raw": int((tab.p_value < 0.05).sum()),
           "n_reject_bh": int(tab.reject_bh.sum()), "n_reject_holm": int(tab.reject_holm.sum()),
           "table": tab.round(6).to_dict("records")}
    log.info("%d tests: raw %d | BH %d | Holm %d", out["n_tests"], out["n_reject_raw"], out["n_reject_bh"],
             out["n_reject_holm"])
    return out
