"""Multiple-testing correction across funnel stages and device/segment slices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.frequentist.hypothesis_tests import two_proportion_z
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("frequentist.multiple_testing")

SLICES = ["viewport_height_px", "mobile_os", "partner_segment", "traffic_source"]
METRICS = ["cta_clicked", "registration_started", "lower_funnel_completed"]


def correct(pvals: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    bh = multipletests(pvals, alpha=alpha, method="fdr_bh")
    holm = multipletests(pvals, alpha=alpha, method="holm")
    return pd.DataFrame({"p_raw": pvals, "p_bh": bh[1], "reject_bh": bh[0], "p_holm": holm[1], "reject_holm": holm[0]})


def slice_table(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        t, c = df[df.variant == 1], df[df.variant == 0]
        r = two_proportion_z(int(t[m].sum()), len(t), int(c[m].sum()), len(c))
        rows.append({"metric": m, "slice": "ALL", "level": "all", "n": len(df), **r})
        for s in SLICES:
            for lvl, g in df.groupby(s):
                t, c = g[g.variant == 1], g[g.variant == 0]
                if len(t) < 50 or len(c) < 50:
                    continue
                r = two_proportion_z(int(t[m].sum()), len(t), int(c[m].sum()), len(c))
                rows.append({"metric": m, "slice": s, "level": str(lvl), "n": len(g), **r})
    res = pd.DataFrame(rows)
    adj = correct(res["p_value"].to_numpy(), alpha)
    return pd.concat([res.reset_index(drop=True), adj.drop(columns="p_raw")], axis=1)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.multiple_testing")
    tab = slice_table(df, cfg["experiment"]["alpha"])
    out = {"n_tests": int(len(tab)), "n_reject_raw": int((tab.p_value < 0.05).sum()),
           "n_reject_bh": int(tab.reject_bh.sum()), "n_reject_holm": int(tab.reject_holm.sum()),
           "table": tab[["metric", "slice", "level", "n", "rel_lift", "abs_lift", "p_value", "p_bh", "p_holm",
                         "reject_bh", "reject_holm"]].round(6).to_dict("records")}
    log.info("%d tests: raw %d | BH %d | Holm %d", out["n_tests"], out["n_reject_raw"], out["n_reject_bh"], out["n_reject_holm"])
    return out
