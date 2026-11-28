"""Multiple-testing correction (Benjamini-Hochberg FDR and Holm-Bonferroni) for booking-CVR lift across brands,
referrer channels, loyalty tiers, devices and brand x channel cells."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.frequentist.hypothesis_tests import counts, two_proportion_z
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("frequentist.multiple_testing")


def correct(pvals: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    bh = multipletests(pvals, alpha=alpha, method="fdr_bh")
    holm = multipletests(pvals, alpha=alpha, method="holm")
    return pd.DataFrame({"p_raw": pvals, "p_bh": bh[1], "reject_bh": bh[0], "p_holm": holm[1], "reject_holm": holm[0]})


def slice_table(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    specs = [("brand", ["brand"]), ("channel", ["referrer_channel"]), ("loyalty", ["user_loyalty_status"]),
             ("device", ["device_type"]), ("brand x channel", ["brand", "referrer_channel"])]
    for fam, cols in specs:
        for key, g in df.groupby(cols):
            x1, n1, x0, n0 = counts(g)
            if min(n1, n0) < 50 or (x1 + x0) == 0:
                continue
            r = two_proportion_z(x1, n1, x0, n0)
            rows.append({"family": fam, "level": " | ".join(map(str, key)) if isinstance(key, tuple) else str(key),
                         "n": len(g), "cvr_control": r["p_control"], "cvr_treatment": r["p_treatment"],
                         "abs_lift": r["abs_lift"], "rel_lift": r["rel_lift"], "p_value": r["p_value"]})
    res = pd.DataFrame(rows)
    parts = []
    for _, grp in res.groupby("family", sort=False):
        adj = correct(grp["p_value"].to_numpy(), alpha)
        parts.append(pd.concat([grp.reset_index(drop=True), adj.drop(columns="p_raw")], axis=1))
    return pd.concat(parts, ignore_index=True)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.multiple_testing")
    tab = slice_table(df, cfg["experiment"]["alpha"])
    out = {"n_tests": int(len(tab)), "n_reject_raw": int((tab.p_value < 0.05).sum()),
           "n_reject_bh": int(tab.reject_bh.sum()), "n_reject_holm": int(tab.reject_holm.sum()),
           "table": tab.round(8).to_dict("records")}
    log.info("%d tests: raw %d | BH %d | Holm %d", out["n_tests"], out["n_reject_raw"], out["n_reject_bh"],
             out["n_reject_holm"])
    return out
