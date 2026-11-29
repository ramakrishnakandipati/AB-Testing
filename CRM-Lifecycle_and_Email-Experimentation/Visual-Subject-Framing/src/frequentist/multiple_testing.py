"""Stage 2d - multiplicity control across property x campaign x (cell vs control) x metric hypotheses.

SIMULATED data. Family: 2 properties x 2 campaigns x 3 treatment cells (vs control cell 0) x 5 metrics (open, CTR, CTOR, booking CVR, RPE)
= 60 two-sided tests (z-tests / delta-method / Welch from factorial_tests.compare). Benjamini-Hochberg (FDR q) and Holm (FWER alpha) are
applied across the whole family and within each metric family. Hypothesis p-values below 1e-300 are floored at 1e-300.
Caveats: tests are positively dependent through shared control rows (BH remains valid under PRDS, Holm is valid regardless); the
metrics are nested (CTR = open x CTOR), so the 60 hypotheses are not independent; low-powered slices (RPE, CVR in small property x
campaign cells) are expected not to survive correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src import domain as D
from src.frequentist.factorial_tests import METRICS, compare
from src.utils.gpu_backend import get_logger

log = get_logger("multiple_testing")


def build_hypotheses(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (prop, camp), g in df.groupby(["property_name", "campaign_type"], observed=True):
        ctrl = g[g.cell == 0]
        for k in (1, 2, 3):
            a = g[g.cell == k]
            for m in METRICS:
                r = compare(a, ctrl, m)
                rows.append({"property": str(prop), "campaign": str(camp), "cell": k, "cell_name": D.CELL_NAMES[k], "metric": m,
                             "diff": r["diff"], "rel_lift": r["rel_lift"], "p_value": max(float(r["p_value"]), 1e-300)})
    return pd.DataFrame(rows)


def adjust(p: np.ndarray, alpha: float, q: float) -> dict:
    return {"bh_q": multipletests(p, alpha=q, method="fdr_bh")[1], "bh_reject": multipletests(p, alpha=q, method="fdr_bh")[0],
            "holm_p": multipletests(p, alpha=alpha, method="holm")[1], "holm_reject": multipletests(p, alpha=alpha, method="holm")[0]}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    alpha, q = cfg["experiment"]["alpha"], cfg["experiment"]["fdr_q"]
    h = build_hypotheses(df)
    adj = adjust(h.p_value.to_numpy(), alpha, q)
    h["raw_reject"] = h.p_value < alpha
    h["bh_q_value"], h["bh_reject"], h["holm_p"], h["holm_reject"] = adj["bh_q"], adj["bh_reject"], adj["holm_p"], adj["holm_reject"]
    by_metric = {}
    for m, g in h.groupby("metric"):
        a = adjust(g.p_value.to_numpy(), alpha, q)
        by_metric[m] = {"n_tests": int(len(g)), "raw_rejections": int(g.raw_reject.sum()), "bh_rejections": int(a["bh_reject"].sum()),
                        "holm_rejections": int(a["holm_reject"].sum())}
    by_cell = {int(k): {"n_tests": int(len(g)), "raw_rejections": int(g.raw_reject.sum()), "bh_rejections": int(g.bh_reject.sum()),
                        "holm_rejections": int(g.holm_reject.sum())} for k, g in h.groupby("cell")}
    survivors_raw_not_holm = h[h.raw_reject & ~h.holm_reject]
    table = h.sort_values("p_value").reset_index(drop=True)
    return {
        "alpha": alpha, "fdr_q": q, "n_hypotheses": int(len(h)),
        "family": "property x campaign x cell-vs-control x metric",
        "raw_rejections": int(h.raw_reject.sum()), "bh_rejections": int(h.bh_reject.sum()), "holm_rejections": int(h.holm_reject.sum()),
        "expected_false_rejections_uncorrected_if_all_null": float(alpha * len(h)),
        "lost_after_holm": [f"{r.property}|{r.campaign}|C{r.cell}|{r.metric}" for r in survivors_raw_not_holm.itertuples()],
        "by_metric": by_metric, "by_cell": by_cell,
        "hypotheses": table.to_dict(orient="records"),
        "headline": {"raw": int(h.raw_reject.sum()), "bh": int(h.bh_reject.sum()), "holm": int(h.holm_reject.sum()), "of": int(len(h))},
        "caveats": ["SIMULATED data; most true effects are non-zero by construction, so rejections are not a false-discovery check.",
                    "Hypotheses are dependent (shared control rows, nested funnel metrics); BH is valid under PRDS, Holm universally.",
                    "RPE and CVR slices are low powered; non-rejection there is absence of evidence, not evidence of no effect."],
    }
