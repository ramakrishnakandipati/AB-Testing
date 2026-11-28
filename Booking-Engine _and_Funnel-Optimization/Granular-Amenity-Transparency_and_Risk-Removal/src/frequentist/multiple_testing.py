"""FDR / FWER control and anytime-valid e-values for 1,000+ concurrent experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.frequentist.hypothesis_tests import two_proportion_ztest


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def holm_bonferroni(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p)
    m = len(p)
    rej = np.zeros(m, bool)
    for i, j in enumerate(np.argsort(p)):
        if p[j] <= alpha / (m - i):
            rej[j] = True
        else:
            break
    return rej


def e_values_binary(x_c, n_c, x_t, n_t, tau2: float = 4e-4) -> np.ndarray:
    """Normal-mixture likelihood ratio (mSPRT at the final n): a valid e-value under the null."""
    x_c, n_c, x_t, n_t = (np.asarray(a, float) for a in (x_c, n_c, x_t, n_t))
    pc, pt = x_c / n_c, x_t / n_t
    V = pc * (1 - pc) / n_c + pt * (1 - pt) / n_t + 1e-15
    d = pt - pc
    return np.sqrt(V / (V + tau2)) * np.exp(np.minimum(tau2 * d ** 2 / (2 * V * (V + tau2)), 700))


def e_bh(e: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """e-BH procedure (Wang & Ramdas): FDR control under arbitrary dependence."""
    e = np.asarray(e)
    m = len(e)
    order = np.argsort(-e)
    ok = e[order] >= m / (alpha * np.arange(1, m + 1))
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def analyze_background_tests(bg: pd.DataFrame, alpha: float = 0.05) -> dict:
    res = [two_proportion_ztest(int(r.conv_control), int(r.n_control), int(r.conv_treatment), int(r.n_treatment))
           for r in bg.itertuples()]
    p = np.array([r["p_value"] for r in res])
    e = e_values_binary(bg.conv_control.values, bg.n_control.values, bg.conv_treatment.values, bg.n_treatment.values)
    truth = ~bg.is_true_null.values
    methods = {"Uncorrected": p < alpha, "Holm-Bonferroni": holm_bonferroni(p, alpha),
               "Benjamini-Hochberg": benjamini_hochberg(p, alpha), "e-BH (e-values)": e_bh(e, alpha)}
    table = []
    for name, rej in methods.items():
        tp, fp = int((rej & truth).sum()), int((rej & ~truth).sum())
        table.append({"method": name, "rejections": int(rej.sum()), "true_positives": tp, "false_positives": fp,
                      "empirical_fdr": fp / max(int(rej.sum()), 1), "power": tp / max(int(truth.sum()), 1)})
    return {"n_tests": len(bg), "n_true_effects": int(truth.sum()), "table": table,
            "p_values": p.tolist(), "e_values": e.tolist(), "is_true_effect": truth.tolist()}
