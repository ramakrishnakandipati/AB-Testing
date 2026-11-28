"""Shared task construction and uplift evaluation (AUUC, Qini, uplift@k, PEHE vs. ground truth)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.bandits.contextual_bandits import context_matrix

TASKS = {
    # name: (row filter, treatment column, ground-truth tau column)
    "risk": (None, "exp_risk_transparency", "true_tau_book_risk"),
    # combined Risk Removal + Scarcity: only sessions where both or neither were shown
    "risk_plus_scarcity": ("combo", "exp_risk_transparency", "true_tau_book_risk_scarcity"),
}


def make_task(df: pd.DataFrame, task: str = "risk", outcome: str = "booked"):
    flt, tcol, tau_col = TASKS[task]
    d = df[df.exp_risk_transparency == df.exp_scarcity_cue] if flt == "combo" else df
    d = d.reset_index(drop=True)
    X = context_matrix(d)[:, :-1]  # drop bias column
    extra = d[["exp_hero_visual"] + ([] if flt == "combo" else ["exp_scarcity_cue"])].values.astype(np.float32)
    X = np.hstack([X, extra])
    return X, d[tcol].values.astype(int), d[outcome].values.astype(float), d[tau_col].values.astype(float), d


def uplift_curve(score: np.ndarray, t: np.ndarray, y: np.ndarray):
    """Cumulative incremental outcome when targeting users in descending score order."""
    order = np.argsort(-score, kind="stable")
    t, y = t[order], y[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    k = np.arange(1, len(t) + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        uplift_gain = (np.where(nt > 0, yt / nt, 0) - np.where(nc > 0, yc / nc, 0)) * k  # "uplift" curve
        qini = yt - np.where(nc > 0, yc * nt / nc, 0)                                      # Qini curve
    return k / len(t), uplift_gain, qini


def _area(x, y):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def evaluate_uplift(score: np.ndarray, t: np.ndarray, y: np.ndarray, tau_true: np.ndarray | None = None) -> dict:
    x, ug, q = uplift_curve(score, t, y)
    x0, ug0, q0 = np.r_[0, x], np.r_[0, ug], np.r_[0, q]
    random_line = ug0[-1] * x0
    qrandom = q0[-1] * x0

    def top(frac):
        m = np.argsort(-score, kind="stable")[: int(frac * len(score))]
        tt, yy = t[m], y[m]
        return float(yy[tt == 1].mean() - yy[tt == 0].mean())

    out = {"auuc": _area(x0, ug0 - random_line), "qini_coefficient": _area(x0, q0 - qrandom),
           "uplift_at_20": top(0.2), "uplift_at_30": top(0.3)}
    if tau_true is not None:
        out["pehe"] = float(np.sqrt(np.mean((score - tau_true) ** 2)))
        out["corr_with_true_tau"] = float(np.corrcoef(score, tau_true)[0, 1])
        # noise-free AUUC: cumulative *true* effect in score order, above the random-targeting line
        ts = tau_true[np.argsort(-score, kind="stable")]
        curve = np.r_[0, np.cumsum(ts)]
        out["auuc_true_tau"] = _area(x0, curve - curve[-1] * x0)
    return out


def curve_for_plot(score, t, y):
    x, ug, q = uplift_curve(score, t, y)
    return {"x": np.r_[0, x].tolist(), "uplift": np.r_[0, ug].tolist(), "qini": np.r_[0, q].tolist()}
