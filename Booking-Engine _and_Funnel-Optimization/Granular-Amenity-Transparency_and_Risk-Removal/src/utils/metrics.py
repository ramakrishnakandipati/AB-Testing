"""Core experiment metrics and the Sample Ratio Mismatch (SRM) diagnostic."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def conversion_rate(df: pd.DataFrame) -> float:
    return float(df["booked"].mean())


def ctr(df: pd.DataFrame) -> float:
    return float(df["hero_clicked"].mean())


def cancellation_rate(df: pd.DataFrame) -> float:
    b = df["booked"].sum()
    return float(df["cancelled_later"].sum() / b) if b else float("nan")


def net_revenue_per_session(df: pd.DataFrame) -> float:
    return float(df["net_revenue_usd"].mean())


def summarize_arm(df: pd.DataFrame) -> dict[str, float]:
    return {"n": int(len(df)), "ctr": ctr(df), "cvr": conversion_rate(df),
            "cancel_rate": cancellation_rate(df), "net_rev_per_session": net_revenue_per_session(df)}


def srm_check(counts: list[int] | np.ndarray, expected_ratio: list[float] | None = None,
              alpha: float = 0.001) -> dict:
    """Chi-square goodness-of-fit of observed arm sizes vs. the intended allocation."""
    obs = np.asarray(counts, dtype=float)
    ratio = np.asarray(expected_ratio if expected_ratio is not None else np.ones(len(obs)), dtype=float)
    exp = obs.sum() * ratio / ratio.sum()
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=len(obs) - 1))
    return {"counts": obs.astype(int).tolist(), "expected": exp.round(1).tolist(), "chi2": chi2,
            "p_value": p, "alert": bool(p < alpha),
            "status": "SRM DETECTED - do not trust results" if p < alpha else "OK"}
