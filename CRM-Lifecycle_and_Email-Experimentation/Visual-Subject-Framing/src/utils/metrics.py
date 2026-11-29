"""Email metrics for the 2x2 factorial: Open Rate, CTR (clicks/sends), CTOR (clicks/opens), Booking CVR (bookings/sends), Revenue Per
Email (RPE), unsubscribe guardrail, 4-cell SRM check, intervals and factorial main-effect summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import domain as D


def srm_chi_square(counts: list[int] | np.ndarray, expected: list[float] | None = None, alert_p: float = 0.001) -> dict:
    obs = np.asarray(counts, float)
    exp = np.full(len(obs), obs.sum() / len(obs)) if expected is None else np.asarray(expected, float) / np.sum(expected) * obs.sum()
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=len(obs) - 1))
    return {"chi2": chi2, "p_value": p, "counts": [int(x) for x in obs], "srm_alert": bool(p < alert_p)}


def srm_from_df(df: pd.DataFrame, alert_p: float = 0.001) -> dict:
    return srm_chi_square(df.cell.value_counts().sort_index().reindex(range(4), fill_value=0).to_numpy(), alert_p=alert_p)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def cell_stats(a: pd.DataFrame) -> dict:
    n, no, nc, nb, nu = len(a), int(a.opened.sum()), int(a.clicked.sum()), int(a.booked.sum()), int(a.unsubscribed.sum())
    rev = float(a.revenue_usd.sum())
    return {"n_sends": n, "n_open": no, "n_click": nc, "n_book": nb, "n_unsub": nu, "revenue_usd": rev,
            "open_rate": no / n if n else float("nan"), "ctr": nc / n if n else float("nan"), "ctor": nc / no if no else float("nan"),
            "booking_cvr": nb / n if n else float("nan"), "rpe_usd": rev / n if n else float("nan"),
            "unsub_rate": nu / n if n else float("nan"), "booking_value_usd": rev / nb if nb else float("nan"),
            "click_to_book": nb / nc if nc else float("nan")}


def cell_table(df: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """One row per cell (optionally per slice x cell) with every funnel metric and a relative lift vs the control cell of the slice."""
    keys = [] if by is None else ([by] if isinstance(by, str) else list(by))
    rows = []
    groups = [((), df)] if not keys else list(df.groupby(keys, observed=True))
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        ctrl = cell_stats(g[g.cell == 0]) if (g.cell == 0).any() else None
        for k in range(4):
            a = g[g.cell == k]
            if not len(a):
                continue
            st = cell_stats(a)
            row = {**dict(zip(keys, key)), "cell": k, "cell_name": D.CELL_NAMES[k], **st}
            for m in ("open_rate", "ctr", "ctor", "booking_cvr", "rpe_usd"):
                row[f"{m}_rel_lift"] = st[m] / ctrl[m] - 1 if ctrl and ctrl[m] else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def main_effects(df: pd.DataFrame) -> dict:
    """Marginal main effects of each factor: pooled across the other factor (e.g. room vs lifestyle on CTR/CTOR, descriptive vs vague on open)."""
    out = {}
    for fac, col in (("visual_room", "visual_room"), ("copy_descriptive", "copy_descriptive")):
        a0, a1 = cell_stats(df[df[col] == 0]), cell_stats(df[df[col] == 1])
        out[fac] = {m: {"level0": a0[m], "level1": a1[m], "abs": a1[m] - a0[m], "rel": a1[m] / a0[m] - 1}
                    for m in ("open_rate", "ctr", "ctor", "booking_cvr", "rpe_usd", "unsub_rate")}
    return out


def interaction_summary(df: pd.DataFrame, metric: str = "ctr") -> dict:
    """Additive vs multiplicative interaction on a rate metric from the four cell means."""
    c = [cell_stats(df[df.cell == k])[metric] for k in range(4)]
    return {"cells": c, "additive_interaction": c[3] - c[2] - c[1] + c[0], "ratio_interaction": (c[3] * c[0]) / (c[1] * c[2]) if c[1] * c[2] else float("nan")}


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    t = cell_table(df)
    base = float(t.loc[t.cell == 0, "unsub_rate"].iloc[0])
    return {int(r.cell): {"unsub_rate": float(r.unsub_rate), "rel_vs_control": float(r.unsub_rate / base - 1),
                          "breach": bool(r.unsub_rate / base - 1 > cfg["guardrails"]["unsub_max_increase_rel"])} for r in t.itertuples()}
