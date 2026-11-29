"""Email metrics per stream: Open Rate, CTOR (= clicks / opens), conversion, Revenue Per Email (RPE), unsubscribe, SRM, and the
control / peak cell definitions every stage shares.  `deployment_mode` is the arm (0 uniform Thursday-10:00 batch, 1 STO / trigger)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import domain as D

ARM = "deployment_mode"


# ---------------------------------------------------------------------------------------------------------------
# sample-ratio mismatch and intervals
# ---------------------------------------------------------------------------------------------------------------
def srm_chi_square(n_control: int, n_treatment: int, expected_ratio: float = 0.5, alert_p: float = 0.001) -> dict:
    total = n_control + n_treatment
    exp = np.array([total * (1 - expected_ratio), total * expected_ratio])
    obs = np.array([n_control, n_treatment])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "p_value": p, "n_control": int(n_control), "n_treatment": int(n_treatment), "srm_alert": bool(p < alert_p)}


def srm_from_df(df: pd.DataFrame, alert_p: float = 0.001) -> dict:
    n1 = int((df[ARM] == 1).sum())
    return srm_chi_square(len(df) - n1, n1, 0.5, alert_p)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


# ---------------------------------------------------------------------------------------------------------------
# cells: the uniform Thursday-10:00 control and the intent-aligned peak window of each stream
# ---------------------------------------------------------------------------------------------------------------
def peak_mask(df: pd.DataFrame, stream: str, cfg: dict) -> pd.Series:
    """Treated emails of `stream` inside its aligned peak window (Leisure: Wednesday, F&B: Tuesday or Wednesday, trigger: lag <= 1h)."""
    pk = cfg["targets"][stream]["peak"]
    m = (df.campaign_stream == stream) & (df[ARM] == 1)
    if "lags" in pk:
        return m & df.trigger_lag_minutes.isin(pk["lags"])
    return m & df.send_day_of_week.isin(pk["days"])


def control_mask(df: pd.DataFrame, stream: str) -> pd.Series:
    return (df.campaign_stream == stream) & (df[ARM] == 0)


def cell_stats(a: pd.DataFrame) -> dict:
    n, no, nc = len(a), int(a.opened.sum()), int(a.clicked.sum())
    nv, nu = int(a.converted.sum()), int(a.unsubscribed.sum())
    rev = float(a.revenue_usd.sum())
    return {"n_sends": n, "n_open": no, "n_click": nc, "n_conv": nv, "n_unsub": nu, "revenue_usd": rev,
            "open_rate": no / n if n else float("nan"), "ctor": nc / no if no else float("nan"), "ctr": nc / n if n else float("nan"),
            "conversion_rate": nv / n if n else float("nan"), "rpe_usd": rev / n if n else float("nan"),
            "unsub_rate": nu / n if n else float("nan"),
            "booking_value_usd": rev / nv if nv else float("nan")}


def stream_summary(df: pd.DataFrame, stream: str, cfg: dict) -> dict:
    d = df[df.campaign_stream == stream]
    c, t = d[d[ARM] == 0], d[d[ARM] == 1]
    pk = peak_mask(df, stream, cfg)
    out = {"control": cell_stats(c), "treated_all": cell_stats(t), "peak": cell_stats(df[pk]), "lift": {}}
    for k, cv in out["control"].items():
        if k.startswith("n_") or k == "revenue_usd":
            continue
        tv = out["peak"][k]
        out["lift"][k] = {"abs": tv - cv, "rel": (tv - cv) / cv if cv else float("nan")}
    cc, pp = out["control"], out["peak"]
    out["multiplier"] = {"open": pp["open_rate"] / cc["open_rate"], "ctor": pp["ctor"] / cc["ctor"],
                         "conversion": pp["conversion_rate"] / cc["conversion_rate"], "rpe": pp["rpe_usd"] / cc["rpe_usd"]}
    out["unsub_reduction_peak"] = 1 - pp["unsub_rate"] / cc["unsub_rate"] if cc["unsub_rate"] else float("nan")
    out["unsub_reduction_all_treated"] = 1 - out["treated_all"]["unsub_rate"] / cc["unsub_rate"] if cc["unsub_rate"] else float("nan")
    out["srm"] = srm_from_df(d)
    return out


def stream_summaries(df: pd.DataFrame, cfg: dict) -> dict:
    return {s: stream_summary(df, s, cfg) for s in D.STREAMS if (df.campaign_stream == s).any()}


# ---------------------------------------------------------------------------------------------------------------
# slices
# ---------------------------------------------------------------------------------------------------------------
def day_table(df: pd.DataFrame, stream: str) -> pd.DataFrame:
    """Treated emails of `stream` by send day of week (all dayparts pooled) - the day-of-week surface."""
    d = df[(df.campaign_stream == stream) & (df[ARM] == 1)]
    rows = []
    for day in D.DAYS:
        a = d[d.send_day_of_week == day]
        if len(a):
            rows.append({"day": day, **cell_stats(a)})
    return pd.DataFrame(rows)


def slot_table(df: pd.DataFrame, stream: str) -> pd.DataFrame:
    """Treated emails of `stream` by (day, daypart) slot."""
    d = df[(df.campaign_stream == stream) & (df[ARM] == 1)]
    rows = []
    for (day, part), a in d.groupby(["send_day_of_week", "send_daypart"], observed=True):
        rows.append({"day": day, "daypart": part, "slot_id": D.DAYS.index(day) * D.N_PARTS + D.DAYPARTS.index(part), **cell_stats(a)})
    return pd.DataFrame(rows).sort_values("slot_id").reset_index(drop=True)


def lag_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.campaign_stream == D.TRIGGER) & (df[ARM] == 1)]
    return pd.DataFrame([{"lag_minutes": int(l), **cell_stats(a)} for l, a in d.groupby("trigger_lag_minutes")])


def segment_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per-slice control / treatment rates and relative lifts."""
    keys = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in df.groupby(keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        c, t = g[g[ARM] == 0], g[g[ARM] == 1]
        row = {**dict(zip(keys, key)), "n_control": len(c), "n_treatment": len(t)}
        for name, col in (("open", "opened"), ("conv", "converted"), ("unsub", "unsubscribed"), ("rpe", "revenue_usd")):
            row[f"{name}_control"], row[f"{name}_treatment"] = c[col].mean(), t[col].mean()
            row[f"{name}_rel_lift"] = (t[col].mean() / c[col].mean() - 1) if c[col].mean() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# guardrails and value
# ---------------------------------------------------------------------------------------------------------------
def pooled_unsub_reduction(df: pd.DataFrame, cfg: dict) -> dict:
    """Unsubscribe rate of the aligned-peak cells (all streams pooled) vs the Thursday-10:00 control rows of the same streams."""
    cm = pd.concat([control_mask(df, s) for s in D.STREAMS], axis=1).any(axis=1)
    pm = pd.concat([peak_mask(df, s, cfg) for s in D.STREAMS], axis=1).any(axis=1)
    c, p = df[cm], df[pm]
    # weight each control stream by the peak cell's stream mix so the comparison is mix-adjusted
    w = p.campaign_stream.value_counts(normalize=True)
    rc = sum(w[s] * df[control_mask(df, s)].unsubscribed.mean() for s in w.index)
    rp = p.unsubscribed.mean()
    return {"control_rate": float(rc), "peak_rate": float(rp), "reduction": float(1 - rp / rc), "n_control": len(c), "n_peak": len(p),
            "n_unsub_peak": int(p.unsubscribed.sum())}


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    need = cfg["unsub"]["reduction"]
    out = {}
    for s, sm in stream_summaries(df, cfg).items():
        out[s] = {"unsub_reduction_peak": sm["unsub_reduction_peak"], "unsub_reduction_all_treated": sm["unsub_reduction_all_treated"],
                  "unsub_guardrail_met": bool(sm["unsub_reduction_peak"] > need - 0.05),
                  "delta_rpe_peak": sm["lift"]["rpe_usd"]["abs"], "delta_rpe_all_treated": sm["treated_all"]["rpe_usd"] - sm["control"]["rpe_usd"],
                  "rpe_breached": bool(sm["treated_all"]["rpe_usd"] < sm["control"]["rpe_usd"])}
    return out


def incremental_value(df: pd.DataFrame, cfg: dict) -> dict:
    """Incremental bookings and revenue per 1,000 emails sent in the aligned peak window vs the Thursday batch, and in total."""
    out = {}
    for s, sm in stream_summaries(df, cfg).items():
        c, p = sm["control"], sm["peak"]
        out[s] = {"incremental_bookings_per_1000": 1000 * (p["conversion_rate"] - c["conversion_rate"]),
                  "incremental_revenue_per_1000_usd": 1000 * (p["rpe_usd"] - c["rpe_usd"]),
                  "total_incremental_revenue_usd": (p["rpe_usd"] - c["rpe_usd"]) * p["n_sends"], "n_peak_sends": p["n_sends"],
                  "unsubscribes_avoided_per_1000": 1000 * (c["unsub_rate"] - p["unsub_rate"])}
    return out
