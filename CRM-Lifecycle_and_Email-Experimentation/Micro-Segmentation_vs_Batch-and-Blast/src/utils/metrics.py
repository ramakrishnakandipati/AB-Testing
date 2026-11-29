"""CRM metrics per tier: open rate, CTR, conversion, unsubscribe, repeat-stay rate, the 10x conversion multiplier,
unsubscribe guardrail, audience-size cap check and SRM diagnostics.  `campaign_type` is the arm (0 blast, 1 micro)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import domain as D

ARM = "campaign_type"
SIZE_BANDS = [0, 1000, 2500, 5000, 50000, 75000, np.inf]
SIZE_LABELS = ["<1k", "1k-2.5k", "2.5k-5k", "5k-50k", "50k-75k", "75k+"]   # 5k-50k is empty by design (no mid-size sends)


# ---------------------------------------------------------------------------------------------------------------
# sample-ratio mismatch
# ---------------------------------------------------------------------------------------------------------------
def srm_chi_square(n_control: int, n_treatment: int, expected_ratio: float = 0.5, alert_p: float = 0.001) -> dict:
    total = n_control + n_treatment
    exp = np.array([total * (1 - expected_ratio), total * expected_ratio])
    obs = np.array([n_control, n_treatment])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "p_value": p, "n_control": int(n_control), "n_treatment": int(n_treatment),
            "srm_alert": bool(p < alert_p)}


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
# arm summaries
# ---------------------------------------------------------------------------------------------------------------
def _mean(a: pd.DataFrame, col: str) -> float:
    return float(a[col].mean()) if col in a and a[col].notna().any() else float("nan")


def _arm(a: pd.DataFrame, tier: str) -> dict:
    prim = D.PRIMARY[tier]
    b = a[a["y_primary"] == 1]
    out = {"n_sends": int(len(a)), "n_open": int(a.opened.sum()), "n_click": int(a.clicked.sum()),
           "n_unsub": int(a.unsubscribed.sum()), "n_primary": int(a["y_primary"].sum()),
           "open_rate": _mean(a, "opened"), "ctr": _mean(a, "clicked"),
           "click_to_open": float(a.clicked.sum() / max(a.opened.sum(), 1)),
           "unsub_rate": _mean(a, "unsubscribed"), "primary_rate": _mean(a, "y_primary"),
           "adr_usd": float(b.adr_usd.mean()) if len(b) else float("nan"),
           "room_revenue_per_contact": _mean(a, "room_revenue_usd"),
           "net_revenue_per_contact": _mean(a, "net_revenue_usd"),
           "offer_cost_per_contact": _mean(a, "offer_cost_usd"),
           "ota_commission_per_contact": _mean(a, "ota_commission_usd"),
           "ota_booking_rate": _mean(a, "ota_booked"),
           "mean_audience_size": float(a.campaign_audience_size.mean())}
    if prim == "converted":
        out["conversion_rate"] = out["primary_rate"]
        out["click_to_conversion"] = float(a.converted.sum() / max(a.clicked.sum(), 1))
    else:
        out["repeat_rate"] = out["primary_rate"]
    return out


def arm_summary(df: pd.DataFrame, tier: str) -> dict:
    out = {"control": _arm(df[df[ARM] == 0], tier), "treatment": _arm(df[df[ARM] == 1], tier), "lift": {}}
    for k, c in out["control"].items():
        if k.startswith("n_") or k == "mean_audience_size":
            continue
        t = out["treatment"][k]
        out["lift"][k] = {"abs": t - c, "rel": (t - c) / c if c else float("nan")}
    c, t = out["control"], out["treatment"]
    out["multiplier"] = t["primary_rate"] / c["primary_rate"] if c["primary_rate"] else float("nan")
    out["unsub_reduction"] = 1 - t["unsub_rate"] / c["unsub_rate"] if c["unsub_rate"] else float("nan")
    out["srm"] = srm_from_df(df)
    return out


def tier_summaries(df: pd.DataFrame) -> dict:
    return {t: arm_summary(df[df.property_cohort == t], t) for t in D.TIERS if (df.property_cohort == t).any()}


# ---------------------------------------------------------------------------------------------------------------
# slices
# ---------------------------------------------------------------------------------------------------------------
def _slice_row(g: pd.DataFrame) -> dict:
    c, t = g[g[ARM] == 0], g[g[ARM] == 1]
    row = {"n_control": len(c), "n_treatment": len(t)}
    for name, col in (("open", "opened"), ("ctr", "clicked"), ("unsub", "unsubscribed"), ("primary", "y_primary")):
        row[f"{name}_control"], row[f"{name}_treatment"] = c[col].mean(), t[col].mean()
        row[f"{name}_rel_lift"] = (t[col].mean() / c[col].mean() - 1) if c[col].mean() else np.nan
    row["net_rev_per_contact_control"], row["net_rev_per_contact_treatment"] = c.net_revenue_usd.mean(), t.net_revenue_usd.mean()
    return row


def segment_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per-slice control / treatment rates and relative lifts."""
    keys = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in df.groupby(keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, key)), **_slice_row(g)})
    return pd.DataFrame(rows)


def cohort_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per micro-campaign cohort, with the true micro-campaign audience size."""
    rows = []
    for (tier, cid), g in df.groupby(["property_cohort", "cohort_id"], observed=True):
        t = g[g[ARM] == 1]
        rows.append({"property_cohort": tier, "cohort_id": cid, "cohort_name": g.cohort_name.iloc[0],
                     "audience_size": int(t.campaign_audience_size.iloc[0]) if len(t) else 0,
                     **_slice_row(g)})
    return pd.DataFrame(rows).sort_values(["property_cohort", "cohort_id"]).reset_index(drop=True)


def size_band_table(df: pd.DataFrame) -> pd.DataFrame:
    """Engagement by campaign audience-size band (micro bands <5k vs blast bands 50k+)."""
    d = df.assign(size_band=pd.cut(df.campaign_audience_size, SIZE_BANDS, labels=SIZE_LABELS, right=False))
    rows = []
    for (tier, band), g in d.groupby(["property_cohort", "size_band"], observed=True):
        rows.append({"property_cohort": tier, "size_band": str(band), "n_sends": len(g),
                     "open_rate": g.opened.mean(), "ctr": g.clicked.mean(), "unsub_rate": g.unsubscribed.mean(),
                     "primary_rate": g.y_primary.mean(), "mean_audience_size": g.campaign_audience_size.mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# guardrails
# ---------------------------------------------------------------------------------------------------------------
def cap_report(df: pd.DataFrame, cfg: dict) -> dict:
    cap, bmin = cfg["experiment"]["micro_cap"], cfg["experiment"]["batch_min"]
    t, c = df[df[ARM] == 1], df[df[ARM] == 0]
    sizes = t.groupby("cohort_id").campaign_audience_size.first()
    return {"micro_cap": cap, "n_micro_campaigns": int(len(sizes)), "max_micro_audience": int(sizes.max()),
            "min_micro_audience": int(sizes.min()), "all_micro_below_cap": bool((sizes < cap).all()),
            "min_blast_audience": int(c.campaign_audience_size.min()), "batch_min": bmin,
            "all_blasts_at_least_batch_min": bool((c.campaign_audience_size >= bmin).all())}


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    """Per tier: unsubscribe must fall by >65%, ADR must not drop beyond the TOST margin, net revenue must not fall."""
    need = cfg["benchmark_claims"]["revinate_unsub_reduction_min"]
    out = {}
    for tier, s in tier_summaries(df).items():
        margin = cfg["adr"]["tost_margin_usd_wailea" if tier == D.WAILEA else "tost_margin_usd_revinate"]
        d_adr = s["lift"]["adr_usd"]["abs"]
        d_net = s["lift"]["net_revenue_per_contact"]["abs"]
        out[tier] = {"unsub_reduction": s["unsub_reduction"], "unsub_guardrail_met": bool(s["unsub_reduction"] > need),
                     "delta_adr": d_adr, "adr_breached": bool(d_adr < -margin),
                     "delta_net_revenue_per_contact": d_net, "net_revenue_breached": bool(d_net < 0)}
    return out


def incremental_value(df: pd.DataFrame) -> dict:
    """Incremental bookings and net revenue per 1,000 treated contacts and in total (RevPAR-contribution proxy)."""
    out = {}
    for tier, s in tier_summaries(df).items():
        c, t = s["control"], s["treatment"]
        n_t = t["n_sends"]
        d_book = t["primary_rate"] - c["primary_rate"]
        d_net = t["net_revenue_per_contact"] - c["net_revenue_per_contact"]
        out[tier] = {"incremental_bookings_per_1000": 1000 * d_book, "incremental_net_revenue_per_1000_usd": 1000 * d_net,
                     "total_incremental_net_revenue_usd": d_net * n_t, "n_treated": n_t,
                     "unsubscribes_avoided_per_1000": 1000 * (c["unsub_rate"] - t["unsub_rate"])}
    return out
