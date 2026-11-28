"""Direct-booking CVR, ADR preservation, net revenue per visitor, OTA shift and SRM diagnostics (per brand)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY = "booked"


def srm_chi_square(n_control: int, n_treatment: int, expected_ratio: float = 0.5, alert_p: float = 0.001) -> dict:
    total = n_control + n_treatment
    exp = np.array([total * (1 - expected_ratio), total * expected_ratio])
    obs = np.array([n_control, n_treatment])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "p_value": p, "n_control": int(n_control), "n_treatment": int(n_treatment),
            "srm_alert": bool(p < alert_p)}


def srm_from_df(df: pd.DataFrame, alert_p: float = 0.001) -> dict:
    n1 = int((df["variant"] == 1).sum())
    return srm_chi_square(len(df) - n1, n1, 0.5, alert_p)


def _arm(a: pd.DataFrame) -> dict:
    b = a[a.booked == 1]
    direct, ota = int(a.booked.sum()), int(a.ota_booked.sum())
    return {"n_sessions": int(len(a)), "n_bookings": direct, "booking_cvr": float(a.booked.mean()),
            "bounce_rate": float(a.bounced.mean()), "message_shown_rate": float(a.shown.mean()),
            "adr_usd": float(b.adr_usd.mean()) if len(b) else float("nan"),
            "adr_sd_usd": float(b.adr_usd.std()) if len(b) > 1 else float("nan"),
            "room_revenue_per_visitor": float(a.room_revenue_usd.mean()),
            "net_revenue_per_visitor": float(a.net_revenue_usd.mean()),   # Net RevPAR proxy (after perks + OTA commission)
            "net_margin_per_visitor": float(a.net_margin_usd.mean()),
            "ota_booking_rate": float(a.ota_booked.mean()),
            "direct_share": direct / max(direct + ota, 1),
            "ota_commission_per_visitor": float(a.ota_commission_usd.mean()),
            "redemption_rate": float(a.redeemed.mean())}


def arm_summary(df: pd.DataFrame) -> dict:
    out = {"control": _arm(df[df.variant == 0]), "treatment": _arm(df[df.variant == 1]), "lift": {}}
    for k, c in out["control"].items():
        if k.startswith("n_"):
            continue
        t = out["treatment"][k]
        out["lift"][k] = {"abs": t - c, "rel": (t - c) / c if c else float("nan")}
    out["multiplier"] = out["treatment"]["booking_cvr"] / out["control"]["booking_cvr"]
    out["commission_saved_total_usd"] = float(df.commission_saved_usd.sum())
    return out


def brand_summaries(df: pd.DataFrame) -> dict:
    return {b: arm_summary(g) for b, g in df.groupby("brand")}


def guardrail_summary(df: pd.DataFrame, cfg: dict) -> dict:
    """Per brand: ADR must not drop beyond the TOST margin; net revenue per visitor must not fall."""
    margin = cfg["adr"]["tost_margin_usd"]
    out = {}
    for b, s in brand_summaries(df).items():
        d_adr = s["lift"]["adr_usd"]["abs"]
        d_net = s["lift"]["net_revenue_per_visitor"]["abs"]
        out[b] = {"delta_adr": d_adr, "adr_breached": bool(d_adr < -margin), "delta_net_revenue_per_visitor": d_net,
                  "net_revenue_breached": bool(d_net < 0), "delta_direct_share": s["lift"]["direct_share"]["abs"]}
    return out


def segment_table(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per-slice direct-booking CVR (control / treatment), lift, ADR and net revenue per visitor."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        c, t = g[g.variant == 0], g[g.variant == 1]
        cb, tb = c[c.booked == 1], t[t.booked == 1]
        rows.append({**(dict(zip(by, key)) if isinstance(by, list) else {by: key}), "n_control": len(c),
                     "n_treatment": len(t), "cvr_control": c.booked.mean(), "cvr_treatment": t.booked.mean(),
                     "abs_lift": t.booked.mean() - c.booked.mean(),
                     "rel_lift": t.booked.mean() / c.booked.mean() - 1 if c.booked.mean() else np.nan,
                     "adr_control": cb.adr_usd.mean() if len(cb) else np.nan,
                     "adr_treatment": tb.adr_usd.mean() if len(tb) else np.nan,
                     "net_rev_control": c.net_revenue_usd.mean(), "net_rev_treatment": t.net_revenue_usd.mean(),
                     "shown_treatment": t.shown.mean()})
    return pd.DataFrame(rows)


def incremental_value(df: pd.DataFrame) -> dict:
    """Per brand: incremental net revenue / margin per visitor and OTA commission saved."""
    out = {}
    for b, g in df.groupby("brand"):
        c, t = g[g.variant == 0], g[g.variant == 1]
        out[b] = {"net_revenue_per_visitor_control": float(c.net_revenue_usd.mean()),
                  "net_revenue_per_visitor_treatment": float(t.net_revenue_usd.mean()),
                  "incremental_net_revenue_per_visitor": float(t.net_revenue_usd.mean() - c.net_revenue_usd.mean()),
                  "incremental_margin_per_visitor": float(t.net_margin_usd.mean() - c.net_margin_usd.mean()),
                  "commission_saved_per_treated_visitor": float(t.commission_saved_usd.mean()),
                  "commission_saved_total_usd": float(t.commission_saved_usd.sum())}
    return out
