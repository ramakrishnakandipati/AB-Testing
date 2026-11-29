"""Stage 1b - turns anonymous cluster ids into named, explainable micro-segments.

For every segment: RFM profile, ancillary affinity (spa / dining / cabana shares), booking lead time, season
preference, engagement and contact pressure.  The segment is NAMED by scoring its behavioural z-scores against the
eight archetype templates - the generator's hidden archetype label is never used to name anything; it is only used by
`naming_accuracy` to audit the names afterwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import domain as D

# archetype template -> score from z-scores of the segment mean vs the tier mean (in tier-std units)
SCORERS = {
    "Anniversary_Fine_Dining_Repeaters": lambda z: z["dining_share"] - z["anniv_gap"],
    "Winter_Spa_Wellness_Escapists": lambda z: z["spa_share"] + 1.2 * z["season_Q1"],
    "Lead90_Oceanview_Suite_Loyalists": lambda z: z["lead"] + z["stays"] + 0.7 * z["spend"],
    "High_Ancillary_Weekend_Couples": lambda z: z["anc_ratio"] - z["lead"],
    "Honeymoon_Cabana_Seekers": lambda z: z["cabana_share"] + 0.7 * z["lead"] - 0.7 * z["stays"],
    "Q4_Festive_Planners": lambda z: 1.5 * z["season_Q4"],
    "Lapsed_Value_Seekers": lambda z: 1.5 * z["dsl"] - 0.6 * z["eng"] - 0.3 * z["anc_ratio"] - 0.2 * z["contacts"],
    "One_Time_Deal_Hunters": lambda z: 1.2 * z["contacts"] - 1.0 * z["eng"] - 0.8 * z["anc_ratio"] - 0.5 * z["lead"] - 0.5 * z["spend"],
}
OFFER_FOR = {"Anniversary_Fine_Dining_Repeaters": "Dining_Wine_Pairing", "Winter_Spa_Wellness_Escapists": "Spa_Wellness_Credit",
             "Lead90_Oceanview_Suite_Loyalists": "Early_Bird_Lead_Time", "High_Ancillary_Weekend_Couples": "Cabana_Excursion_Upgrade",
             "Honeymoon_Cabana_Seekers": "Anniversary_Suite_Upgrade", "Q4_Festive_Planners": "Early_Bird_Lead_Time",
             "Lapsed_Value_Seekers": "Generic_10pct_Off", "One_Time_Deal_Hunters": "Generic_10pct_Off"}
_COLS = {"dining_share": "dining_share", "spa_share": "spa_share", "cabana_share": "cabana_share",
         "anc_ratio": "anc_to_room", "lead": "historical_booking_lead_time_days", "stays": "past_stays_count",
         "spend": "historical_room_spend_usd", "eng": "email_engagement_score", "dsl": "days_since_last_stay",
         "contacts": "contacts_last_30d", "anniv_gap": "anniv_gap_days"}
_PRETTY = {"dining_share": "fine-dining share", "spa_share": "spa share", "cabana_share": "cabana/excursion share",
           "anc_ratio": "ancillary-to-room spend", "lead": "booking lead time", "stays": "past stays",
           "spend": "room spend", "eng": "engagement", "dsl": "days since last stay", "contacts": "contacts last 30d",
           "anniv_gap": "days to stay anniversary"}


def _seg_means(d: pd.DataFrame) -> dict[str, float]:
    m = {k: float(d[c].mean()) for k, c in _COLS.items()}
    for i, s in enumerate(D.SEASONS):
        m[f"season_Q{i + 1}"] = float((d.preferred_season_quarter == s).mean())
    return m


def profile(df: pd.DataFrame, seg_ids: list[str], cfg: dict) -> pd.DataFrame:
    """One row per segment.  `df` must carry `segment_hat`."""
    d = D.add_derived(df)
    base = _seg_means(d)
    sd = {k: float(d[c].std()) or 1.0 for k, c in _COLS.items()}
    for i in range(4):
        p = base[f"season_Q{i + 1}"]
        sd[f"season_Q{i + 1}"] = float(np.sqrt(p * (1 - p))) or 1.0
    rows, used = [], {}
    for sid in seg_ids:
        g = d[d.segment_hat == sid]
        if g.empty:
            continue
        m = _seg_means(g)
        z = {k: (m[k] - base[k]) / sd[k] for k in m}
        scores = {a: float(f(z)) for a, f in SCORERS.items()}
        arch = max(scores, key=scores.get)
        used[arch] = used.get(arch, 0) + 1
        top = sorted((k for k in _COLS), key=lambda k: -abs(z[k]))[:3]
        rule = "; ".join(f"{_PRETTY[k]} {'high' if z[k] > 0 else 'low'} ({m[k]:.2f}, {z[k]:+.1f} sd)" for k in top)
        spend_tier = "high-spend" if z["spend"] > 0.5 else ("value" if z["spend"] < -0.5 else "core-spend")
        top_season = D.SEASONS[int(np.argmax([m[f"season_Q{i + 1}"] for i in range(4)]))]
        rows.append({"segment_id": sid, "size": int(len(g)), "archetype_guess": arch,
                     "name": f"{cfg['archetype_label'][arch]} [{spend_tier}]",
                     "rule": rule, "recency_days": m["dsl"], "past_stays": m["stays"], "room_spend_usd": m["spend"],
                     "spa_share": m["spa_share"], "dining_share": m["dining_share"], "cabana_share": m["cabana_share"],
                     "ancillary_to_room": m["anc_ratio"], "lead_time_days": m["lead"], "top_season": top_season,
                     "season_share": max(m[f"season_Q{i + 1}"] for i in range(4)), "engagement": m["eng"],
                     "contacts_30d": m["contacts"], "days_to_anniversary": m["anniv_gap"],
                     "recommended_offer": OFFER_FOR[arch],
                     "recommended_action": "throttle (contact fatigue)" if arch == "One_Time_Deal_Hunters" else "send personalised micro-campaign"})
    out = pd.DataFrame(rows)
    # disambiguate repeated names within a tier
    dup = out.groupby("name").cumcount()
    out["name"] = np.where(out.groupby("name").name.transform("size") > 1, out.name + " #" + (dup + 1).astype(str), out.name)
    return out


def naming_accuracy(prof: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Audit only: share of guests whose segment was named after their true latent archetype."""
    if "archetype_true" not in df:
        return {}
    guess = dict(zip(prof.segment_id, prof.archetype_guess))
    hit = (df.segment_hat.map(guess) == df.archetype_true)
    per_arch = hit.groupby(df.archetype_true).mean().round(3).to_dict()
    return {"row_accuracy": float(hit.mean()), "per_archetype": per_arch}
