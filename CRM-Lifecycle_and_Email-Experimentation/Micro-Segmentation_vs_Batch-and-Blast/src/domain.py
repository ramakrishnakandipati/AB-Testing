"""Shared vocabulary: levels, feature lists and the design matrix (identical at training and serving time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

WAILEA = "Hotel_Wailea_Luxury"
REVINATE = "Revinate_Hospitality_Benchmark"
TIERS = [WAILEA, REVINATE]
TIER_SHORT = {WAILEA: "Hotel Wailea", REVINATE: "Revinate benchmark"}

ARCHETYPES = ["Anniversary_Fine_Dining_Repeaters", "Winter_Spa_Wellness_Escapists",
              "Lead90_Oceanview_Suite_Loyalists", "High_Ancillary_Weekend_Couples", "Honeymoon_Cabana_Seekers",
              "Q4_Festive_Planners", "Lapsed_Value_Seekers", "One_Time_Deal_Hunters"]
SEASONS = ["Q1_Winter", "Q2_Spring", "Q3_Summer", "Q4_Festive"]
SUITES = ["Garden_Studio", "Oceanview_Suite", "Premier_Suite", "Private_Villa"]
HOTEL_TIERS = ["Luxury_Resort", "Upper_Upscale", "Urban_Select", "Midscale_Value"]
OFFERS = ["Generic_10pct_Off", "Spa_Wellness_Credit", "Dining_Wine_Pairing", "Cabana_Excursion_Upgrade",
          "Anniversary_Suite_Upgrade", "Early_Bird_Lead_Time"]
SLOTS = ["Morning_Weekday", "Evening_Weekday", "Weekend_Leisure"]
SUBJECTS = ["Name_Personalised", "Experiential_Story"]
QUADRANTS = ["Persuadable", "Sure_Thing", "Lost_Cause", "Sleeping_Dog"]
CAMPAIGN_TYPES = {0: "Batch-and-Blast", 1: "Micro-Segment"}

# funnel metrics reported for every tier, and the primary outcome of each tier
FUNNEL = ["opened", "clicked", "converted", "unsubscribed"]
PRIMARY = {WAILEA: "repeat_booking", REVINATE: "converted"}

# pre-campaign covariates (never touched by treatment)
NUM_PRE = ["past_stays_count", "days_since_last_stay", "historical_room_spend_usd", "spa_wellness_spend_usd",
           "fine_dining_wine_spend_usd", "excursion_cabana_spend_usd", "historical_booking_lead_time_days",
           "email_engagement_score", "pre_campaign_repeat_rate", "contacts_last_30d", "rfm_score"]
CAT_PRE = ["preferred_season_quarter", "last_suite_category", "property_cohort"]
CAT_LEVELS = {"preferred_season_quarter": SEASONS, "last_suite_category": SUITES, "property_cohort": TIERS}
# what the segmenter sees (no tier / suite label: segments must be recoverable from behaviour)
SEGMENT_NUM = ["past_stays_count", "days_since_last_stay", "historical_room_spend_usd", "spa_share", "dining_share",
               "cabana_share", "anc_to_room", "historical_booking_lead_time_days", "email_engagement_score",
               "contacts_last_30d", "anniv_gap_days"]
CUPED_COVARIATES = ["email_engagement_score", "pre_campaign_repeat_rate"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic features computed from the raw pre-campaign columns."""
    anc = (df["spa_wellness_spend_usd"] + df["fine_dining_wine_spend_usd"] + df["excursion_cabana_spend_usd"]).astype(float)
    out = df.copy()
    out["ancillary_total_usd"] = anc
    out["spa_share"] = df["spa_wellness_spend_usd"] / (anc + 1.0)
    out["dining_share"] = df["fine_dining_wine_spend_usd"] / (anc + 1.0)
    out["cabana_share"] = df["excursion_cabana_spend_usd"] / (anc + 1.0)
    out["anc_to_room"] = anc / df["historical_room_spend_usd"].clip(lower=1.0)
    out["anniv_gap_days"] = (365 - (df["days_since_last_stay"] % 365)) % 365
    return out


MODEL_NUM = NUM_PRE + ["spa_share", "dining_share", "cabana_share", "anc_to_room", "anniv_gap_days"]


def design_columns() -> list[str]:
    cols = list(MODEL_NUM)
    for c in CAT_PRE:
        cols += [f"{c}={lv}" for lv in CAT_LEVELS[c]]
    return cols


def design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Float32 design matrix with a fixed one-hot column set, so training and serving always agree."""
    d = add_derived(df) if "spa_share" not in df.columns else df
    parts = [d[MODEL_NUM].to_numpy(dtype=np.float32)]
    for c in CAT_PRE:
        v = d[c].to_numpy()
        parts.append(np.stack([(v == lv) for lv in CAT_LEVELS[c]], 1).astype(np.float32))
    return np.concatenate(parts, 1), design_columns()


def segment_matrix(df: pd.DataFrame) -> np.ndarray:
    """Raw (unscaled) behavioural features used for micro-segmentation, season one-hot appended."""
    d = add_derived(df) if "spa_share" not in df.columns else df
    num = d[SEGMENT_NUM].to_numpy(dtype=np.float64)
    seas = np.stack([(d["preferred_season_quarter"].to_numpy() == s) for s in SEASONS], 1).astype(np.float64)
    return np.concatenate([num, seas], 1)


SEGMENT_COLUMNS = SEGMENT_NUM + [f"season={s}" for s in SEASONS]
