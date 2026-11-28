"""Shared constants: level names, feature lists and the fixed one-hot design matrix."""
from __future__ import annotations

import numpy as np

BRANDS = ["Abigails_Hotel", "SENTIDO_Resorts"]
BRAND_LABEL = {"Abigails_Hotel": "Abigail's Hotel", "SENTIDO_Resorts": "SENTIDO Resorts"}
CHANNELS = ["OTA_Metasearch_Compare", "Paid_Brand_Search", "Organic_Direct", "Email_CRM", "Social_Retargeting"]
LOYALTY = ["New_Visitor", "Returning_Non_Member", "Direct_Club_Member"]
DEVICES = ["Mobile_Web", "Desktop", "Tablet"]
MESSAGES = ["None", "Price_Match", "Direct_Perk", "Flex_Cancel"]      # index = bandit action id
ACTION_NAMES = ["Holdout (no message)", "OTA Price-Match Widget", "Complimentary Direct Perk",
                "Flexible Free-Cancellation"]

QUADRANTS = ["Persuadable", "Sure_Thing", "Lost_Cause", "Do_Not_Disturb"]

# Pre-experiment covariates (known before the session): used for CUPED / CUPAC.
PRE_NUM = ["historical_direct_cvr", "past_site_visits"]
PRE_CAT = ["brand", "referrer_channel", "user_loyalty_status", "device_type"]
PRE_FEATURES = PRE_CAT + PRE_NUM
# Live telemetry observed before the trigger decision.
LIVE_NUM = ["rate_comparison_hover_count", "date_picker_changes", "time_on_booking_engine_sec",
            "scroll_velocity_up_spikes", "idle_hesitation_sec"]
CONTEXT_CAT = PRE_CAT
CONTEXT_NUM = PRE_NUM + LIVE_NUM

_LEVELS = {"brand": BRANDS, "referrer_channel": CHANNELS, "user_loyalty_status": LOYALTY, "device_type": DEVICES}


def design_matrix(df, cats: list[str] | None = None, nums: list[str] | None = None) -> np.ndarray:
    """One-hot design matrix with a fixed column set (so training and serving agree)."""
    cats = CONTEXT_CAT if cats is None else cats
    nums = CONTEXT_NUM if nums is None else nums
    cols = [df[n].astype(float).to_numpy()[:, None] for n in nums]
    for c in cats:
        cols.append(np.stack([(df[c] == lvl).to_numpy(float) for lvl in _LEVELS[c]], axis=1))
    return np.hstack(cols).astype(np.float32)


def design_columns(cats: list[str] | None = None, nums: list[str] | None = None) -> list[str]:
    cats = CONTEXT_CAT if cats is None else cats
    nums = CONTEXT_NUM if nums is None else nums
    return list(nums) + [f"{c}={lvl}" for c in cats for lvl in _LEVELS[c]]
