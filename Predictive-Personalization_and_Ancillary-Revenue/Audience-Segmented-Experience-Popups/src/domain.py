"""Shared constants: segment / device / tier names, feature lists and quadrant labels."""
from __future__ import annotations

import numpy as np

SEGMENTS = ["First_Time_Browser", "Loyalty_Member", "Cart_Abandoner"]
DEVICES = ["Mobile_Web", "Mobile_App", "Desktop"]
TIERS = ["None", "Silver", "Gold", "Platinum"]
STAGES = ["Browse", "Search", "Rate_Select", "Checkout"]
POPUP_BY_SEGMENT = {"First_Time_Browser": "Discovery_Badge", "Loyalty_Member": "Member_Banner",
                    "Cart_Abandoner": "Exit_Overlay"}
CONTROL_POPUP = "Blanket_Modal"

QUADRANTS = ["Persuadable", "Sure_Thing", "Lost_Cause", "Do_Not_Disturb"]

# Pre-experiment covariates only (known before the session / before any popup could fire).
PRE_NUM = ["historical_cvr", "past_90d_sessions"]
PRE_CAT = ["audience_segment", "device_type", "loyalty_tier"]
PRE_FEATURES = PRE_CAT + PRE_NUM
# Live telemetry observed before the trigger decision.
LIVE_NUM = ["time_on_site_sec", "pages_viewed", "scroll_depth_pct", "exit_intent_detected", "cart_value_usd",
            "member_login_or_search"]
CONTEXT_CAT = PRE_CAT + ["funnel_stage"]
CONTEXT_NUM = PRE_NUM + LIVE_NUM

_LEVELS = {"audience_segment": SEGMENTS, "device_type": DEVICES, "loyalty_tier": TIERS, "funnel_stage": STAGES}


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
