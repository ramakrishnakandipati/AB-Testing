"""Shared vocabulary: cells, factors, levels, feature lists and the design matrix (identical at training and serving time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

PAPANDAYAN, WOODSTOCK = "The_Papandayan", "Hotel_Woodstock"
PROPERTIES = [PAPANDAYAN, WOODSTOCK]
PROPERTY_SHORT = {PAPANDAYAN: "The Papandayan", WOODSTOCK: "Hotel Woodstock"}
CAMPAIGNS = ["Pre_Arrival_Upgrade", "Promotional_Stay_Offer"]
SEGMENTS = ["Business_Executive", "Couple_Weekend_Getaway", "Family_Vacationer", "Solo_Design_Traveler", "Repeat_Loyalty_Guest"]
DEVICES = ["Mobile_Mail_App", "Desktop_Webmail", "Tablet"]
TIERS = ["Classic", "Deluxe", "Executive", "Suite"]

# 2x2 factorial: cell = 2 * visual_room + copy_descriptive
N_CELLS = 4
CELL_NAMES = {0: "Lifestyle + Vague (Control)", 1: "Lifestyle + Descriptive", 2: "Room Hero + Vague", 3: "Room Hero + Descriptive"}
CELL_SHORT = {0: "C0 Lifestyle+Vague", 1: "C1 Lifestyle+Descr", 2: "C2 Room+Vague", 3: "C3 Room+Descr"}
CONTROL_CELL, BEST_CELL = 0, 3


def cell_of(visual_room: int, copy_descriptive: int) -> int:
    return 2 * int(visual_room) + int(copy_descriptive)


def factors_of(cell: int) -> tuple[int, int]:
    return cell // 2, cell % 2            # (visual_room, copy_descriptive)


# observed outcomes and potential-outcome truth columns written by the generator
Y_OPEN, Y_CLICK, Y_BOOK, Y_REV, Y_UNSUB, T_CLICK = "opened", "clicked", "booked", "revenue_usd", "unsubscribed", "hours_to_click"
POTENTIAL = {k: [f"{k}_c{c}" for c in range(N_CELLS)] for k in ("y_open", "y_click", "y_book", "y_rev")}

# pre-campaign covariates (never touched by treatment)
NUM_PRE = ["days_to_checkin", "historical_open_rate", "historical_ctr", "pre_campaign_rpe_usd", "past_stays_count", "contacts_last_30d"]
CAT_PRE = ["property_name", "campaign_type", "guest_segment", "device_type", "booked_room_tier"]
CAT_LEVELS = {"property_name": PROPERTIES, "campaign_type": CAMPAIGNS, "guest_segment": SEGMENTS, "device_type": DEVICES,
              "booked_room_tier": TIERS}
CUPED_COVARIATES = ["historical_open_rate", "historical_ctr", "pre_campaign_rpe_usd"]
MULTIMODAL = ["visual_room_area_ratio", "human_face_count", "subject_line_specificity_score", "value_proposition_clarity"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_days"] = np.log(out["days_to_checkin"].astype(float))
    out["log_rpe"] = np.log1p(out["pre_campaign_rpe_usd"].astype(float))
    return out


MODEL_NUM = NUM_PRE + ["log_days", "log_rpe"]


def design_columns() -> list[str]:
    cols = list(MODEL_NUM)
    for c in CAT_PRE:
        cols += [f"{c}={lv}" for lv in CAT_LEVELS[c]]
    return cols


def design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Float32 design matrix with a fixed one-hot column set, so training and serving always agree."""
    d = add_derived(df) if "log_days" not in df.columns else df
    parts = [d[MODEL_NUM].to_numpy(dtype=np.float32)]
    for c in CAT_PRE:
        v = d[c].to_numpy()
        parts.append(np.stack([(v == lv) for lv in CAT_LEVELS[c]], 1).astype(np.float32))
    return np.concatenate(parts, 1), design_columns()
