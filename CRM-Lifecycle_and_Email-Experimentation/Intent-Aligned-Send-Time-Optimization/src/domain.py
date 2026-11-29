"""Shared vocabulary: levels, slot / arm indexing, feature lists and the design matrix (identical at training and serving time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

LEISURE = "Leisure_Stay_Offer"
FNB = "FnB_Spa_Local_Offer"
TRIGGER = "Booking_Recovery_Trigger"
STREAMS = [LEISURE, FNB, TRIGGER]
STREAM_SHORT = {LEISURE: "Leisure Stay Offers", FNB: "F&B and Spa", TRIGGER: "Booking-Recovery Trigger"}
STREAM_ID = {s: i for i, s in enumerate(STREAMS)}

SEGMENTS = ["Destination_Leisure_Planner", "Local_Drive_Market_Guest", "Spa_Wellness_Enthusiast",
            "High_Intent_Cart_Abandoner", "Repeat_Resort_VIP"]
NATIVE_STREAM = {"Destination_Leisure_Planner": LEISURE, "Repeat_Resort_VIP": LEISURE, "Local_Drive_Market_Guest": FNB,
                 "Spa_Wellness_Enthusiast": FNB, "High_Intent_Cart_Abandoner": TRIGGER}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAYPARTS = ["Morning", "Midday", "Evening", "Night"]                  # 06-10, 11-15, 16-20, 21-05
DAYPART_HOURS = {"Morning": range(6, 11), "Midday": range(11, 16), "Evening": range(16, 21), "Night": (21, 22, 23, 0, 1, 2, 3, 4, 5)}
N_DAYS, N_PARTS = len(DAYS), len(DAYPARTS)
N_SLOTS = N_DAYS * N_PARTS                                            # 28 (day, daypart) send slots
LAGS = [15, 60, 240, 1440]                                            # minutes after abandonment
N_LAGS = len(LAGS)
CONTROL_DAY, CONTROL_HOUR = DAYS.index("Thursday"), 10
CONTROL_SLOT = CONTROL_DAY * N_PARTS + 0                               # Thursday morning
DEPLOYMENT = {0: "Control (uniform Thursday 10:00 batch)", 1: "Treatment (Intent-Aligned STO & Trigger Engine)"}

# the 60 actions of the contextual bandit: Leisure slots 0-27, F&B slots 28-55, trigger lags 56-59
N_ARMS = 2 * N_SLOTS + N_LAGS
ARM_LEISURE0, ARM_FNB0, ARM_TRIG0 = 0, N_SLOTS, 2 * N_SLOTS


def slot_id(day: int, part: int) -> int:
    return day * N_PARTS + part


def slot_name(s: int) -> str:
    return f"{DAYS[s // N_PARTS][:3]} {DAYPARTS[s % N_PARTS]}"


def part_of_hour(h: int) -> int:
    return 0 if 6 <= h <= 10 else 1 if 11 <= h <= 15 else 2 if 16 <= h <= 20 else 3


def arm_name(a: int) -> str:
    if a < ARM_FNB0:
        return f"Leisure | {slot_name(a)}"
    if a < ARM_TRIG0:
        return f"F&B-Spa | {slot_name(a - ARM_FNB0)}"
    return f"Trigger | {LAGS[a - ARM_TRIG0]}m after abandonment"


def arm_stream(a: int) -> str:
    return LEISURE if a < ARM_FNB0 else FNB if a < ARM_TRIG0 else TRIGGER


HIST_DOW = [f"hist_open_{d[:3].lower()}" for d in DAYS]
HIST_PART = [f"hist_open_{p.lower()}" for p in DAYPARTS]

# pre-campaign covariates (never touched by treatment)
NUM_PRE = ["distance_to_resort_miles", "decision_horizon_days", "historical_open_rate", "historical_ctor", "pre_campaign_rpe_usd",
           "contacts_last_30d", "past_stays_count", "days_since_last_stay", "cart_value_usd"] + HIST_DOW + HIST_PART
CAT_PRE = ["guest_segment", "campaign_stream"]
CAT_LEVELS = {"guest_segment": SEGMENTS, "campaign_stream": STREAMS}
# what the temporal clusterer sees: timing + intent only (no segment / stream label, so clusters must be recoverable from behaviour)
HORIZON_NUM = ["distance_to_resort_miles", "decision_horizon_days", "historical_open_rate", "historical_ctor", "contacts_last_30d"]
CUPED_COVARIATES = ["historical_open_rate", "pre_campaign_rpe_usd"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_horizon"] = np.log(df["decision_horizon_days"].astype(float))
    out["log_distance"] = np.log(df["distance_to_resort_miles"].astype(float))
    return out


MODEL_NUM = NUM_PRE + ["log_horizon", "log_distance"]


def design_columns() -> list[str]:
    cols = list(MODEL_NUM)
    for c in CAT_PRE:
        cols += [f"{c}={lv}" for lv in CAT_LEVELS[c]]
    return cols


def design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Float32 design matrix with a fixed one-hot column set, so training and serving always agree."""
    d = add_derived(df) if "log_horizon" not in df.columns else df
    parts = [d[MODEL_NUM].to_numpy(dtype=np.float32)]
    for c in CAT_PRE:
        v = d[c].to_numpy()
        parts.append(np.stack([(v == lv) for lv in CAT_LEVELS[c]], 1).astype(np.float32))
    return np.concatenate(parts, 1), design_columns()


def horizon_matrix(df: pd.DataFrame) -> np.ndarray:
    """Raw (unscaled) intent / timing features for horizon clustering: log horizon & distance, engagement, fatigue, 7 + 4 open-timing
    shares and the cyclic (sin, cos) of the guest's preferred open day and daypart."""
    d = add_derived(df) if "log_horizon" not in df.columns else df
    num = d[["log_horizon", "log_distance", "historical_open_rate", "historical_ctor", "contacts_last_30d"]].to_numpy(dtype=np.float64)
    dow, prt = d[HIST_DOW].to_numpy(dtype=np.float64), d[HIST_PART].to_numpy(dtype=np.float64)
    ang_d = 2 * np.pi * np.arange(N_DAYS) / N_DAYS
    ang_p = 2 * np.pi * np.arange(N_PARTS) / N_PARTS
    cyc = np.stack([(dow * np.sin(ang_d)).sum(1), (dow * np.cos(ang_d)).sum(1), (prt * np.sin(ang_p)).sum(1), (prt * np.cos(ang_p)).sum(1)], 1)
    return np.concatenate([num, dow, prt, cyc], 1)


HORIZON_COLUMNS = (["log_horizon", "log_distance", "historical_open_rate", "historical_ctor", "contacts_last_30d"] + HIST_DOW + HIST_PART +
                   ["dow_sin", "dow_cos", "part_sin", "part_cos"])


def slot_features(day: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Cyclic send-time encoding (sin/cos of day-of-week and hour) used by the send-window scorer."""
    ad, ah = 2 * np.pi * np.asarray(day, float) / N_DAYS, 2 * np.pi * np.asarray(hour, float) / 24.0
    return np.stack([np.sin(ad), np.cos(ad), np.sin(ah), np.cos(ah)], 1).astype(np.float32)
