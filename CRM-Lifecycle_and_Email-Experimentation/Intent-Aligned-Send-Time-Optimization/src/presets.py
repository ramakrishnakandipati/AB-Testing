"""Named HMA Resort guest and campaign presets shared by the Streamlit app, the API examples, the screenshot script and the tests."""
from __future__ import annotations

import pandas as pd

from src import domain as D

_L, _F, _T = D.LEISURE, D.FNB, D.TRIGGER

# A guest as the API / app see it: a CRM profile plus the day / daypart they most often open email.
GUEST_PRESETS: dict[str, dict] = {
    "Fly-in Leisure Planner, 70-day horizon (Leisure Stay Offer)": dict(
        guest_segment="Destination_Leisure_Planner", campaign_stream=_L, distance_to_resort_miles=820, decision_horizon_days=70,
        historical_open_rate=0.17, historical_ctor=0.09, pre_campaign_rpe_usd=9.0, contacts_last_30d=3, past_stays_count=1,
        days_since_last_stay=420, cart_value_usd=0, preferred_open_day="Sunday", preferred_open_daypart="Evening"),
    "Repeat Resort VIP, 30-day horizon (Leisure Stay Offer)": dict(
        guest_segment="Repeat_Resort_VIP", campaign_stream=_L, distance_to_resort_miles=240, decision_horizon_days=30,
        historical_open_rate=0.34, historical_ctor=0.15, pre_campaign_rpe_usd=31.0, contacts_last_30d=2, past_stays_count=6,
        days_since_last_stay=150, cart_value_usd=0, preferred_open_day="Monday", preferred_open_daypart="Morning"),
    "Local Drive-Market Diner, 4-day horizon (F&B / Spa offer)": dict(
        guest_segment="Local_Drive_Market_Guest", campaign_stream=_F, distance_to_resort_miles=22, decision_horizon_days=4,
        historical_open_rate=0.27, historical_ctor=0.11, pre_campaign_rpe_usd=3.4, contacts_last_30d=5, past_stays_count=3,
        days_since_last_stay=210, cart_value_usd=0, preferred_open_day="Tuesday", preferred_open_daypart="Midday"),
    "Spa & Wellness Enthusiast, evening opener (F&B / Spa offer)": dict(
        guest_segment="Spa_Wellness_Enthusiast", campaign_stream=_F, distance_to_resort_miles=55, decision_horizon_days=10,
        historical_open_rate=0.29, historical_ctor=0.12, pre_campaign_rpe_usd=5.2, contacts_last_30d=4, past_stays_count=3,
        days_since_last_stay=190, cart_value_usd=0, preferred_open_day="Wednesday", preferred_open_daypart="Evening"),
    "High-Intent Cart Abandoner, $2,400 cart (Booking-Recovery Trigger)": dict(
        guest_segment="High_Intent_Cart_Abandoner", campaign_stream=_T, distance_to_resort_miles=380, decision_horizon_days=14,
        historical_open_rate=0.22, historical_ctor=0.10, pre_campaign_rpe_usd=11.0, contacts_last_30d=5, past_stays_count=1,
        days_since_last_stay=300, cart_value_usd=2400, preferred_open_day="Thursday", preferred_open_daypart="Evening"),
    "Over-mailed Local Guest, 14 emails / 30d (F&B / Spa offer)": dict(
        guest_segment="Local_Drive_Market_Guest", campaign_stream=_F, distance_to_resort_miles=30, decision_horizon_days=6,
        historical_open_rate=0.09, historical_ctor=0.04, pre_campaign_rpe_usd=0.6, contacts_last_30d=14, past_stays_count=1,
        days_since_last_stay=520, cart_value_usd=0, preferred_open_day="Saturday", preferred_open_daypart="Night"),
}

# campaign read-outs for /analyze-schedule (counts are the calibrated simulation's own cells)
CAMPAIGN_PRESETS: dict[str, dict] = {
    "Leisure Stay Offer: Wednesday window vs the Thursday-10:00 batch": dict(
        campaign_stream=_L, treatment_window="Wednesday (all dayparts)",
        treatment=dict(sends=3572, opens=815, clicks=137, conversions=88, unsubscribes=13, revenue_usd=52865.60),
        control=dict(sends=25000, opens=3525, clicks=345, conversions=230, unsubscribes=225, revenue_usd=136249.96)),
    "F&B / Spa local offer: Tue + Wed window vs the Thursday-10:00 batch": dict(
        campaign_stream=_F, treatment_window="Tuesday + Wednesday (all dayparts)",
        treatment=dict(sends=5716, opens=1406, clicks=179, conversions=177, unsubscribes=23, revenue_usd=39440.39),
        control=dict(sends=20000, opens=3500, clicks=259, conversions=282, unsubscribes=190, revenue_usd=62999.94)),
    "Booking recovery: trigger within 1 hour vs the Thursday batch": dict(
        campaign_stream=_T, treatment_window="Trigger 15 + 60 minutes after abandonment",
        treatment=dict(sends=7500, opens=2835, clicks=805, conversions=608, unsubscribes=22, revenue_usd=364499.94),
        control=dict(sends=15000, opens=2550, clicks=280, conversions=240, unsubscribes=105, revenue_usd=143999.92)),
    "Leisure Stay Offer: a Thursday send slot (no real change)": dict(
        campaign_stream=_L, treatment_window="Thursday (all dayparts)",
        treatment=dict(sends=3572, opens=514, clicks=42, conversions=30, unsubscribes=28, revenue_usd=16737.78),
        control=dict(sends=25000, opens=3525, clicks=345, conversions=230, unsubscribes=225, revenue_usd=136249.96)),
    "Booking recovery: trigger sent 24 hours late": dict(
        campaign_stream=_T, treatment_window="Trigger 1440 minutes after abandonment",
        treatment=dict(sends=3750, opens=809, clicks=123, conversions=108, unsubscribes=30, revenue_usd=59362.35),
        control=dict(sends=15000, opens=2550, clicks=280, conversions=240, unsubscribes=105, revenue_usd=143999.92)),
}


def hist_shares(preferred_open_day: str | None, preferred_open_daypart: str | None) -> dict[str, float]:
    """Turn 'opens mostly on Tuesdays at midday' into the 7 + 4 historical open-timing shares the models were trained on."""
    out: dict[str, float] = {}
    for d, c in zip(D.DAYS, D.HIST_DOW):
        out[c] = 1 / 7 if preferred_open_day in (None, "None") else (0.28 if d == preferred_open_day else 0.72 / 6)
    for p, c in zip(D.DAYPARTS, D.HIST_PART):
        out[c] = 0.25 if preferred_open_daypart in (None, "None") else (0.45 if p == preferred_open_daypart else 0.55 / 3)
    return out


def guest_frame(g: dict) -> pd.DataFrame:
    """One-row frame with every pre-campaign column the models expect, from an API / app guest dict."""
    row = {k: v for k, v in g.items() if k not in ("preferred_open_day", "preferred_open_daypart")}
    row.update(hist_shares(g.get("preferred_open_day"), g.get("preferred_open_daypart")))
    return pd.DataFrame([row])
