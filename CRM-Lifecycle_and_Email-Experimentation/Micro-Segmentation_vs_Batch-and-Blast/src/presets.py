"""Named guest and campaign presets shared by the Streamlit app, the API examples, the screenshot script and the tests."""
from __future__ import annotations

from src import domain as D

_W, _R = D.WAILEA, D.REVINATE

GUEST_PRESETS: dict[str, dict] = {
    "Anniversary Fine-Dining Repeater (Hotel Wailea)": dict(
        property_cohort=_W, past_stays_count=4, days_since_last_stay=348, historical_room_spend_usd=13800,
        spa_wellness_spend_usd=900, fine_dining_wine_spend_usd=3100, excursion_cabana_spend_usd=1300,
        historical_booking_lead_time_days=70, preferred_season_quarter="Q2_Spring", email_engagement_score=0.66,
        pre_campaign_repeat_rate=0.32, contacts_last_30d=3, rfm_score=12, last_suite_category="Oceanview_Suite"),
    "Winter Spa & Wellness Escapist (Hotel Wailea)": dict(
        property_cohort=_W, past_stays_count=3, days_since_last_stay=205, historical_room_spend_usd=9200,
        spa_wellness_spend_usd=2600, fine_dining_wine_spend_usd=700, excursion_cabana_spend_usd=450,
        historical_booking_lead_time_days=55, preferred_season_quarter="Q1_Winter", email_engagement_score=0.58,
        pre_campaign_repeat_rate=0.18, contacts_last_30d=4, rfm_score=10, last_suite_category="Premier_Suite"),
    "90-Day Lead-Time Oceanview Suite Loyalist (Hotel Wailea)": dict(
        property_cohort=_W, past_stays_count=7, days_since_last_stay=160, historical_room_spend_usd=17100,
        spa_wellness_spend_usd=1100, fine_dining_wine_spend_usd=1500, excursion_cabana_spend_usd=1700,
        historical_booking_lead_time_days=95, preferred_season_quarter="Q2_Spring", email_engagement_score=0.7,
        pre_campaign_repeat_rate=0.45, contacts_last_30d=2, rfm_score=14, last_suite_category="Oceanview_Suite"),
    "High-Ancillary Weekend Couple (Hotel Wailea)": dict(
        property_cohort=_W, past_stays_count=2, days_since_last_stay=118, historical_room_spend_usd=6700,
        spa_wellness_spend_usd=1300, fine_dining_wine_spend_usd=1250, excursion_cabana_spend_usd=1100,
        historical_booking_lead_time_days=26, preferred_season_quarter="Q3_Summer", email_engagement_score=0.5,
        pre_campaign_repeat_rate=0.12, contacts_last_30d=4, rfm_score=8, last_suite_category="Garden_Studio"),
    "Engaged Resort Repeater (Revinate benchmark)": dict(
        property_cohort=_R, past_stays_count=4, days_since_last_stay=190, historical_room_spend_usd=2600,
        spa_wellness_spend_usd=260, fine_dining_wine_spend_usd=420, excursion_cabana_spend_usd=300,
        historical_booking_lead_time_days=60, preferred_season_quarter="Q3_Summer", email_engagement_score=0.68,
        pre_campaign_repeat_rate=0.28, contacts_last_30d=3, rfm_score=11, last_suite_category="Premier_Suite"),
    "Over-mailed Deal Hunter, 26 emails/30d (Revinate benchmark)": dict(
        property_cohort=_R, past_stays_count=1, days_since_last_stay=470, historical_room_spend_usd=420,
        spa_wellness_spend_usd=20, fine_dining_wine_spend_usd=25, excursion_cabana_spend_usd=15,
        historical_booking_lead_time_days=12, preferred_season_quarter="Q1_Winter", email_engagement_score=0.18,
        pre_campaign_repeat_rate=0.03, contacts_last_30d=26, rfm_score=4, last_suite_category="Garden_Studio"),
}

# campaign read-outs for /analyze-campaign (counts match the calibrated simulation)
CAMPAIGN_PRESETS: dict[str, dict] = {
    "Revinate benchmark: 50,000 micro-segment sends vs 50,000-recipient blast": dict(
        property_cohort=_R, treatment_audience_size=4900, control_audience_size=52400,
        treatment=dict(sends=50000, opens=21650, clicks=2100, conversions=1105, unsubscribes=95),
        control=dict(sends=50000, opens=9100, clicks=425, conversions=110, unsubscribes=340)),
    "Hotel Wailea: 10,000 micro-segment guests vs generic blast (repeat guests)": dict(
        property_cohort=_W, treatment_audience_size=2640, control_audience_size=52800,
        treatment=dict(sends=10000, opens=5200, clicks=560, conversions=1282, unsubscribes=15),
        control=dict(sends=10000, opens=2400, clicks=110, conversions=640, unsubscribes=55)),
    "Single small micro-campaign (n = 1,420) vs its look-alikes": dict(
        property_cohort=_W, treatment_audience_size=1420, control_audience_size=52800,
        treatment=dict(sends=1420, opens=738, clicks=79, conversions=182, unsubscribes=2),
        control=dict(sends=1420, opens=341, clicks=16, conversions=91, unsubscribes=8)),
    "Oversized send (audience 12,000 - breaks the <5,000 rule)": dict(
        property_cohort=_R, treatment_audience_size=12000, control_audience_size=52400,
        treatment=dict(sends=12000, opens=3600, clicks=210, conversions=40, unsubscribes=60),
        control=dict(sends=12000, opens=2184, clicks=102, conversions=26, unsubscribes=82)),
}
