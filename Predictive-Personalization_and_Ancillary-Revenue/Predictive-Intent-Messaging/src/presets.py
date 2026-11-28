"""The four one-click visitor scenarios shared by the Streamlit simulator, the screenshots and the tests."""
from __future__ import annotations

PRESETS = {
    "1. Abigail's - Price-Comparing Metasearch Visitor": dict(
        brand="Abigails_Hotel", referrer_channel="OTA_Metasearch_Compare", user_loyalty_status="New_Visitor",
        device_type="Desktop", rate_comparison_hover_count=3, date_picker_changes=4, time_on_booking_engine_sec=180,
        scroll_velocity_up_spikes=3, idle_hesitation_sec=6, historical_direct_cvr=0.0, past_site_visits=0),
    "2. SENTIDO - Hesitating Family Vacationer": dict(
        brand="SENTIDO_Resorts", referrer_channel="Paid_Brand_Search", user_loyalty_status="Returning_Non_Member",
        device_type="Mobile_Web", rate_comparison_hover_count=0, date_picker_changes=3, time_on_booking_engine_sec=200,
        scroll_velocity_up_spikes=0, idle_hesitation_sec=48, historical_direct_cvr=0.028, past_site_visits=1),
    "3. Abigail's - Returning Loyal Corporate Guest": dict(
        brand="Abigails_Hotel", referrer_channel="Organic_Direct", user_loyalty_status="Direct_Club_Member",
        device_type="Desktop", rate_comparison_hover_count=0, date_picker_changes=0, time_on_booking_engine_sec=168,
        scroll_velocity_up_spikes=0, idle_hesitation_sec=2, historical_direct_cvr=0.067, past_site_visits=19),
    "4. SENTIDO - Early-Stage Window Shopper": dict(
        brand="SENTIDO_Resorts", referrer_channel="Social_Retargeting", user_loyalty_status="New_Visitor",
        device_type="Mobile_Web", rate_comparison_hover_count=0, date_picker_changes=0, time_on_booking_engine_sec=6,
        scroll_velocity_up_spikes=0, idle_hesitation_sec=1, historical_direct_cvr=0.0, past_site_visits=0)}
