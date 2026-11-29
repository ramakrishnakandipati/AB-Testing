"""Interactive scenario presets for the dashboard and the API examples (guest profiles + creative choices)."""
from __future__ import annotations

SUBJECTS = {
    "Vague": "Something Special Awaits Your Upcoming Trip...",
    "Descriptive": "Upgrade to an Ambassador Suite with Private Balcony & Breakfast — 20% Off",
}
HEROES = {
    "Lifestyle": "Lifestyle photography - guests at the pool and restaurant (2-4 faces, 25% room area)",
    "Room_Hero": "Room-focused architectural hero - unobstructed suite interior, balcony, bedding (0 faces, 85% room area)",
}

GUEST_PRESETS: dict[str, dict] = {
    "Papandayan - executive, pre-arrival upgrade, mobile": {
        "property_name": "The_Papandayan", "campaign_type": "Pre_Arrival_Upgrade", "guest_segment": "Business_Executive",
        "device_type": "Mobile_Mail_App", "booked_room_tier": "Executive", "days_to_checkin": 3, "historical_open_rate": 0.31,
        "historical_ctr": 0.035, "pre_campaign_rpe_usd": 9.5, "past_stays_count": 4, "contacts_last_30d": 3},
    "Woodstock - solo design traveller, promo, mobile": {
        "property_name": "Hotel_Woodstock", "campaign_type": "Promotional_Stay_Offer", "guest_segment": "Solo_Design_Traveler",
        "device_type": "Mobile_Mail_App", "booked_room_tier": "Deluxe", "days_to_checkin": 21, "historical_open_rate": 0.27,
        "historical_ctr": 0.030, "pre_campaign_rpe_usd": 5.2, "past_stays_count": 2, "contacts_last_30d": 2},
    "Woodstock - couple weekend getaway, promo, tablet": {
        "property_name": "Hotel_Woodstock", "campaign_type": "Promotional_Stay_Offer", "guest_segment": "Couple_Weekend_Getaway",
        "device_type": "Tablet", "booked_room_tier": "Suite", "days_to_checkin": 14, "historical_open_rate": 0.24,
        "historical_ctr": 0.024, "pre_campaign_rpe_usd": 7.0, "past_stays_count": 1, "contacts_last_30d": 3},
    "Papandayan - family vacationer, promo, desktop": {
        "property_name": "The_Papandayan", "campaign_type": "Promotional_Stay_Offer", "guest_segment": "Family_Vacationer",
        "device_type": "Desktop_Webmail", "booked_room_tier": "Classic", "days_to_checkin": 35, "historical_open_rate": 0.20,
        "historical_ctr": 0.018, "pre_campaign_rpe_usd": 3.1, "past_stays_count": 1, "contacts_last_30d": 4},
    "Papandayan - loyalty guest, pre-arrival, fatigued (10 contacts)": {
        "property_name": "The_Papandayan", "campaign_type": "Pre_Arrival_Upgrade", "guest_segment": "Repeat_Loyalty_Guest",
        "device_type": "Desktop_Webmail", "booked_room_tier": "Suite", "days_to_checkin": 5, "historical_open_rate": 0.38,
        "historical_ctr": 0.045, "pre_campaign_rpe_usd": 14.0, "past_stays_count": 9, "contacts_last_30d": 10},
}

FACTORIAL_EXAMPLE = {"scope": "all", "metric": "ctr"}
