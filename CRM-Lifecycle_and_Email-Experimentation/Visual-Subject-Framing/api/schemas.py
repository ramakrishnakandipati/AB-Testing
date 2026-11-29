"""Pydantic v2 request / response schemas with The Papandayan & Hotel Woodstock examples."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Prop = Literal["The_Papandayan", "Hotel_Woodstock"]
Camp = Literal["Pre_Arrival_Upgrade", "Promotional_Stay_Offer"]
Seg = Literal["Business_Executive", "Couple_Weekend_Getaway", "Family_Vacationer", "Solo_Design_Traveler", "Repeat_Loyalty_Guest"]
Dev = Literal["Mobile_Mail_App", "Desktop_Webmail", "Tablet"]
Tier = Literal["Classic", "Deluxe", "Executive", "Suite"]

_EX_GUEST = {"property_name": "Hotel_Woodstock", "campaign_type": "Promotional_Stay_Offer", "guest_segment": "Solo_Design_Traveler",
             "device_type": "Mobile_Mail_App", "booked_room_tier": "Deluxe", "days_to_checkin": 21, "historical_open_rate": 0.27,
             "historical_ctr": 0.030, "pre_campaign_rpe_usd": 5.2, "past_stays_count": 2, "contacts_last_30d": 2}


class Guest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": _EX_GUEST})
    property_name: Prop
    campaign_type: Camp
    guest_segment: Seg
    device_type: Dev
    booked_room_tier: Tier = "Deluxe"
    days_to_checkin: int = Field(14, ge=1, le=60)
    historical_open_rate: float = Field(0.25, ge=0, le=1)
    historical_ctr: float = Field(0.025, ge=0, le=1)
    pre_campaign_rpe_usd: float = Field(5.0, ge=0)
    past_stays_count: int = Field(1, ge=0)
    contacts_last_30d: int = Field(3, ge=0)


class FactorialRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"property_name": "The_Papandayan", "campaign_type": None}})
    property_name: Prop | None = Field(None, description="Restrict to one property; null = both")
    campaign_type: Camp | None = Field(None, description="Restrict to one campaign type; null = both")


class CellRow(BaseModel):
    cell: int
    name: str
    n_sends: int
    open_rate: float
    ctr: float
    ctor: float
    booking_cvr: float
    rpe_usd: float


class Effect(BaseModel):
    metric: str
    level0: float
    level1: float
    rel_lift: float
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None


class FactorialResponse(BaseModel):
    scope: dict
    cells: list[CellRow]
    visual_room_effects: list[Effect]
    copy_descriptive_effects: list[Effect]
    ctr_additive_interaction: float
    ctr_interaction_p_value: float | None = None
    srm: dict
    note: str = "SIMULATED data calibrated to quoted figures; cells 2 and 3 are derived assumptions"


class CreativeRequest(BaseModel):
    guest: Guest
    exclude_visual: Literal["Lifestyle", "Room_Hero"] | None = None


class CreativeResponse(BaseModel):
    cell: int
    cell_name: str
    visual: str
    copy_variant: str
    subject_line: str
    scores: dict[str, float]
    fatigue_suppressed: bool = False
    router: str = "per-cell ridge-logistic click model (CPU, numpy)"


class UpliftRequest(BaseModel):
    guest: Guest


class UpliftResponse(BaseModel):
    cate_ctr: float
    cate_rpe: float | None = None
    recommended_visual: str
    segment_notes: list[str] = []
    note: str = "CATE of Room_Hero vs Lifestyle framing; SIMULATED ground truth"
