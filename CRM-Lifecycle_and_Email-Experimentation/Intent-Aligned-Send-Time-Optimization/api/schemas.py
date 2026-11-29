"""Pydantic v2 request / response schemas.  Examples come from the shared presets (HMA Resort guests and campaigns)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402

Stream = Literal["Leisure_Stay_Offer", "FnB_Spa_Local_Offer", "Booking_Recovery_Trigger"]
Segment = Literal["Destination_Leisure_Planner", "Local_Drive_Market_Guest", "Spa_Wellness_Enthusiast", "High_Intent_Cart_Abandoner",
                  "Repeat_Resort_VIP"]
Day = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "None"]
Daypart = Literal["Morning", "Midday", "Evening", "Night", "None"]
_G = list(GUEST_PRESETS.values())


class GuestFeatures(BaseModel):
    """Pre-campaign CRM profile of one guest, and the email stream being planned for them."""
    model_config = ConfigDict(json_schema_extra={"examples": [_G[0], _G[2], _G[4]]})
    guest_segment: Segment
    campaign_stream: Stream = Field(..., description="The email stream being planned for this guest")
    distance_to_resort_miles: float = Field(..., ge=5, le=1500, description="Separates local drive-market guests from fly-in travellers")
    decision_horizon_days: int = Field(..., ge=1, le=120, description="Days between this email and the stay decision")
    historical_open_rate: float = Field(..., ge=0, le=1)
    historical_ctor: float = Field(..., ge=0, le=1, description="Historical clicks / opens")
    pre_campaign_rpe_usd: float = Field(..., ge=0, le=400, description="Historical revenue per email")
    contacts_last_30d: int = Field(3, ge=0, le=30, description="Marketing emails received in the last 30 days (fatigue pressure)")
    past_stays_count: int = Field(1, ge=1, le=12)
    days_since_last_stay: int = Field(300, ge=10, le=1500)
    cart_value_usd: float = Field(0, ge=0, le=6000, description="Value of the abandoned booking (recovery stream)")
    preferred_open_day: Day = "None"
    preferred_open_daypart: Daypart = "None"


class ArmCounts(BaseModel):
    sends: int = Field(..., ge=1)
    opens: int = Field(..., ge=0)
    clicks: int = Field(..., ge=0)
    conversions: int = Field(..., ge=0, description="Bookings attributed within 7 days of an open")
    unsubscribes: int = Field(..., ge=0)
    revenue_usd: float = Field(..., ge=0)


class AnalyzeScheduleRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": list(CAMPAIGN_PRESETS.values())[:3]})
    campaign_stream: Stream
    treatment_window: str = Field("", description="Free text: the intent-aligned send window being read out")
    planned_treatment_share: float | None = Field(None, gt=0, lt=1, description="Planned share of emails in the treatment window; enables the SRM check")
    treatment: ArmCounts
    control: ArmCounts


class MetricTest(BaseModel):
    metric: str
    rate_control: float
    rate_treatment: float
    relative_lift: float | None
    lift_ci: list[float | None]
    p_value: float
    p_treatment_better_bayes: float
    significant: bool


class AnalyzeScheduleResponse(BaseModel):
    srm: dict
    metrics: list[MetricTest]
    benchmark_check: dict
    guardrails: dict
    verdict: str


class SlotScore(BaseModel):
    slot: str
    day: str
    daypart: str
    expected_open_rate: float
    expected_ctor: float
    expected_rpe_usd: float | None = None


class OptimizeSendTimeResponse(BaseModel):
    stream: str
    horizon_cluster: dict
    recommended_slot: SlotScore
    thursday_baseline: SlotScore
    expected_rpe_gain_vs_thursday_pct: float | None
    top_slots: list[SlotScore]
    best_day: str
    trigger: dict | None = None
    surface_open_by_slot: list[list[float]] = Field(..., description="7 x 4 matrix of expected open rate (rows Monday..Sunday)")
    note: str


class UpliftResponse(BaseModel):
    cate_rpe_usd: float
    cate_conversion: float
    cate_unsubscribe: float
    net_value_usd: float
    action: str
    segment_note: str
    outcome_definition: str = "revenue per email (RPE), attributed bookings within 7 days of an open"


class HealthResponse(BaseModel):
    status: str
    gpu: dict
    models_loaded: dict
    streams: list[str] = Field(default_factory=lambda: list(D.STREAMS))
