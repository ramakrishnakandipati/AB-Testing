"""Pydantic v2 request/response schemas with realistic weather + booking payloads."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Weather = Literal["Sunny_Clear", "Rain_Thunderstorms", "Snow_Cold", "Overcast_Mild", "Extreme_Heat"]
Property = Literal["Beach Resort", "Mountain Lodge", "Urban Luxury Hotel", "Family Theme-Park Resort", "Boutique Spa Hotel"]
Segment = Literal["Leisure Couple", "Family with Kids", "Solo Business Traveler", "Wellness Seeker", "Weekend Getaway"]


class CheckoutContext(BaseModel):
    """Booking + real-time destination forecast for the check-in window."""
    property_type: Property
    guest_segment: Segment
    forecast_condition: Weather
    length_of_stay_nights: int = Field(3, ge=1, le=10)
    base_room_cart_usd: float = Field(254.0, ge=180, le=2400)
    lead_time_days: int = Field(7, ge=0, le=90)
    historical_ancillary_spend_usd: float = Field(40.0, ge=0)
    pre_checkout_browse_score: float = Field(0.5, ge=0, le=1)
    precipitation_prob: float = Field(0.1, ge=0, le=1)
    temp_high_f: float = Field(78.0, ge=20, le=102)
    uv_index: int = Field(7, ge=1, le=11)

    model_config = {"json_schema_extra": {"examples": [{
        "property_type": "Beach Resort", "guest_segment": "Family with Kids", "forecast_condition": "Rain_Thunderstorms",
        "length_of_stay_nights": 4, "base_room_cart_usd": 310.0, "lead_time_days": 5,
        "historical_ancillary_spend_usd": 85.0, "pre_checkout_browse_score": 0.7,
        "precipitation_prob": 0.88, "temp_high_f": 68.0, "uv_index": 3}]}}


class AddOn(BaseModel):
    item_id: int
    name: str
    price_usd: float
    kind: Literal["indoor", "outdoor"]
    score: float | None = None
    p_purchase: float | None = None
    p_refund: float | None = None


class RecommendResponse(BaseModel):
    slate: list[AddOn] = Field(description="Multi-objective ranked top-3 add-ons (two-tower + refund-aware)")
    bandit_bundle: list[AddOn] = Field(description="Bundle chosen by the LinUCB contextual bandit")
    static_menu: list[AddOn] = Field(description="Control: static default top-3")
    weather_rationale: str
    expected_uplift_usd: float = Field(description="Predicted AOV uplift of this slate vs the static menu (X-learner)")
    latency_ms: float
    device: str


class UpliftRequest(BaseModel):
    records: list[CheckoutContext] = Field(min_length=1, max_length=1000)


class UpliftResponse(BaseModel):
    predicted_aov_uplift_usd: list[float]
    serve_weather_engine: list[bool]
    mean_uplift_usd: float
    latency_ms: float


class ArmStats(BaseModel):
    n: int = Field(gt=1)
    aov_mean: float
    aov_std: float = Field(gt=0)
    attach_rate: float = Field(ge=0, le=1)


class AnalyzeRequest(BaseModel):
    """Summary statistics per arm; defaults are the benchmark readout."""
    control: ArmStats = ArmStats(n=41885, aov_mean=275.80, aov_std=168.0, attach_rate=0.185)
    treatment: ArmStats = ArmStats(n=42316, aov_mean=310.00, aov_std=190.0, attach_rate=0.278)
    sessions_control: int = Field(49664, gt=1)
    sessions_treatment: int = Field(50336, gt=1)
    alpha: float = Field(0.05, gt=0, lt=1)


class AnalyzeResponse(BaseModel):
    srm_p_value: float
    srm_alert: bool
    aov_lift_usd: float
    aov_rel_lift_pct: float
    ci95_usd: tuple[float, float]
    welch_p_value: float
    p_treatment_better: float
    expected_loss_ship_usd: float
    attach_z_p_value: float
    decision: str
    benchmark: dict
