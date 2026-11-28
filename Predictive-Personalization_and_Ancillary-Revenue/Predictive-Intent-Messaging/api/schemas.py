"""Pydantic v2 request/response schemas with Abigail's Hotel and SENTIDO examples (Swagger works out of the box)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Brand = Literal["Abigails_Hotel", "SENTIDO_Resorts"]
Channel = Literal["OTA_Metasearch_Compare", "Paid_Brand_Search", "Organic_Direct", "Email_CRM", "Social_Retargeting"]
Loyalty = Literal["New_Visitor", "Returning_Non_Member", "Direct_Club_Member"]
Device = Literal["Mobile_Web", "Desktop", "Tablet"]

METASEARCH_EX = {"brand": "Abigails_Hotel", "referrer_channel": "OTA_Metasearch_Compare",
                 "user_loyalty_status": "New_Visitor", "device_type": "Desktop", "rate_comparison_hover_count": 3,
                 "date_picker_changes": 4, "time_on_booking_engine_sec": 180, "scroll_velocity_up_spikes": 3,
                 "idle_hesitation_sec": 6, "historical_direct_cvr": 0.0, "past_site_visits": 0}
FAMILY_EX = {"brand": "SENTIDO_Resorts", "referrer_channel": "Paid_Brand_Search",
             "user_loyalty_status": "Returning_Non_Member", "device_type": "Mobile_Web",
             "rate_comparison_hover_count": 0, "date_picker_changes": 1, "time_on_booking_engine_sec": 140,
             "scroll_velocity_up_spikes": 1, "idle_hesitation_sec": 48, "historical_direct_cvr": 0.01,
             "past_site_visits": 2}
LOYAL_EX = {"brand": "Abigails_Hotel", "referrer_channel": "Organic_Direct", "user_loyalty_status": "Direct_Club_Member",
            "device_type": "Desktop", "rate_comparison_hover_count": 0, "date_picker_changes": 0,
            "time_on_booking_engine_sec": 210, "scroll_velocity_up_spikes": 0, "idle_hesitation_sec": 2,
            "historical_direct_cvr": 0.12, "past_site_visits": 14}


class VisitorTelemetry(BaseModel):
    """Live visitor telemetry known at decision time (no outcome fields)."""
    model_config = ConfigDict(json_schema_extra={"examples": [METASEARCH_EX, FAMILY_EX, LOYAL_EX]})
    brand: Brand = Field(..., examples=["Abigails_Hotel"])
    referrer_channel: Channel = Field(..., examples=["OTA_Metasearch_Compare"])
    user_loyalty_status: Loyalty = Field("New_Visitor", examples=["New_Visitor"])
    device_type: Device = Field("Desktop", examples=["Desktop"])
    rate_comparison_hover_count: int = Field(0, ge=0, le=12, examples=[3], description="Hovers/highlights on room rates")
    date_picker_changes: int = Field(1, ge=0, le=12, examples=[4])
    time_on_booking_engine_sec: int = Field(90, ge=5, le=480, examples=[180])
    scroll_velocity_up_spikes: int = Field(0, ge=0, le=10, examples=[3], description="Rapid upward scrolls toward the address bar")
    idle_hesitation_sec: int = Field(0, ge=0, le=240, examples=[6], description="Pause on room selection without clicking Book")
    historical_direct_cvr: float = Field(0.0, ge=0, le=1, examples=[0.0])
    past_site_visits: int = Field(0, ge=0, le=60, examples=[0])


class IntentDecision(BaseModel):
    p_bounce: float = Field(..., examples=[0.93], description="Calibrated P(bounce without booking)")
    tau_star: float = Field(..., examples=[0.79], description="ADR-safe bounce threshold")
    tau_cvr: float = Field(..., examples=[0.041], description="Causal uplift: P(book | message) - P(book | no message)")
    p_book_control: float
    quadrant: str = Field(..., examples=["Persuadable"])
    action_id: int = Field(..., examples=[1], description="0 Holdout | 1 Price-Match | 2 Direct Perk | 3 Flex-Cancel")
    action: str = Field(..., examples=["Trigger Price-Match"])
    message_copy: str
    expected_adr_erosion_usd: float = Field(..., description="Rate cut given to the visitor (always 0: no discounting)")
    expected_net_revpar_gain_usd: float = Field(..., description="Expected net revenue gain per visitor vs no message")
    rationale: str
    latency_ms: float


class UpliftRequest(BaseModel):
    records: list[VisitorTelemetry] = Field(..., examples=[[METASEARCH_EX, FAMILY_EX, LOYAL_EX]])


class UpliftResponse(BaseModel):
    cate_cvr: dict[str, list[float]] = Field(..., description="CVR CATE (probability) per learner per record")
    cate_adr: dict[str, list[float]] = Field(..., description="ADR CATE ($ per booking) per learner per record")
    mean_cate_cvr: dict[str, float]
    mean_cate_adr: dict[str, float]
    latency_ms: float


class ArmStats(BaseModel):
    sessions: int = Field(..., gt=0)
    bookings: int = Field(..., ge=0)
    adr_mean: float = Field(..., gt=0, description="Mean realised ADR among bookers ($)")
    adr_sd: float = Field(40.0, gt=0, description="SD of ADR among bookers ($)")


class BrandCounts(BaseModel):
    control: ArmStats
    treatment: ArmStats


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "brands": ["Abigails_Hotel", "SENTIDO_Resorts"], "alpha": 0.05, "adr_margin_usd": 2.0,
        "overrides": {"Abigails_Hotel": {
            "control": {"sessions": 25000, "bookings": 463, "adr_mean": 245.10, "adr_sd": 40.0},
            "treatment": {"sessions": 25000, "bookings": 822, "adr_mean": 246.40, "adr_sd": 40.0}}}}]})
    brands: list[Brand] = Field(["Abigails_Hotel", "SENTIDO_Resorts"], examples=[["Abigails_Hotel", "SENTIDO_Resorts"]])
    alpha: float = Field(0.05, gt=0, lt=1)
    adr_margin_usd: float = Field(2.0, gt=0, description="TOST non-inferiority margin")
    overrides: dict[str, BrandCounts] | None = Field(None, description="Optional counts; default = stored experiment readout")


class BrandReadout(BaseModel):
    brand: str
    srm: dict
    cvr_control: float
    cvr_treatment: float
    rel_lift_pct: float
    z_p_value: float
    fieller_ci_pct: tuple[float, float]
    naive_ci_pct: tuple[float, float]
    adr: dict
    bayesian: dict
    variance_reduction: dict
    decision: str


class AnalyzeResponse(BaseModel):
    brands: dict[str, BrandReadout]
    multiple_testing_note: str
