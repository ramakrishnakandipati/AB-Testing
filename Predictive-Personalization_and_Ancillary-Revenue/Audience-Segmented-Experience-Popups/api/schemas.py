"""Pydantic v2 request/response schemas with realistic hospitality session examples."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Segment = Literal["First_Time_Browser", "Loyalty_Member", "Cart_Abandoner"]
Device = Literal["Mobile_Web", "Mobile_App", "Desktop"]
Tier = Literal["None", "Silver", "Gold", "Platinum"]
Stage = Literal["Browse", "Search", "Rate_Select", "Checkout"]

BROWSER_EX = {"audience_segment": "First_Time_Browser", "device_type": "Mobile_Web", "loyalty_tier": "None",
              "funnel_stage": "Browse", "time_on_site_sec": 41, "pages_viewed": 4, "scroll_depth_pct": 58,
              "exit_intent_detected": 0, "cart_value_usd": 0.0, "historical_cvr": 0.0, "past_90d_sessions": 0,
              "member_login_or_search": 0}
GOLD_EX = {"audience_segment": "Loyalty_Member", "device_type": "Mobile_App", "loyalty_tier": "Gold",
           "funnel_stage": "Search", "time_on_site_sec": 22, "pages_viewed": 3, "scroll_depth_pct": 30,
           "exit_intent_detected": 0, "cart_value_usd": 0.0, "historical_cvr": 0.05, "past_90d_sessions": 6,
           "member_login_or_search": 1}
ABANDONER_EX = {"audience_segment": "Cart_Abandoner", "device_type": "Desktop", "loyalty_tier": "None",
                "funnel_stage": "Checkout", "time_on_site_sec": 140, "pages_viewed": 8, "scroll_depth_pct": 72,
                "exit_intent_detected": 1, "cart_value_usd": 780.0, "historical_cvr": 0.02, "past_90d_sessions": 2,
                "member_login_or_search": 0}


class SessionContext(BaseModel):
    """Live visitor telemetry known at trigger-decision time (no outcome fields)."""
    model_config = ConfigDict(json_schema_extra={"examples": [BROWSER_EX, GOLD_EX, ABANDONER_EX]})
    audience_segment: Segment
    device_type: Device
    loyalty_tier: Tier = "None"
    funnel_stage: Stage = "Browse"
    time_on_site_sec: int = Field(40, ge=1, le=600)
    pages_viewed: int = Field(3, ge=1, le=15)
    scroll_depth_pct: int = Field(40, ge=0, le=100)
    exit_intent_detected: int = Field(0, ge=0, le=1)
    cart_value_usd: float = Field(0.0, ge=0, le=1800)
    historical_cvr: float = Field(0.0, ge=0, le=1)
    past_90d_sessions: int = Field(0, ge=0, le=60)
    member_login_or_search: int = Field(0, ge=0, le=1)


class TriggerDecision(BaseModel):
    show_popup: bool
    popup_type: str
    trigger_rule: str
    trigger_fired: bool
    delay_sec: float
    copy_text: str
    p_book_blanket: float
    p_book_segmented: float
    uplift_pp: float
    quadrant: str
    margin_if_segmented_usd: float
    margin_if_blanket_usd: float
    margin_if_suppressed_usd: float
    rationale: str
    latency_ms: float


class UpliftRequest(BaseModel):
    records: list[SessionContext] = Field(..., examples=[[BROWSER_EX, GOLD_EX, ABANDONER_EX]])


class UpliftResponse(BaseModel):
    uplift_pp: list[float]
    p_book_blanket: list[float]
    p_book_segmented: list[float]
    quadrant: list[str]
    suppress_popup: list[bool]
    mean_uplift_pp: float
    latency_ms: float


class ArmCounts(BaseModel):
    sessions: int = Field(..., gt=0)
    bookings: int = Field(..., ge=0)
    modals_shown: int = Field(..., ge=0)
    dismissed_immediately: int = Field(..., ge=0)
    immediate_bounces: int = Field(..., ge=0)


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "control": {"sessions": 55000, "bookings": 880, "modals_shown": 52800, "dismissed_immediately": 41395,
                    "immediate_bounces": 18810},
        "treatment": {"sessions": 55000, "bookings": 2756, "modals_shown": 29975, "dismissed_immediately": 7224,
                      "immediate_bounces": 8140}, "alpha": 0.05}]})
    control: ArmCounts
    treatment: ArmCounts
    alpha: float = Field(0.05, gt=0, lt=1)


class AnalyzeResponse(BaseModel):
    srm_p_value: float
    srm_alert: bool
    cvr_control: float
    cvr_treatment: float
    multiplier: float
    rel_lift_pct: float
    z_p_value: float
    fisher_p_value: float
    fieller_ci_pct: tuple[float, float]
    naive_ci_pct: tuple[float, float]
    p_treatment_better: float
    expected_loss_ship: float
    dismissal_rate: dict[str, float]
    bounce_rate: dict[str, float]
    guardrails_ok: bool
    decision: str
    benchmark: dict = {}
