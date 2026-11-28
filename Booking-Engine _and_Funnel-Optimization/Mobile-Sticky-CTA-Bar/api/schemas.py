"""Pydantic v2 request/response schemas with realistic mobile partner examples."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Segment = Literal["Individual Vacation Rental Host", "Multi-Property Manager", "Boutique Hotelier",
                  "B&B / Guesthouse Owner", "First-Time Host"]
Source = Literal["Paid Search Partner Ads", "Organic SEO", "Retargeting", "Email Referral"]
OS = Literal["iOS", "Android"]


class VisitorContext(BaseModel):
    partner_segment: Segment
    mobile_os: OS
    viewport_height_px: int = Field(ge=480, le=1200, description="667 compact / 844 standard / 932 Pro Max")
    page_length_px: int = Field(ge=5000, le=12000, default=9000)
    traffic_source: Source
    intent_score: float = Field(ge=0, le=1)
    pre_exp_engagement_score: float = Field(default=50.0, description="Pre-experiment engagement covariate")
    historical_partner_leads: int = Field(default=1, ge=0)

    model_config = {"json_schema_extra": {"examples": [{
        "partner_segment": "First-Time Host", "mobile_os": "Android", "viewport_height_px": 844,
        "page_length_px": 9400, "traffic_source": "Paid Search Partner Ads", "intent_score": 0.72,
        "pre_exp_engagement_score": 54.0, "historical_partner_leads": 2}]}}


class ArmStats(BaseModel):
    sessions: int = Field(gt=0)
    cta_clicks: int = Field(ge=0)
    registrations: int = Field(ge=0)
    completions: int = Field(ge=0)


class FunnelRequest(BaseModel):
    control: ArmStats
    treatment: ArmStats
    alpha: float = Field(default=0.05, gt=0, lt=1)

    model_config = {"json_schema_extra": {"examples": [{
        "control": {"sessions": 47500, "cta_clicks": 3230, "registrations": 1948, "completions": 689},
        "treatment": {"sessions": 47500, "cta_clicks": 4489, "registrations": 2575, "completions": 898},
        "alpha": 0.05}]}}


class StageResult(BaseModel):
    stage: str
    control_rate: float
    treatment_rate: float
    abs_lift: float
    rel_lift: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    prob_treatment_better: float
    expected_loss: float


class FunnelResponse(BaseModel):
    srm_p_value: float
    srm_alert: bool
    stages: list[StageResult]
    reg_to_completion_ratio_test: dict
    verdict: str


class UpliftRequest(BaseModel):
    visitors: list[VisitorContext] = Field(min_length=1, max_length=1000)

    model_config = {"json_schema_extra": {"examples": [{"visitors": [
        {"partner_segment": "Boutique Hotelier", "mobile_os": "iOS", "viewport_height_px": 932,
         "page_length_px": 10100, "traffic_source": "Retargeting", "intent_score": 0.81,
         "pre_exp_engagement_score": 63.0, "historical_partner_leads": 4},
        {"partner_segment": "Individual Vacation Rental Host", "mobile_os": "Android", "viewport_height_px": 667,
         "page_length_px": 8800, "traffic_source": "Organic SEO", "intent_score": 0.35,
         "pre_exp_engagement_score": 45.0, "historical_partner_leads": 0}]}]}}


class UpliftItem(BaseModel):
    cate_registration_start: float = Field(description="Predicted absolute lift in P(registration start)")
    recommendation: Literal["show_sticky_bar", "suppress_sticky_bar"]


class UpliftResponse(BaseModel):
    predictions: list[UpliftItem]
    model: str


class BanditRequest(BaseModel):
    context: VisitorContext


class BanditResponse(BaseModel):
    arm: int
    arm_name: str
    scores: dict[str, float]
    policy: str
