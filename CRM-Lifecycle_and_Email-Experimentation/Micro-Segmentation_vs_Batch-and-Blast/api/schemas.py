"""Pydantic v2 request / response schemas.  Examples come from the shared presets (Hotel Wailea & Revinate guests)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402

Tier = Literal["Hotel_Wailea_Luxury", "Revinate_Hospitality_Benchmark"]
Season = Literal["Q1_Winter", "Q2_Spring", "Q3_Summer", "Q4_Festive"]
Suite = Literal["Garden_Studio", "Oceanview_Suite", "Premier_Suite", "Private_Villa"]
_G = list(GUEST_PRESETS.values())


class GuestFeatures(BaseModel):
    """Pre-campaign CRM profile of one guest."""
    model_config = ConfigDict(json_schema_extra={"examples": _G[:2] + _G[4:]})
    property_cohort: Tier = Field(..., description="Hotel Wailea luxury guest, or a Revinate benchmark hospitality guest")
    past_stays_count: int = Field(..., ge=1, le=12, description="Frequency")
    days_since_last_stay: int = Field(..., ge=15, le=730, description="Recency")
    historical_room_spend_usd: float = Field(..., ge=300, le=18000, description="Monetary")
    spa_wellness_spend_usd: float = Field(0, ge=0, le=20000)
    fine_dining_wine_spend_usd: float = Field(0, ge=0, le=20000)
    excursion_cabana_spend_usd: float = Field(0, ge=0, le=20000)
    historical_booking_lead_time_days: int = Field(..., ge=3, le=240)
    preferred_season_quarter: Season
    email_engagement_score: float = Field(..., ge=0, le=1)
    pre_campaign_repeat_rate: float = Field(..., ge=0, le=1)
    contacts_last_30d: int = Field(3, ge=0, le=30, description="Marketing emails received in the last 30 days (contact pressure)")
    rfm_score: int = Field(9, ge=3, le=15)
    last_suite_category: Suite = "Oceanview_Suite"


class ArmCounts(BaseModel):
    sends: int = Field(..., ge=1)
    opens: int = Field(..., ge=0)
    clicks: int = Field(..., ge=0)
    conversions: int = Field(..., ge=0, description="Email conversions (Revinate) or repeat guests (Hotel Wailea)")
    unsubscribes: int = Field(..., ge=0)


class AnalyzeCampaignRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": list(CAMPAIGN_PRESETS.values())[:2]})
    property_cohort: Tier
    treatment_audience_size: int = Field(..., ge=1, description="Contacts in the micro-segment campaign (must be < 5,000)")
    control_audience_size: int = Field(..., ge=1, description="Recipients of the batch-and-blast (50,000+)")
    treatment: ArmCounts
    control: ArmCounts


class MetricTest(BaseModel):
    metric: str
    rate_control: float
    rate_treatment: float
    ratio: float | None
    ratio_ci_fieller: list[float | None]
    p_value: float
    p_treatment_better_bayes: float
    significant: bool


class AnalyzeCampaignResponse(BaseModel):
    audience_check: dict
    srm: dict
    metrics: list[MetricTest]
    headline: dict
    verdict: str


class SegmentAssignment(BaseModel):
    segment_id: str
    name: str
    segment_size: int
    below_5000_cap: bool
    rule: str
    recommended_offer: str
    recommended_action: str
    distance_to_centroid: float
    profile: dict
    nearest_alternatives: list[dict]


class UpliftResponse(BaseModel):
    p_outcome_blast: float
    p_outcome_micro: float
    uplift: float
    unsubscribe_uplift: float
    net_value_usd: float
    quadrant: Literal["Persuadable", "Sure_Thing", "Lost_Cause", "Sleeping_Dog"]
    action: str
    outcome_definition: str
    send_timing: dict | None = None


class HealthResponse(BaseModel):
    status: str
    gpu: dict
    models_loaded: dict
    micro_cap: int
    tiers: list[str] = Field(default_factory=lambda: list(D.TIERS))
