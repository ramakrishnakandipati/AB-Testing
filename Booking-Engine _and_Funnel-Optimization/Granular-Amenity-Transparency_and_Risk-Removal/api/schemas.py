"""Pydantic v2 request/response schemas with realistic defaults (so Swagger 'Try it out' works instantly)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Segment = Literal["Leisure Family", "Business Traveler", "Solo Backpacker", "Last-Minute Mobile Booker", "Luxury Seeker"]
Device = Literal["iOS App", "Android App", "Mobile Web", "Desktop"]
Destination = Literal["Beach/Resort", "Urban/Cityscape", "Mountain/Nature"]
Purpose = Literal["Leisure", "Business", "Weekend Getaway"]


class UserContext(BaseModel):
    user_segment: Segment = "Leisure Family"
    device_type: Device = "iOS App"
    booking_window_days: int = Field(21, ge=0, le=180)
    trip_purpose: Purpose = "Leisure"
    destination_type: Destination = "Beach/Resort"
    historical_ctr: float = Field(0.12, gt=0, lt=1)
    historical_cvr: float = Field(0.024, gt=0, lt=1)
    pre_experiment_searches: int = Field(4, ge=0)


class UpliftRequest(UserContext):
    task: Literal["risk", "risk_plus_scarcity"] = "risk"
    exp_hero_visual: Literal[0, 1] = 1
    exp_scarcity_cue: Literal[0, 1] = 0
    min_uplift_pp: float = Field(0.2, description="Ship the treatment if predicted uplift exceeds this many percentage points.")


class UpliftResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    task: str
    model_name: str
    predicted_uplift_pp: float = Field(description="Predicted change in booking probability, percentage points")
    recommendation: str
    device: str


class BanditRequest(BaseModel):
    contexts: list[UserContext] = Field(default_factory=lambda: [UserContext(),
                                                                  UserContext(user_segment="Business Traveler", device_type="Desktop",
                                                                              destination_type="Urban/Cityscape", trip_purpose="Business",
                                                                              booking_window_days=5)])
    policy: Literal["LinUCB", "Neural bandit (MC-Dropout)"] = "LinUCB"


class BanditResponse(BaseModel):
    policy: str
    arms: list[str]
    recommended_arm: list[str]
    scores: list[list[float]]


class ExperimentCounts(BaseModel):
    control_conversions: int = Field(2397, ge=0)
    control_visitors: int = Field(60070, gt=0)
    treatment_conversions: int = Field(3132, ge=0)
    treatment_visitors: int = Field(59930, gt=0)
    alpha: float = Field(0.05, gt=0, lt=1)
    guardrail_cancel_control: float | None = Field(0.19, description="optional: control cancellation rate")
    guardrail_cancel_treatment: float | None = Field(0.24, description="optional: treatment cancellation rate")
    max_cancel_increase: float = 0.06


class AnalyzeResponse(BaseModel):
    frequentist: dict
    bayesian: dict
    srm: dict
    guardrail: dict | None = None
    decision: str


class SRMRequest(BaseModel):
    observed_counts: list[int] = Field(default_factory=lambda: [60070, 59930], min_length=2)
    expected_ratio: list[float] | None = Field(default_factory=lambda: [1.0, 1.0])
    alpha: float = 0.001


class HealthResponse(BaseModel):
    status: str
    cuda_available: bool
    device: str
    device_name: str | None
    torch_version: str | None
    models_loaded: list[str]
    results_available: bool
