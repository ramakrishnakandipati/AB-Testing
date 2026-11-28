"""FastAPI serving layer.  Run:  uvicorn src.api.main:app --port 8000"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.inference import SCENARIOS, Predictor
from src.utils.gpu_utils import gpu_info
from src.utils.logger import setup_logging

log = setup_logging("api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = Predictor()
    log.info("API ready; models loaded: %s", list(STATE["predictor"].models))
    yield
    log.info("API shutdown")


app = FastAPI(title="Arenaturist Booking-Engine Layout A/B API",
              description="Horizontal Bar vs Vertical Step-by-Step reservation widget: experiment results, CATE and layout routing.",
              version="1.0.0", lifespan=lifespan)


class Session(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": SCENARIOS["Mobile family, peak season"]})
    device_type: Literal["mobile", "desktop", "tablet"] = "mobile"
    traffic_source: Literal["organic", "paid_search", "metasearch", "direct", "email"] = "organic"
    traveler_segment: Literal["family_multi_room", "couple", "solo_business", "group"] = "couple"
    lead_time_days: int = Field(45, ge=0, le=365)
    length_of_stay: int = Field(3, ge=1, le=30)
    is_returning_guest: Literal[0, 1] = 0
    is_international: Literal[0, 1] = 0
    page_load_ms: int = Field(1800, ge=100, le=60000)
    pre_session_pageviews: int = Field(3, ge=0, le=500)
    seasonality_index: float = Field(1.0, ge=0.1, le=3.0)
    browser_viewport_width: int = Field(390, ge=200, le=5000)


class UpliftResponse(BaseModel):
    cate_by_model: dict[str, float]
    consensus_cate_mean: float
    consensus_cate_median: float
    model_agreement_positive: float


class RecommendResponse(BaseModel):
    recommended_layout: Literal["vertical_step_by_step", "horizontal_bar"]
    p_conversion_horizontal: float
    p_conversion_vertical: float
    consensus_cate: float
    expected_booking_value_usd: float
    incremental_revenue_per_1k_sessions_usd: float
    latency_ms: float


def _pred() -> Predictor:
    p = STATE.get("predictor")
    if p is None or not p.ready:
        raise HTTPException(503, "Models not loaded. Run `python scripts/run_pipeline.py` first.")
    return p


@app.get("/health")
def health():
    p = STATE.get("predictor")
    s = p.summary if p else None
    return dict(status="ok" if p and p.ready else "degraded", gpu=gpu_info(),
                models_loaded=list(p.models) if p else [],
                experiment=None if not s else dict(n_sessions=s["n_sessions"], control_cvr=s["control_cvr"],
                                                   treatment_cvr=s["treatment_cvr"]))


@app.get("/experiment-summary")
def experiment_summary():
    s = _pred().summary
    if not s:
        raise HTTPException(503, "evaluation_summary.json missing")
    f, b = s["frequentist"], s["bayesian"]
    return dict(n_sessions=s["n_sessions"], control_cvr=s["control_cvr"], treatment_cvr=s["treatment_cvr"],
                relative_lift=s["treatment_cvr"] / s["control_cvr"] - 1, true_ate=s["true_ate"],
                incremental_bookings=s["incremental_bookings"], incremental_revenue_usd=s["incremental_revenue"],
                frequentist=dict(z_test=f["z_test"], chi_square=f["chi_square"], msprt=f["msprt"]),
                cuped=dict(variance_reduction=f["cuped_conversion"]["variance_reduction"],
                           adjusted=f["cuped_conversion"]["adjusted"], raw=f["cuped_conversion"]["raw"]),
                bayesian=dict(beta_binomial=b["beta_binomial"], hierarchical=b["hierarchical"]),
                aipw=s["aipw"])


@app.post("/predict-uplift", response_model=UpliftResponse)
def predict_uplift(session: Session):
    try:
        return _pred().predict_uplift([session.model_dump()])[0]
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/recommend-layout", response_model=RecommendResponse)
def recommend_layout(session: Session):
    try:
        t0 = time.perf_counter()
        r = _pred().recommend([session.model_dump()])[0]
        r["latency_ms"] = (time.perf_counter() - t0) * 1000
        return r
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/scenarios")
def scenarios():
    return SCENARIOS
