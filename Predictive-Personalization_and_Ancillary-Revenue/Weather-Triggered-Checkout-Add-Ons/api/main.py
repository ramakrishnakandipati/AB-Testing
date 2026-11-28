"""FastAPI service: /health, /analyze-experiment, /recommend-addons, /predict-uplift.

    uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schemas import (AddOn, AnalyzeRequest, AnalyzeResponse, CheckoutContext, RecommendResponse,  # noqa: E402
                         UpliftRequest, UpliftResponse)
from src import domain as D  # noqa: E402
from src.bandits.contextual_bandits import MODEL_PATH as BANDIT_PATH, PHI_DIM  # noqa: E402
from src.causal_ml.meta_learners import MODEL_PATH as CATE_PATH, load_model, predict_cate  # noqa: E402
from src.ranking import checkout_ranker as ranker  # noqa: E402
from src.simulator import MULTIHOT, context_features  # noqa: E402
from src.utils.gpu_backend import acceleration_status, cuda_available, load_config  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    STATE["cfg"] = cfg
    if (ROOT / "outputs" / "models" / "ranker_xgb.joblib").exists():
        STATE["ranker"] = ranker.load()
    if CATE_PATH.exists():
        STATE["cate"] = load_model()
    if BANDIT_PATH.exists():
        st = torch.load(BANDIT_PATH, map_location="cpu")
        STATE["theta"] = torch.linalg.solve(st["A"], st["b"])        # LinUCB posterior mean (greedy serving)
        STATE["r_scale"] = st["r_scale"]
    res = ROOT / "outputs" / "results_summary.json"
    STATE["results"] = json.loads(res.read_text()) if res.exists() else {}
    if "ranker" in STATE:                      # warm-up so the first live request meets the latency budget
        warm = CheckoutContext(property_type="Beach Resort", guest_segment="Leisure Couple", forecast_condition="Sunny_Clear")
        for _ in range(3):
            recommend(warm)
    yield


app = FastAPI(title="Weather-Triggered Checkout Add-Ons API", version="1.0", lifespan=lifespan,
              description="Optimizely Hospitality benchmark: weather-contextual add-on recommendation, uplift and experiment readout.")


def _item(i: int, **kw) -> AddOn:
    return AddOn(item_id=int(i), name=D.ITEM_NAMES[i], price_usd=float(D.PRICES[i]),
                 kind="outdoor" if D.OUTDOOR[i] else "indoor", **kw)


def _rationale(c: CheckoutContext, slate: list[dict]) -> str:
    out = sum(1 for s in slate if s["kind"] == "outdoor")
    mood = {"Rain_Thunderstorms": "rain/storms", "Snow_Cold": "cold/snow", "Sunny_Clear": "clear skies",
            "Extreme_Heat": "extreme heat", "Overcast_Mild": "mild overcast weather"}[c.forecast_condition]
    return (f"Forecast {mood} ({c.precipitation_prob:.0%} precip, {c.temp_high_f:.0f}F, UV {c.uv_index}) for a "
            f"{c.guest_segment.lower()} at a {c.property_type.lower()}: {3 - out} indoor + {out} outdoor add-ons ranked by "
            f"purchase likelihood, margin and refund risk.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "cuda": cuda_available(), "acceleration": acceleration_status(),
            "models": {"ranker": "ranker" in STATE, "cate": "cate" in STATE, "bandit": "theta" in STATE},
            "latency_budget_ms": STATE["cfg"]["guardrails"]["max_latency_ms"]}


@app.post("/recommend-addons", response_model=RecommendResponse)
def recommend(ctx: CheckoutContext) -> RecommendResponse:
    if "ranker" not in STATE:
        raise HTTPException(503, "ranker model not trained; run run_all.py")
    t0 = time.perf_counter()
    rec = ctx.model_dump()
    top = ranker.rank_items(STATE["ranker"], rec, 3)
    bandit: list[AddOn] = []
    if "theta" in STATE:
        x = torch.as_tensor(context_features(pd.DataFrame([rec])))
        mh = torch.as_tensor(MULTIHOT)
        P = (mh[:, :, None] * x[None, :, :]).reshape(len(mh), PHI_DIM)
        best = int((P @ STATE["theta"]).argmax())
        bandit = [_item(i) for i in np.where(MULTIHOT[best] > 0)[0]]
    uplift = predict_cate(STATE["cate"], [rec])[0] if "cate" in STATE else float("nan")
    ms = (time.perf_counter() - t0) * 1e3
    return RecommendResponse(
        slate=[AddOn(**{k: v for k, v in s.items() if k in AddOn.model_fields}) for s in top], bandit_bundle=bandit,
        static_menu=[_item(i) for i in D.STATIC_MENU], weather_rationale=_rationale(ctx, top),
        expected_uplift_usd=round(uplift, 2), latency_ms=round(ms, 2), device="cpu (serving) / cuda (training)" if cuda_available() else "cpu")


@app.post("/predict-uplift", response_model=UpliftResponse)
def predict_uplift(req: UpliftRequest) -> UpliftResponse:
    if "cate" not in STATE:
        raise HTTPException(503, "CATE model not trained; run run_all.py")
    t0 = time.perf_counter()
    tau = predict_cate(STATE["cate"], [r.model_dump() for r in req.records])
    return UpliftResponse(predicted_aov_uplift_usd=[round(v, 2) for v in tau], serve_weather_engine=[v > 0 for v in tau],
                          mean_uplift_usd=round(float(np.mean(tau)), 2), latency_ms=round((time.perf_counter() - t0) * 1e3, 2))


@app.post("/analyze-experiment", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    c, t = req.control, req.treatment
    srm = srm_chi_square(req.sessions_control, req.sessions_treatment, 0.5, STATE["cfg"]["experiment"]["srm_alert_p"])
    diff = t.aov_mean - c.aov_mean
    se = float(np.sqrt(c.aov_std ** 2 / c.n + t.aov_std ** 2 / t.n))
    z = diff / se
    zc = stats.norm.ppf(1 - req.alpha / 2)
    pp = (c.attach_rate * c.n + t.attach_rate * t.n) / (c.n + t.n)
    za = (t.attach_rate - c.attach_rate) / np.sqrt(pp * (1 - pp) * (1 / c.n + 1 / t.n))
    p_better = float(stats.norm.cdf(z))
    exp_loss = float(se * (stats.norm.pdf(z) - abs(z) * stats.norm.sf(z))) if z > 0 else float(-diff + se * stats.norm.pdf(z))
    if srm["srm_alert"]:
        decision = "INVALID: sample-ratio mismatch - fix assignment before reading results"
    elif 2 * stats.norm.sf(abs(z)) < req.alpha and diff > 0:
        decision = "SHIP: significant AOV lift"
    else:
        decision = "KEEP TESTING: no significant lift"
    return AnalyzeResponse(srm_p_value=srm["p_value"], srm_alert=srm["srm_alert"], aov_lift_usd=round(diff, 2),
                           aov_rel_lift_pct=round(100 * diff / c.aov_mean, 2),
                           ci95_usd=(round(diff - zc * se, 2), round(diff + zc * se, 2)),
                           welch_p_value=float(2 * stats.norm.sf(abs(z))), p_treatment_better=p_better,
                           expected_loss_ship_usd=round(exp_loss, 4), attach_z_p_value=float(2 * stats.norm.sf(abs(za))),
                           decision=decision, benchmark=STATE["results"].get("arms", {}))
