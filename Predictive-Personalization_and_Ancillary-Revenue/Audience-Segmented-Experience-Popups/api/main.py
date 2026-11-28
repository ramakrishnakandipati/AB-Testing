"""FastAPI service: /health, /analyze-experiment, /trigger-decision, /predict-uplift.

    uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schemas import (AnalyzeRequest, AnalyzeResponse, SessionContext, TriggerDecision,  # noqa: E402
                         UpliftRequest, UpliftResponse)
from src import domain as D  # noqa: E402
from src.frequentist.hypothesis_tests import fieller_ci, fisher_exact, relative_lift_delta_ci, two_proportion_z  # noqa: E402
from src.utils.gpu_backend import acceleration_status, cuda_available, load_config  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

STATE: dict = {}
MODEL_PATH = ROOT / "outputs" / "models" / "uplift_serving.joblib"

COPY = {"First_Time_Browser": "New here? Unlock 15% Off + Free Breakfast on your first 2+ night stay",
        "Loyalty_Member": "Welcome back, {tier} Member — apply your exclusive 15% Member Rate + Free Breakfast",
        "Cart_Abandoner": "Don't lose your room! Complete your booking now for 15% Off + Free Breakfast"}
RULE = {"First_Time_Browser": "35s engagement OR 50% scroll -> bottom-left slide-in discovery badge",
        "Loyalty_Member": "login / search event -> inline member-recognition banner",
        "Cart_Abandoner": "exit intent AND active checkout selection -> urgency overlay"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["cfg"] = load_config()
    if MODEL_PATH.exists():
        STATE["uplift"] = joblib.load(MODEL_PATH)
    res = ROOT / "outputs" / "results_summary.json"
    STATE["results"] = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {}
    yield


app = FastAPI(title="Audience-Segmented Experience Popups API", version="1.0", lifespan=lifespan,
              description="Optimizely Hospitality benchmark: segment-aware popup trigger decisions, uplift scoring and "
                          "experiment readout. Same offer (15% off + free breakfast), different audience triggers.")


def _predict(recs: list[SessionContext]) -> tuple[np.ndarray, np.ndarray]:
    if "uplift" not in STATE:
        raise HTTPException(503, "uplift model not trained; run run_all.py")
    df = pd.DataFrame([r.model_dump() for r in recs])
    X = D.design_matrix(df)
    p_c = STATE["uplift"]["control"].predict_proba(X)[:, 1]
    p_t = STATE["uplift"]["treatment"].predict_proba(X)[:, 1]
    return p_c, p_t


def classify_quadrant(tau: float, p_ctrl: float, cfg: dict) -> str:
    c = cfg["causal_ml"]
    p_t = p_ctrl + tau
    if tau < -c["quadrant_tau_threshold"]:
        return "Do_Not_Disturb"
    if p_ctrl >= c["sure_thing_p0"] and p_ctrl >= 0.4 * p_t:
        return "Sure_Thing"
    return "Persuadable" if tau > c["quadrant_tau_threshold"] else "Lost_Cause"


def _trigger_fired(s: SessionContext, cfg: dict) -> tuple[bool, float]:
    r = cfg["trigger_rules"]
    if s.audience_segment == "First_Time_Browser":
        return (s.time_on_site_sec >= r["browser_engagement_sec"] or s.scroll_depth_pct >= r["browser_scroll_pct"],
                float(r["browser_engagement_sec"]))
    if s.audience_segment == "Loyalty_Member":
        return bool(s.member_login_or_search), 0.0
    return bool(s.exit_intent_detected and s.funnel_stage == "Checkout"), 0.0


def _margins(rev: float, p_c: float, p_t: float, cfg: dict) -> tuple[float, float, float]:
    d, mr, bf = cfg["offer"]["discount_pct"], cfg["economics"]["margin_rate"], cfg["offer"]["breakfast_cost_usd"]
    disc_unit = rev * (1 - d) * mr - bf          # margin of a booking that redeemed the offer
    return p_t * disc_unit, p_c * disc_unit, p_c * rev * mr   # segmented popup, blanket modal, no popup (organic)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "cuda": cuda_available(), "acceleration": acceleration_status(),
            "models": {"uplift": "uplift" in STATE}, "results_loaded": bool(STATE.get("results"))}


@app.post("/trigger-decision", response_model=TriggerDecision)
def trigger_decision(s: SessionContext) -> TriggerDecision:
    t0 = time.perf_counter()
    cfg = STATE["cfg"]
    p_c, p_t = _predict([s])
    p_c, p_t = float(p_c[0]), float(p_t[0])
    tau = p_t - p_c
    rev = s.cart_value_usd if s.audience_segment == "Cart_Abandoner" and s.cart_value_usd > 0 \
        else STATE["uplift"]["mean_list_revenue"]
    m_seg, m_blk, m_none = _margins(rev, p_c, p_t, cfg)
    quad = classify_quadrant(tau, p_c, cfg)
    fired, delay = _trigger_fired(s, cfg)
    show = bool(fired and quad in ("Persuadable",) and m_seg >= m_none)
    if not fired:
        why = "trigger conditions not met yet; keep the page clean (no blocking modal)"
    elif quad == "Sure_Thing":
        why = "likely to book anyway; the discount would only burn margin - suppress the popup"
    elif quad == "Do_Not_Disturb":
        why = "popup lowers booking probability for this profile - suppress"
    elif quad == "Lost_Cause":
        why = "low booking propensity with or without a popup - not worth the discount"
    elif not show:
        why = "incremental bookings do not cover the discount cost - suppress"
    else:
        why = f"persuadable: +{100 * tau:.2f}pp booking probability vs the blanket modal"
    copy = COPY[s.audience_segment].format(tier=s.loyalty_tier if s.loyalty_tier != "None" else "Rewards")
    return TriggerDecision(show_popup=show, popup_type=D.POPUP_BY_SEGMENT[s.audience_segment],
                           trigger_rule=RULE[s.audience_segment], trigger_fired=bool(fired), delay_sec=delay,
                           copy_text=copy, p_book_blanket=round(p_c, 5), p_book_segmented=round(p_t, 5),
                           uplift_pp=round(100 * tau, 3), quadrant=quad, margin_if_segmented_usd=round(m_seg, 2),
                           margin_if_blanket_usd=round(m_blk, 2), margin_if_suppressed_usd=round(m_none, 2),
                           rationale=why, latency_ms=round((time.perf_counter() - t0) * 1e3, 2))


@app.post("/predict-uplift", response_model=UpliftResponse)
def predict_uplift(req: UpliftRequest) -> UpliftResponse:
    t0 = time.perf_counter()
    p_c, p_t = _predict(req.records)
    tau = p_t - p_c
    cfg = STATE["cfg"]
    quad = [classify_quadrant(float(a), float(b), cfg) for a, b in zip(tau, p_c)]
    return UpliftResponse(uplift_pp=[round(100 * float(v), 3) for v in tau],
                          p_book_blanket=[round(float(v), 5) for v in p_c],
                          p_book_segmented=[round(float(v), 5) for v in p_t], quadrant=quad,
                          suppress_popup=[q != "Persuadable" for q in quad],
                          mean_uplift_pp=round(100 * float(tau.mean()), 3),
                          latency_ms=round((time.perf_counter() - t0) * 1e3, 2))


@app.post("/analyze-experiment", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    c, t = req.control, req.treatment
    cfg = STATE["cfg"]
    srm = srm_chi_square(c.sessions, t.sessions, 0.5, cfg["experiment"]["srm_alert_p"])
    a = (t.bookings, t.sessions, c.bookings, c.sessions)
    z = two_proportion_z(*a)
    delta = relative_lift_delta_ci(*a, alpha=req.alpha)
    fie = fieller_ci(*a, alpha=req.alpha)
    # Beta-Binomial (uniform prior) normal approximation of P(treatment > control) and expected loss of shipping
    pt, pc = (t.bookings + 1) / (t.sessions + 2), (c.bookings + 1) / (c.sessions + 2)
    sd = np.sqrt(pt * (1 - pt) / t.sessions + pc * (1 - pc) / c.sessions)
    d = pt - pc
    p_better = float(stats.norm.cdf(d / sd))
    loss = float(sd * stats.norm.pdf(d / sd) - d * stats.norm.sf(d / sd)) if d / sd > -8 else 0.0
    dis = lambda x: x.dismissed_immediately / max(x.modals_shown, 1)       # noqa: E731
    g_ok = bool(dis(t) <= dis(c) and t.immediate_bounces / t.sessions <= c.immediate_bounces / c.sessions)
    if srm["srm_alert"]:
        decision = "INVALID: sample-ratio mismatch - fix assignment before reading results"
    elif z["p_value"] < req.alpha and z["abs_lift"] > 0 and g_ok:
        decision = "SHIP: significant booking lift and guardrails clean"
    elif z["p_value"] < req.alpha and z["abs_lift"] > 0:
        decision = "REVIEW: significant lift but a friction guardrail regressed"
    else:
        decision = "KEEP TESTING: no significant lift"
    return AnalyzeResponse(
        srm_p_value=srm["p_value"], srm_alert=srm["srm_alert"], cvr_control=z["p_control"],
        cvr_treatment=z["p_treatment"], multiplier=round(z["p_treatment"] / z["p_control"], 3),
        rel_lift_pct=round(100 * z["rel_lift"], 2), z_p_value=z["p_value"],
        fisher_p_value=fisher_exact(*a)["p_value"],
        fieller_ci_pct=(round(100 * fie["low"], 2), round(100 * fie["high"], 2)),
        naive_ci_pct=(round(100 * delta["naive_low"], 2), round(100 * delta["naive_high"], 2)),
        p_treatment_better=p_better, expected_loss_ship=loss,
        dismissal_rate={"control": dis(c), "treatment": dis(t)},
        bounce_rate={"control": c.immediate_bounces / c.sessions, "treatment": t.immediate_bounces / t.sessions},
        guardrails_ok=g_ok, decision=decision, benchmark=STATE["results"].get("arms", {}))
