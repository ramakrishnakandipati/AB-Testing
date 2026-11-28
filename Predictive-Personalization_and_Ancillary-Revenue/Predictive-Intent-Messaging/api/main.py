"""FastAPI service: /health, /analyze-experiment, /score-intent, /predict-uplift.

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
from fastapi import FastAPI, HTTPException
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schemas import (AnalyzeRequest, AnalyzeResponse, BrandReadout, IntentDecision, UpliftRequest,  # noqa: E402
                         UpliftResponse, VisitorTelemetry)
from src import domain as D  # noqa: E402
from src.causal_ml import serving  # noqa: E402
from src.frequentist.hypothesis_tests import fieller_ci, relative_lift_delta_ci, two_proportion_z  # noqa: E402
from src.propensity.calibration_optimizer import SERVING_PATH  # noqa: E402
from src.utils.gpu_backend import acceleration_status, cuda_available, load_config  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

STATE: dict = {}
LEVELS = {"brand": D.BRANDS, "referrer_channel": D.CHANNELS, "user_loyalty_status": D.LOYALTY, "device_type": D.DEVICES}
REDEEM = 0.90

COPY = {
    "Abigails_Hotel": {
        1: "Book Direct & Save: Guaranteed Lowest Rate vs. Expedia & Booking.com - we match any lower price",
        2: "Exclusive Direct Perk: Complimentary Breakfast + Early Check-In Included",
        3: "Book with Confidence: Free Cancellation up to 48h before arrival"},
    "SENTIDO_Resorts": {
        1: "Book Direct & Save: Guaranteed Lowest Rate vs. Expedia & Booking.com - we match any lower price",
        2: "Exclusive Direct Perk: Complimentary Airport Transfer + Kids Eat Free",
        3: "Book with Confidence: Free Cancellation up to 48h before arrival"}}
ACTION_LABEL = {0: "Suppress to Protect ADR", 1: "Trigger Price-Match", 2: "Trigger Direct Perk",
                3: "Trigger Flexible Free Cancellation"}


def _load(path: Path):
    return joblib.load(path) if path.exists() else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["cfg"] = load_config()
    STATE["prop"] = _load(SERVING_PATH)
    STATE["uplift"] = _load(serving.BUNDLE_PATH)
    res = ROOT / "outputs" / "results_summary.json"
    STATE["results"] = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {}
    if STATE["prop"] is not None:                       # warm the fast path so the first request is not an outlier
        _score(VisitorTelemetry(brand="Abigails_Hotel", referrer_channel="Organic_Direct"))
    yield


app = FastAPI(title="THN Predictive Intent Messaging API", version="1.0", lifespan=lifespan,
              description="The Hotels Network style predictive intent layer for Abigail's Hotel and SENTIDO Resorts: "
                          "bounce-propensity scoring, causal uplift, ADR-preserving message decisions (<12ms) and "
                          "experiment readouts (SRM, Fieller, ADR TOST, CUPED/CUPAC, Bayesian).")


# --------------------------------------------------------------------------------------------- fast feature path
_COLS = D.design_columns()
_NUM_IDX = {c: i for i, c in enumerate(D.CONTEXT_NUM)}
_CAT_OFF: dict[str, int] = {}
_o = len(D.CONTEXT_NUM)
for _c in D.CONTEXT_CAT:
    _CAT_OFF[_c] = _o
    _o += len(LEVELS[_c])


def design_row(v: VisitorTelemetry) -> np.ndarray:
    """One row of src.domain.design_matrix without pandas (keeps scoring well under 12 ms)."""
    x = np.zeros((1, len(_COLS)), dtype=np.float32)
    d = v.model_dump()
    for k, i in _NUM_IDX.items():
        x[0, i] = d[k]
    for c, off in _CAT_OFF.items():
        x[0, off + LEVELS[c].index(d[c])] = 1.0
    return x


def _classify(tau: float, p0: float, cfg: dict) -> str:
    c = cfg["causal_ml"]
    p1 = p0 + tau
    if tau < -c["tau_threshold"]:
        return "Do_Not_Disturb"
    if p0 >= c["sure_thing_p0"] and p0 >= 0.4 * p1:
        return "Sure_Thing"
    return "Persuadable" if tau > c["tau_threshold"] else "Lost_Cause"


def pick_message(v: VisitorTelemetry) -> int:
    """Same routing rule as the deployed trigger: price-comparison / hesitation / date-shopping signals."""
    s_pm = v.rate_comparison_hover_count + 0.7 * v.scroll_velocity_up_spikes + (v.referrer_channel == "OTA_Metasearch_Compare")
    s_pk = v.idle_hesitation_sec / 12.0
    s_fx = 0.8 * v.date_picker_changes
    return 1 + int(np.argmax([s_pm, s_pk, s_fx]))


def _score(v: VisitorTelemetry) -> dict:
    cfg, P, U = STATE["cfg"], STATE["prop"], STATE["uplift"]
    x = design_row(v)
    p = float(P["isotonic"].predict(P["model"].predict_proba(x)[:, 1])[0])
    p1, p0 = float(U["cvr"]["t1"].prob(x)[0]), float(U["cvr"]["t0"].prob(x)[0])
    tau = p1 - p0
    return {"p": p, "tau": tau, "p0": p0, "p1": p1}


def _net_revpar_gain(v: VisitorTelemetry, action: int, s: dict, cfg: dict) -> float:
    prof, tg = cfg["brand_profile"][v.brand], cfg["targets"][v.brand]["adr"]
    u = tg[1] / tg[0] - 1
    adr = tg[0]
    cost = [0.0, 0.0, prof["perk_cost_usd"], prof["flex_cost_usd"]][action]
    if action == 0:
        return 0.0
    return float(s["p1"] * (adr * (1 + u) * prof["nights_mean"] - REDEEM * cost) - s["p0"] * adr * prof["nights_mean"])


# --------------------------------------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    import torch
    return {"status": "ok", "cuda_available": cuda_available(),
            "gpu_device": torch.cuda.get_device_name(0) if cuda_available() else None,
            "acceleration": acceleration_status(),
            "models_loaded": {"bounce_propensity_xgboost_isotonic": STATE.get("prop") is not None,
                              "uplift_bundle(S/T/X/R, CausalForestDML, DragonNet)": STATE.get("uplift") is not None},
            "tau_star": STATE["prop"]["tau_star"] if STATE.get("prop") else None,
            "results_loaded": bool(STATE.get("results"))}


@app.post("/score-intent", response_model=IntentDecision)
def score_intent(v: VisitorTelemetry) -> IntentDecision:
    """Score a live session in <12 ms: bounce propensity, causal uplift, and the ADR-safe action."""
    t0 = time.perf_counter()
    if STATE.get("prop") is None or STATE.get("uplift") is None:
        raise HTTPException(503, "models not trained; run run_all.py")
    cfg = STATE["cfg"]
    s = _score(v)
    tau_star, thr = STATE["prop"]["tau_star"], cfg["causal_ml"]["tau_threshold"]
    quad = _classify(s["tau"], s["p0"], cfg)
    msg = pick_message(v)
    if s["p"] < tau_star:
        action, why = 0, (f"bounce risk {s['p']:.0%} is below tau*={tau_star:.0%}: likely to book organically - "
                          f"suppress to protect ADR and perk margin")
    elif quad in ("Lost_Cause", "Do_Not_Disturb") or s["tau"] <= thr:
        action, why = 0, (f"high bounce risk but causal uplift is {100 * s['tau']:+.2f}pp ({quad}): "
                          f"a message would not change the outcome - keep the page clean")
    else:
        action = msg
        why = (f"bounce risk {s['p']:.0%} >= tau*={tau_star:.0%} and uplift {100 * s['tau']:+.2f}pp: persuadable; "
               f"{ACTION_LABEL[action].lower()} (no room-rate discount)")
    gain = _net_revpar_gain(v, action, s, cfg)
    return IntentDecision(p_bounce=round(s["p"], 4), tau_star=round(tau_star, 4), tau_cvr=round(s["tau"], 5),
                          p_book_control=round(s["p0"], 5), quadrant=quad, action_id=action, action=ACTION_LABEL[action],
                          message_copy=COPY[v.brand][action] if action else "", expected_adr_erosion_usd=0.0,
                          expected_net_revpar_gain_usd=round(gain, 2), rationale=why,
                          latency_ms=round((time.perf_counter() - t0) * 1e3, 2))


@app.post("/predict-uplift", response_model=UpliftResponse)
def predict_uplift(req: UpliftRequest) -> UpliftResponse:
    """Individualised CVR and ADR CATE from every causal learner (S/T/X/R, CausalForestDML, DragonNet)."""
    t0 = time.perf_counter()
    if STATE.get("uplift") is None:
        raise HTTPException(503, "uplift bundle not trained; run run_all.py")
    X = np.vstack([design_row(r) for r in req.records])
    out = serving.predict_all(STATE["uplift"], X)
    cvr = {k: [round(float(a), 5) for a in v] for k, v in out["cvr"].items()}
    adr = {k: [round(float(a), 3) for a in v] for k, v in out["adr"].items()}
    return UpliftResponse(cate_cvr=cvr, cate_adr=adr,
                          mean_cate_cvr={k: round(float(np.mean(v)), 5) for k, v in cvr.items()},
                          mean_cate_adr={k: round(float(np.mean(v)), 3) for k, v in adr.items()},
                          latency_ms=round((time.perf_counter() - t0) * 1e3, 2))


def _adr_tost(t, c, margin: float, alpha: float) -> dict:
    se = float(np.sqrt(t.adr_sd ** 2 / max(t.bookings, 2) + c.adr_sd ** 2 / max(c.bookings, 2)))
    d = t.adr_mean - c.adr_mean
    dfree = t.bookings + c.bookings - 2
    p_ni = float(stats.t.sf((d + margin) / se, dfree))
    crit = stats.t.ppf(1 - alpha, dfree)
    return {"adr_control": c.adr_mean, "adr_treatment": t.adr_mean, "delta": round(d, 3), "se": round(se, 3),
            "ci90": [round(d - crit * se, 3), round(d + crit * se, 3)], "margin": margin, "p_noninferiority": p_ni,
            "noninferior": bool(p_ni < alpha), "prob_adr_preserved": float(stats.norm.cdf((d + margin) / se))}


@app.post("/analyze-experiment", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    """Brand-specific SRM, raw z/Fieller lift, ADR TOST non-inferiority, Bayesian posteriors and CUPED/CUPAC."""
    from api.schemas import ArmStats, BrandCounts
    res, cfg = STATE["results"], STATE["cfg"]
    out: dict[str, BrandReadout] = {}
    rng = np.random.default_rng(0)
    for b in req.brands:
        if req.overrides and b in req.overrides:
            bc = req.overrides[b]
        else:
            if not res:
                raise HTTPException(503, "no stored results; run run_all.py or pass overrides")
            a = res["brands"][b]
            mk = lambda arm: ArmStats(sessions=a[arm]["n_sessions"], bookings=a[arm]["n_bookings"],      # noqa: E731
                                      adr_mean=a[arm]["adr_usd"], adr_sd=a[arm].get("adr_sd_usd") or 40.0)
            bc = BrandCounts(control=mk("control"), treatment=mk("treatment"))
        c, t = bc.control, bc.treatment
        srm = srm_chi_square(c.sessions, t.sessions, 0.5, cfg["experiment"]["srm_alert_p"])
        cnt = (t.bookings, t.sessions, c.bookings, c.sessions)
        z, fie, dl = two_proportion_z(*cnt), fieller_ci(*cnt, alpha=req.alpha), relative_lift_delta_ci(*cnt, alpha=req.alpha)
        tost = _adr_tost(t, c, req.adr_margin_usd, req.alpha)
        d1 = rng.beta(1 + t.bookings, 1 + t.sessions - t.bookings, 400_000)
        d0 = rng.beta(1 + c.bookings, 1 + c.sessions - c.bookings, 400_000)
        rel = d1 / d0 - 1
        lo, hi = np.percentile(rel, [2.5, 97.5])
        bayes = {"prob_treatment_better": float((d1 > d0).mean()), "expected_loss_ship": float(np.clip(d0 - d1, 0, None).mean()),
                 "rel_lift_mean": float(rel.mean()), "rel_lift_ci95": [float(lo), float(hi)],
                 "prob_adr_preserved": tost["prob_adr_preserved"]}
        vr = {}
        if res.get("variance_reduction", {}).get(b):
            r = res["variance_reduction"][b]["booked"]
            vr = {k: {"ate": r[k]["ate"], "ci_width_reduction_pct": r[k].get("ci_width_reduction_pct", 0.0)}
                  for k in ("naive", "cuped", "cupac_xgboost")}
        if srm["srm_alert"]:
            decision = "INVALID: sample-ratio mismatch - fix assignment before reading results"
        elif z["p_value"] < req.alpha and z["abs_lift"] > 0 and tost["noninferior"]:
            decision = "SHIP: significant direct-booking lift and ADR non-inferior (no rate erosion)"
        elif z["p_value"] < req.alpha and z["abs_lift"] > 0:
            decision = "REVIEW: significant lift but ADR non-inferiority not established"
        else:
            decision = "KEEP TESTING: no significant lift"
        out[b] = BrandReadout(brand=b, srm=srm, cvr_control=z["p_control"], cvr_treatment=z["p_treatment"],
                              rel_lift_pct=round(100 * z["rel_lift"], 2), z_p_value=z["p_value"],
                              fieller_ci_pct=(round(100 * fie["low"], 2), round(100 * fie["high"], 2)),
                              naive_ci_pct=(round(100 * dl["naive_low"], 2), round(100 * dl["naive_high"], 2)),
                              adr=tost, bayesian=bayes, variance_reduction=vr, decision=decision)
    return AnalyzeResponse(brands=out, multiple_testing_note="Run Benjamini-Hochberg / Holm across brand x channel cells; "
                           "see outputs/results_summary.json -> multiple_testing")
