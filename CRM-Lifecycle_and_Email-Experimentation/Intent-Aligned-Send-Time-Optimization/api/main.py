"""FastAPI serving layer for the HMA Resort Intent-Aligned Send Time Optimization experiment.

    uvicorn api.main:app --port 8000        (Swagger UI at /docs)

  GET  /health               liveness, loaded artifacts, hardware status recorded by the benchmark
  GET  /presets              guest and campaign presets (HMA Resort)
  GET  /benchmark            the headline claims with observed numbers (from results_summary.json)
  POST /analyze-schedule     read out a send window vs the Thursday-10:00 batch: SRM, open / CTOR / conversion / RPE / unsubscribe tests, benchmark check
  POST /optimize-send-time   the best (day, daypart) slot for one guest - or the best trigger lag for an abandoner - with the 7 x 4 surface
  POST /predict-uplift       per-guest uplift of the STO policy on RPE, conversion and unsubscribe, net value and the send / hold action

The endpoint logic lives in plain functions (`analyze_schedule`, `optimize_send_time`, `predict_uplift`) so the Streamlit app can call them
without HTTP.  This process never touches CUDA: serving models are CPU-only (CUDA boosters inside worker threads crash on Windows at shutdown).
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src.causal_ml import serving as SV  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS, guest_frame  # noqa: E402
from src.temporal import horizon_clusterer as HC  # noqa: E402
from src.temporal import send_window_scorer as SW  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_logger, load_config  # noqa: E402

log = get_logger("api")
STATE: dict = {}
RESULTS_PATH = ROOT / "outputs" / "results_summary.json"


def load_state(force: bool = False) -> dict:
    """Load config, serving models and the results summary once (also used by the Streamlit app)."""
    if STATE and not force:
        return STATE
    STATE.clear()
    STATE["cfg"] = load_config()
    if SV.BUNDLE_PATH.exists():
        STATE["bundle"] = SV.load_bundle()
    if SW.MODEL_PATH.exists():
        STATE["scorer"] = SW.load_model()
    if HC.MODEL_PATH.exists():
        STATE["clusters"] = HC.load_segmenters()
    if RESULTS_PATH.exists():
        STATE["results"] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return STATE


def _need(key: str):
    st = load_state()
    if key not in st:
        raise HTTPException(503, f"'{key}' artifact missing - run `python run_all.py` (or the benchmark runner) first")
    return st[key]


def guest_row(g: S.GuestFeatures) -> pd.DataFrame:
    return guest_frame(g.model_dump())


# ---------------------------------------------------------------------------------------------------------------
# /analyze-schedule
# ---------------------------------------------------------------------------------------------------------------
def _z_test(k1: int, n1: int, k0: int, n0: int) -> tuple[float, float, list[float]]:
    """Two-proportion z-test (treatment minus control): relative lift, two-sided p, 95% CI of the relative lift (delta method on log ratio)."""
    p1, p0 = k1 / n1, k0 / n0
    pp = (k1 + k0) / (n1 + n0)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    p = float(2 * stats.norm.sf(abs((p1 - p0) / se0))) if se0 > 0 else 1.0
    if k1 == 0 or k0 == 0:
        return float("nan"), p, [float("nan"), float("nan")]
    se = np.sqrt((1 - p1) / (k1) + (1 - p0) / (k0))
    lr = np.log(p1 / p0)
    return float(p1 / p0 - 1), p, [float(np.exp(lr - 1.96 * se) - 1), float(np.exp(lr + 1.96 * se) - 1)]


def _bayes_better(k1: int, n1: int, k0: int, n0: int, lower_is_better: bool, n: int = 200_000) -> float:
    rng = np.random.default_rng(7)
    p1, p0 = rng.beta(1 + k1, 1 + n1 - k1, n), rng.beta(1 + k0, 1 + n0 - k0, n)
    return float((p1 < p0).mean() if lower_is_better else (p1 > p0).mean())


def _rpe_moments(a: S.ArmCounts, cv: float) -> tuple[float, float]:
    """Mean and variance of revenue per email from summary counts; booking-value spread assumed lognormal with coefficient of variation `cv`."""
    p, mu = a.conversions / a.sends, (a.revenue_usd / a.conversions if a.conversions else 0.0)
    return a.revenue_usd / a.sends, p * ((cv * mu) ** 2 + mu ** 2) - (p * mu) ** 2


def analyze_schedule(req: S.AnalyzeScheduleRequest) -> S.AnalyzeScheduleResponse:
    cfg = load_state()["cfg"]
    alpha = cfg["experiment"]["alpha"]
    t, c = req.treatment, req.control
    for nm, a in (("treatment", t), ("control", c)):
        if a.clicks > a.opens or a.opens > a.sends or a.conversions > a.opens or a.unsubscribes > a.sends:
            raise HTTPException(422, f"{nm}: counts must satisfy clicks <= opens <= sends, conversions <= opens, unsubscribes <= sends")
    srm = ({"checked": False, "note": "set planned_treatment_share to check the sample ratio"} if req.planned_treatment_share is None else
           {"checked": True, **M.srm_chi_square(c.sends, t.sends, req.planned_treatment_share, cfg["experiment"]["srm_alert_p"])})
    cv = float(np.sqrt(np.exp(cfg["generator"]["value_sigma"] ** 2) - 1))
    rows, by = [], {}
    for name, k1, n1, k0, n0, lower in (("Open rate", t.opens, t.sends, c.opens, c.sends, False),
                                        ("CTOR (clicks / opens)", t.clicks, t.opens, c.clicks, c.opens, False),
                                        ("Conversion rate", t.conversions, t.sends, c.conversions, c.sends, False),
                                        ("Unsubscribe rate", t.unsubscribes, t.sends, c.unsubscribes, c.sends, True)):
        lift, p, ci = _z_test(k1, n1, k0, n0)
        pb = _bayes_better(k1, n1, k0, n0, lower)
        better = (k1 / n1 < k0 / n0) if lower else (k1 / n1 > k0 / n0)
        rows.append(S.MetricTest(metric=name, rate_control=k0 / n0, rate_treatment=k1 / n1, relative_lift=lift, lift_ci=ci, p_value=p,
                                 p_treatment_better_bayes=pb, significant=bool(p < alpha and better)))
        by[name] = rows[-1]
    m1, v1 = _rpe_moments(t, cv)
    m0, v0 = _rpe_moments(c, cv)
    se = np.sqrt(v1 / t.sends + v0 / c.sends)
    z = (m1 - m0) / se if se > 0 else 0.0
    pr = float(2 * stats.norm.sf(abs(z)))
    ratio = m1 / m0 if m0 > 0 else float("nan")
    rows.append(S.MetricTest(metric="Revenue per email (RPE, approx.)", rate_control=m0, rate_treatment=m1, relative_lift=ratio - 1 if m0 > 0 else None,
                             lift_ci=[float((m1 - m0 - 1.96 * se) / m0) if m0 > 0 else None, float((m1 - m0 + 1.96 * se) / m0) if m0 > 0 else None],
                             p_value=pr, p_treatment_better_bayes=float(stats.norm.cdf(z)), significant=bool(pr < alpha and m1 > m0)))
    # ---- benchmark check: does the read-out sit on the calibrated cells? ---------------------------------------------------------
    tg = cfg["targets"][req.campaign_stream]
    chk = {}
    for nm, obs, tgt, se_ in (("treatment open rate", t.opens / t.sends, tg["peak"]["open"], np.sqrt(tg["peak"]["open"] * (1 - tg["peak"]["open"]) / t.sends)),
                              ("control open rate", c.opens / c.sends, tg["control"]["open"], np.sqrt(tg["control"]["open"] * (1 - tg["control"]["open"]) / c.sends)),
                              ("treatment RPE ($)", m1, tg["peak"]["rpe"], np.sqrt(v1 / t.sends)),
                              ("control RPE ($)", m0, tg["control"]["rpe"], np.sqrt(v0 / c.sends))):
        chk[nm] = {"observed": float(obs), "benchmark": float(tgt), "z": float((obs - tgt) / se_) if se_ > 0 else None,
                   "consistent_with_benchmark": bool(se_ > 0 and abs(obs - tgt) < 1.96 * se_)}
    need = cfg["unsub"]["reduction"]
    u_red = 1 - (t.unsubscribes / t.sends) / (c.unsubscribes / c.sends) if c.unsubscribes else None
    guard = {"unsubscribe_reduction": u_red, "unsubscribe_target": need, "unsubscribe_target_met": None if u_red is None else bool(u_red >= need - 0.05),
             "rpe_not_below_control": bool(m1 >= m0)}
    issues = []
    if srm.get("srm_alert"):
        issues.append("sample-ratio mismatch")
    if m1 < m0:
        issues.append("revenue per email is below the Thursday batch")
    if u_red is not None and u_red < 0:
        issues.append("unsubscribes rose versus the batch")
    rpe_row = rows[-1]
    if issues:
        verdict = "REVIEW: " + "; ".join(issues) + "."
    elif rpe_row.significant and by["Open rate"].significant:
        verdict = (f"PASS: {req.treatment_window or 'the treatment window'} lifts open rate {100 * (by['Open rate'].relative_lift or 0):.0f}% and RPE "
                   f"{100 * (rpe_row.relative_lift or 0):.0f}% over the Thursday batch"
                   + (f", with unsubscribes down {100 * u_red:.0f}%." if u_red is not None else "."))
    else:
        verdict = f"INCONCLUSIVE: the lift in revenue per email is not statistically distinguishable from the Thursday batch at alpha = {alpha}."
    return S.AnalyzeScheduleResponse(srm=srm, metrics=rows, benchmark_check=chk, guardrails=guard, verdict=verdict)


# ---------------------------------------------------------------------------------------------------------------
# /optimize-send-time
# ---------------------------------------------------------------------------------------------------------------
def _slot(s: int, op: float, ct: float, rpe: float | None) -> S.SlotScore:
    return S.SlotScore(slot=D.slot_name(s), day=D.DAYS[s // D.N_PARTS], daypart=D.DAYPARTS[s % D.N_PARTS], expected_open_rate=float(op),
                       expected_ctor=float(ct), expected_rpe_usd=None if rpe is None else float(rpe))


def optimize_send_time(g: S.GuestFeatures) -> S.OptimizeSendTimeResponse:
    scorer, clusters, res = _need("scorer"), _need("clusters"), load_state().get("results", {})
    row = guest_row(g)
    cl = HC.assign_guest(clusters, row)
    surf = SW.predict_surface(scorer, row, g.campaign_stream if g.campaign_stream != D.TRIGGER else D.LEISURE)
    op, ct, ri = surf["open"][0], surf["ctor"][0], surf["rpe_index"][0]
    # Stage 1 found the per-guest CTOR surface noisier than the stream-average one (CTOR is learned from ~1,000 clicks), so rank slots by the guest's own
    # open-rate surface times the stream's slot-level CTOR
    hm = load_state().get("results", {}).get("send_window_scorer", {}).get("heatmaps", {})
    skey = g.campaign_stream if g.campaign_stream != D.TRIGGER else D.LEISURE
    if skey in hm:
        ct = np.array(hm[skey]["ctor"], float).reshape(-1)
        ri = op * ct
    best = int(np.argmax(ri))
    thu = D.CONTROL_SLOT
    gain = float(ri[best] / ri[thu] - 1) if ri[thu] > 0 else None
    top = [_slot(int(s), op[s], ct[s], ri[s]) for s in np.argsort(-ri)[:5]]
    day_best = D.DAYS[int(np.argmax(ri.reshape(D.N_DAYS, D.N_PARTS).mean(1)))]
    trigger = None
    note = ("Expected open rate is per guest, CTOR is the stream's slot-level average (the per-guest CTOR surface was noisier than the average); both come from a "
            "model trained on the randomised-slot emails. Slots are ranked by open x CTOR - an index, not a dollar forecast. Simulated data.")
    if g.campaign_stream == D.TRIGGER:
        bands = (res.get("survival", {}).get("abandonment_recovery", {}) or {}).get("bands", {})
        band = bands.get("short" if g.decision_horizon_days <= 7 else "medium" if g.decision_horizon_days <= 30 else "long", {})
        trigger = {"recommended_lag_minutes": band.get("recommended_lag_model", 15), "decision_horizon_band": band.get("label"),
                   "model_predicted_conversion_by_lag": band.get("model_pred_conv_by_lag"),
                   "note": "an event-driven trigger replaces the scheduled slot; the recovery window closes within hours, so the earliest lag wins unless the guest's horizon is long"}
    return S.OptimizeSendTimeResponse(
        stream=g.campaign_stream, horizon_cluster=cl, recommended_slot=_slot(best, op[best], ct[best], ri[best]),
        thursday_baseline=_slot(thu, op[thu], ct[thu], ri[thu]), expected_rpe_gain_vs_thursday_pct=None if gain is None else 100 * gain,
        top_slots=top, best_day=day_best, trigger=trigger, surface_open_by_slot=op.reshape(D.N_DAYS, D.N_PARTS).round(4).tolist(), note=note)


# ---------------------------------------------------------------------------------------------------------------
# /predict-uplift
# ---------------------------------------------------------------------------------------------------------------
def predict_uplift(g: S.GuestFeatures) -> S.UpliftResponse:
    out = SV.predict_uplift(_need("bundle"), guest_row(g))
    return S.UpliftResponse(cate_rpe_usd=out["cate_rpe"], cate_conversion=out["cate_conversion"], cate_unsubscribe=out["cate_unsub"],
                            net_value_usd=out["net_value_usd"], action=out["action"], segment_note=out.get("note", ""))


# ---------------------------------------------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    st = load_state(force=True)
    if "bundle" in st:                                                   # warm-up so the first request is fast
        try:
            predict_uplift(S.GuestFeatures(**next(iter(GUEST_PRESETS.values()))))
        except Exception as e:                                           # pragma: no cover
            log.warning("warm-up failed: %s", e)
    yield
    STATE.clear()


app = FastAPI(title="HMA Resort - Intent-Aligned Send Time Optimization & Behavioural Triggers", version="1.0.0", lifespan=lifespan,
              description="Synthetic, calibrated simulation of replacing the uniform Thursday-10:00 email batch with intent-aligned send windows and "
                          "event-driven booking-recovery triggers. Not real HMA Resort data.")


@app.get("/health", response_model=S.HealthResponse, tags=["service"])
def health() -> S.HealthResponse:
    st = load_state()
    return S.HealthResponse(status="ok", gpu=st.get("results", {}).get("acceleration", {"note": "run the benchmark to record hardware status"}),
                            models_loaded={k: (k in st) for k in ("bundle", "scorer", "clusters", "results")})


@app.get("/presets", tags=["service"])
def presets() -> dict:
    return {"guests": GUEST_PRESETS, "campaigns": CAMPAIGN_PRESETS}


@app.get("/benchmark", tags=["service"])
def benchmark() -> dict:
    res = _need("results")
    return {"claims": res["claims_check"], "n_rows": res["n_rows"]}


@app.post("/analyze-schedule", response_model=S.AnalyzeScheduleResponse, tags=["experiment"])
def analyze_schedule_endpoint(req: S.AnalyzeScheduleRequest) -> S.AnalyzeScheduleResponse:
    return analyze_schedule(req)


@app.post("/optimize-send-time", response_model=S.OptimizeSendTimeResponse, tags=["temporal"])
def optimize_send_time_endpoint(g: S.GuestFeatures) -> S.OptimizeSendTimeResponse:
    return optimize_send_time(g)


@app.post("/predict-uplift", response_model=S.UpliftResponse, tags=["causal-ml"])
def predict_uplift_endpoint(g: S.GuestFeatures) -> S.UpliftResponse:
    return predict_uplift(g)
