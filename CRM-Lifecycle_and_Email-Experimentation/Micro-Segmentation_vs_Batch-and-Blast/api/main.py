"""FastAPI serving layer for the Revinate x Hotel Wailea micro-segmentation experiment.

    uvicorn api.main:app --port 8000        (Swagger UI at /docs)

  GET  /health               liveness, loaded artifacts, micro-segment cap
  GET  /presets              guest and campaign presets (Hotel Wailea & Revinate)
  GET  /benchmark            the headline claims with observed numbers (from results_summary.json)
  POST /analyze-campaign     read out a campaign: SRM, audience cap, Z / Fieller ratio CI / Bayes, unsubscribe guardrail
  POST /assign-microsegment  which behavioural micro-segment (< 5,000 contacts) a guest belongs to, and what to send
  POST /predict-uplift       per-guest uplift, unsubscribe uplift, persuasion quadrant, send-or-hold, optimal send day

The endpoint logic lives in plain functions (`analyze_campaign`, `assign_microsegment`, `predict_uplift`) so the Streamlit app can call
them without HTTP.  This process never touches CUDA: serving models are CPU-only (CUDA boosters inside worker threads crash on
Windows at shutdown).
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src.causal_ml import serving as SV  # noqa: E402
from src.frequentist import hypothesis_tests as H  # noqa: E402
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS  # noqa: E402
from src.segmentation import micro_segmenter as SEG  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_logger, load_config  # noqa: E402

log = get_logger("api")
STATE: dict = {}
RESULTS_PATH = ROOT / "outputs" / "results_summary.json"


def load_state(force: bool = False) -> dict:
    """Load config, serving bundle, segmenters and the results summary once (also used by the Streamlit app)."""
    if STATE and not force:
        return STATE
    STATE.clear()
    STATE["cfg"] = load_config()
    if SV.BUNDLE_PATH.exists():
        STATE["bundle"] = SV.load_bundle()
    if SEG.MODEL_PATH.exists():
        STATE["seg"] = SEG.load_segmenters()
    if RESULTS_PATH.exists():
        STATE["results"] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return STATE


def _need(key: str) -> dict:
    st = load_state()
    if key not in st:
        raise HTTPException(503, f"'{key}' artifact missing - run `python run_all.py` (or the benchmark runner) first")
    return st[key]


def guest_row(g: S.GuestFeatures) -> pd.DataFrame:
    return pd.DataFrame([g.model_dump()])


# ---------------------------------------------------------------------------------------------------------------
# core logic
# ---------------------------------------------------------------------------------------------------------------
def _bayes_better(k1: int, n1: int, k0: int, n0: int, lower_is_better: bool, n: int = 200_000) -> float:
    rng = np.random.default_rng(7)
    p1, p0 = rng.beta(1 + k1, 1 + n1 - k1, n), rng.beta(1 + k0, 1 + n0 - k0, n)
    return float((p1 < p0).mean() if lower_is_better else (p1 > p0).mean())


def analyze_campaign(req: S.AnalyzeCampaignRequest) -> S.AnalyzeCampaignResponse:
    cfg = load_state()["cfg"]
    cap, bmin, alpha = cfg["experiment"]["micro_cap"], cfg["experiment"]["batch_min"], cfg["experiment"]["alpha"]
    t, c = req.treatment, req.control
    if max(t.opens, t.clicks, t.conversions, t.unsubscribes) > t.sends or max(c.opens, c.clicks, c.conversions, c.unsubscribes) > c.sends:
        raise HTTPException(422, "an outcome count exceeds the number of sends")
    prim = "repeat guests" if req.property_cohort == D.WAILEA else "email conversions"
    audience = {"micro_audience_size": req.treatment_audience_size, "micro_cap": cap, "micro_below_cap": req.treatment_audience_size < cap,
                "blast_audience_size": req.control_audience_size, "blast_min": bmin, "blast_is_batch_and_blast": req.control_audience_size >= bmin}
    srm = M.srm_chi_square(c.sends, t.sends, 0.5, cfg["experiment"]["srm_alert_p"])
    srm["note"] = "assumes a planned 50/50 split between micro-segment and look-alike blast recipients"
    rows, by_name = [], {}
    for name, k1, k0, lower in (("Open rate", t.opens, c.opens, False), ("Click-through rate", t.clicks, c.clicks, False),
                                (prim.capitalize(), t.conversions, c.conversions, False), ("Unsubscribe rate", t.unsubscribes, c.unsubscribes, True)):
        r = H.prop_test(k1, t.sends, k0, c.sends, alpha)
        ci = r.get("ratio_ci_fieller", [None, None])
        pb = _bayes_better(k1, t.sends, k0, c.sends, lower)
        better = (r["rate_treatment"] < r["rate_control"]) if lower else (r["rate_treatment"] > r["rate_control"])
        rows.append(S.MetricTest(metric=name, rate_control=r["rate_control"], rate_treatment=r["rate_treatment"], ratio=r.get("ratio"),
                                 ratio_ci_fieller=[None if v is None or not np.isfinite(v) else float(v) for v in ci], p_value=r["p_value"],
                                 p_treatment_better_bayes=pb, significant=bool(r["p_value"] < alpha and better)))
        by_name[name] = (r, ci)
    pr, pci = by_name[prim.capitalize()]
    ur, uci = by_name["Unsubscribe rate"]
    need = cfg["benchmark_claims"]["revinate_unsub_reduction_min"]
    unsub_red = None if "ratio" not in ur else 1 - ur["ratio"]
    unsub_red_lo = None if uci[1] is None or not np.isfinite(uci[1]) else 1 - uci[1]
    headline = {"primary_metric": prim, "primary_ratio": pr.get("ratio"), "primary_ratio_ci": pci,
                "primary_lift_pct": None if "ratio" not in pr else 100 * (pr["ratio"] - 1),
                "unsubscribe_reduction": unsub_red, "unsubscribe_reduction_ci_lower": unsub_red_lo,
                "unsubscribe_guardrail_threshold": need,
                "unsubscribe_guardrail_met": None if unsub_red is None else bool(unsub_red > need),
                "ratio_claim": 2.0 if req.property_cohort == D.WAILEA else cfg["benchmark_claims"]["revinate_conversion_multiplier"],
                "ratio_ci_contains_claim": None if pci[0] is None or not np.isfinite(pci[0]) else bool(pci[0] <= (2.0 if req.property_cohort == D.WAILEA else 10.0) <= pci[1])}
    issues = []
    if not audience["micro_below_cap"]:
        issues.append(f"micro audience {req.treatment_audience_size:,} is not below the {cap:,}-contact cap")
    if not audience["blast_is_batch_and_blast"]:
        issues.append(f"control audience {req.control_audience_size:,} is below the {bmin:,}+ batch-and-blast definition")
    if srm["srm_alert"]:
        issues.append("sample-ratio mismatch")
    if unsub_red is not None and unsub_red <= need:
        issues.append(f"unsubscribe reduction {unsub_red:.0%} does not clear the >{need:.0%} guardrail")
    sig = rows[2].significant
    if issues:
        verdict = "REVIEW: " + "; ".join(issues) + "."
    elif sig:
        verdict = (f"PASS: micro-segment lifts {prim} x{pr['ratio']:.2f} (95% Fieller CI {pci[0]:.2f}-{pci[1]:.2f}) with unsubscribes down "
                   f"{unsub_red:.0%}; audience below the {cap:,} cap.")
    else:
        verdict = f"INCONCLUSIVE: the lift in {prim} is not statistically distinguishable from the blast at alpha={alpha}."
    return S.AnalyzeCampaignResponse(audience_check=audience, srm=srm, metrics=rows, headline=headline, verdict=verdict)


def assign_microsegment(g: S.GuestFeatures) -> S.SegmentAssignment:
    segs = _need("seg")
    sg = segs[g.property_cohort]
    row = guest_row(g)
    Z = sg.scaler.transform(D.segment_matrix(row))
    dist = np.sqrt(((Z[:, None, :] - sg.centroids[None]) ** 2).sum(2))[0]
    order = np.argsort(dist)
    prof = sg.profile.set_index("segment_id")
    i = int(order[0])
    sid = sg.seg_ids[i]
    p = prof.loc[sid]
    cap = load_state()["cfg"]["experiment"]["micro_cap"]
    return S.SegmentAssignment(
        segment_id=sid, name=str(p["name"]), segment_size=int(p["size"]), below_5000_cap=bool(p["size"] < cap), rule=str(p["rule"]),
        recommended_offer=str(p["recommended_offer"]), recommended_action=str(p["recommended_action"]), distance_to_centroid=float(dist[i]),
        profile={k: (float(p[k]) if isinstance(p[k], (int, float, np.floating, np.integer)) else str(p[k]))
                 for k in ("recency_days", "past_stays", "room_spend_usd", "spa_share", "dining_share", "cabana_share", "lead_time_days",
                           "top_season", "engagement", "contacts_30d")},
        nearest_alternatives=[{"segment_id": sg.seg_ids[j], "name": str(prof.loc[sg.seg_ids[j], "name"]), "distance": float(dist[j])}
                              for j in order[1:4]])


def predict_uplift(g: S.GuestFeatures) -> S.UpliftResponse:
    bundle = _need("bundle")
    out = SV.predict_uplift(bundle, g.property_cohort, guest_row(g))
    out["outcome_definition"] = ("repeat stay within 365 days" if g.property_cohort == D.WAILEA else "email-attributed booking conversion")
    return S.UpliftResponse(**out)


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


app = FastAPI(title="Revinate x Hotel Wailea - CRM Micro-Segmentation vs Batch-and-Blast", version="1.0.0", lifespan=lifespan,
              description="Synthetic, calibrated simulation of replacing 50,000+ recipient batch-and-blast emails with behavioural "
                          "micro-segments of fewer than 5,000 contacts.  Not real Revinate or Hotel Wailea data.")


@app.get("/health", response_model=S.HealthResponse, tags=["service"])
def health() -> S.HealthResponse:
    st = load_state()
    return S.HealthResponse(status="ok", gpu=st.get("results", {}).get("acceleration", {"note": "run the benchmark to record hardware status"}),
                            models_loaded={k: (k in st) for k in ("bundle", "seg", "results")}, micro_cap=st["cfg"]["experiment"]["micro_cap"])


@app.get("/presets", tags=["service"])
def presets() -> dict:
    return {"guests": GUEST_PRESETS, "campaigns": CAMPAIGN_PRESETS}


@app.get("/benchmark", tags=["service"])
def benchmark() -> dict:
    res = _need("results")
    return {"claims": res["claims_check"], "n_rows": res["n_rows"], "micro_cap": res["config"]["micro_cap"]}


@app.post("/analyze-campaign", response_model=S.AnalyzeCampaignResponse, tags=["experiment"])
def analyze_campaign_endpoint(req: S.AnalyzeCampaignRequest) -> S.AnalyzeCampaignResponse:
    return analyze_campaign(req)


@app.post("/assign-microsegment", response_model=S.SegmentAssignment, tags=["segmentation"])
def assign_microsegment_endpoint(g: S.GuestFeatures) -> S.SegmentAssignment:
    return assign_microsegment(g)


@app.post("/predict-uplift", response_model=S.UpliftResponse, tags=["causal-ml"])
def predict_uplift_endpoint(g: S.GuestFeatures) -> S.UpliftResponse:
    return predict_uplift(g)
