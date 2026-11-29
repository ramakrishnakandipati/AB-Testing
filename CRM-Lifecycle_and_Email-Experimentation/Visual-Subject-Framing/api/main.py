"""FastAPI serving layer for the Visual Subject Framing & Descriptive Copy experiment.

    uvicorn api.main:app --port 8000        (Swagger UI at /docs)

  GET  /health             liveness and loaded artifacts
  GET  /presets            guest presets (The Papandayan, Hotel Woodstock)
  POST /analyze-factorial  2x2 factorial readout (cells, main effects, interaction, SRM) for all sends or one property / campaign slice
  POST /select-creative    the creative cell (hero x subject line) for one guest, with per-cell predicted CTR
  POST /predict-uplift     per-guest CATE of Room-Hero vs Lifestyle framing, recommended visual, fatigue suppression

Endpoint logic lives in plain functions (`analyze_factorial`, `select_creative`, `predict_uplift`) so Streamlit can call them without HTTP.
This process never touches CUDA: serving models are CPU-only (CUDA boosters inside worker threads crash on Windows at shutdown).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import schemas as S  # noqa: E402
from src import domain as D  # noqa: E402
from src.bandits import contextual_bandits as CB  # noqa: E402
from src.causal_ml import creative_policy as CP  # noqa: E402
from src.frequentist import factorial_tests as FT  # noqa: E402
from src.presets import GUEST_PRESETS, SUBJECTS  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_logger, load_config  # noqa: E402

log = get_logger("api")
DATA = ROOT / "data" / "email_sends.parquet"
RESULTS = ROOT / "outputs" / "results_summary.json"
STATE: dict = {}


def load_state() -> dict:
    if not STATE:
        STATE["cfg"] = load_config()
        if DATA.exists():
            import pyarrow.parquet as pq
            cols = [c for c in pq.read_schema(DATA).names if not c.startswith(("y_open_", "y_click_", "y_book_", "y_rev_"))]
            STATE["df"] = pd.read_parquet(DATA, columns=cols)
        if RESULTS.exists():
            STATE["results"] = json.loads(RESULTS.read_text(encoding="utf-8"))
    return STATE


def _df() -> pd.DataFrame:
    st = load_state()
    if "df" not in st:
        raise HTTPException(503, "data/email_sends.parquet missing - run `python data/synthetic_generator.py` first")
    return st["df"]


def _effect(a1: pd.DataFrame, a0: pd.DataFrame, metric: str) -> S.Effect:
    r = FT.compare(a1, a0, metric)
    return S.Effect(metric=metric, level0=float(r["est0"]), level1=float(r["est1"]), rel_lift=float(r["rel_lift"]),
                    ci_low=float(r["rel_lift_ci"][0]), ci_high=float(r["rel_lift_ci"][1]), p_value=float(r["p_value"]))


def analyze_factorial(req: S.FactorialRequest) -> S.FactorialResponse:
    df = _df()
    if req.property_name:
        df = df[df.property_name == req.property_name]
    if req.campaign_type:
        df = df[df.campaign_type == req.campaign_type]
    if len(df) < 400 or df.cell.nunique() < 4:
        raise HTTPException(422, "slice too small for a 4-cell readout")
    t = M.cell_table(df)
    cells = [S.CellRow(cell=int(r.cell), name=D.CELL_NAMES[int(r.cell)], n_sends=int(r.n_sends), open_rate=r.open_rate, ctr=r.ctr,
                       ctor=r.ctor, booking_cvr=r.booking_cvr, rpe_usd=r.rpe_usd) for r in t.itertuples()]
    metrics = ("open", "ctr", "ctor", "cvr", "rpe")
    room = [_effect(df[df.visual_room == 1], df[df.visual_room == 0], m) for m in metrics]
    copy = [_effect(df[df.copy_descriptive == 1], df[df.copy_descriptive == 0], m) for m in metrics]
    ic = FT.interaction_contrast(df)["ctr"]
    return S.FactorialResponse(scope={"property_name": req.property_name, "campaign_type": req.campaign_type, "n": len(df)}, cells=cells,
                               visual_room_effects=room, copy_descriptive_effects=copy, ctr_additive_interaction=float(ic["additive"]),
                               ctr_interaction_p_value=float(ic["additive_p"]), srm=M.srm_from_df(df))


def select_creative(req: S.CreativeRequest) -> S.CreativeResponse:
    g = req.guest.model_dump()
    out = CB.select_creative(g)
    scores = {k: float(v) for k, v in out["scores"].items()}
    cell = int(out["cell"])
    if req.exclude_visual:                                        # e.g. brand wants no lifestyle imagery this week
        keep = [k for k in range(4) if (D.factors_of(k)[0] == 1) == (req.exclude_visual == "Lifestyle")]
        cell = max(keep, key=lambda k: scores[str(k)])
    cap = load_config()["guardrails"]["fatigue_contacts_30d"]
    vis, cp = D.factors_of(cell)
    copy_name = "Descriptive" if cp else "Vague"
    return S.CreativeResponse(cell=cell, cell_name=D.CELL_NAMES[cell], visual="Room_Hero" if vis else "Lifestyle", copy_variant=copy_name,
                              subject_line=SUBJECTS[copy_name], scores=scores, fatigue_suppressed=bool(g["contacts_last_30d"] >= cap))


def predict_uplift(req: S.UpliftRequest) -> S.UpliftResponse:
    try:
        CP.ensure_bundle(_df(), load_config()) if not CP.BUNDLE_PATH.exists() else None
        r = CP.predict_uplift(req.guest.model_dump())
    except FileNotFoundError as ex:
        raise HTTPException(503, f"uplift bundle missing - run the benchmark first ({ex})")
    return S.UpliftResponse(cate_ctr=float(r["cate_ctr"]), cate_rpe=None if r.get("cate_rpe") is None else float(r["cate_rpe"]),
                            recommended_visual=r["recommended_visual"],
                            segment_notes=list(r.get("segment_notes", [])) + (["fatigue guardrail: suppress this send"] if r.get("suppress") else []))


app = FastAPI(title="Visual Subject Framing & Descriptive Copy - The Papandayan / Hotel Woodstock", version="1.0.0",
              description="SIMULATED 2x2 factorial (hero imagery x subject specificity) experiment. Data is calibrated, not real.")


@app.get("/health")
def health() -> dict:
    st = load_state()
    return {"status": "ok", "data_loaded": "df" in st, "results_loaded": "results" in st, "uplift_bundle": CP.BUNDLE_PATH.exists(),
            "router": (ROOT / "outputs" / "models" / "creative_router.json").exists(), "simulated": True}


@app.get("/presets")
def presets() -> dict:
    return {"guests": GUEST_PRESETS, "subject_lines": SUBJECTS}


@app.post("/analyze-factorial", response_model=S.FactorialResponse)
def analyze_factorial_ep(req: S.FactorialRequest) -> S.FactorialResponse:
    return analyze_factorial(req)


@app.post("/select-creative", response_model=S.CreativeResponse)
def select_creative_ep(req: S.CreativeRequest) -> S.CreativeResponse:
    return select_creative(req)


@app.post("/predict-uplift", response_model=S.UpliftResponse)
def predict_uplift_ep(req: S.UpliftRequest) -> S.UpliftResponse:
    return predict_uplift(req)
