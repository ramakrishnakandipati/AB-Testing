"""FastAPI service: uplift prediction, bandit allocation, experiment analysis and SRM checks."""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.schemas import (AnalyzeResponse, BanditRequest, BanditResponse, ExperimentCounts, HealthResponse,  # noqa: E402
                         SRMRequest, UpliftRequest, UpliftResponse)
from src.bandits.contextual_bandits import ARMS, LinUCB, context_matrix  # noqa: E402
from src.bayesian.beta_binomial import beta_binomial_ab  # noqa: E402
from src.frequentist.hypothesis_tests import two_proportion_ztest  # noqa: E402
from src.utils.gpu_backend import get_device, gpu_report  # noqa: E402
from src.utils.metrics import srm_check  # noqa: E402

MODELS = ROOT / "outputs" / "models"
STATE: dict = {"uplift": {}, "bandits": {}}


def _serve_on_cpu(obj, _seen=None) -> None:
    """Move every XGBoost estimator inside a fitted learner to CPU for online serving.

    Single-row scoring is latency-bound (GPU kernel launch > tree traversal), and running a CUDA booster
    inside FastAPI's worker threads crashes the process at thread-pool teardown on Windows.
    Training and batch benchmarking remain on the GPU.
    """
    import xgboost as xgb
    _seen = _seen if _seen is not None else set()
    if id(obj) in _seen:
        return
    _seen.add(id(obj))
    if isinstance(obj, xgb.XGBModel):
        obj.set_params(device="cpu")
        obj.get_booster().set_param({"device": "cpu"})
        return
    for v in (vars(obj).values() if hasattr(obj, "__dict__") else []):
        _serve_on_cpu(v, _seen)


def _load_artifacts() -> None:
    STATE["uplift"].clear()
    STATE["bandits"].clear()
    for task in ("risk", "risk_plus_scarcity"):
        p = MODELS / f"uplift_{task}.joblib"
        if p.exists():
            art = joblib.load(p)
            _serve_on_cpu(art["model"])
            STATE["uplift"][task] = art
    p = MODELS / "linucb.pt"
    if p.exists():
        blob = torch.load(p, map_location="cpu")
        dev = get_device()
        pol = LinUCB(len(ARMS), blob["A"].shape[-1], dev, alpha=blob["alpha"])
        pol.A, pol.b = blob["A"].to(dev), blob["b"].to(dev)
        STATE["bandits"]["LinUCB"] = pol


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(title="Booking Experimentation Platform API", version="1.0.0", lifespan=lifespan,
              description="Uplift prediction, contextual-bandit routing, A/B analysis and SRM diagnostics for the "
                          "Granular Amenity Transparency, Scarcity and Hero-visual experiments.")


def _frame(ctx) -> pd.DataFrame:
    d = ctx.model_dump() if hasattr(ctx, "model_dump") else dict(ctx)
    return pd.DataFrame([d])


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    r = gpu_report()
    loaded = [f"uplift:{k} ({v['name']})" for k, v in STATE["uplift"].items()] + [f"bandit:{k}" for k in STATE["bandits"]]
    return HealthResponse(status="ok", cuda_available=r["cuda_available"], device=r["device"], device_name=r["device_name"],
                          torch_version=r["torch"], models_loaded=loaded,
                          results_available=(ROOT / "outputs" / "results_summary.json").exists())


@app.post("/predict-uplift", response_model=UpliftResponse, tags=["causal-ml"])
def predict_uplift(req: UpliftRequest):
    art = STATE["uplift"].get(req.task)
    if art is None:
        raise HTTPException(503, f"uplift model '{req.task}' not loaded - run `python run_all.py` first")
    df = _frame(req)
    extra = [req.exp_hero_visual] + ([] if req.task == "risk_plus_scarcity" else [req.exp_scarcity_cue])
    X = np.hstack([context_matrix(df)[:, :-1], np.array([extra], dtype=np.float32)])
    uplift_pp = float(np.asarray(art["model"].predict(X)).ravel()[0] * 100)
    rec = ("SHIP: show the risk-removal variant" if uplift_pp >= req.min_uplift_pp
           else "HOLD: predicted uplift below the threshold; keep the control experience")
    if req.task == "risk_plus_scarcity" and uplift_pp >= req.min_uplift_pp:
        rec = "SHIP: show risk-removal + scarcity cue"
    return UpliftResponse(task=req.task, model_name=art["name"], predicted_uplift_pp=round(uplift_pp, 4),
                          recommendation=rec, device="cpu (online scoring)")


@app.post("/bandit-allocate", response_model=BanditResponse, tags=["bandits"])
def bandit_allocate(req: BanditRequest):
    pol = STATE["bandits"].get("LinUCB")
    if pol is None:
        raise HTTPException(503, "bandit state not loaded - run `python run_all.py` first")
    df = pd.DataFrame([c.model_dump() for c in req.contexts])
    x = torch.as_tensor(context_matrix(df), device=get_device())
    mean, bonus = pol.scores(x)
    score = (mean + bonus).cpu().numpy()
    return BanditResponse(policy="LinUCB", arms=ARMS, recommended_arm=[ARMS[i] for i in score.argmax(1)],
                          scores=np.round(score, 5).tolist())


@app.post("/analyze-experiment", response_model=AnalyzeResponse, tags=["analysis"])
def analyze_experiment(req: ExperimentCounts):
    if req.control_conversions > req.control_visitors or req.treatment_conversions > req.treatment_visitors:
        raise HTTPException(422, "conversions cannot exceed visitors")
    srm = srm_check([req.control_visitors, req.treatment_visitors], [1, 1])
    f = two_proportion_ztest(req.control_conversions, req.control_visitors, req.treatment_conversions,
                             req.treatment_visitors, req.alpha)
    b = beta_binomial_ab(req.control_conversions, req.control_visitors, req.treatment_conversions, req.treatment_visitors)
    b = {k: v for k, v in b.items() if k not in ("posterior_control", "posterior_treatment")}
    guard = None
    if req.guardrail_cancel_control is not None and req.guardrail_cancel_treatment is not None:
        delta = req.guardrail_cancel_treatment - req.guardrail_cancel_control
        guard = {"cancel_delta": delta, "max_allowed": req.max_cancel_increase, "ok": bool(delta <= req.max_cancel_increase)}
    if srm["alert"]:
        decision = "DO NOT SHIP: sample ratio mismatch - assignment is broken"
    elif guard and not guard["ok"]:
        decision = "DO NOT SHIP: cancellation guardrail breached"
    elif f["p_value"] < req.alpha and f["diff"] > 0:
        decision = "SHIP: significant positive lift, guardrails pass"
    elif f["p_value"] < req.alpha:
        decision = "DO NOT SHIP: significant negative effect"
    else:
        decision = "INCONCLUSIVE: keep collecting data"
    return AnalyzeResponse(frequentist=f, bayesian=b, srm=srm, guardrail=guard, decision=decision)


@app.post("/srm-check", tags=["analysis"])
def srm_endpoint(req: SRMRequest):
    if req.expected_ratio and len(req.expected_ratio) != len(req.observed_counts):
        raise HTTPException(422, "expected_ratio must match observed_counts length")
    return srm_check(req.observed_counts, req.expected_ratio, req.alpha)
