"""FastAPI service: /health, /analyze-funnel, /predict-uplift, /bandit-policy."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.schemas import (BanditRequest, BanditResponse, FunnelRequest, FunnelResponse, StageResult,  # noqa: E402
                         UpliftItem, UpliftRequest, UpliftResponse)
from src.utils.gpu_backend import acceleration_status, get_device, load_config  # noqa: E402
from src.utils.metrics import srm_chi_square  # noqa: E402

app = FastAPI(title="Partner Hub Mobile Sticky CTA Experiment API", version="1.0.0",
              description="Funnel analysis (frequentist + Bayesian), CATE uplift prediction and "
                          "contextual-bandit policy for the Booking.com Partner Hub sticky CTA experiment.")


@lru_cache(maxsize=1)
def _cate_bundle():
    from src.causal_ml.meta_learners import load_model
    return load_model()


@lru_cache(maxsize=1)
def _bandit_state():
    from src.bandits.contextual_bandits import load_policy
    return load_policy()


def _artifact(loader, name: str):
    try:
        return loader()
    except Exception as exc:  # artifacts are produced by run_all.py / benchmark_runner
        raise HTTPException(503, f"{name} artifact unavailable ({type(exc).__name__}); run `python run_all.py` first.")


@app.get("/health", tags=["system"])
def health() -> dict:
    mp = ROOT / "outputs" / "models"
    return {"status": "ok", "hardware": acceleration_status(),
            "artifacts": {"cate_model": (mp / "cate_model.joblib").exists(),
                          "bandit_policy": (mp / "bandit_policy.pt").exists(),
                          "results_summary": (ROOT / "outputs" / "results_summary.json").exists()}}


def _beta_mc(x1, n1, x0, n0, draws=400_000, seed=0):
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(seed)
    a1 = torch.distributions.Gamma(torch.tensor(1.0 + x1, device=dev), 1.0).sample((draws,))
    b1 = torch.distributions.Gamma(torch.tensor(1.0 + n1 - x1, device=dev), 1.0).sample((draws,))
    a0 = torch.distributions.Gamma(torch.tensor(1.0 + x0, device=dev), 1.0).sample((draws,))
    b0 = torch.distributions.Gamma(torch.tensor(1.0 + n0 - x0, device=dev), 1.0).sample((draws,))
    p1, p0 = a1 / (a1 + b1), a0 / (a0 + b0)
    d = p1 - p0
    return float((d > 0).float().mean()), float(torch.clamp(-d, min=0).mean())


@app.post("/analyze-funnel", response_model=FunnelResponse, tags=["analysis"])
def analyze_funnel(req: FunnelRequest) -> FunnelResponse:
    from src.frequentist.hypothesis_tests import two_proportion_z
    c, t = req.control, req.treatment
    srm = srm_chi_square(c.sessions, t.sessions, 0.5, load_config()["experiment"]["srm_alert_p"])
    stages = []
    for name, xc, xt in [("cta_clicked", c.cta_clicks, t.cta_clicks),
                         ("registration_started", c.registrations, t.registrations),
                         ("lower_funnel_completed", c.completions, t.completions)]:
        r = two_proportion_z(xt, t.sessions, xc, c.sessions)
        pb, el = _beta_mc(xt, t.sessions, xc, c.sessions)
        stages.append(StageResult(stage=name, control_rate=r["p_control"], treatment_rate=r["p_treatment"],
                                  abs_lift=r["abs_lift"], rel_lift=r["rel_lift"], z=r["z"], p_value=r["p_value"],
                                  ci_low=r["ci_low"], ci_high=r["ci_high"], prob_treatment_better=pb, expected_loss=el))
    # step-to-step ratio test (registration -> completion) from aggregates (binomial delta method)
    r0, r1 = c.completions / max(c.registrations, 1), t.completions / max(t.registrations, 1)
    se = np.sqrt(r0 * (1 - r0) / max(c.registrations, 1) + r1 * (1 - r1) / max(t.registrations, 1))
    z = (r1 - r0) / se if se > 0 else 0.0
    ratio = {"control": r0, "treatment": r1, "diff": r1 - r0, "z": float(z),
             "p_value": float(2 * stats.norm.sf(abs(z)))}
    if srm["srm_alert"]:
        verdict = "SRM detected - do not trust the readout; investigate assignment."
    elif stages[1].p_value < req.alpha and stages[1].prob_treatment_better > 0.95:
        verdict = "Ship: sticky CTA bar significantly lifts registration starts (frequentist + Bayesian agree)."
    else:
        verdict = "Inconclusive: keep collecting data."
    return FunnelResponse(srm_p_value=srm["p_value"], srm_alert=srm["srm_alert"], stages=stages,
                          reg_to_completion_ratio_test=ratio, verdict=verdict)


@app.post("/predict-uplift", response_model=UpliftResponse, tags=["causal-ml"])
def predict_uplift(req: UpliftRequest) -> UpliftResponse:
    from src.causal_ml.meta_learners import predict_cate
    bundle = _artifact(_cate_bundle, "CATE model")
    cate = predict_cate(bundle, [v.model_dump() for v in req.visitors])
    items = [UpliftItem(cate_registration_start=float(c),
                        recommendation="show_sticky_bar" if c > 0 else "suppress_sticky_bar") for c in cate]
    return UpliftResponse(predictions=items, model=bundle.get("name", "x_learner_xgboost"))


@app.post("/bandit-policy", response_model=BanditResponse, tags=["bandits"])
def bandit_policy(req: BanditRequest) -> BanditResponse:
    from src.bandits.contextual_bandits import choose_arm
    state = _artifact(_bandit_state, "Bandit policy")
    res = choose_arm(state, req.context.model_dump())
    names = load_config()["arms"]
    scores = res["scores"]
    scores = {str(k): float(v) for k, v in (scores.items() if isinstance(scores, dict) else enumerate(scores))}
    return BanditResponse(arm=int(res["arm"]), arm_name=names[int(res["arm"])], scores=scores,
                          policy=res.get("policy", state.get("name", "linucb")))
