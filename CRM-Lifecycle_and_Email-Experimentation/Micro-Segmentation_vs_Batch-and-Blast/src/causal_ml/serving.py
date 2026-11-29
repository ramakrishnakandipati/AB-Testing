"""Serving bundle for `/predict-uplift`: trained on all rows, CPU-only.

Per tier: X-learner (XGBoost effect models) for the primary-outcome CATE, a control-outcome classifier for p0, the regularised
logistic S-learner for unsubscribe uplift, plus the fatigue-policy economics.  Wailea additionally carries the discrete-time
hazard network that yields each guest's optimal send day.

Boosted models are trained on the GPU and then forced to CPU: CUDA boosters living inside FastAPI worker threads crash the
process at thread-pool teardown on Windows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import fatigue_policy as FP  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.survival import repeat_booking_hazard as RH  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.serving")
BUNDLE_PATH = ROOT / "outputs" / "models" / "uplift_serving.joblib"


def _cpu(model):
    if hasattr(model, "get_booster"):
        model.get_booster().set_param({"device": "cpu"})
    return model


def train_tier(df: pd.DataFrame, tier: str, cfg: dict) -> dict:
    seed = cfg["experiment"]["seed"]
    d = df[df.property_cohort == tier]
    X, cols = D.design_matrix(d)
    mu, sd = X.mean(0), np.where(X.std(0) < 1e-6, 1.0, X.std(0))
    Xs = ((X - mu) / sd).astype(np.float32)
    y, yu, w = d.y_primary.to_numpy().astype(float), d.unsubscribed.to_numpy().astype(float), d[ML.ARM].to_numpy()
    t, c = w == 1, w == 0
    mu1 = _cpu(ML.make_model("xgb", True, seed).fit(Xs[t], y[t]))             # CPU before any predict: no CUDA booster is kept
    mu0 = _cpu(ML.make_model("xgb", True, seed + 1).fit(Xs[c], y[c]))
    d1 = y[t] - mu0.predict_proba(Xs[t])[:, 1]
    d0 = mu1.predict_proba(Xs[c])[:, 1] - y[c]
    tau1 = _cpu(ML.make_model("xgb", False, seed + 2).fit(Xs[t], d1))
    tau0 = _cpu(ML.make_model("xgb", False, seed + 3).fit(Xs[c], d0))
    A = np.c_[Xs, w, Xs * w[:, None]]
    unsub = LogisticRegression(C=0.05, max_iter=500).fit(A, yu)
    econ = cfg["economics"][tier]
    return {"mean": mu, "std": sd, "cols": cols, "p0_model": _cpu(mu0), "tau1_model": _cpu(tau1), "tau0_model": _cpu(tau0),
            "unsub_model": unsub, "economics": econ, "value_per_booking_usd": FP.unit_value(d, econ), "quadrant": cfg["quadrant"][tier],
            "ate_train": float(y[t].mean() - y[c].mean()), "base_rate_control": float(y[c].mean())}


def train_bundle(df: pd.DataFrame, cfg: dict) -> str:
    bundle = {tier: train_tier(df, tier, cfg) for tier in D.TIERS if (df.property_cohort == tier).any()}
    bundle["survival"] = RH.fit_serving(df, cfg)
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    log.info("serving bundle saved -> %s", BUNDLE_PATH)
    return str(BUNDLE_PATH)


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    return joblib.load(path)


def predict_uplift(bundle: dict, tier: str, row: pd.DataFrame) -> dict:
    """Uplift decision for ONE guest (1-row DataFrame with the raw CRM columns)."""
    b = bundle[tier]
    X, _ = D.design_matrix(row)
    Xs = ((X - b["mean"]) / b["std"]).astype(np.float32)
    p0 = float(b["p0_model"].predict_proba(Xs)[0, 1])
    tau = float(0.5 * (b["tau0_model"].predict(Xs)[0] + b["tau1_model"].predict(Xs)[0]))
    p1 = float(np.clip(p0 + tau, 0, 1))
    A = lambda w: np.c_[Xs, np.full(len(Xs), w), Xs * w]                                      # noqa: E731
    tau_u = float(b["unsub_model"].predict_proba(A(1.0))[0, 1] - b["unsub_model"].predict_proba(A(0.0))[0, 1])
    e = b["economics"]
    net = tau * b["value_per_booking_usd"] - p1 * FP.REDEEM * e["offer_cost_usd"] - e["send_cost_usd"] - tau_u * e["unsub_ltv_loss_usd"]
    quad = str(FP._quadrants(np.array([tau]), np.array([p0]), np.array([p1]), np.array([net]), b["quadrant"])[0])
    out = {"p_outcome_blast": p0, "p_outcome_micro": p1, "uplift": tau, "unsubscribe_uplift": tau_u, "net_value_usd": float(net),
           "quadrant": quad, "action": "send_micro_segment_campaign" if net > 0 else "default_hold_or_blast"}
    if tier == D.WAILEA:
        out["send_timing"] = RH.predict_send_day(bundle["survival"], row)
    return out
