"""CUPED (linear control variate) and CUPAC (ML-predicted baseline) on GPU tensors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold

from src.utils.gpu_backend import (get_device, get_logger, load_config, log_acceleration_status, xgb_params)

log = get_logger("frequentist.variance_reduction")

PRE_FEATURES = ["partner_segment", "mobile_os", "viewport_height_px", "page_length_px", "traffic_source",
                "intent_score", "pre_exp_engagement_score", "historical_partner_leads"]


def _design(df: pd.DataFrame) -> np.ndarray:
    X = pd.get_dummies(df[PRE_FEATURES], columns=["partner_segment", "mobile_os", "traffic_source"], dtype=float)
    return X.to_numpy(np.float32)


def _ate(y: torch.Tensor, w: torch.Tensor) -> dict:
    y1, y0 = y[w == 1], y[w == 0]
    d = y1.mean() - y0.mean()
    se = torch.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
    z = float(d / se)
    return {"ate": float(d), "se": float(se), "z": z, "p_value": float(2 * stats.norm.sf(abs(z))),
            "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se)}


def cuped_adjust(y: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """theta = Cov(Y, X) / Var(X);  Y_adj = Y - theta (X - mean X)."""
    xc = x - x.mean()
    theta = float((xc * (y - y.mean())).mean() / xc.var(unbiased=False))
    return y - theta * xc, theta


def cupac_covariate(df: pd.DataFrame, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold ML prediction of Y from pre-experiment features (GPU XGBoost)."""
    X = _design(df)
    oof = np.zeros(len(df), dtype=np.float64)
    params = dict(objective="binary:logistic" if set(np.unique(y)) <= {0, 1} else "reg:squarederror",
                  n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=20, random_state=seed, **xgb_params())
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = xgb.XGBClassifier(**params) if params["objective"].startswith("binary") else xgb.XGBRegressor(**params)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1] if params["objective"].startswith("binary") else m.predict(X[va])
    return oof


def analyze_metric(df: pd.DataFrame, col: str, folds: int = 5) -> dict:
    dev = get_device()
    y_np = df[col].to_numpy(np.float64)
    y = torch.tensor(y_np, device=dev, dtype=torch.float64)
    w = torch.tensor(df.variant.to_numpy(), device=dev)
    naive = _ate(y, w)
    out = {"naive": naive}
    covs = {"cuped": torch.tensor(df.pre_exp_engagement_score.to_numpy(np.float64), device=dev),
            "cupac": torch.tensor(cupac_covariate(df, y_np, folds), device=dev, dtype=torch.float64)}
    # CUPED + extra covariate (historical leads) via multivariate regression on GPU
    Z = torch.stack([covs["cuped"], torch.tensor(df.historical_partner_leads.to_numpy(np.float64), device=dev)], 1)
    for name, x in covs.items():
        y_adj, theta = cuped_adjust(y, x)
        res = _ate(y_adj, w)
        res.update({"theta": theta, "corr_with_y": float(torch.corrcoef(torch.stack([y, x]))[0, 1]),
                    "variance_reduction_pct": float(100 * (1 - y_adj.var() / y.var())),
                    "ci_width_reduction_pct": float(100 * (1 - res["se"] / naive["se"]))})
        out[name] = res
    Zc = Z - Z.mean(0)
    beta = torch.linalg.solve(Zc.T @ Zc, Zc.T @ (y - y.mean()))
    y_adj = y - Zc @ beta
    res = _ate(y_adj, w)
    res.update({"variance_reduction_pct": float(100 * (1 - y_adj.var() / y.var())),
                "ci_width_reduction_pct": float(100 * (1 - res["se"] / naive["se"]))})
    out["cuped_multi"] = res
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.variance_reduction")
    folds = cfg["causal_ml"]["cross_fit_folds"]
    out = {col: analyze_metric(df, col, folds) for col in ["registration_started", "lower_funnel_completed"]}
    for col, r in out.items():
        log.info("%s: CI width reduction CUPED %.1f%% | CUPAC %.1f%%", col,
                 r["cuped"]["ci_width_reduction_pct"], r["cupac"]["ci_width_reduction_pct"])
    return out
