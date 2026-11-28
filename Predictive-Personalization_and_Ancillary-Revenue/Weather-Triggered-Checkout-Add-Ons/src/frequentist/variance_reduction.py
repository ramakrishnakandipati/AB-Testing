"""CUPED (linear control variate) and CUPAC (cross-fitted ML baseline) for AOV, on GPU tensors."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold

from src.utils.gpu_backend import (get_device, get_logger, lightgbm_params, load_config, log_acceleration_status,
                                   xgb_params)
from src.utils.metrics import PRIMARY, completed_orders

log = get_logger("frequentist.variance_reduction")

# Pre-treatment covariates only (known before the add-on menu renders).
PRE_NUM = ["length_of_stay_nights", "base_room_cart_usd", "lead_time_days", "historical_ancillary_spend_usd",
           "pre_checkout_browse_score"]
PRE_CAT = ["property_type", "guest_segment"]
PRE_FEATURES = PRE_CAT + PRE_NUM


def design(df: pd.DataFrame, extra_cat: list[str] | None = None) -> np.ndarray:
    cats = PRE_CAT + (extra_cat or [])
    X = pd.get_dummies(df[cats + PRE_NUM], columns=cats, dtype=float)
    return X.to_numpy(np.float32)


def _ate(y: torch.Tensor, w: torch.Tensor) -> dict:
    y1, y0 = y[w == 1], y[w == 0]
    d = y1.mean() - y0.mean()
    se = torch.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
    z = float(d / se)
    return {"ate": float(d), "se": float(se), "z": z, "p_value": float(2 * stats.norm.sf(abs(z))),
            "ci_low": float(d - 1.96 * se), "ci_high": float(d + 1.96 * se), "ci_width": float(3.92 * se)}


def cuped_adjust(y: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """theta = Cov(Y, X) / Var(X);  Y_adj = Y - theta (X - mean X)."""
    xc = x - x.mean()
    theta = float((xc * (y - y.mean())).mean() / xc.var(unbiased=False))
    return y - theta * xc, theta


def cupac_covariate(df: pd.DataFrame, y: np.ndarray, folds: int = 5, seed: int = 0, engine: str = "xgboost") -> np.ndarray:
    """Out-of-fold prediction of Y from pre-treatment features (cross-fitting avoids overfit leakage)."""
    X = design(df)
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        if engine == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                  **lightgbm_params())
        else:
            m = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=20, random_state=seed, **xgb_params())
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


def analyze_metric(d: pd.DataFrame, col: str = PRIMARY, folds: int = 5) -> dict:
    dev = get_device()
    y_np = d[col].to_numpy(np.float64)
    y = torch.tensor(y_np, device=dev, dtype=torch.float64)
    w = torch.tensor(d.variant.to_numpy(), device=dev)
    naive = _ate(y, w)
    out: dict = {"naive": naive}
    covs = {"cuped": torch.tensor(d.base_room_cart_usd.to_numpy(np.float64), device=dev),
            "cupac_xgboost": torch.tensor(cupac_covariate(d, y_np, folds), device=dev, dtype=torch.float64),
            "cupac_lightgbm": torch.tensor(cupac_covariate(d, y_np, folds, engine="lightgbm"), device=dev,
                                           dtype=torch.float64)}
    for name, x in covs.items():
        y_adj, theta = cuped_adjust(y, x)
        res = _ate(y_adj, w)
        res.update({"theta": theta, "corr_with_y": float(torch.corrcoef(torch.stack([y, x]))[0, 1]),
                    "variance_reduction_pct": float(100 * (1 - y_adj.var() / y.var())),
                    "ci_width_reduction_pct": float(100 * (1 - res["se"] / naive["se"]))})
        out[name] = res
    out["cupac"] = out["cupac_xgboost"]
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("frequentist.variance_reduction")
    d = completed_orders(df)
    out = {"aov": analyze_metric(d, PRIMARY, cfg["variance_reduction"]["cupac_folds"])}
    r = out["aov"]
    log.info("AOV CI width: naive %.2f | CUPED -%.1f%% | CUPAC-XGB -%.1f%% | CUPAC-LGBM -%.1f%%",
             r["naive"]["ci_width"], r["cuped"]["ci_width_reduction_pct"], r["cupac_xgboost"]["ci_width_reduction_pct"],
             r["cupac_lightgbm"]["ci_width_reduction_pct"])
    return out
