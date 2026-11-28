"""CUPED (linear control variate) and CUPAC (cross-fitted ML baseline propensity) for booking and net revenue per
visitor, per brand, on GPU tensors.  Covariates are strictly pre-experiment (historical direct CVR, past visits,
brand, referrer channel, loyalty, device)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold

from src import domain as D
from src.utils.gpu_backend import (get_device, get_logger, lightgbm_params, load_config, log_acceleration_status,
                                   xgb_params)

log = get_logger("frequentist.variance_reduction")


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
    """Out-of-fold prediction of Y from pre-experiment features (cross-fitting avoids leakage)."""
    X = D.design_matrix(df, D.PRE_CAT, D.PRE_NUM)
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        if engine == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=200,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                  **lightgbm_params())
        else:
            m = xgb.XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=50, random_state=seed, **xgb_params())
        m.fit(X[tr], y[tr])
        if engine != "lightgbm":
            m.get_booster().set_param({"device": "cpu"})     # predict on host arrays without device-mismatch fallback
        oof[va] = m.predict(X[va])
    return oof


def analyze_metric(d: pd.DataFrame, col: str = "booked", folds: int = 5) -> dict:
    dev = get_device()
    y_np = d[col].to_numpy(np.float64)
    y = torch.tensor(y_np, device=dev, dtype=torch.float64)
    w = torch.tensor(d.variant.to_numpy(), device=dev)
    naive = _ate(y, w)
    out: dict = {"naive": naive}
    covs = {"cuped": torch.tensor(d.historical_direct_cvr.to_numpy(np.float64), device=dev),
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
    folds = cfg["variance_reduction"]["cupac_folds"]
    out: dict = {}
    for b, g in df.groupby("brand"):
        g = g.reset_index(drop=True)
        out[b] = {"booked": analyze_metric(g, "booked", folds),
                  "net_revenue": analyze_metric(g, "net_revenue_usd", folds)}
        for k, r in out[b].items():
            log.info("%s/%s CI width: naive %.5f | CUPED -%.1f%% | CUPAC-XGB -%.1f%% | CUPAC-LGBM -%.1f%%", b, k,
                     r["naive"]["ci_width"], r["cuped"]["ci_width_reduction_pct"],
                     r["cupac_xgboost"]["ci_width_reduction_pct"], r["cupac_lightgbm"]["ci_width_reduction_pct"])
    return out
