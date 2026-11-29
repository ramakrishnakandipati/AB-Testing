"""Stage 2b - variance reduction on the GPU: CUPED and CUPAC.

CUPED  : y_adj = y - theta' (x - mean(x)) with x = (email_engagement_score, pre_campaign_repeat_rate); theta from an OLS of
         y on [x, arm] so the adjustment cannot bias the treatment effect (x is pre-assignment, hence independent of arm).
CUPAC  : the control variate is an out-of-fold XGBoost (GPU) prediction of the outcome from ALL pre-campaign CRM features
         (RFM, ancillary spend, lead time, season, contact pressure ...) - a non-linear covariate CUPED cannot build.
Reported per metric: effect, SE, 95% CI and the variance / CI-width reduction versus the unadjusted estimator.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, xgb_params  # noqa: E402

log = get_logger("frequentist.variance_reduction")
ARM = M.ARM


def _effect(y: torch.Tensor, arm: torch.Tensor) -> tuple[float, float]:
    y1, y0 = y[arm == 1], y[arm == 0]
    se = torch.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
    return float(y1.mean() - y0.mean()), float(se)


def cuped_adjust(y: torch.Tensor, X: torch.Tensor, arm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (y_adj, theta).  X is (n, p) pre-campaign covariates."""
    Xc = X - X.mean(0, keepdim=True)
    design = torch.cat([Xc, arm.to(y.dtype)[:, None], torch.ones_like(y)[:, None]], 1)
    beta = torch.linalg.lstsq(design, y[:, None]).solution.squeeze(1)
    theta = beta[: X.shape[1]]
    return y - Xc @ theta, theta


def cupac_covariate(Xd: np.ndarray, y: np.ndarray, binary: bool, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold ML prediction of the outcome from pre-campaign features (GPU XGBoost)."""
    oof = np.zeros(len(y))
    common = dict(n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, random_state=seed, **xgb_params())
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(Xd):
        m = xgb.XGBClassifier(**common) if binary else xgb.XGBRegressor(**common)
        m.fit(Xd[tr], y[tr])
        m.get_booster().set_param({"device": "cpu"})                             # leave no CUDA booster behind; predict on CPU
        oof[te] = m.predict_proba(Xd[te])[:, 1] if binary else m.predict(Xd[te])
    return oof


def analyze_tier(d: pd.DataFrame, tier: str, cfg: dict) -> dict:
    dev = get_device()
    folds, seed, alpha = cfg["variance_reduction"]["cupac_folds"], cfg["experiment"]["seed"], cfg["experiment"]["alpha"]
    Xd, _ = D.design_matrix(d)
    arm = torch.as_tensor(d[ARM].to_numpy(), device=dev)
    cov = torch.as_tensor(d[D.CUPED_COVARIATES].to_numpy(dtype=np.float64), device=dev)
    zc = stats.norm.ppf(1 - alpha / 2)
    metrics = {"opened": "opened", "clicked": "clicked", "primary": D.PRIMARY[tier], "unsubscribed": "unsubscribed",
               "net_revenue_per_contact": "net_revenue_usd"}
    out: dict = {}
    for name, col in metrics.items():
        y_np = d[col].to_numpy(dtype=np.float64)
        binary = col != "net_revenue_usd"
        y = torch.as_tensor(y_np, device=dev)
        eff0, se0 = _effect(y, arm)
        res = {"raw": {"effect": eff0, "se": se0, "ci": [eff0 - zc * se0, eff0 + zc * se0]}}
        oof = cupac_covariate(Xd, y_np, binary, folds, seed)
        oof_t = torch.as_tensor(oof, device=dev)[:, None]
        ctrl = d[ARM].to_numpy() == 0
        for tag, X in (("cuped", cov), ("cupac", oof_t), ("cupac_plus_cuped", torch.cat([cov, oof_t], 1))):
            y_adj, theta = cuped_adjust(y, X, arm)
            eff, se = _effect(y_adj, arm)
            res[tag] = {"effect": eff, "se": se, "ci": [eff - zc * se, eff + zc * se],
                        "variance_reduction_pct": 100 * (1 - (se / se0) ** 2), "ci_width_reduction_pct": 100 * (1 - se / se0),
                        "theta": [float(v) for v in theta.cpu().numpy()]}
        res["corr_cuped_x_with_y_control"] = {c: float(np.corrcoef(d[c].to_numpy()[ctrl], y_np[ctrl])[0, 1])
                                              for c in D.CUPED_COVARIATES}
        res["corr_cupac_with_y_control"] = float(np.corrcoef(oof[ctrl], y_np[ctrl])[0, 1])
        out[name] = res
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res = {"tiers": {}}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if len(d):
            res["tiers"][tier] = analyze_tier(d, tier, cfg)
    best = {t: {m: max(("cuped", "cupac", "cupac_plus_cuped"), key=lambda k: v[k]["variance_reduction_pct"]) for m, v in blk.items()}
            for t, blk in res["tiers"].items()}
    res["best_method"] = best
    return res
