"""Stage 2b - variance reduction for CTR, booking CVR and RPE: CUPED and CUPAC (GPU / torch).

SIMULATED data. For three contrasts (Room Hero vs Lifestyle pooled over copy, Descriptive vs Vague pooled over visual, full cell 3 vs
control cell 0) and three outcomes the treatment effect is estimated by
  * naive : difference in means (OLS y ~ 1 + arm),
  * CUPED : OLS y ~ 1 + arm + (x - mean x), x = D.CUPED_COVARIATES (historical open rate, historical CTR, pre-campaign RPE), torch float32/64 solve,
  * CUPAC : single control variate = 5-fold CROSS-FITTED XGBoost (GPU) prediction of the outcome from pre-campaign covariates
            (D.design_matrix), trained on all arms pooled WITHOUT the arm, each row predicted by a model that did not see it,
  * CUPAC+CUPED : both.
Reports effect, SE, CI, variance reduction % (1 - SE_adj^2/SE_naive^2) and CI-width ratio (adj/naive).
Caveats: reductions are bounded by how predictive pre-campaign covariates are of the outcome in this synthetic generator; conversion
outcomes are very sparse so reductions are small; effect point estimates change only through randomisation noise, not bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import KFold

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, xgb_params

log = get_logger("variance_reduction")
OUTCOMES = {"ctr": "clicked", "cvr": "booked", "rpe": "revenue_usd"}
CONTRASTS = {"room_vs_lifestyle": ("visual_room", None), "descriptive_vs_vague": ("copy_descriptive", None), "full_vs_control": ("cell", (3, 0))}


def ols_effect(y: np.ndarray, arm: np.ndarray, X: np.ndarray | None, device=None) -> dict:
    """Torch OLS of y on [1, arm, centred X]; returns arm coefficient with HC1-robust SE and the theta vector."""
    dev = device or get_device()
    n = len(y)
    cols = [torch.ones(n, dtype=torch.float64, device=dev), torch.as_tensor(arm, dtype=torch.float64, device=dev)]
    A = torch.stack(cols, 1)
    if X is not None and X.shape[1]:
        Xc = torch.as_tensor(X, dtype=torch.float64, device=dev)
        Xc = Xc - Xc.mean(0, keepdim=True)
        A = torch.cat([A, Xc], 1)
    yt = torch.as_tensor(y, dtype=torch.float64, device=dev)
    AtA_inv = torch.linalg.inv(A.T @ A)
    beta = AtA_inv @ (A.T @ yt)
    res = yt - A @ beta
    meat = (A * res[:, None]).T @ (A * res[:, None])
    cov = AtA_inv @ meat @ AtA_inv * n / (n - A.shape[1])
    return {"effect": float(beta[1]), "se": float(cov[1, 1].sqrt()), "theta": [float(b) for b in beta[2:]]}


def cupac_scores(df: pd.DataFrame, outcome: str, seed: int, n_folds: int = 5) -> tuple[np.ndarray, dict]:
    """Cross-fitted GBM prediction of `outcome` from pre-campaign covariates (arm-blind, all arms pooled)."""
    X, _ = D.design_matrix(df)
    y = df[outcome].to_numpy(np.float32)
    oof = np.zeros(len(y), np.float32)
    p = {**xgb_params(), "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 50,
         "reg_lambda": 10.0, "objective": "reg:squarederror", "seed": seed}
    p.pop("n_estimators", None)
    for k, (tr, te) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(X)):
        booster = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=200)
        booster.set_param({"device": "cpu"})
        oof[te] = booster.predict(xgb.DMatrix(X[te]))
    ss_res, ss_tot = float(((y - oof) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return oof, {"oof_r2": 1 - ss_res / ss_tot, "oof_corr": float(np.corrcoef(y, oof)[0, 1]) if oof.std() > 0 else None, "n_folds": n_folds}


def _subset(df: pd.DataFrame, spec) -> tuple[np.ndarray, np.ndarray]:
    col, pair = spec
    if pair is None:
        return np.ones(len(df), bool), df[col].to_numpy().astype(float)
    m = df[col].isin(pair).to_numpy()
    return m, (df[col].to_numpy() == pair[0]).astype(float)


def _pack(r: dict, base: dict | None) -> dict:
    out = {"effect": r["effect"], "se": r["se"], "ci": [r["effect"] - 1.96 * r["se"], r["effect"] + 1.96 * r["se"]],
           "ci_width": 3.92 * r["se"], "theta": r["theta"]}
    if base is not None:
        out["variance_reduction_pct"] = 100 * (1 - r["se"] ** 2 / base["se"] ** 2)
        out["ci_width_ratio"] = r["se"] / base["se"]
    return out


def analyze(df: pd.DataFrame, seed: int) -> dict:
    cov = df[D.CUPED_COVARIATES].to_numpy(np.float64)
    res: dict = {}
    cupac_meta = {}
    for name, col in OUTCOMES.items():
        score, meta = cupac_scores(df, col, seed)
        cupac_meta[name] = {**meta, "corr_with_cuped_covariates": {c: float(np.corrcoef(df[c], df[col])[0, 1]) for c in D.CUPED_COVARIATES}}
        y = df[col].to_numpy(np.float64)
        res[name] = {}
        for cname, spec in CONTRASTS.items():
            m, arm = _subset(df, spec)
            yy, aa, cv, sc = y[m], arm[m], cov[m], score[m][:, None].astype(np.float64)
            naive = ols_effect(yy, aa, None)
            out = {"naive": _pack(naive, None), "cuped": _pack(ols_effect(yy, aa, cv), naive), "cupac": _pack(ols_effect(yy, aa, sc), naive),
                   "cupac_cuped": _pack(ols_effect(yy, aa, np.hstack([cv, sc])), naive)}
            out["best_method"] = max(("cuped", "cupac", "cupac_cuped"), key=lambda k: out[k]["variance_reduction_pct"])
            out["covariates"] = list(D.CUPED_COVARIATES)
            res[name][cname] = out
    return {"results": res, "cupac_model": cupac_meta}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    a = analyze(df, int(cfg["seed"]))
    head = {}
    for m in OUTCOMES:
        full = a["results"][m]["full_vs_control"]
        head[m] = {k: {"variance_reduction_pct": full[k]["variance_reduction_pct"], "ci_width_ratio": full[k]["ci_width_ratio"]} for k in ("cuped", "cupac", "cupac_cuped")}
        head[m]["best_method"] = full["best_method"]
    return {"alpha": cfg["experiment"]["alpha"], "device": str(get_device()), "covariates": list(D.CUPED_COVARIATES),
            "results": a["results"], "cupac_model": a["cupac_model"], "headline_full_vs_control": head,
            "caveats": ["SIMULATED data: achievable variance reduction depends on the generator's covariate-outcome link.",
                        "CVR/RPE are sparse; expect only a few percent reduction, CTR slightly more.",
                        "CUPAC is cross-fitted and arm-blind, so the control variate stays pre-treatment; estimates remain unbiased.",
                        "Reductions are quoted for the SE of the effect (robust HC1); CI-width ratio = adjusted SE / naive SE."]}
