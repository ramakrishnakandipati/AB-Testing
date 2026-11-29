"""Stage 2b - variance reduction on RPE: CUPED and CUPAC (GPU).

For every stream and for {peak vs control, all-treated vs control} the RPE (mean `revenue_usd` per email) difference is estimated
  * naive      : difference in means,
  * CUPED      : y - theta'(x - mean(x)) with x = (historical_open_rate, pre_campaign_rpe_usd); theta from a torch OLS of y on
                 [x, arm] on the GPU,
  * CUPAC      : x = the 5-fold CROSS-FITTED GPU-XGBoost prediction of RPE from `domain.design_matrix` (pre-campaign features only).
                 The model is fitted on the stream's control + treated rows POOLED, never given the arm, and each row is predicted by
                 a model that did not see it - so the control variate stays a pre-treatment function of the covariates,
  * CUPAC+CUPED: both together (extra, not in the spec).
Reported per method: effect, SE, 95% CI, CI width, variance-reduction %, theta, and the covariate-outcome correlation.

Result dict
  alpha, covariates, notes
  streams[stream][peak | all_treated]
      n_control, n_treated
      naive / cuped / cupac / cupac_cuped   {effect, se, ci, ci_width, p_value, variance_reduction_pct, ci_width_reduction_pct,
                                              effective_sample_multiplier, theta {covariate: value}}
      correlation   {historical_open_rate, pre_campaign_rpe_usd, cupac_prediction: corr with RPE in the control arm and in the pooled sample}
      best_method   method with the largest variance reduction
  streams[stream].cupac_model  {n_folds, oof_r2, oof_corr, ...}   streams[stream].covariate_balance  standardised mean differences (arm balance check)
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
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status, xgb_params  # noqa: E402

log = get_logger("frequentist.variance_reduction")
ARM = M.ARM
COV = list(D.CUPED_COVARIATES)          # historical_open_rate, pre_campaign_rpe_usd (pre-campaign only)


def effect_se(y: torch.Tensor, arm: torch.Tensor) -> tuple[float, float]:
    """Treated-minus-control difference in means and its (unpooled) standard error."""
    y1, y0 = y[arm == 1], y[arm == 0]
    se = torch.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
    return float(y1.mean() - y0.mean()), float(se)


def cuped_adjust(y: torch.Tensor, X: torch.Tensor, arm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OLS of y on [standardised X, arm, 1] (torch / GPU).  Returns (y_adj = y - theta'(X - mean X), theta in the original units of X).
    X is (n, p) PRE-campaign covariates, so mean(X) is independent of the arm and the adjustment cannot bias the effect."""
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-12)
    Z = (X - mu) / sd
    A = torch.cat([Z, arm.to(y.dtype)[:, None], torch.ones_like(y)[:, None]], 1)
    beta = torch.linalg.solve(A.T @ A, A.T @ y[:, None]).squeeze(1)
    theta = beta[: X.shape[1]] / sd.squeeze(0)
    return y - (X - mu) @ theta, theta


def cupac_covariate(Xd: np.ndarray, y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold GPU-XGBoost prediction of y from pre-campaign features.  The arm is NOT a feature and the folds are fitted on
    control + treated rows pooled, so the prediction is a function of pre-campaign covariates only."""
    oof = np.zeros(len(y))
    common = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
                  reg_lambda=5.0, random_state=seed, **xgb_params())
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(Xd):
        m = xgb.XGBRegressor(**common)
        m.fit(Xd[tr], y[tr])
        m.get_booster().set_param({"device": "cpu"})                              # leave no CUDA booster behind; predict on CPU
        oof[te] = m.predict(Xd[te])
    return oof


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def _method_block(y: torch.Tensor, arm: torch.Tensor, X: torch.Tensor | None, names: list[str], base: dict | None, zc: float) -> dict:
    if X is None:
        eff, se = effect_se(y, arm)
        theta = None
    else:
        y_adj, th = cuped_adjust(y, X, arm)
        eff, se = effect_se(y_adj, arm)
        theta = {n: float(v) for n, v in zip(names, th.cpu().numpy())}
    out = {"effect": eff, "se": se, "ci": [eff - zc * se, eff + zc * se], "ci_width": 2 * zc * se,
           "p_value": float(2 * stats.norm.sf(abs(eff / se))), "theta": theta}
    if base is not None:
        out.update({"variance_reduction_pct": 100 * (1 - (se / base["se"]) ** 2), "ci_width_reduction_pct": 100 * (1 - se / base["se"]),
                    "effective_sample_multiplier": float((base["se"] / se) ** 2)})
    return out


def analyze_stream(df: pd.DataFrame, stream: str, cfg: dict) -> dict:
    dev = get_device()
    alpha, seed = cfg["experiment"]["alpha"], cfg["experiment"]["seed"]
    zc = float(stats.norm.ppf(1 - alpha / 2))
    d = df[df.campaign_stream == stream]
    Xd, _ = D.design_matrix(d)                                                      # pre-campaign features only (no truth columns)
    y_all = d.revenue_usd.to_numpy(dtype=np.float64)
    oof = cupac_covariate(Xd, y_all, cfg["variance_reduction"]["cupac_folds"], seed)
    arm_all = d[ARM].to_numpy()
    ctrl = arm_all == 0
    ss_res, ss_tot = float(((y_all - oof) ** 2).sum()), float(((y_all - y_all.mean()) ** 2).sum())
    out: dict = {"cupac_model": {"n_folds": cfg["variance_reduction"]["cupac_folds"], "n_rows": int(len(d)), "oof_r2": 1 - ss_res / ss_tot,
                                 "oof_corr": _corr(oof, y_all), "oof_corr_control": _corr(oof[ctrl], y_all[ctrl]),
                                 "features": "domain.design_matrix (pre-campaign covariates + segment / stream one-hots); arm excluded"}}
    bal = {}
    for c in COV:
        x = d[c].to_numpy(dtype=np.float64)
        sd = np.sqrt((x[arm_all == 1].var(ddof=1) + x[ctrl].var(ddof=1)) / 2)
        bal[c] = float((x[arm_all == 1].mean() - x[ctrl].mean()) / sd) if sd > 0 else float("nan")
    out["covariate_balance_smd_treated_vs_control"] = bal

    masks = {"peak": (M.peak_mask(df, stream, cfg)[d.index] | (d[ARM] == 0)).to_numpy(), "all_treated": np.ones(len(d), dtype=bool)}
    for name, keep in masks.items():
        y = torch.as_tensor(y_all[keep], device=dev)
        arm = torch.as_tensor(arm_all[keep], device=dev)
        cov = torch.as_tensor(d[COV].to_numpy(dtype=np.float64)[keep], device=dev)
        cpc = torch.as_tensor(oof[keep], device=dev)[:, None]
        naive = _method_block(y, arm, None, [], None, zc)
        blk = {"n_control": int((arm_all[keep] == 0).sum()), "n_treated": int((arm_all[keep] == 1).sum()), "naive": naive,
               "cuped": _method_block(y, arm, cov, COV, naive, zc),
               "cupac": _method_block(y, arm, cpc, ["cupac_prediction"], naive, zc),
               "cupac_cuped": _method_block(y, arm, torch.cat([cov, cpc], 1), COV + ["cupac_prediction"], naive, zc)}
        yk, ak = y_all[keep], arm_all[keep]
        corr = {c: {"control": _corr(d[c].to_numpy()[keep][ak == 0], yk[ak == 0]), "pooled": _corr(d[c].to_numpy()[keep], yk)} for c in COV}
        corr["cupac_prediction"] = {"control": _corr(oof[keep][ak == 0], yk[ak == 0]), "pooled": _corr(oof[keep], yk)}
        blk["correlation_with_rpe"] = corr
        blk["best_method"] = max(("cuped", "cupac", "cupac_cuped"), key=lambda k: blk[k]["variance_reduction_pct"])
        out[name] = blk
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """CUPED / CUPAC variance reduction on RPE for every stream (see the module docstring)."""
    log_acceleration_status(__name__)
    res: dict = {"alpha": cfg["experiment"]["alpha"], "covariates": {"cuped": COV, "cupac": "5-fold cross-fitted XGBoost on domain.design_matrix"},
                 "streams": {}, "notes": []}
    for s in D.STREAMS:
        res["streams"][s] = analyze_stream(df, s, cfg)
    for s, blk in res["streams"].items():
        for cmp in ("peak", "all_treated"):
            b = blk[cmp]
            res["notes"].append(f"{D.STREAM_SHORT[s]} {cmp}: variance reduction CUPED {b['cuped']['variance_reduction_pct']:.1f}%, CUPAC "
                                f"{b['cupac']['variance_reduction_pct']:.1f}%, CUPAC+CUPED {b['cupac_cuped']['variance_reduction_pct']:.1f}% "
                                f"(naive SE ${b['naive']['se']:.2f}).")
    vr = {m: [b[c][m]["variance_reduction_pct"] for b in res["streams"].values() for c in ("peak", "all_treated")] for m in ("cuped", "cupac", "cupac_cuped")}
    best = max(max(v) for v in vr.values())
    res["notes"].append(f"Variance reduction is modest (best {best:.1f}% across all streams / comparisons): RPE is dominated by rare, heavy-tailed booking values "
                        "(a few % of emails pay) that pre-campaign covariates predict only weakly (cross-fitted out-of-fold R2 of the CUPAC model "
                        + ", ".join(f"{D.STREAM_SHORT[s]} {b['cupac_model']['oof_r2']:.3f}" for s, b in res["streams"].items())
                        + f"). Reported as measured; no tuning was done to raise it. Mean variance reduction over streams / comparisons: CUPED {np.mean(vr['cuped']):.1f}%, "
                        f"CUPAC {np.mean(vr['cupac']):.1f}%, CUPAC+CUPED {np.mean(vr['cupac_cuped']):.1f}%.")
    return _jsonable(res)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o
