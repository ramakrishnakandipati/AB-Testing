"""S/T/X/R meta-learners for the booking uplift (THN intent message vs standard booking engine), 5-fold cross-fitted.

Base learners: XGBoost (tree_method=hist, device=cuda) is primary; CatBoost (task_type=GPU) and LightGBM are
alternate base learners for the T-learner.  CATE is on the probability scale (booking-rate difference).
Ground-truth columns (p0, p1, true_cate, ...) are used only for *evaluation*, never as features.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import KFold

from src import domain as D
from src.utils.gpu_backend import (catboost_params, get_logger, lightgbm_params, load_config,
                                   log_acceleration_status, xgb_params)

log = get_logger("causal_ml.meta_learners")
E_PROP = 0.5            # known randomisation probability (stratified 50/50)


# ----------------------------------------------------------------------------------------------------- bases
class _Prob:
    """Binary outcome model with a uniform .prob(X) interface."""

    def __init__(self, kind: str, seed: int = 0):
        if kind == "catboost":
            self.m = CatBoostClassifier(iterations=200, depth=4, learning_rate=0.08, l2_leaf_reg=5, verbose=0,
                                        random_seed=seed, **catboost_params())
        elif kind == "lightgbm":
            self.m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=100,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                                        random_state=seed, **lightgbm_params())
        else:
            self.m = xgb.XGBClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, min_child_weight=10,
                                       subsample=0.8, colsample_bytree=0.8, reg_lambda=5, random_state=seed,
                                       **xgb_params())
        self.kind = kind

    def fit(self, X, y):
        self.m.fit(X, y)
        if self.kind == "xgboost":
            self.m.get_booster().set_param({"device": "cpu"})      # predict on host arrays, no device fallback
        return self

    def prob(self, X) -> np.ndarray:
        return self.m.predict_proba(X)[:, 1]


def _reg(seed: int = 0) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=30, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=10, random_state=seed, **xgb_params())


def _predict_reg(m: xgb.XGBRegressor, X) -> np.ndarray:
    m.get_booster().set_param({"device": "cpu"})
    return m.predict(X)


# ------------------------------------------------------------------------------------------------ learners
def s_learner(Xtr, ytr, wtr, Xva, kind="xgboost") -> np.ndarray:
    m = _Prob(kind).fit(np.column_stack([Xtr, wtr]), ytr)
    n = len(Xva)
    return m.prob(np.column_stack([Xva, np.ones(n)])) - m.prob(np.column_stack([Xva, np.zeros(n)]))


def t_learner(Xtr, ytr, wtr, Xva, kind="xgboost") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m1 = _Prob(kind).fit(Xtr[wtr == 1], ytr[wtr == 1])
    m0 = _Prob(kind).fit(Xtr[wtr == 0], ytr[wtr == 0])
    return m1.prob(Xva) - m0.prob(Xva), m0.prob(Xva), (m1, m0)


def x_learner(Xtr, ytr, wtr, Xva) -> np.ndarray:
    m1 = _Prob("xgboost").fit(Xtr[wtr == 1], ytr[wtr == 1])
    m0 = _Prob("xgboost").fit(Xtr[wtr == 0], ytr[wtr == 0])
    d1 = ytr[wtr == 1] - m0.prob(Xtr[wtr == 1])            # imputed effects for treated
    d0 = m1.prob(Xtr[wtr == 0]) - ytr[wtr == 0]            # imputed effects for controls
    t1 = _reg(1).fit(Xtr[wtr == 1], d1)
    t0 = _reg(2).fit(Xtr[wtr == 0], d0)
    return E_PROP * _predict_reg(t0, Xva) + (1 - E_PROP) * _predict_reg(t1, Xva)


def r_learner(Xtr, ytr, wtr, Xva, inner_folds: int = 3) -> np.ndarray:
    m_tr = np.zeros(len(Xtr))
    for a, b in KFold(inner_folds, shuffle=True, random_state=7).split(Xtr):
        m_tr[b] = _Prob("xgboost").fit(Xtr[a], ytr[a]).prob(Xtr[b])      # out-of-fold E[y|x]
    ry, rw = ytr - m_tr, wtr - E_PROP
    # tau minimises sum rw^2 (ry/rw - tau(x))^2 ; rw^2 is constant under 50/50 randomisation
    reg = _reg(3).fit(Xtr, ry / rw, sample_weight=rw ** 2)
    return _predict_reg(reg, Xva)


def cross_fit_cate(df: pd.DataFrame, cfg: dict | None = None) -> dict[str, np.ndarray]:
    """Per-visitor out-of-fold CATE for every learner + baseline booking propensity `p0_hat` (T-learner control model)."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.meta_learners")
    X = D.design_matrix(df)
    y, w = df.booked.to_numpy(float), df.variant.to_numpy(int)
    keys = ["s_xgboost", "t_xgboost", "t_catboost", "t_lightgbm", "x_xgboost", "r_xgboost"]
    out = {k: np.zeros(len(df)) for k in keys}
    out["p0_hat"] = np.zeros(len(df))
    for i, (tr, va) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=0).split(X)):
        Xtr, ytr, wtr, Xva = X[tr], y[tr], w[tr], X[va]
        out["s_xgboost"][va] = s_learner(Xtr, ytr, wtr, Xva)
        out["t_xgboost"][va], out["p0_hat"][va], _ = t_learner(Xtr, ytr, wtr, Xva)
        out["t_catboost"][va] = t_learner(Xtr, ytr, wtr, Xva, "catboost")[0]
        out["t_lightgbm"][va] = t_learner(Xtr, ytr, wtr, Xva, "lightgbm")[0]
        out["x_xgboost"][va] = x_learner(Xtr, ytr, wtr, Xva)
        out["r_xgboost"][va] = r_learner(Xtr, ytr, wtr, Xva)
        log.info("cross-fit fold %d/%d done", i + 1, cfg["causal_ml"]["cross_fit_folds"])
    return out


# ------------------------------------------------------------------------------------------------ evaluation
def qini_curve(y: np.ndarray, w: np.ndarray, tau: np.ndarray, n_points: int = 100) -> dict:
    """Qini curve on observed outcomes: Q(k) = Y_t(k) - Y_c(k) * N_t(k)/N_c(k), visitors ranked by tau desc.
    Values are scaled by 1/N (incremental bookings per visitor in the whole population)."""
    o = np.argsort(-tau, kind="stable")
    y, w = y[o], w[o]
    nt, nc = np.cumsum(w), np.cumsum(1 - w)
    yt, yc = np.cumsum(y * w), np.cumsum(y * (1 - w))
    q = (yt - yc * nt / np.maximum(nc, 1)) / len(y)
    frac = np.arange(1, len(y) + 1) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    frac0, q0 = np.r_[0, frac], np.r_[0, q]
    auuc = float(np.trapezoid(q0, frac0))
    qini_coef = float(auuc - 0.5 * q[-1])                        # area above the random-targeting diagonal
    return {"frac": frac[idx].tolist(), "qini": q[idx].tolist(), "random": (q[-1] * frac[idx]).tolist(),
            "auuc": auuc, "qini_coef": qini_coef}


def top_k_uplift(y, w, tau, k: float = 0.1) -> float:
    top = np.argsort(-tau)[: int(len(y) * k)]
    yt, wt = y[top], w[top]
    return float(yt[wt == 1].mean() - yt[wt == 0].mean())


def policy_value_topk(df: pd.DataFrame, tau: np.ndarray, ks=(0.2, 0.4, 0.6, 0.8, 1.0)) -> dict:
    """Expected booking rate if the top-k share (by tau) gets the intent message and the rest the standard engine.
    Truth (p0,p1) is used only to evaluate; IPW on observed outcomes is the model-free check."""
    o = np.argsort(-tau)
    p0, p1 = df.p0.to_numpy(), df.p1.to_numpy()
    y, w = df.booked.to_numpy(float), df.variant.to_numpy()
    res = {}
    for k in ks:
        pi = np.zeros(len(df), bool)
        pi[o[: int(len(df) * k)]] = True
        ipw = np.mean(np.where(pi, w * y, (1 - w) * y) / E_PROP)
        res[f"top_{int(k * 100)}pct"] = {"expected_cvr": float(np.where(pi, p1, p0).mean()), "ipw_cvr": float(ipw)}
    return res


def evaluate(df: pd.DataFrame, tau: np.ndarray) -> dict:
    y, w = df.booked.to_numpy(float), df.variant.to_numpy(int)
    q = qini_curve(y, w, tau)
    true = df.true_cate.to_numpy()
    return {"corr_true_cate": float(np.corrcoef(tau, true)[0, 1]),
            "spearman_true_cate": float(pd.Series(tau).corr(pd.Series(true), method="spearman")),
            "pehe": float(np.sqrt(np.mean((tau - true) ** 2))), "mean_tau_hat": float(tau.mean()),
            "mean_true_cate": float(true.mean()), "auuc": q["auuc"], "qini_coef": q["qini_coef"],
            "top_decile_uplift": top_k_uplift(y, w, tau, 0.1), "qini_curve": {k: q[k] for k in ("frac", "qini", "random")},
            "policy_value": policy_value_topk(df, tau)}


def run(df: pd.DataFrame, cfg: dict | None = None, cate: dict[str, np.ndarray] | None = None) -> dict:
    cfg = cfg or load_config()
    cate = cate or cross_fit_cate(df, cfg)
    out = {name: evaluate(df, tau) for name, tau in cate.items() if name != "p0_hat"}
    o = np.argsort(-df.true_cate.to_numpy())
    out["oracle_ranking"] = {"policy_value": policy_value_topk(df, df.true_cate.to_numpy()),
                             "auuc": qini_curve(df.booked.to_numpy(float), df.variant.to_numpy(int),
                                                df.true_cate.to_numpy())["auuc"]}
    out["p0_hat_corr_true_p0"] = float(np.corrcoef(cate["p0_hat"], df.p0)[0, 1])
    out["best_by_auuc"] = max((k for k in out if k.endswith(("xgboost", "catboost", "lightgbm"))),
                              key=lambda k: out[k]["auuc"])
    for k, v in out.items():
        if isinstance(v, dict) and "corr_true_cate" in v:
            log.info("%-11s corr=%.3f PEHE=%.4f AUUC=%.5f top-decile uplift=%.3f", k, v["corr_true_cate"], v["pehe"],
                     v["auuc"], v["top_decile_uplift"])
    return out
