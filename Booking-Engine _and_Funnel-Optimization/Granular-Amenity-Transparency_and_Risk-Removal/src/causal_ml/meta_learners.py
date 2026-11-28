"""S/T/X/R meta-learners with GPU XGBoost (plus LightGBM and CatBoost-GPU base-learner variants)."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from src.utils.gpu_backend import catboost_params, lgbm_params, log_acceleration, xgb_params

_XGB = dict(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=20, reg_lambda=5.0)


def _clf(kind: str = "xgb"):
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, min_child_samples=40, reg_lambda=5.0, **lgbm_params())
    if kind == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=5, verbose=0,
                                  **catboost_params())
    return xgb.XGBClassifier(**_XGB, **xgb_params())


def _reg():
    return xgb.XGBRegressor(**_XGB, **xgb_params())


def _p1(model, X):
    return model.predict_proba(X)[:, 1]


class SLearner:
    name = "S-Learner"

    def __init__(self, base: str = "xgb"):
        self.base = base

    def fit(self, X, t, y):
        self.m = _clf(self.base).fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        one, zero = np.ones((len(X), 1)), np.zeros((len(X), 1))
        return _p1(self.m, np.hstack([X, one])) - _p1(self.m, np.hstack([X, zero]))


class TLearner:
    name = "T-Learner"

    def __init__(self, base: str = "xgb"):
        self.base = base
        if base != "xgb":
            self.name = f"T-Learner ({'LightGBM' if base == 'lgbm' else 'CatBoost-GPU'})"

    def fit(self, X, t, y):
        self.m0 = _clf(self.base).fit(X[t == 0], y[t == 0])
        self.m1 = _clf(self.base).fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return _p1(self.m1, X) - _p1(self.m0, X)


class XLearner:
    name = "X-Learner"

    def __init__(self, propensity: float = 0.5):
        self.e = propensity

    def fit(self, X, t, y):
        self.m0 = _clf().fit(X[t == 0], y[t == 0])
        self.m1 = _clf().fit(X[t == 1], y[t == 1])
        d1 = y[t == 1] - _p1(self.m0, X[t == 1])   # imputed effects, treated
        d0 = _p1(self.m1, X[t == 0]) - y[t == 0]   # imputed effects, control
        self.tau1 = _reg().fit(X[t == 1], d1)
        self.tau0 = _reg().fit(X[t == 0], d0)
        return self

    def predict(self, X):
        return self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)


class RLearner:
    """Robinson residual-on-residual with cross-fitted outcome model and known randomisation propensity."""
    name = "R-Learner"

    def __init__(self, propensity: float = 0.5, folds: int = 3, seed: int = 0):
        self.e, self.folds, self.seed = propensity, folds, seed

    def fit(self, X, t, y):
        m = np.zeros(len(y))
        for tr, te in StratifiedKFold(self.folds, shuffle=True, random_state=self.seed).split(X, y):
            m[te] = _p1(_clf().fit(X[tr], y[tr]), X[te])
        tr_ = t - self.e
        pseudo = (y - m) / np.where(np.abs(tr_) < 1e-6, 1e-6, tr_)
        self.tau = _reg().fit(X, pseudo, sample_weight=tr_ ** 2)
        return self

    def predict(self, X):
        return self.tau.predict(X)


def all_meta_learners():
    log_acceleration("meta_learners")
    return [SLearner(), TLearner(), XLearner(), RLearner(), TLearner("lgbm"), TLearner("catboost")]
