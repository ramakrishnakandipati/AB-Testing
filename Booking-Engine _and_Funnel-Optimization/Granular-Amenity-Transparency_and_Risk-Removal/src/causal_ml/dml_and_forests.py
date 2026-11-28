"""Double Machine Learning (EconML): LinearDML and CausalForestDML for individualised CATE."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from src.utils.gpu_backend import log_acceleration, xgb_params


def _nuisance_y():
    return xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, min_child_weight=20,
                            reg_lambda=5.0, **xgb_params())


def _nuisance_t():
    return xgb.XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, **xgb_params())


class LinearDMLModel:
    name = "LinearDML"

    def fit(self, X, t, y):
        from econml.dml import LinearDML
        log_acceleration("dml")
        self.m = LinearDML(model_y=_nuisance_y(), model_t=_nuisance_t(), discrete_treatment=True, cv=3,
                           random_state=0)
        self.m.fit(y, t, X=X)
        return self

    def predict(self, X):
        return np.asarray(self.m.effect(X)).ravel()

    def inference(self, X, alpha: float = 0.05):
        lo, hi = self.m.effect_interval(X, alpha=alpha)
        return np.asarray(lo).ravel(), np.asarray(hi).ravel()


class CausalForestDMLModel:
    name = "CausalForestDML"

    def __init__(self, n_estimators: int = 200, min_samples_leaf: int = 100):
        self.n, self.leaf = n_estimators, min_samples_leaf

    def fit(self, X, t, y):
        from econml.dml import CausalForestDML
        log_acceleration("causal_forest")
        self.m = CausalForestDML(model_y=_nuisance_y(), model_t=_nuisance_t(), discrete_treatment=True, cv=3,
                                 n_estimators=self.n, min_samples_leaf=self.leaf, max_samples=0.25,
                                 random_state=0, n_jobs=-1)
        self.m.fit(y, t, X=X)
        return self

    def predict(self, X):
        return np.asarray(self.m.effect(X)).ravel()
