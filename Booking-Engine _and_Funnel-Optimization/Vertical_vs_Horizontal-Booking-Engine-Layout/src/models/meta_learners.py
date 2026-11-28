"""S/T/X/R/DR meta-learners on GPU-capable gradient boosting (XGBoost / LightGBM / CatBoost).

All learners expose  fit(X, T, Y) -> self  and  predict(X) -> CATE on the probability scale.
Outcome nuisance models are classifiers (binary conversion); pseudo-outcome stages are regressors.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from src.utils.gpu_utils import catboost_params, lgbm_params, xgb_params

log = logging.getLogger("meta")
BACKENDS = ("xgb", "lgbm", "catboost")


class _Model:
    """Thin wrapper: classifier or regressor, GPU first, silent CPU fallback."""

    def __init__(self, backend: str, kind: str, hp: dict, seed: int):
        self.backend, self.kind, self.hp, self.seed = backend, kind, hp, seed
        self.m = self._build(gpu=True)

    def _build(self, gpu: bool):
        hp, s = self.hp, self.seed
        n, d, lr = hp["n_estimators"], hp["max_depth"], hp["learning_rate"]
        clf = self.kind == "clf"
        if self.backend == "xgb":
            import xgboost as xgb
            kw = xgb_params(n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=5 if clf else 20, reg_lambda=5.0, random_state=s)
            if not gpu:
                kw["device"] = "cpu"
            return xgb.XGBClassifier(**kw) if clf else xgb.XGBRegressor(**kw)
        if self.backend == "lgbm":
            import lightgbm as lgb
            kw = lgbm_params(n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, min_child_samples=20 if clf else 50, reg_lambda=5.0,
                             num_leaves=2 ** d, random_state=s)
            return lgb.LGBMClassifier(**kw) if clf else lgb.LGBMRegressor(**kw)
        if self.backend == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor
            kw = catboost_params(iterations=n, depth=d, learning_rate=lr, l2_leaf_reg=5.0, random_seed=s)
            if not gpu:
                kw["task_type"] = "CPU"
            return CatBoostClassifier(**kw) if clf else CatBoostRegressor(**kw)
        raise ValueError(self.backend)

    def fit(self, X, y, w=None):
        X = np.asarray(X, dtype=np.float32)
        try:
            self.m.fit(X, y, sample_weight=w)
        except Exception as e:  # GPU failure -> CPU
            log.warning("%s GPU fit failed (%s); retrying on CPU", self.backend, str(e)[:80])
            self.m = self._build(gpu=False)
            self.m.fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.kind == "clf":
            return self.m.predict_proba(X)[:, 1]
        return np.asarray(self.m.predict(X), dtype=float)


class BaseMeta:
    name = "base"

    def __init__(self, backend: str = "xgb", hp: dict | None = None, seed: int = 0, n_folds: int = 3,
                 propensity: float | None = None):
        self.backend, self.seed, self.n_folds = backend, seed, n_folds
        self.hp = hp or dict(n_estimators=200, max_depth=3, learning_rate=0.05)
        self.propensity = propensity            # known randomisation prob; None -> estimate

    def _clf(self):
        return _Model(self.backend, "clf", self.hp, self.seed)

    def _reg(self):
        # pseudo-outcome stages are extremely noisy (~0.2% base rate) -> heavily shrunk final-stage learner
        hp = dict(self.hp, n_estimators=max(40, self.hp["n_estimators"] // 4),
                  max_depth=max(1, self.hp["max_depth"] - 1), learning_rate=self.hp["learning_rate"] * 0.4)
        return _Model(self.backend, "reg", hp, self.seed)

    def _prop(self, X, T):
        if self.propensity is not None:
            return np.full(len(T), self.propensity)
        return np.clip(self._clf().fit(X, T).predict(X), 0.05, 0.95)

    def _oof(self, X, T, Y):
        """Cross-fitted out-of-fold mu0, mu1, e (stratified on Y*2+T so rare events appear in each fold)."""
        n = len(Y)
        mu0, mu1, e, m = (np.zeros(n) for _ in range(4))
        strat = (Y * 2 + T).astype(int)
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        for tr, te in skf.split(X, strat):
            Xt, Tt, Yt = X[tr], T[tr], Y[tr]
            mu0[te] = self._clf().fit(Xt[Tt == 0], Yt[Tt == 0]).predict(X[te])
            mu1[te] = self._clf().fit(Xt[Tt == 1], Yt[Tt == 1]).predict(X[te])
            m[te] = self._clf().fit(Xt, Yt).predict(X[te])
            e[te] = self.propensity if self.propensity is not None else \
                np.clip(self._clf().fit(Xt, Tt).predict(X[te]), 0.05, 0.95)
        return mu0, mu1, e, m


class SLearner(BaseMeta):
    name = "S-Learner"

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X), np.asarray(T), np.asarray(Y)
        self.m = self._clf().fit(np.column_stack([X, T]), Y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        one, zero = np.ones((len(X), 1)), np.zeros((len(X), 1))
        return self.m.predict(np.hstack([X, one])) - self.m.predict(np.hstack([X, zero]))


class TLearner(BaseMeta):
    name = "T-Learner"

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X), np.asarray(T), np.asarray(Y)
        self.m0 = self._clf().fit(X[T == 0], Y[T == 0])
        self.m1 = self._clf().fit(X[T == 1], Y[T == 1])
        return self

    def predict(self, X):
        return self.m1.predict(X) - self.m0.predict(X)


class XLearner(BaseMeta):
    name = "X-Learner"

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X), np.asarray(T), np.asarray(Y)
        X0, X1, Y0, Y1 = X[T == 0], X[T == 1], Y[T == 0], Y[T == 1]
        self.m0 = self._clf().fit(X0, Y0)
        self.m1 = self._clf().fit(X1, Y1)
        d1 = Y1 - self.m0.predict(X1)           # imputed effects for treated
        d0 = self.m1.predict(X0) - Y0           # imputed effects for controls
        self.t1 = self._reg().fit(X1, d1)
        self.t0 = self._reg().fit(X0, d0)
        self.g = self.propensity if self.propensity is not None else float(T.mean())
        self.prop_model = None if self.propensity is not None else self._clf().fit(X, T)
        return self

    def predict(self, X):
        g = self.g if self.prop_model is None else np.clip(self.prop_model.predict(X), 0.05, 0.95)
        return g * self.t0.predict(X) + (1 - g) * self.t1.predict(X)


class RLearner(BaseMeta):
    name = "R-Learner"

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X), np.asarray(T), np.asarray(Y)
        _, _, e, m = self._oof(X, T, Y)
        ry, rt = Y - m, T - e
        rt = np.where(np.abs(rt) < 0.05, 0.05 * np.sign(rt + 1e-12), rt)
        self.m = self._reg().fit(X, ry / rt, w=rt**2)       # Robinson transformation
        return self

    def predict(self, X):
        return self.m.predict(X)


class DRLearner(BaseMeta):
    name = "DR-Learner"

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X), np.asarray(T), np.asarray(Y)
        mu0, mu1, e, _ = self._oof(X, T, Y)
        pseudo = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
        self.pseudo_ate = float(pseudo.mean())
        self.m = self._reg().fit(X, pseudo)
        return self

    def predict(self, X):
        return self.m.predict(X)


LEARNERS = {"S": SLearner, "T": TLearner, "X": XLearner, "R": RLearner, "DR": DRLearner}


def build_learner(kind: str, backend: str, cfg: dict, seed: int, propensity: float | None):
    lc = cfg["learners"]
    hp = dict(n_estimators=lc["n_estimators"], max_depth=lc["max_depth"], learning_rate=lc["learning_rate"])
    return LEARNERS[kind](backend=backend, hp=hp, seed=seed, n_folds=lc["n_folds"], propensity=propensity)
