"""Causal Forest (EconML CausalForestDML, GPU nuisance models) and IPW / AIPW ATE & ATT estimators."""
from __future__ import annotations

import logging

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold

from src.models.meta_learners import _Model

log = logging.getLogger("forest")


# ----------------------------------------------------------------------------------------
# IPW / AIPW
# ----------------------------------------------------------------------------------------
def _crossfit_outcomes(X, T, Y, backend="xgb", hp=None, seed=0, n_folds=3, propensity=None):
    hp = hp or dict(n_estimators=200, max_depth=3, learning_rate=0.05)
    n = len(Y)
    mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, (Y * 2 + T).astype(int)):
        mu0[te] = _Model(backend, "clf", hp, seed).fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0]).predict(X[te])
        mu1[te] = _Model(backend, "clf", hp, seed).fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1]).predict(X[te])
        e[te] = propensity if propensity is not None else \
            np.clip(_Model(backend, "clf", hp, seed).fit(X[tr], T[tr]).predict(X[te]), 0.05, 0.95)
    return mu0, mu1, e


def _summ(name, est, psi, alpha=0.05, extra=None):
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    z = stats.norm.ppf(1 - alpha / 2)
    out = dict(estimator=name, estimate=float(est), se=se, ci_low=float(est - z * se), ci_high=float(est + z * se),
               p_value=float(2 * (1 - stats.norm.cdf(abs(est / se)))) if se > 0 else np.nan)
    out.update(extra or {})
    return out


def ipw_aipw(X, T, Y, backend="xgb", seed=0, propensity=None, alpha=0.05) -> dict:
    X, T, Y = np.asarray(X, np.float32), np.asarray(T), np.asarray(Y, float)
    mu0, mu1, e = _crossfit_outcomes(X, T, Y, backend, seed=seed, propensity=propensity)
    psi_ipw = T * Y / e - (1 - T) * Y / (1 - e)
    psi_dr = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
    ate_ipw = psi_ipw.mean()
    ate_dr = psi_dr.mean()
    # ATT (doubly robust): E[Y1 - Y0 | T=1]
    pt = T.mean()
    att_psi = (T * (Y - mu0) - (1 - T) * (e / (1 - e)) * (Y - mu0)) / pt
    att = att_psi.mean()
    base = Y[T == 0].mean()
    return dict(
        ipw_ate=_summ("IPW-ATE", ate_ipw, psi_ipw, alpha),
        aipw_ate=_summ("AIPW-ATE", ate_dr, psi_dr, alpha, dict(rel_lift=float(ate_dr / base) if base > 0 else None)),
        aipw_att=_summ("AIPW-ATT", att, att_psi - att + att, alpha),
        dr_scores=psi_dr,
    )


# ----------------------------------------------------------------------------------------
# Causal forest
# ----------------------------------------------------------------------------------------
class CausalForest:
    """EconML CausalForestDML (honest GRF, DML orthogonalisation). Nuisance models: GPU XGBoost.
    Falls back to a DR-pseudo-outcome ExtraTrees forest if EconML is unavailable.
    """

    name = "CausalForestDML"

    def __init__(self, cfg: dict, seed: int = 0, propensity: float | None = 0.5, n_estimators: int = 400):
        self.cfg, self.seed, self.propensity, self.n_estimators = cfg, seed, propensity, n_estimators
        self.backend = None

    def fit(self, X, T, Y):
        X, T, Y = np.asarray(X, np.float32), np.asarray(T), np.asarray(Y, float)
        try:
            import xgboost as xgb
            from econml.dml import CausalForestDML
            from src.utils.gpu_utils import xgb_params

            my = xgb.XGBRegressor(**xgb_params(n_estimators=150, max_depth=3, learning_rate=0.05,
                                               min_child_weight=10, reg_lambda=5.0, random_state=self.seed))
            mt = xgb.XGBClassifier(**xgb_params(n_estimators=60, max_depth=2, learning_rate=0.05, random_state=self.seed))
            self.m = CausalForestDML(model_y=my, model_t=mt, discrete_treatment=True, n_estimators=self.n_estimators,
                                     min_samples_leaf=400, max_depth=6, max_samples=0.4, cv=3,
                                     random_state=self.seed, n_jobs=-1)
            self.m.fit(Y, T, X=X)
            self.backend = "econml"
        except Exception as e:  # pragma: no cover
            log.warning("EconML CausalForestDML unavailable (%s) -> DR ExtraTrees forest", str(e)[:100])
            mu0, mu1, ehat = _crossfit_outcomes(X, T, Y, seed=self.seed, propensity=self.propensity)
            pseudo = mu1 - mu0 + T * (Y - mu1) / ehat - (1 - T) * (Y - mu0) / (1 - ehat)
            self.m = ExtraTreesRegressor(300, min_samples_leaf=400, max_features=0.5, n_jobs=-1,
                                         random_state=self.seed).fit(X, pseudo)
            self.backend = "dr-extratrees"
        return self

    def predict(self, X):
        X = np.asarray(X, np.float32)
        if self.backend == "econml":
            return np.asarray(self.m.effect(X)).ravel()
        return self.m.predict(X)

    def predict_interval(self, X, alpha=0.05):
        if self.backend != "econml":
            p = self.predict(X)
            return p, p, p
        X = np.asarray(X, np.float32)
        lo, hi = self.m.effect_interval(X, alpha=alpha)
        return self.predict(X), np.asarray(lo).ravel(), np.asarray(hi).ravel()
