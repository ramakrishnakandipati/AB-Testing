"""Stage 6b - Double Machine Learning for the primary outcome (repeat stay / email conversion) with EconML.

  * LinearDML      - CATE linear in the (standardised) CRM features after orthogonalisation; gives an ATE with a valid CI.
  * CausalForestDML - honest generalised random forest on the orthogonalised residuals (non-linear CATE).

Nuisances: outcome model = XGBoost (CPU, shallow); treatment model = the known constant propensity (randomised 50/50), via
a prior-only classifier.  CATEs are CROSS-FITTED across guests; each fold model trains on at most `dml_max_n` rows (the causal
forest does not scale linearly), and scores every held-out guest.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.dml_and_forests")


def _y_model(seed: int):
    return xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                            tree_method="hist", device="cpu", n_jobs=8, random_state=seed)


def _make(kind: str, seed: int):
    from econml.dml import CausalForestDML, LinearDML
    common = dict(model_y=_y_model(seed), model_t=DummyClassifier(strategy="prior"), discrete_treatment=True, random_state=seed)
    if kind == "linear":
        return LinearDML(cv=3, **common)
    return CausalForestDML(n_estimators=160, min_samples_leaf=25, max_samples=0.4, cv=2, n_jobs=8, **common)


def cross_fit_dml(kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int, max_n: int, seed: int) -> np.ndarray:
    tau = np.zeros(len(X))
    rng = np.random.default_rng(seed)
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        if len(tr) > max_n:
            tr = rng.choice(tr, max_n, replace=False)
        est = _make(kind, seed + k)
        est.fit(y[tr], w[tr].astype(int), X=X[tr])
        tau[te] = np.asarray(est.effect(X[te])).ravel()
    return tau


def linear_ate(X: np.ndarray, y: np.ndarray, w: np.ndarray, max_n: int, seed: int) -> dict:
    ix = np.random.default_rng(seed).choice(len(X), min(len(X), max_n * 2), replace=False)
    est = _make("linear", seed)
    est.fit(y[ix], w[ix].astype(int), X=X[ix])
    inf = est.ate_inference(X[ix])
    lo, hi = inf.conf_int_mean()
    return {"ate": float(np.ravel(inf.mean_point)[0]), "ci95": [float(np.ravel(lo)[0]), float(np.ravel(hi)[0])],
            "p_value": float(np.ravel(inf.pvalue())[0]), "n": int(len(ix))}


def forest_importance(X: np.ndarray, y: np.ndarray, w: np.ndarray, cols: list[str], max_n: int, seed: int) -> list[dict]:
    ix = np.random.default_rng(seed + 1).choice(len(X), min(len(X), max_n), replace=False)
    est = _make("forest", seed)
    est.fit(y[ix], w[ix].astype(int), X=X[ix])
    imp = np.asarray(est.feature_importances_)
    order = np.argsort(-imp)[:8]
    return [{"feature": cols[i], "importance": float(imp[i])} for i in order]


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    store = store or ML.cross_fit_cate(df, cfg)
    seed, max_n = cfg["experiment"]["seed"], cfg["causal_ml"]["dml_max_n"]
    res: dict = {"tiers": {}}
    for tier, s in store.items():
        blk: dict = {}
        for kind, name, folds in (("linear", "dml_linear", 3), ("forest", "dml_forest", 2)):
            t0 = time.time()
            s["tau"][name] = cross_fit_dml(kind, s["X"], s["y"], s["w"], folds, max_n, seed)
            blk[name] = {**ML.evaluate(s["tau"][name], s["y"], s["w"], s["true_cate"]), "time_s": time.time() - t0}
            log.info("%s %s %.1fs", tier, name, time.time() - t0)
        blk["linear_dml_ate"] = linear_ate(s["X"], s["y"], s["w"], max_n, seed)
        try:
            blk["forest_top_features"] = forest_importance(s["X"], s["y"], s["w"], s["cols"], max_n, seed)
        except Exception as e:                                                      # pragma: no cover
            blk["forest_top_features"] = [{"error": str(e)}]
        blk["ate_observed"] = float(s["y"][s["w"] == 1].mean() - s["y"][s["w"] == 0].mean())
        res["tiers"][tier] = blk
    return res
