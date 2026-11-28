"""Double Machine Learning (LinearDML) and CausalForestDML via EconML, GPU XGBoost nuisances."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_ml.meta_learners import build_features, evaluate_all  # noqa: E402
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status, xgb_params  # noqa: E402

log = get_logger("causal_ml.dml")


def _nuisances(seed: int):
    import xgboost as xgb
    my = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                          random_state=seed, **xgb_params())
    mt = xgb.XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, random_state=seed, **xgb_params())
    return my, mt


def fit_predict(df: pd.DataFrame, cfg: dict | None = None, outcome: str = "registration_started",
                forest_max_train: int = 40000, n_trees: int = 300, seed: int = 0) -> dict[str, np.ndarray]:
    """Out-of-fold CATE from LinearDML and CausalForestDML (outer K-fold, EconML inner cross-fitting)."""
    from econml.dml import CausalForestDML, LinearDML
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.dml")
    warnings.filterwarnings("ignore")
    X, _ = build_features(df)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd                       # standardised for the linear CATE head
    t, y = df["variant"].to_numpy(), df[outcome].to_numpy().astype(float)
    k = cfg["causal_ml"]["cross_fit_folds"]
    rng = np.random.default_rng(seed)
    out = {"linear_dml": np.zeros(len(df)), "causal_forest": np.zeros(len(df))}
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        my, mt = _nuisances(seed + i)
        ldml = LinearDML(model_y=my, model_t=mt, discrete_treatment=True, cv=3, random_state=seed + i)
        ldml.fit(y[tr], t[tr], X=Xs[tr])
        out["linear_dml"][te] = np.ravel(ldml.effect(Xs[te]))
        sub = tr if len(tr) <= forest_max_train else rng.choice(tr, forest_max_train, replace=False)
        my, mt = _nuisances(seed + i)
        cf = CausalForestDML(model_y=my, model_t=mt, discrete_treatment=True, cv=3, n_estimators=n_trees,
                             min_samples_leaf=40, max_depth=10, max_samples=0.4, honest=True,
                             random_state=seed + i, n_jobs=-1)
        cf.fit(y[sub], t[sub], X=X[sub])
        out["causal_forest"][te] = np.ravel(cf.effect(X[te]))
        log.info("DML fold %d/%d done", i + 1, k)
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log.info("LinearDML + CausalForestDML on registration_started")
    res = evaluate_all(df, fit_predict(df, cfg), "registration_started")
    return {"registration_started": res}


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r["registration_started"]["metrics"], indent=1), f"{time.time() - t0:.0f}s")
