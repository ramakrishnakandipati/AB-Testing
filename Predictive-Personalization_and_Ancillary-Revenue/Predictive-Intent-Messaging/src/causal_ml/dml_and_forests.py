"""Double Machine Learning (LinearDML) and CausalForestDML via EconML for the direct-booking CATE (tau_CVR) and the
ADR CATE (tau_ADR, fitted on bookers because ADR only exists for a booked session).

Randomisation is known (stratified 50/50), so the treatment model is the constant prior; the outcome nuisance is a
GPU XGBoost regressor.  CATE is returned on the probability scale, out-of-fold (outer K-fold, EconML cross-fits inside).
Only context features (src.domain.design_matrix) are used - never the simulator's ground-truth columns.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status, xgb_params  # noqa: E402

log = get_logger("causal_ml.dml")

OUTCOME = "booked"


# --------------------------------------------------------------------------------------------- evaluation helpers
def qini_curve(y: np.ndarray, w: np.ndarray, tau: np.ndarray, n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative incremental bookings (scaled to the full population) when targeting the top-k% by predicted tau."""
    order = np.argsort(-tau)
    y, w = y[order], w[order]
    cy1, cy0 = np.cumsum(y * w), np.cumsum(y * (1 - w))
    cn1, cn0 = np.cumsum(w), np.cumsum(1 - w)
    idx = np.unique(np.linspace(1, len(y), n_points).astype(int)) - 1
    gain = cy1[idx] - cy0[idx] * cn1[idx] / np.maximum(cn0[idx], 1)
    frac = (idx + 1) / len(y)
    return np.concatenate([[0.0], frac]), np.concatenate([[0.0], gain])


def auuc_normalised(y: np.ndarray, w: np.ndarray, tau: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting diagonal, divided by total incremental bookings."""
    frac, gain = qini_curve(y, w, tau)
    random = gain[-1] * frac
    return float(np.trapezoid(gain - random, frac) / max(abs(gain[-1]), 1e-9))


def top_decile_uplift(y: np.ndarray, w: np.ndarray, tau: np.ndarray, q: float = 0.1) -> dict:
    k = max(int(len(tau) * q), 1)
    top = np.argsort(-tau)[:k]
    yt, wt = y[top], w[top]
    t, c = yt[wt == 1].mean(), yt[wt == 0].mean()
    return {"treated_cvr": float(t), "control_cvr": float(c), "uplift_abs": float(t - c)}


def evaluate_cate(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    """Metrics per method: corr/PEHE vs true CATE (if present), AUUC, top-decile uplift, mean predicted ATE."""
    y, w = df[OUTCOME].to_numpy(float), df["variant"].to_numpy()
    true = df["true_cate"].to_numpy() if "true_cate" in df else None
    out = {}
    for name, tau in preds.items():
        m = {"mean_pred_ate": float(np.mean(tau)), "auuc_norm": auuc_normalised(y, w, tau),
             "top_decile": top_decile_uplift(y, w, tau)}
        if true is not None:
            m["corr_true_cate"] = float(np.corrcoef(tau, true)[0, 1])
            m["pehe"] = float(np.sqrt(np.mean((tau - true) ** 2)))
        out[name] = m
    if true is not None:
        out["_true_mean_cate"] = float(true.mean())
    return out


# ------------------------------------------------------------------------------------------------- model fitting
def _features(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = D.design_matrix(d).astype(np.float64)
    return X, (X - X.mean(0)) / (X.std(0) + 1e-6)


def _model_y(seed: int):
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, min_child_weight=50,
                            random_state=seed, **xgb_params())


def fit_cate(d: pd.DataFrame, cfg: dict | None = None, forest_max_train: int = 40000, n_trees: int = 300,
             seed: int = 0) -> dict[str, np.ndarray]:
    """Out-of-fold booking-probability CATE from LinearDML and CausalForestDML."""
    from econml.dml import CausalForestDML, LinearDML
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.dml")
    warnings.filterwarnings("ignore")
    X, Xs = _features(d)
    t, y = d["variant"].to_numpy(), d[OUTCOME].to_numpy().astype(float)
    k = cfg["causal_ml"]["cross_fit_folds"]
    rng = np.random.default_rng(seed)
    out = {"linear_dml": np.zeros(len(d)), "causal_forest": np.zeros(len(d))}
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        ldml = LinearDML(model_y=_model_y(seed + i), model_t=DummyClassifier(strategy="prior"),
                         discrete_treatment=True, cv=3, random_state=seed + i)
        ldml.fit(y[tr], t[tr], X=Xs[tr])
        out["linear_dml"][te] = np.ravel(ldml.effect(Xs[te]))
        sub = tr if len(tr) <= forest_max_train else rng.choice(tr, forest_max_train, replace=False)
        cf = CausalForestDML(model_y=_model_y(seed + i), model_t=DummyClassifier(strategy="prior"),
                             discrete_treatment=True, cv=3, n_estimators=n_trees, min_samples_leaf=60, max_depth=10,
                             max_samples=0.4, honest=True, random_state=seed + i, n_jobs=-1)
        cf.fit(y[sub], t[sub], X=X[sub])
        out["causal_forest"][te] = np.ravel(cf.effect(X[te]))
        log.info("DML fold %d/%d done", i + 1, k)
    return out


def _model_y_adr(seed: int):
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.08, subsample=0.8, min_child_weight=3,
                            random_state=seed, **xgb_params())


def _model_t_cls(seed: int):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, min_child_weight=20, random_state=seed,
                             **xgb_params())


def fit_adr_cate(d: pd.DataFrame, cfg: dict | None = None, seed: int = 0, n_trees: int = 200) -> dict[str, np.ndarray]:
    """Out-of-fold ADR CATE (USD per booking).  Fitted on booked sessions only (ADR is undefined otherwise); the
    treatment nuisance is learned because arm shares among bookers are no longer 50/50.  Predicted for every row."""
    from econml.dml import CausalForestDML, LinearDML
    cfg = cfg or load_config()
    warnings.filterwarnings("ignore")
    X, Xs = _features(d)
    t, adr, booked = d["variant"].to_numpy(), d["adr_usd"].to_numpy(float), d["booked"].to_numpy() == 1
    out = {"linear_dml_adr": np.zeros(len(d)), "causal_forest_adr": np.zeros(len(d))}
    for i, (tr, te) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=seed).split(X)):
        trb = tr[booked[tr]]
        ldml = LinearDML(model_y=_model_y_adr(seed + i), model_t=_model_t_cls(seed + i), discrete_treatment=True, cv=3,
                         random_state=seed + i)
        ldml.fit(adr[trb], t[trb], X=Xs[trb])
        out["linear_dml_adr"][te] = np.ravel(ldml.effect(Xs[te]))
        cf = CausalForestDML(model_y=_model_y_adr(seed + i), model_t=_model_t_cls(seed + i), discrete_treatment=True, cv=3,
                             n_estimators=n_trees, min_samples_leaf=15, max_depth=8, max_samples=0.5, honest=True,
                             random_state=seed + i, n_jobs=-1)
        cf.fit(adr[trb], t[trb], X=X[trb])
        out["causal_forest_adr"][te] = np.ravel(cf.effect(X[te]))
    return out


def evaluate_adr_cate(d: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    b = d.booked.to_numpy() == 1
    true = d.true_adr_cate.to_numpy() if "true_adr_cate" in d else None
    obs = d[b & (d.variant == 1)].adr_usd.mean() - d[b & (d.variant == 0)].adr_usd.mean()
    out = {"_observed_adr_delta": float(obs)}
    for k, tau in preds.items():
        m = {"mean_pred_adr_cate": float(tau.mean()), "mean_pred_adr_cate_bookers": float(tau[b].mean())}
        if true is not None:
            m["corr_true_adr_cate"] = float(np.corrcoef(tau, true)[0, 1])
            m["corr_true_adr_cate_bookers"] = float(np.corrcoef(tau[b], true[b])[0, 1])
        out[k] = m
    return out


def ate_inference(d: pd.DataFrame, seed: int = 0) -> dict:
    """Doubly-robust ATE with 95% CI from a single LinearDML fit on all data."""
    from econml.dml import LinearDML
    _, Xs = _features(d)
    m = LinearDML(model_y=_model_y(seed), model_t=DummyClassifier(strategy="prior"), discrete_treatment=True, cv=3,
                  random_state=seed)
    m.fit(d[OUTCOME].to_numpy(float), d["variant"].to_numpy(), X=Xs)
    lo, hi = m.ate_interval(Xs, alpha=0.05)
    return {"ate": float(m.ate(Xs)), "ci_low": float(lo), "ci_high": float(hi)}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.dml")
    d = df.reset_index(drop=True)
    log.info("LinearDML + CausalForestDML on booking (n=%d)", len(d))
    preds = fit_cate(d, cfg)
    out = {"ate": ate_inference(d), "metrics": evaluate_cate(d, preds)}
    adr_preds = fit_adr_cate(d, cfg)
    out["adr_metrics"] = evaluate_adr_cate(d, adr_preds)
    for k, m in out["adr_metrics"].items():
        if isinstance(m, dict):
            log.info("%s: mean ADR CATE $%.2f corr(true, bookers)=%.3f", k, m["mean_pred_adr_cate_bookers"],
                     m.get("corr_true_adr_cate_bookers", float("nan")))
    for name in preds:
        m = out["metrics"][name]
        log.info("%s: corr(true)=%.3f PEHE=%.4f AUUC=%.3f", name, m.get("corr_true_cate", float("nan")),
                 m.get("pehe", float("nan")), m["auuc_norm"])
    return out


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = run(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r, indent=1), f"{time.time() - t0:.0f}s")
