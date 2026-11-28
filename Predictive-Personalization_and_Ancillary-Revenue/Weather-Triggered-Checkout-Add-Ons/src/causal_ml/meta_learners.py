"""S/T/X/R meta-learners (GPU XGBoost; CatBoost GPU / LightGBM selectable), cross-fitted, for the AOV CATE.

Also hosts shared helpers reused by dml_and_forests / deep_uplift / the API:
``build_features``, ``evaluate_all`` (RMSE / rank-corr / Qini / policy value), ``fit_final_model``,
``predict_cate``.  Outcome = total_order_value_usd on completed orders; the generator's ``true_cate_aov``
is the ground truth used only for evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import (catboost_params, get_logger, lightgbm_params,  # noqa: E402
                                   load_config, log_acceleration_status, xgb_params)
from src.utils.metrics import PRIMARY, completed_orders  # noqa: E402

log = get_logger("causal_ml.meta_learners")
_trapz = getattr(np, "trapezoid", None) or np.trapz

NUMERIC = ["length_of_stay_nights", "base_room_cart_usd", "lead_time_days", "historical_ancillary_spend_usd",
           "pre_checkout_browse_score", "precipitation_prob", "temp_high_f", "uv_index"]
DEFAULTS = {"property_type": D.PROPERTIES[0], "guest_segment": D.SEGMENTS[0], "forecast_condition": D.CONDITIONS[0],
            "length_of_stay_nights": 3, "base_room_cart_usd": 254.0, "lead_time_days": 14,
            "historical_ancillary_spend_usd": 40.0, "pre_checkout_browse_score": 0.5, "precipitation_prob": 0.1,
            "temp_high_f": 78.0, "uv_index": 7}
MODEL_PATH = ROOT / "outputs" / "models" / "cate_model.joblib"


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Deterministic encoding: one-hot over fixed levels (weather, property, segment) + numeric covariates."""
    cols, names = [], []
    for col, levels, tag in (("forecast_condition", D.CONDITIONS, "wx"), ("property_type", D.PROPERTIES, "prop"),
                             ("guest_segment", D.SEGMENTS, "seg")):
        for lv in levels:
            cols.append((df[col] == lv).to_numpy(np.float32)); names.append(f"{tag}={lv}")
    for c in NUMERIC:
        cols.append(df[c].to_numpy(np.float32)); names.append(c)
    return np.column_stack(cols).astype(np.float32), names


def make_reg(base: str = "xgboost", seed: int = 0, n: int = 200, depth: int = 4, lr: float = 0.05):
    if base == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, min_child_samples=100, random_state=seed, **lightgbm_params())
    if base == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=n, depth=depth, learning_rate=lr + 0.03, random_seed=seed, verbose=0,
                                 **catboost_params())
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=50, random_state=seed, **xgb_params())


def _fit_predict_fold(Xtr, ttr, ytr, Xte, base, seed):
    """Fit S/T/X/R on the training fold and return CATE for the test fold."""
    e = float(ttr.mean())
    out = {}
    s = make_reg(base, seed, n=300).fit(np.column_stack([Xtr, ttr]), ytr)
    out["s"] = s.predict(np.column_stack([Xte, np.ones(len(Xte))])) - s.predict(np.column_stack([Xte, np.zeros(len(Xte))]))
    m0 = make_reg(base, seed).fit(Xtr[ttr == 0], ytr[ttr == 0])
    m1 = make_reg(base, seed).fit(Xtr[ttr == 1], ytr[ttr == 1])
    out["t"] = m1.predict(Xte) - m0.predict(Xte)
    d1 = ytr[ttr == 1] - m0.predict(Xtr[ttr == 1])
    d0 = m1.predict(Xtr[ttr == 0]) - ytr[ttr == 0]
    t1 = make_reg(base, seed, n=120, depth=3).fit(Xtr[ttr == 1], d1)
    t0 = make_reg(base, seed, n=120, depth=3).fit(Xtr[ttr == 0], d0)
    out["x"] = e * t0.predict(Xte) + (1 - e) * t1.predict(Xte)
    m_hat = np.zeros(len(Xtr))
    for a, b in KFold(3, shuffle=True, random_state=seed).split(Xtr):
        m_hat[b] = make_reg(base, seed).fit(Xtr[a], ytr[a]).predict(Xtr[b])
    resid_t = ttr - e
    r = make_reg(base, seed, n=120, depth=3)
    r.fit(Xtr, (ytr - m_hat) / resid_t, sample_weight=resid_t ** 2)
    out["r"] = r.predict(Xte)
    return out


def fit_predict(d: pd.DataFrame, cfg: dict | None = None, base: str = "xgboost", seed: int = 0) -> dict[str, np.ndarray]:
    """Cross-fitted (out-of-fold) AOV-CATE predictions for S/T/X/R learners on completed orders ``d``."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.meta_learners")
    X, _ = build_features(d)
    t, y = d["variant"].to_numpy(), d[PRIMARY].to_numpy()
    preds = {n: np.zeros(len(d)) for n in "stxr"}
    for i, (tr, te) in enumerate(KFold(cfg["causal_ml"]["cross_fit_folds"], shuffle=True, random_state=seed).split(X)):
        fold = _fit_predict_fold(X[tr], t[tr], y[tr], X[te], base, seed + i)
        for n in preds:
            preds[n][te] = fold[n]
    return preds


# --------------------------------------------------------------------------- evaluation
def qini_curve(tau: np.ndarray, t: np.ndarray, y: np.ndarray, n_points: int = 50) -> dict:
    """Cumulative incremental revenue when treating the top-k% by predicted CATE (observed data)."""
    order = np.argsort(-tau)
    t_o, y_o = t[order], y[order]
    ct, cc = np.cumsum(t_o), np.cumsum(1 - t_o)
    yt, yc = np.cumsum(y_o * t_o), np.cumsum(y_o * (1 - t_o))
    with np.errstate(divide="ignore", invalid="ignore"):
        uplift = np.where(ct > 0, yt / ct, 0) - np.where(cc > 0, yc / cc, 0)
    q = uplift * (ct + cc)
    idx = np.unique(np.linspace(0, len(tau) - 1, n_points).astype(int))
    x, qy = (idx + 1) / len(tau), q[idx]
    auuc = float(_trapz(np.r_[0, qy], np.r_[0, x]))
    random = float(_trapz(np.r_[0, qy[-1] * x], np.r_[0, x]))
    return {"x": x.tolist(), "y": qy.tolist(), "auuc": auuc, "qini_coefficient": auuc - random}


def _group_table(d, tau, truth, col):
    g = pd.DataFrame({"g": d[col].to_numpy(), "pred": tau, "true": truth}).groupby("g").mean().reset_index()
    return [{"group": str(a), "pred_cate": float(b), "true_cate": float(c)} for a, b, c in g.itertuples(index=False)]


def evaluate_all(d: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    truth = d["true_cate_aov"].to_numpy()
    t, y = d["variant"].to_numpy(), d[PRIMARY].to_numpy()
    metrics, qini, by_w, by_p, by_s = {}, {}, {}, {}, {}
    for name, tau in preds.items():
        tau = np.asarray(tau, dtype=float)
        q = qini_curve(tau, t, y)
        qini[name] = {"x": q["x"], "y": q["y"]}
        # policy value: treat (use weather engine) only where predicted CATE > 0; true value = mean truth where treated
        treat = tau > 0
        metrics[name] = {"rmse_vs_true_cate": float(np.sqrt(np.mean((tau - truth) ** 2))),
                         "rank_corr_vs_true_cate": float(spearmanr(tau, truth)[0]),
                         "mean_cate": float(tau.mean()), "auuc": q["auuc"], "qini_coefficient": q["qini_coefficient"],
                         "policy_value_usd": float(np.where(treat, truth, 0).mean()),
                         "pct_treated": float(treat.mean())}
        by_w[name] = _group_table(d, tau, truth, "forecast_condition")
        by_p[name] = _group_table(d, tau, truth, "property_type")
        by_s[name] = _group_table(d, tau, truth, "guest_segment")
    oracle = qini_curve(truth, t, y)
    qini["oracle(true_cate)"] = {"x": oracle["x"], "y": oracle["y"]}
    return {"true_ate": float(truth.mean()), "baseline_rmse_constant_ate": float(np.sqrt(np.mean((truth - truth.mean()) ** 2))),
            "oracle_qini_coefficient": oracle["qini_coefficient"], "oracle_policy_value_usd": float(np.maximum(truth, 0).mean()),
            "metrics": metrics, "plot_data": {"qini": qini, "cate_by_weather": by_w, "cate_by_property": by_p,
                                              "cate_by_segment": by_s}}


def run(df: pd.DataFrame, cfg: dict | None = None, base: str = "xgboost") -> dict:
    cfg = cfg or load_config()
    d = completed_orders(df).reset_index(drop=True)
    log.info("Meta-learners (%s) on AOV, n=%d completed orders", base, len(d))
    return {"base_learner": base, "aov": evaluate_all(d, fit_predict(d, cfg, base))}


# --------------------------------------------------------------------------- final model / serving
def fit_final_model(df: pd.DataFrame, cfg: dict | None = None, path: Path | str = MODEL_PATH) -> dict:
    """Fit an XGBoost X-learner on all completed orders and persist it (CPU-predict ready) for the API."""
    log_acceleration_status("causal_ml.meta_learners")
    d = completed_orders(df)
    X, names = build_features(d)
    t, y = d["variant"].to_numpy(), d[PRIMARY].to_numpy()
    e = float(t.mean())
    m0 = make_reg("xgboost").fit(X[t == 0], y[t == 0])
    m1 = make_reg("xgboost").fit(X[t == 1], y[t == 1])
    tau1 = make_reg("xgboost", n=120, depth=3).fit(X[t == 1], y[t == 1] - m0.predict(X[t == 1]))
    tau0 = make_reg("xgboost", n=120, depth=3).fit(X[t == 0], m1.predict(X[t == 0]) - y[t == 0])
    for m in (m0, m1, tau0, tau1):
        m.set_params(device="cpu")
    bundle = {"type": "x_learner_xgboost", "outcome": PRIMARY, "propensity": e, "feature_names": names,
              "tau0": tau0, "tau1": tau1, "mu0": m0, "mu1": m1}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    log.info("Saved CATE model -> %s", path)
    return bundle


def load_model(path: Path | str = MODEL_PATH) -> dict:
    b = joblib.load(path)
    for k in ("tau0", "tau1", "mu0", "mu1"):
        b[k].set_params(n_jobs=1)
    return b


def predict_cate(bundle: dict, records: list[dict]) -> list[float]:
    """Predicted AOV uplift ($) of the weather-triggered engine vs the static menu for each record."""
    df = pd.DataFrame([{**DEFAULTS, **r} for r in records])
    X, _ = build_features(df)
    e = bundle["propensity"]
    tau = e * bundle["tau0"].predict(X) + (1 - e) * bundle["tau1"].predict(X)
    return [float(v) for v in tau]


if __name__ == "__main__":
    import json
    d = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    r = run(d)
    print(json.dumps(r["aov"]["metrics"], indent=1))
    fit_final_model(d)
