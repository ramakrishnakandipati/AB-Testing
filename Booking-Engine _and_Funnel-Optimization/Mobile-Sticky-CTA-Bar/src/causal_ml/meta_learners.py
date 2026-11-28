"""S/T/X/R meta-learners (GPU XGBoost; CatBoost GPU / LightGBM selectable), cross-fitted.

Also hosts shared helpers reused by dml_and_forests / deep_uplift / the API:
``build_features``, ``evaluate_all`` (RMSE/rank-corr/sign/Qini), ``fit_final_model``,
``predict_cate`` and ``recommend_arm``.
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

from src.utils.gpu_backend import (catboost_params, get_logger, lightgbm_params,  # noqa: E402
                                   load_config, log_acceleration_status, xgb_params)

log = get_logger("causal_ml.meta_learners")
_trapz = getattr(np, "trapezoid", None) or np.trapz

SEGMENTS = ["Individual Vacation Rental Host", "Multi-Property Manager", "Boutique Hotelier",
            "B&B / Guesthouse Owner", "First-Time Host"]
SOURCES = ["Paid Search Partner Ads", "Organic SEO", "Retargeting", "Email Referral"]
NUMERIC = ["viewport_height_px", "page_length_px", "intent_score", "pre_exp_engagement_score",
           "historical_partner_leads"]
DEFAULTS = {"partner_segment": SEGMENTS[0], "mobile_os": "iOS", "viewport_height_px": 844,
            "page_length_px": 9000, "traffic_source": SOURCES[1], "intent_score": 0.4,
            "pre_exp_engagement_score": 50.0, "historical_partner_leads": 2}
MODEL_PATH = ROOT / "outputs" / "models" / "cate_model.joblib"


# --------------------------------------------------------------------------- features
def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Deterministic encoding: segment/source one-hot over fixed levels, OS flag, numerics."""
    cols, names = [], []
    for s in SEGMENTS:
        cols.append((df["partner_segment"] == s).to_numpy(np.float32)); names.append(f"seg={s}")
    for s in SOURCES:
        cols.append((df["traffic_source"] == s).to_numpy(np.float32)); names.append(f"src={s}")
    cols.append((df["mobile_os"] == "Android").to_numpy(np.float32)); names.append("os_android")
    for c in NUMERIC:
        cols.append(df[c].to_numpy(np.float32)); names.append(c)
    return np.column_stack(cols).astype(np.float32), names


# --------------------------------------------------------------------------- base learners
def make_clf(base: str = "xgboost", seed: int = 0, n: int = 200, depth: int = 3):
    if base == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, **lightgbm_params())
    if base == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=n, depth=depth, learning_rate=0.08, random_seed=seed,
                                  verbose=0, **catboost_params())
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, **xgb_params())


def make_reg(base: str = "xgboost", seed: int = 0, n: int = 150, depth: int = 3):
    if base == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=n, max_depth=depth, learning_rate=0.04, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, min_child_samples=100,
                                 random_state=seed, **lightgbm_params())
    if base == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=n, depth=depth, learning_rate=0.06, random_seed=seed,
                                 verbose=0, **catboost_params())
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=0.04, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=50, random_state=seed, **xgb_params())


def _p1(clf, X):
    return clf.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- learners
def _fit_predict_fold(Xtr, ttr, ytr, Xte, base, seed):
    """Fit S/T/X/R on the training fold and return CATE for the test fold."""
    e = float(ttr.mean())  # randomised 50/50 -> propensity ~0.5
    out = {}
    # S-learner
    s = make_clf(base, seed).fit(np.column_stack([Xtr, ttr]), ytr)
    out["s"] = (_p1(s, np.column_stack([Xte, np.ones(len(Xte))])) -
                _p1(s, np.column_stack([Xte, np.zeros(len(Xte))])))
    # T-learner (also gives nuisances for X)
    m0 = make_clf(base, seed).fit(Xtr[ttr == 0], ytr[ttr == 0])
    m1 = make_clf(base, seed).fit(Xtr[ttr == 1], ytr[ttr == 1])
    out["t"] = _p1(m1, Xte) - _p1(m0, Xte)
    # X-learner
    d1 = ytr[ttr == 1] - _p1(m0, Xtr[ttr == 1])
    d0 = _p1(m1, Xtr[ttr == 0]) - ytr[ttr == 0]
    t1 = make_reg(base, seed).fit(Xtr[ttr == 1], d1)
    t0 = make_reg(base, seed).fit(Xtr[ttr == 0], d0)
    out["x"] = e * t0.predict(Xte) + (1 - e) * t1.predict(Xte)
    # R-learner (known randomisation propensity; outcome nuisance cross-fitted inside the fold)
    m_hat = np.zeros(len(Xtr))
    for a, b in KFold(3, shuffle=True, random_state=seed).split(Xtr):
        m_hat[b] = _p1(make_clf(base, seed).fit(Xtr[a], ytr[a]), Xtr[b])
    resid_t = ttr - e
    r = make_reg(base, seed)
    r.fit(Xtr, (ytr - m_hat) / resid_t, sample_weight=resid_t ** 2)
    out["r"] = r.predict(Xte)
    return out


def fit_predict(df: pd.DataFrame, cfg: dict | None = None, outcome: str = "registration_started",
                base: str = "xgboost", seed: int = 0) -> dict[str, np.ndarray]:
    """Cross-fitted (out-of-fold) CATE predictions for S/T/X/R learners."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.meta_learners")
    X, _ = build_features(df)
    t, y = df["variant"].to_numpy(), df[outcome].to_numpy()
    k = cfg["causal_ml"]["cross_fit_folds"]
    preds = {n: np.zeros(len(df)) for n in "stxr"}
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        fold = _fit_predict_fold(X[tr], t[tr], y[tr], X[te], base, seed + i)
        for n in preds:
            preds[n][te] = fold[n]
    return preds


# --------------------------------------------------------------------------- evaluation
def truth_col(outcome: str) -> str:
    return "true_cate_comp" if outcome == "lower_funnel_completed" else "true_cate_reg"


def qini_curve(tau: np.ndarray, t: np.ndarray, y: np.ndarray, n_points: int = 50) -> dict:
    """Cumulative incremental outcomes when treating top-k% by predicted CATE (observed data)."""
    order = np.argsort(-tau)
    t_o, y_o = t[order], y[order]
    ct, cc = np.cumsum(t_o), np.cumsum(1 - t_o)
    yt, yc = np.cumsum(y_o * t_o), np.cumsum(y_o * (1 - t_o))
    with np.errstate(divide="ignore", invalid="ignore"):
        uplift = np.where(ct > 0, yt / ct, 0) - np.where(cc > 0, yc / cc, 0)
    q = uplift * (ct + cc)
    idx = np.unique(np.linspace(0, len(tau) - 1, n_points).astype(int))
    x = (idx + 1) / len(tau)
    qy = q[idx]
    auuc = float(_trapz(np.r_[0, qy], np.r_[0, x]))
    random = float(_trapz(np.r_[0, qy[-1] * x], np.r_[0, x]))
    return {"x": x.tolist(), "y": qy.tolist(), "auuc": auuc, "qini_coefficient": auuc - random}


def _group_table(df, tau, truth, col):
    g = pd.DataFrame({"g": df[col].to_numpy(), "pred": tau, "true": truth}).groupby("g").mean().reset_index()
    return [{"group": (str(a) if not isinstance(a, (int, np.integer)) else int(a)),
             "pred_cate": float(b), "true_cate": float(c)} for a, b, c in g.itertuples(index=False)]


def evaluate_all(df: pd.DataFrame, preds: dict[str, np.ndarray], outcome: str = "registration_started") -> dict:
    truth = df[truth_col(outcome)].to_numpy()
    t, y = df["variant"].to_numpy(), df[outcome].to_numpy()
    comp = df["is_compact_viewport"].to_numpy() == 1
    metrics, qini, seg, vp, os_ = {}, {}, {}, {}, {}
    for name, tau in preds.items():
        tau = np.asarray(tau, dtype=float)
        q = qini_curve(tau, t, y)
        qini[name] = {"x": q["x"], "y": q["y"]}
        metrics[name] = {
            "rmse_vs_true_cate": float(np.sqrt(np.mean((tau - truth) ** 2))),
            "rank_corr_vs_true_cate": float(spearmanr(tau, truth)[0]),
            "compact_sign_accuracy": float(np.mean(tau[comp] < 0)) if comp.any() else float("nan"),
            "compact_mean_cate": float(tau[comp].mean()) if comp.any() else float("nan"),
            "noncompact_mean_cate": float(tau[~comp].mean()),
            "mean_cate": float(tau.mean()),
            "auuc": q["auuc"], "qini_coefficient": q["qini_coefficient"],
        }
        seg[name] = _group_table(df, tau, truth, "partner_segment")
        vp[name] = _group_table(df, tau, truth, "viewport_height_px")
        os_[name] = _group_table(df, tau, truth, "mobile_os")
    oracle = qini_curve(truth, t, y)
    qini["oracle(true_cate)"] = {"x": oracle["x"], "y": oracle["y"]}
    return {"outcome": outcome, "true_ate": float(truth.mean()),
            "baseline_rmse_constant_ate": float(np.sqrt(np.mean((truth - truth.mean()) ** 2))),
            "oracle_qini_coefficient": oracle["qini_coefficient"], "metrics": metrics,
            "plot_data": {"qini": qini, "cate_by_segment": seg, "cate_by_viewport": vp, "cate_by_os": os_}}


def run(df: pd.DataFrame, cfg: dict | None = None, base: str = "xgboost") -> dict:
    cfg = cfg or load_config()
    res = {"base_learner": base}
    for outcome in ("registration_started", "lower_funnel_completed"):
        log.info("Meta-learners (%s) on %s", base, outcome)
        res[outcome] = evaluate_all(df, fit_predict(df, cfg, outcome, base), outcome)
    return res


# --------------------------------------------------------------------------- final model / serving
def fit_final_model(df: pd.DataFrame, cfg: dict | None = None, outcome: str = "registration_started",
                    path: Path | str = MODEL_PATH) -> dict:
    """Fit an XGBoost X-learner on all data and persist it (CPU-predict ready) for the API."""
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.meta_learners")
    X, names = build_features(df)
    t, y = df["variant"].to_numpy(), df[outcome].to_numpy()
    e = float(t.mean())
    m0 = make_clf("xgboost").fit(X[t == 0], y[t == 0])
    m1 = make_clf("xgboost").fit(X[t == 1], y[t == 1])
    tau1 = make_reg("xgboost").fit(X[t == 1], y[t == 1] - _p1(m0, X[t == 1]))
    tau0 = make_reg("xgboost").fit(X[t == 0], _p1(m1, X[t == 0]) - y[t == 0])
    for m in (m0, m1, tau0, tau1):
        m.set_params(device="cpu")  # portable for CPU-only API hosts
    bundle = {"type": "x_learner_xgboost", "outcome": outcome, "propensity": e, "feature_names": names,
              "tau0": tau0, "tau1": tau1, "mu0": m0, "mu1": m1}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    log.info("Saved CATE model -> %s", path)
    return bundle


def load_model(path: Path | str = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict_cate(bundle: dict, records: list[dict]) -> list[float]:
    """Predicted absolute CATE on P(outcome) of the sticky bar vs control for each record."""
    df = pd.DataFrame([{**DEFAULTS, **r} for r in records])
    X, _ = build_features(df)
    e = bundle["propensity"]
    tau = e * bundle["tau0"].predict(X) + (1 - e) * bundle["tau1"].predict(X)
    return [float(v) for v in tau]


def recommend_arm(cate: float, viewport_height_px: int, threshold: float = 0.0,
                  compact_px: int = 680) -> dict:
    """Suppression rule: show immediate sticky bar if CATE>threshold; on compact screens with
    non-positive CATE fall back to the smart scroll-triggered bar (arm 2), else static CTA."""
    if cate > threshold:
        arm, why = 1, "positive predicted uplift"
    elif viewport_height_px <= compact_px:
        arm, why = 2, "negative uplift on compact viewport: delay bar (smart scroll trigger)"
    else:
        arm, why = 0, "no predicted uplift: suppress sticky bar"
    return {"arm": arm, "suppress_immediate_bar": arm != 1, "reason": why}


if __name__ == "__main__":
    import json
    d = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    r = run(d)
    print(json.dumps({o: r[o]["metrics"] for o in ("registration_started", "lower_funnel_completed")}, indent=1))
    fit_final_model(d)
