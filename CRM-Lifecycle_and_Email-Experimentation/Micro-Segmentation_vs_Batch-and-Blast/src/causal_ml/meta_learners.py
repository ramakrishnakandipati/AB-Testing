"""Stage 6a - meta-learners for heterogeneous treatment effects (uplift): S, T, X and R.

Base learners: XGBoost (CUDA), CatBoost (GPU) and LightGBM (CPU).  Every CATE is CROSS-FITTED (each guest is scored by a model
that never saw them).  The experiment is randomised 50/50 inside each cohort, so the propensity is the known constant 0.5.

Evaluation (shared helpers, re-used by the DML / deep-uplift / policy modules):
  * Qini coefficient and normalised AUUC from the OBSERVED outcomes (what a practitioner can compute),
  * RMSE / Spearman / top-30% policy value against the generator's TRUE individual effects (synthetic data only).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import catboost_params, get_logger, lightgbm_params, xgb_params  # noqa: E402

log = get_logger("causal_ml.meta_learners")
ARM = M.ARM


# ---------------------------------------------------------------------------------------------------------------
# base learners
# ---------------------------------------------------------------------------------------------------------------
def make_model(kind: str, binary: bool, seed: int, light: bool = False):
    n = 120 if light else 250
    if kind == "xgb":
        kw = dict(n_estimators=n, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  reg_lambda=2.0, random_state=seed, **xgb_params())
        return xgb.XGBClassifier(**kw) if binary else xgb.XGBRegressor(**kw)
    if kind == "cat":
        kw = dict(iterations=n, depth=5, learning_rate=0.08, verbose=0, random_seed=seed, **catboost_params())
        return cb.CatBoostClassifier(**kw) if binary else cb.CatBoostRegressor(**kw)
    kw = dict(n_estimators=n, num_leaves=15, learning_rate=0.06, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              min_child_samples=20, random_state=seed, n_jobs=8, **lightgbm_params())
    return lgb.LGBMClassifier(**kw) if binary else lgb.LGBMRegressor(**kw)


def fit_predict(kind: str, binary: bool, Xtr, ytr, Xte_list: list, seed: int, w=None, light: bool = False) -> list[np.ndarray]:
    """Fit one base learner, predict P(y=1) (binary) or E[y] for every matrix in Xte_list, then move boosters to CPU."""
    m = make_model(kind, binary, seed, light)
    if kind == "cat":
        m.fit(Xtr, ytr, sample_weight=w)
    else:
        m.fit(Xtr, ytr, sample_weight=w)
    if kind == "xgb":
        m.get_booster().set_param({"device": "cpu"})                     # predict on CPU: numpy input + CUDA booster warns
    return [m.predict_proba(X)[:, 1] if binary else m.predict(X) for X in Xte_list]


# ---------------------------------------------------------------------------------------------------------------
# learners: each returns tau_hat on Xte (and the control-outcome prediction where available)
# ---------------------------------------------------------------------------------------------------------------
def s_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=True):
    A = np.c_[Xtr, wtr]
    p1, p0 = fit_predict(kind, binary, A, ytr, [np.c_[Xte, np.ones(len(Xte))], np.c_[Xte, np.zeros(len(Xte))]], seed)
    return p1 - p0, p0


def t_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=True):
    t, c = wtr == 1, wtr == 0
    p1 = fit_predict(kind, binary, Xtr[t], ytr[t], [Xte], seed)[0]
    p0 = fit_predict(kind, binary, Xtr[c], ytr[c], [Xte], seed + 1)[0]
    return p1 - p0, p0


def x_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=True, prop: float = 0.5):
    t, c = wtr == 1, wtr == 0
    mu1_all, mu1_te = fit_predict(kind, binary, Xtr[t], ytr[t], [Xtr, Xte], seed)
    mu0_all, mu0_te = fit_predict(kind, binary, Xtr[c], ytr[c], [Xtr, Xte], seed + 1)
    d1 = ytr[t] - mu0_all[t]                                      # imputed effects for treated
    d0 = mu1_all[c] - ytr[c]                                      # imputed effects for controls
    tau1 = fit_predict(kind, False, Xtr[t], d1, [Xte], seed + 2)[0]
    tau0 = fit_predict(kind, False, Xtr[c], d0, [Xte], seed + 3)[0]
    return prop * tau0 + (1 - prop) * tau1, mu0_te


def r_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=True, prop: float = 0.5, inner: int = 3):
    m_hat = np.zeros(len(Xtr))
    for tr, te in KFold(inner, shuffle=True, random_state=seed).split(Xtr):
        m_hat[te] = fit_predict(kind, binary, Xtr[tr], ytr[tr], [Xtr[te]], seed + 5, light=True)[0]
    yr, wr = ytr - m_hat, wtr - prop
    wr = np.where(np.abs(wr) < 1e-3, 1e-3, wr)
    tau = fit_predict(kind, False, Xtr, yr / wr, [Xte], seed + 6, w=wr ** 2)[0]
    p0 = fit_predict(kind, binary, Xtr[wtr == 0], ytr[wtr == 0], [Xte], seed + 7, light=True)[0]
    return tau, p0


LEARNERS = {"s": s_learner, "t": t_learner, "x": x_learner, "r": r_learner}
# CatBoost-GPU carries ~1.5 s of fixed setup per fit, so it runs on the T-learner only (10 fits); the X-learner uses XGBoost + LightGBM
VARIANTS = [("s", "xgb"), ("t", "xgb"), ("x", "xgb"), ("r", "xgb"), ("t", "cat"), ("t", "lgbm"), ("x", "lgbm")]


def cross_fit(learner: str, kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    tau, p0 = np.zeros(len(X)), np.zeros(len(X))
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        tau[te], p0[te] = LEARNERS[learner](X[tr], y[tr], w[tr], X[te], kind, seed + 10 * k)
    return tau, p0


def logit_s_cate(X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int, seed: int, C: float = 0.05) -> np.ndarray:
    """Cross-fitted L2-regularised logistic S-learner with treatment interactions.  For RARE binary outcomes (unsubscribes are
    ~0.2-0.7% of sends, i.e. 15-340 events per arm) a low-capacity parametric model has far lower variance than boosted trees."""
    tau = np.zeros(len(X))
    A = lambda X_, w_: np.c_[X_, w_, X_ * w_[:, None]]                                       # noqa: E731
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = LogisticRegression(C=C, max_iter=500).fit(A(X[tr], w[tr]), y[tr])
        tau[te] = m.predict_proba(A(X[te], np.ones(len(te))))[:, 1] - m.predict_proba(A(X[te], np.zeros(len(te))))[:, 1]
    return tau


# ---------------------------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------------------------
def qini_curve(tau: np.ndarray, y: np.ndarray, w: np.ndarray, n_points: int = 100) -> dict:
    """Qini(phi) = (Y_t(phi) - Y_c(phi) * N_t(phi)/N_c(phi)) / N, targeting the top-phi share by predicted uplift."""
    order = np.argsort(-tau, kind="stable")
    yo, wo = y[order], w[order]
    Nt, Nc = np.cumsum(wo), np.cumsum(1 - wo)
    Yt, Yc = np.cumsum(yo * wo), np.cumsum(yo * (1 - wo))
    q = (Yt - Yc * Nt / np.maximum(Nc, 1)) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    frac = (idx + 1) / len(y)
    return {"frac": np.r_[0, frac], "qini": np.r_[0, q[idx]], "total": float(q[-1])}


def qini_coefficient(tau, y, w) -> dict:
    c = qini_curve(tau, y, w, 200)
    area = np.trapezoid(c["qini"], c["frac"])
    rand = 0.5 * c["total"]                                         # area under the straight random-targeting line
    return {"qini_coef": float(area - rand), "auuc_gain_pct": float(100 * (area - rand) / max(abs(rand), 1e-12)),
            "total_uplift": c["total"]}


def eval_vs_truth(tau: np.ndarray, true_cate: np.ndarray, k: float = 0.30, capture: bool = True) -> dict:
    """`capture` (share of the oracle top-k value) only makes sense when true effects are mostly positive."""
    n = len(tau)
    top = np.argsort(-tau)[: int(k * n)]
    oracle = np.argsort(-true_cate)[: int(k * n)]
    out = {"rmse": float(np.sqrt(np.mean((tau - true_cate) ** 2))), "pearson": float(np.corrcoef(tau, true_cate)[0, 1]),
            "spearman": float(stats.spearmanr(tau, true_cate).statistic),
            "ate_hat": float(tau.mean()), "ate_true": float(true_cate.mean()),
            "top30_overlap_with_oracle": float(len(np.intersect1d(top, oracle)) / len(top))}
    if capture:
        out["top30_value_capture"] = float(true_cate[top].sum() / max(true_cate[oracle].sum(), 1e-12))
    return out


def evaluate(tau: np.ndarray, y: np.ndarray, w: np.ndarray, true_cate: np.ndarray) -> dict:
    return {**qini_coefficient(tau, y, w), **eval_vs_truth(tau, true_cate)}


# ---------------------------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame, tier: str) -> dict:
    d = df[df.property_cohort == tier]
    X, cols = D.design_matrix(d)
    X = ((X - X.mean(0)) / np.where(X.std(0) < 1e-6, 1.0, X.std(0))).astype(np.float32)
    return {"tier": tier, "index": d.index.to_numpy(), "X": X, "cols": cols, "w": d[ARM].to_numpy().astype(np.float64),
            "y": d["y_primary"].to_numpy().astype(np.float64), "y_unsub": d["unsubscribed"].to_numpy().astype(np.float64),
            "true_cate": d.true_cate.to_numpy(), "true_unsub_cate": d.true_unsub_cate.to_numpy(), "tau": {}, "mu0": {}}


def cross_fit_cate(df: pd.DataFrame, cfg: dict) -> dict:
    """Cross-fitted CATE of every meta-learner variant for the primary outcome, plus an unsubscribe-uplift model (X-learner,
    XGBoost).  Returns {tier: store}; the store is extended by the DML and deep-uplift modules."""
    folds, seed = cfg["causal_ml"]["cross_fit_folds"], cfg["experiment"]["seed"]
    store = {}
    for tier in D.TIERS:
        if not (df.property_cohort == tier).any():
            continue
        s = prepare(df, tier)
        for learner, kind in VARIANTS:
            t0 = time.time()
            s["tau"][f"{learner}_{kind}"], s["mu0"][f"{learner}_{kind}"] = cross_fit(learner, kind, s["X"], s["y"], s["w"], folds, seed)
            log.info("%s %s-learner(%s) %.1fs", tier, learner.upper(), kind, time.time() - t0)
        s["tau_unsub_candidates"] = {"logit_s_learner": logit_s_cate(s["X"], s["y_unsub"], s["w"], folds, seed + 101),
                                     "x_learner_xgb": cross_fit("x", "xgb", s["X"], s["y_unsub"], s["w"], folds, seed + 101)[0]}
        s["tau_unsub"] = s["tau_unsub_candidates"]["logit_s_learner"]                  # default: lowest-variance estimator
        store[tier] = s
    return store


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    store = store or cross_fit_cate(df, cfg)
    res: dict = {"tiers": {}}
    for tier, s in store.items():
        rows = {name: evaluate(tau, s["y"], s["w"], s["true_cate"]) for name, tau in s["tau"].items()
                if name.split("_")[0] in LEARNERS}
        best = max(rows, key=lambda k: rows[k]["qini_coef"])
        res["tiers"][tier] = {"learners": rows, "best_by_qini": best,
                              "unsub_uplift": {"default": "logit_s_learner",
                                               "candidates": {k: {**eval_vs_truth(v, s["true_unsub_cate"], capture=False),
                                                                  "observed_qini_reduction": qini_coefficient(-v, s["y_unsub"], s["w"])["qini_coef"]}
                                                              for k, v in s["tau_unsub_candidates"].items()},
                                               "note": "chosen for variance on a rare outcome; the choice was informed by the synthetic ground truth"},
                              "ate_observed": float(s["y"][s["w"] == 1].mean() - s["y"][s["w"] == 0].mean()),
                              "curves": {name: {k: v.tolist() for k, v in qini_curve(tau, s["y"], s["w"], 60).items() if k != "total"}
                                         for name, tau in s["tau"].items() if name in (best, "t_xgb", "s_xgb", "x_xgb")}}
    return res
