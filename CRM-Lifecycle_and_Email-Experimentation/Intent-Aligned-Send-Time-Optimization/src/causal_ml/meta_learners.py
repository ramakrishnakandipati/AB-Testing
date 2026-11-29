"""Stage 6a - meta-learners for heterogeneous treatment effects (uplift): S, T, X and R, plus a linear baseline.

Question answered: how much does the randomised intent-aligned STO policy (random slot for Leisure / F&B, event trigger for
recovery) change Revenue Per Email (RPE) for THIS guest, relative to the uniform Thursday-10:00 batch?  Treatment = `deployment_mode`
(randomised 50/50 inside each stream, propensity 0.5).  Features = `domain.design_matrix(df)` only (pre-campaign; the send slot is
random for treated guests and is NOT a feature, so the CATE is the effect of the policy averaged over the slot draw = `cate_rpe_true`).

Base learners: XGBoost (CUDA; moved to CPU before predicting), LightGBM (CPU), CatBoost (GPU, T-learner only - ~1.5 s set-up per fit),
and a ridge S-learner with treatment interactions as the "simple linear" baseline.  Every CATE is CROSS-FITTED (each guest is scored
by models that never saw them; folds stratified by stream x arm).  The three streams differ ~15x in revenue scale (trigger ATE ~ +$23,
Leisure ~ +$2.2, F&B ~ +$2.7 per email), so revenue is divided by its stream's standard deviation before fitting and the predictions
are multiplied back; stream is also a feature.

Shared store (`cross_fit_cate` returns it, `store.update(...)` merges it; the DML / deep / policy modules extend it):
  X, cols, w, y (revenue), y_conv, y_unsub, y_scale, stream, segment, strata, truth{rpe, conv, unsub}   - evaluation inputs
  tau{name: OOF CATE of revenue}, mu0{name: OOF control-revenue prediction}   - aligned to df rows
  tau_conv{name}, tau_unsub{name}   - OOF CATEs of the secondary / guardrail outcomes (probability scale)
  default_unsub / default_conv      - the estimator the policy and the serving bundle use for those outcomes

Result-dict keys of `run` (all CATEs scored on pooled data and within each stream):
  outcome, n_rows, folds, streams, notes
  truth                  {pooled|stream: {ate_true, sd_true, share_positive}}
  observed               {pooled|stream: difference-in-means ATE, se, ci95}
  learners               {name: {learner, base, time_s, pooled: M, streams: {stream: M}}} where M =
                           {ate_hat, ate_dr, ate_dr_se, ate_dr_ci95, covers_true, ate_true, pearson, spearman, rmse, nrmse, bias,
                            calib_slope, qini_coef, auuc_gain_pct, total_uplift, uplift_at: {10|20|30: {...}},
                            topk_capture: {10|20|30}, deciles: [{decile, n, pred, true, observed_uplift, observed_se}]}
  ranking                pooled learners sorted by observed Qini, with the within-stream Spearman of each
  best_by_qini           {pooled|stream: name}
  curves                 {pooled|stream: {name: {frac, qini}}} (downsampled, for plotting)
  secondary              {conversion|unsubscribe: {default, candidates: {name: {pooled, streams}}}}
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import (catboost_params, get_logger, lightgbm_params, log_acceleration_status,  # noqa: E402
                                   xgb_params)

log = get_logger("causal_ml.meta_learners")
ARM = M.ARM
PROP = 0.5                                                      # randomised 50/50 inside every stream: known propensity
KS = (10, 20, 30)                                               # uplift@k% targeting depths
GROUPS = ["pooled"] + D.STREAMS


# ---------------------------------------------------------------------------------------------------------------
# base learners
# ---------------------------------------------------------------------------------------------------------------
def make_model(kind: str, binary: bool, seed: int, light: bool = False):
    """Boosted-tree base learner.  Revenue is ~1-4% non-zero, so leaves are kept large (min child weight 20) and trees shallow."""
    n = 120 if light else 250
    if kind == "xgb":
        kw = dict(n_estimators=n, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  reg_lambda=5.0, random_state=seed, **xgb_params())
        return xgb.XGBClassifier(**kw) if binary else xgb.XGBRegressor(**kw)
    if kind == "cat":
        kw = dict(iterations=n, depth=5, learning_rate=0.06, l2_leaf_reg=10.0, verbose=0, random_seed=seed, **catboost_params())
        return cb.CatBoostClassifier(**kw) if binary else cb.CatBoostRegressor(**kw)
    kw = dict(n_estimators=n, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              min_child_samples=40, reg_lambda=5.0, random_state=seed, n_jobs=8, **lightgbm_params())
    return lgb.LGBMClassifier(**kw) if binary else lgb.LGBMRegressor(**kw)


def to_cpu(model):
    """Force an XGBoost sklearn model onto the CPU (a CUDA booster inside a FastAPI worker thread crashes the process on Windows)."""
    if hasattr(model, "get_booster"):
        try:
            model.set_params(device="cpu")
        except Exception:                                                                    # pragma: no cover
            pass
        model.get_booster().set_param({"device": "cpu"})
    return model


def fit_predict(kind: str, binary: bool, Xtr, ytr, Xte_list: list, seed: int, w=None, light: bool = False) -> list[np.ndarray]:
    """Fit one base learner, predict P(y=1) (binary) or E[y] for every matrix in Xte_list, then move boosters to the CPU."""
    m = make_model(kind, binary, seed, light)
    m.fit(Xtr, ytr, sample_weight=w)
    if kind == "xgb":
        to_cpu(m)
    return [m.predict_proba(X)[:, 1] if binary else m.predict(X) for X in Xte_list]


# ---------------------------------------------------------------------------------------------------------------
# learners: each returns (tau_hat, control-outcome prediction) on Xte
# ---------------------------------------------------------------------------------------------------------------
def s_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=False):
    A = np.c_[Xtr, wtr].astype(np.float32)
    p1, p0 = fit_predict(kind, binary, A, ytr, [np.c_[Xte, np.ones(len(Xte))].astype(np.float32),
                                                np.c_[Xte, np.zeros(len(Xte))].astype(np.float32)], seed)
    return p1 - p0, p0


def t_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=False):
    t, c = wtr == 1, wtr == 0
    p1 = fit_predict(kind, binary, Xtr[t], ytr[t], [Xte], seed)[0]
    p0 = fit_predict(kind, binary, Xtr[c], ytr[c], [Xte], seed + 1)[0]
    return p1 - p0, p0


def x_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=False, prop: float = PROP):
    t, c = wtr == 1, wtr == 0
    mu1_all, mu1_te = fit_predict(kind, binary, Xtr[t], ytr[t], [Xtr, Xte], seed)
    mu0_all, mu0_te = fit_predict(kind, binary, Xtr[c], ytr[c], [Xtr, Xte], seed + 1)
    d1 = ytr[t] - mu0_all[t]                                      # imputed effects for treated
    d0 = mu1_all[c] - ytr[c]                                      # imputed effects for controls
    tau1 = fit_predict(kind, False, Xtr[t], d1, [Xte], seed + 2)[0]
    tau0 = fit_predict(kind, False, Xtr[c], d0, [Xte], seed + 3)[0]
    return prop * tau0 + (1 - prop) * tau1, mu0_te


def r_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=False, prop: float = PROP, inner: int = 3):
    from sklearn.model_selection import KFold
    m_hat = np.zeros(len(Xtr))
    for tr, te in KFold(inner, shuffle=True, random_state=seed).split(Xtr):
        m_hat[te] = fit_predict(kind, binary, Xtr[tr], ytr[tr], [Xtr[te]], seed + 5, light=True)[0]
    yr, wr = ytr - m_hat, wtr - prop
    tau = fit_predict(kind, False, Xtr, yr / wr, [Xte], seed + 6, w=wr ** 2)[0]
    p0 = fit_predict(kind, binary, Xtr[wtr == 0], ytr[wtr == 0], [Xte], seed + 7, light=True)[0]
    return tau, p0


def linear_s_learner(Xtr, ytr, wtr, Xte, kind, seed, binary=False, alpha: float = 300.0):
    """Ridge S-learner with full treatment x covariate interactions: the 'simple linear model' baseline."""
    A = lambda X_, w_: np.c_[X_, w_, X_ * w_[:, None]]                                       # noqa: E731
    m = Ridge(alpha=alpha).fit(A(Xtr, wtr), ytr)
    p1, p0 = m.predict(A(Xte, np.ones(len(Xte)))), m.predict(A(Xte, np.zeros(len(Xte))))
    return p1 - p0, p0


LEARNERS = {"s": s_learner, "t": t_learner, "x": x_learner, "r": r_learner, "linear": linear_s_learner}
# CatBoost-GPU carries ~1.5 s of fixed set-up per fit, so it runs on the T-learner only (10 fits); X-learner also on LightGBM (CPU)
VARIANTS = [("s", "xgb"), ("t", "xgb"), ("x", "xgb"), ("r", "xgb"), ("t", "cat"), ("t", "lgbm"), ("x", "lgbm"), ("linear", "ridge")]


def variant_name(learner: str, kind: str) -> str:
    return "linear_s" if learner == "linear" else f"{learner}_{kind}"


def cross_fit(learner: str, kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int, seed: int, strata: np.ndarray,
              scale: np.ndarray | None = None, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold CATE and control-outcome prediction.  `scale` (per-row stream scale) divides y for fitting and multiplies back."""
    tau, p0 = np.zeros(len(X)), np.zeros(len(X))
    ys = y if scale is None else y / scale
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strata)):
        t_, p_ = LEARNERS[learner](X[tr], ys[tr], w[tr], X[te], kind, seed + 10 * k, binary=binary)
        tau[te], p0[te] = (t_, p_) if scale is None else (t_ * scale[te], p_ * scale[te])
    return tau, p0


def logit_s_cate(X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int, seed: int, strata: np.ndarray, C: float = 0.01) -> np.ndarray:
    """Cross-fitted L2-regularised logistic S-learner with treatment interactions.  For RARE binary outcomes (unsubscribes are
    ~0.6-0.9% of sends) a low-capacity parametric model has far lower variance than boosted trees.  C = 0.01 minimises the held-out
    log-loss of the observed outcome over C in {0.002 ... 1} (a truth-free choice; the curve is flat between 0.005 and 0.05)."""
    tau = np.zeros(len(X))
    A = lambda X_, w_: np.c_[X_, w_, X_ * w_[:, None]]                                       # noqa: E731
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strata):
        m = LogisticRegression(C=C, max_iter=500).fit(A(X[tr], w[tr]), y[tr])
        tau[te] = m.predict_proba(A(X[te], np.ones(len(te))))[:, 1] - m.predict_proba(A(X[te], np.zeros(len(te))))[:, 1]
    return tau


# ---------------------------------------------------------------------------------------------------------------
# evaluation helpers (re-used by the DML / deep-uplift / policy modules)
# ---------------------------------------------------------------------------------------------------------------
def qini_curve(tau: np.ndarray, y: np.ndarray, w: np.ndarray, n_points: int = 100) -> dict:
    """Qini(phi) = (Y_t(phi) - Y_c(phi) * N_t(phi)/N_c(phi)) / N, targeting the top-phi share by predicted uplift (observed outcomes)."""
    order = np.argsort(-tau, kind="stable")
    yo, wo = y[order], w[order]
    Nt, Nc = np.cumsum(wo), np.cumsum(1 - wo)
    Yt, Yc = np.cumsum(yo * wo), np.cumsum(yo * (1 - wo))
    q = (Yt - Yc * Nt / np.maximum(Nc, 1)) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    frac = (idx + 1) / len(y)
    return {"frac": np.r_[0, frac], "qini": np.r_[0, q[idx]], "total": float(q[-1])}


def qini_coefficient(tau: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    c = qini_curve(tau, y, w, 200)
    area = np.trapezoid(c["qini"], c["frac"])
    rand = 0.5 * c["total"]                                         # area under the straight random-targeting line
    return {"qini_coef": float(area - rand), "auuc_gain_pct": float(100 * (area - rand) / max(abs(rand), 1e-12)),
            "total_uplift": c["total"]}


def dr_ate(tau: np.ndarray, mu0: np.ndarray | None, y: np.ndarray, w: np.ndarray, prop: float = PROP) -> dict:
    """Doubly-robust (AIPW) ATE with a 95% CI from OUT-OF-FOLD CATE and control-outcome predictions.  Without mu0 it falls back to
    the model-free difference in means (valid because the arm is randomised)."""
    if mu0 is None:
        m1, m0 = y[w == 1], y[w == 0]
        est = float(m1.mean() - m0.mean())
        se = float(np.sqrt(m1.var(ddof=1) / len(m1) + m0.var(ddof=1) / len(m0)))
    else:
        m = mu0 + prop * tau                                        # marginal outcome mean E[y | x]
        score = tau + (w - prop) / (prop * (1 - prop)) * (y - m - (w - prop) * tau)
        est, se = float(score.mean()), float(score.std(ddof=1) / np.sqrt(len(score)))
    return {"ate": est, "se": se, "ci95": [est - 1.96 * se, est + 1.96 * se]}


def _uplift(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    t, c = y[w == 1], y[w == 0]
    if len(t) < 2 or len(c) < 2:
        return float("nan"), float("nan")
    return float(t.mean() - c.mean()), float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))


def eval_vs_truth(tau: np.ndarray, truth: np.ndarray) -> dict:
    """Accuracy against the generator's true individual effects (synthetic data only)."""
    sd = float(truth.std())
    rmse = float(np.sqrt(np.mean((tau - truth) ** 2)))
    ok = tau.std() > 1e-12
    slope = float(np.polyfit(tau, truth, 1)[0]) if ok else float("nan")                      # 1.0 = perfectly calibrated scale
    return {"rmse": rmse, "nrmse": rmse / sd if sd > 0 else float("nan"), "bias": float(np.mean(tau - truth)),
            "pearson": float(np.corrcoef(tau, truth)[0, 1]) if ok else float("nan"),
            "spearman": float(stats.spearmanr(tau, truth).statistic) if ok else float("nan"), "calib_slope": slope,
            "ate_hat": float(tau.mean()), "ate_true": float(truth.mean())}


def topk_block(tau: np.ndarray, truth: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[dict, dict]:
    """Observed uplift@k% (difference in mean outcome among the top-k% by predicted CATE) and the share of the oracle top-k% true
    effect captured."""
    n = len(tau)
    order = np.argsort(-tau, kind="stable")
    oracle = np.argsort(-truth, kind="stable")
    up, cap = {}, {}
    for k in KS:
        m = int(k / 100 * n)
        top = order[:m]
        u, se = _uplift(y[top], w[top])
        up[str(k)] = {"uplift": u, "se": se, "true_mean_cate": float(truth[top].mean()), "n": m}
        cap[str(k)] = float(truth[top].sum() / truth[oracle[:m]].sum()) if truth[oracle[:m]].sum() > 0 else float("nan")
    return up, cap


def deciles_block(tau: np.ndarray, truth: np.ndarray, y: np.ndarray, w: np.ndarray, q: int = 10) -> list[dict]:
    """Decile calibration: mean predicted vs mean true CATE (and the observed uplift) by predicted-CATE decile (1 = highest)."""
    order = np.argsort(-tau, kind="stable")
    out = []
    for d, ix in enumerate(np.array_split(order, q), 1):
        u, se = _uplift(y[ix], w[ix])
        out.append({"decile": d, "n": int(len(ix)), "pred": float(tau[ix].mean()), "true": float(truth[ix].mean()),
                    "observed_uplift": u, "observed_se": se})
    return out


def eval_group(tau: np.ndarray, mu0: np.ndarray | None, y: np.ndarray, w: np.ndarray, truth: np.ndarray) -> dict:
    """Full metric block for one group of guests (pooled or one stream)."""
    dr = dr_ate(tau, mu0, y, w)
    up, cap = topk_block(tau, truth, y, w)
    ate_true = float(truth.mean())
    return {**eval_vs_truth(tau, truth), **qini_coefficient(tau, y, w),
            "ate_dr": dr["ate"], "ate_dr_se": dr["se"], "ate_dr_ci95": dr["ci95"],
            "covers_true": bool(dr["ci95"][0] <= ate_true <= dr["ci95"][1]),
            "uplift_at": up, "topk_capture": cap, "deciles": deciles_block(tau, truth, y, w)}


def group_masks(s: dict) -> dict[str, np.ndarray]:
    return {"pooled": np.ones(len(s["w"]), bool), **{st: s["stream"] == st for st in D.STREAMS}}


def evaluate(tau: np.ndarray, s: dict, mu0: np.ndarray | None = None, truth_key: str = "rpe", y_key: str = "y") -> dict:
    """Metric blocks for a CATE vector aligned to the store rows: {"pooled": M, "streams": {stream: M}}."""
    out: dict = {"streams": {}}
    for g, m in group_masks(s).items():
        blk = eval_group(tau[m], None if mu0 is None else mu0[m], s[y_key][m], s["w"][m], s["truth"][truth_key][m])
        if g == "pooled":
            out["pooled"] = blk
        else:
            out["streams"][g] = blk
    return out


def curves_for(tau: np.ndarray, s: dict, y_key: str = "y", n_points: int = 50) -> dict:
    """Downsampled observed Qini curves (pooled and per stream) for plotting."""
    out = {}
    for g, m in group_masks(s).items():
        c = qini_curve(tau[m], s[y_key][m], s["w"][m], n_points)
        out[g] = {"frac": c["frac"].tolist(), "qini": c["qini"].tolist()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame) -> dict:
    """Evaluation inputs shared by every Stage-6 module.  Standardised design matrix (pre-campaign features only); truth columns are
    kept under `truth` for scoring only."""
    X, cols = D.design_matrix(df)
    sd = X.std(0)
    X = ((X - X.mean(0)) / np.where(sd < 1e-6, 1.0, sd)).astype(np.float32)
    stream = df.campaign_stream.to_numpy()
    y = df["revenue_usd"].to_numpy().astype(np.float64)
    sc = {st: float(y[stream == st].std()) for st in D.STREAMS}                                # outcome scale only - no truth
    w = df[ARM].to_numpy().astype(np.float64)
    sid = np.array([D.STREAM_ID[x] for x in stream])
    return {"index": df.index.to_numpy(), "X": X, "cols": cols, "w": w, "y": y,
            "y_conv": df["converted"].to_numpy().astype(np.float64), "y_unsub": df["unsubscribed"].to_numpy().astype(np.float64),
            "y_scale": np.array([sc[x] for x in stream]), "stream_scale": sc, "stream": stream,
            "segment": df.guest_segment.to_numpy(), "strata": sid * 2 + w.astype(int),
            "truth": {"rpe": df.cate_rpe_true.to_numpy(), "conv": df.cate_conv_true.to_numpy(), "unsub": df.cate_unsub_true.to_numpy()},
            "tau": {}, "mu0": {}, "tau_conv": {}, "tau_unsub": {}, "fit_time": {}}


def ref_mu0(s: dict) -> np.ndarray | None:
    """Out-of-fold control-revenue prediction (mean of the boosted meta-learners') used for the doubly-robust ATE of CATE models that
    do not produce their own (DML, forests)."""
    vals = [v for k, v in s["mu0"].items() if k.split("_")[0] in ("s", "t", "x", "r")]
    return np.mean(vals, 0) if vals else None


def ensure_store(df: pd.DataFrame, store: dict | None) -> dict:
    """Return a store holding at least the evaluation inputs (builds them if the caller passed nothing)."""
    if store and "X" in store:
        return store
    s = prepare(df)
    if store is not None:
        store.update(s)
        return store
    return s


def secondary_cates(s: dict, folds: int, seed: int) -> None:
    """Cross-fitted CATEs of conversion and of the unsubscribe guardrail (probability scale): logistic S-learner, XGBoost S- and X-learners
    (a binary XGBoost T-learner ranked last in the first trial and was dropped to save ~30 s)."""
    for outcome, y, key in (("conv", s["y_conv"], "tau_conv"), ("unsub", s["y_unsub"], "tau_unsub")):
        t0 = time.time()
        s[key]["logit_s"] = logit_s_cate(s["X"], y, s["w"], folds, seed + 101, s["strata"])
        s[key]["x_xgb"] = cross_fit("x", "xgb", s["X"], y, s["w"], folds, seed + 101, s["strata"], binary=True)[0]
        s[key]["s_xgb"] = cross_fit("s", "xgb", s["X"], y, s["w"], folds, seed + 101, s["strata"], binary=True)[0]
        log.info("secondary CATEs (%s) %.1fs", outcome, time.time() - t0)
    # defaults: the regularised logistic S-learner for both (lowest variance on rare outcomes, and a single sklearn model to serve);
    # the candidates table in `run()["secondary"]` shows every estimator, including ones that score higher on conversion
    s["default_unsub"], s["default_conv"] = "logit_s", "logit_s"


def cross_fit_cate(df: pd.DataFrame, cfg: dict) -> dict:
    """Cross-fitted CATE of every meta-learner variant for revenue (RPE), plus conversion and unsubscribe uplift models.  Returns
    the store (see module docstring); the DML, deep-uplift and policy modules extend it."""
    log_acceleration_status(__name__)
    folds, seed = cfg["causal_ml"]["cross_fit_folds"], cfg["experiment"]["seed"]
    s = prepare(df)
    for learner, kind in VARIANTS:
        t0 = time.time()
        name = variant_name(learner, kind)
        s["tau"][name], s["mu0"][name] = cross_fit(learner, kind, s["X"], s["y"], s["w"], folds, seed, s["strata"], s["y_scale"])
        s["fit_time"][name] = time.time() - t0
        log.info("%s-learner(%s) %.1fs", learner.upper(), kind, s["fit_time"][name])
    secondary_cates(s, folds, seed)
    return s


# ---------------------------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------------------------
def _obs_block(s: dict) -> dict:
    out = {}
    for g, m in group_masks(s).items():
        d = dr_ate(np.zeros(m.sum()), None, s["y"][m], s["w"][m])
        out[g] = {"ate_diff_in_means": d["ate"], "se": d["se"], "ci95": d["ci95"], "n": int(m.sum())}
    return out


def _truth_block(s: dict) -> dict:
    out = {}
    for g, m in group_masks(s).items():
        t = s["truth"]["rpe"][m]
        out[g] = {"ate_true": float(t.mean()), "sd_true": float(t.std()), "share_positive": float((t > 0).mean()),
                  "ate_true_conv": float(s["truth"]["conv"][m].mean()), "ate_true_unsub": float(s["truth"]["unsub"][m].mean())}
    return out


def _secondary_block(s: dict) -> dict:
    out = {}
    for label, key, ykey, tk in (("conversion", "tau_conv", "y_conv", "conv"), ("unsubscribe", "tau_unsub", "y_unsub", "unsub")):
        cands = {}
        for name, tau in s[key].items():
            ev = {"pooled": None, "streams": {}}
            for g, m in group_masks(s).items():
                a = eval_vs_truth(tau[m], s["truth"][tk][m])
                a.update({"qini_coef": qini_coefficient(-tau[m] if label == "unsubscribe" else tau[m], s[ykey][m], s["w"][m])["qini_coef"],
                          "ate_dr": dr_ate(tau[m], None, s[ykey][m], s["w"][m])["ate"]})
                if g == "pooled":
                    ev["pooled"] = a
                else:
                    ev["streams"][g] = a
            cands[name] = ev
        out[label] = {"default": s["default_conv" if label == "conversion" else "default_unsub"], "candidates": cands,
                      "note": ("unsubscribe: qini_coef is computed on the reduction (-tau), i.e. targeting guests whose unsubscribe risk "
                               "falls most" if label == "unsubscribe" else "conversion CATE on the probability scale")}
    return out


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    """Score every meta-learner on pooled data and within each stream (accuracy vs truth, observed Qini / AUUC, uplift@k, calibration)."""
    log_acceleration_status(__name__)
    if not store or "tau" not in store or not store["tau"]:
        store = store if store is not None else {}
        store.update(cross_fit_cate(df, cfg))
    s = store
    learners = {}
    for name, tau in s["tau"].items():
        if name.split("_")[0] not in LEARNERS:                                      # skip DML / deep CATEs added later
            continue
        learner, base = ("linear", "ridge") if name == "linear_s" else name.split("_")
        learners[name] = {"learner": learner, "base": base, "time_s": s["fit_time"].get(name, float("nan")),
                          **evaluate(tau, s, s["mu0"].get(name))}
    rank = sorted(learners, key=lambda k: learners[k]["pooled"]["qini_coef"], reverse=True)
    best = {"pooled": rank[0]}
    for st in D.STREAMS:
        best[st] = max(learners, key=lambda k: learners[k]["streams"][st]["qini_coef"])
    ranking = [{"learner": k, "qini_coef": learners[k]["pooled"]["qini_coef"], "spearman_pooled": learners[k]["pooled"]["spearman"],
                **{f"spearman_{st}": learners[k]["streams"][st]["spearman"] for st in D.STREAMS},
                "uplift_at_30_pooled": learners[k]["pooled"]["uplift_at"]["30"]["uplift"]} for k in rank]
    show = list(dict.fromkeys([best["pooled"], "t_xgb", "s_xgb", "x_xgb", "r_xgb", "linear_s"] + list(best.values())))
    curves = {g: {} for g in GROUPS}
    for name in show:
        if name in s["tau"]:
            for g, c in curves_for(s["tau"][name], s).items():
                curves[g][name] = c
    notes = [
        "SIMULATED data. Treatment = randomised STO policy vs the Thursday batch; the CATE averages over the random send slot "
        "(cate_rpe_true). Truth columns are used for scoring only.",
        "Revenue is zero-inflated and heavy-tailed (1-4% of emails book, bookings run to ~$5k): individual CATEs are noisy and "
        "observed Qini / uplift@k carry wide standard errors - read them with the se fields.",
        "The three streams differ ~15x in revenue scale; the pooled correlation is inflated by between-stream differences, so judge "
        "ranking skill by the within-stream Spearman / Qini.",
    ]
    wl = [k for k in learners if learners[k]["streams"][D.LEISURE]["spearman"] < 0.2]
    if wl:
        notes.append(f"Weak within-Leisure ranking (Spearman < 0.2): {', '.join(wl)}.")
    return {"outcome": "revenue_usd (RPE)", "n_rows": int(len(s["w"])), "folds": cfg["causal_ml"]["cross_fit_folds"],
            "streams": D.STREAMS, "stream_scale_usd": s["stream_scale"], "truth": _truth_block(s), "observed": _obs_block(s),
            "learners": learners, "ranking": ranking, "best_by_qini": best, "curves": curves, "secondary": _secondary_block(s),
            "notes": notes}
