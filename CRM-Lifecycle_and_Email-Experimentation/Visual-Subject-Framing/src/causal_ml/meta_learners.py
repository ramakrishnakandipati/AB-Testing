"""Stage 6a - meta-learners for the heterogeneous effect (CATE) of ROOM-HERO vs LIFESTYLE visual framing.

SIMULATED data.  Treatment w = visual_room (1 Room_Hero, 0 Lifestyle; randomised, propensity 0.5).  Descriptive copy is the other randomised
factor: it enters every model as a COVARIATE (last feature column) and the reported CATE is marginalised over copy
(mean of the prediction with copy=0 and copy=1; the copy arms are 50/50).  Features = `domain.design_matrix(df)` + copy_descriptive
(pre-campaign covariates only; creative-encoder scores are functions of the assigned cell, so they are deliberately NOT used).
Outcomes: click (CTR) and revenue per email (RPE; scaled by its SD before fitting, heavy tailed).
Ground truth (only for evaluation): tau_click = mean_copy[y_click_c(2+k) - y_click_c(k)], likewise revenue; per-copy truths kept too.

Learners: XGBoost (CUDA, moved to CPU before predict) S/T/X/R, LightGBM (CPU) T/X, CatBoost (GPU) T only, ridge S-learner with treatment
interactions as the simple linear baseline.  Every CATE is cross-fitted (3 folds, stratified by cell).
Caveats: click is a ~3% event, so a per-row CATE is dominated by noise; metrics against the truth are the honest yardstick, observed Qini is
noisy (see se).  Rows of `learners` are keyed `<outcome>/<learner>`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import catboost_params, get_logger, lightgbm_params, xgb_params  # noqa: E402

log = get_logger("causal_ml.meta_learners")
OUTCOMES = ("click", "rev")
LEARNERS = ["xgb_S", "xgb_T", "xgb_X", "xgb_R", "lgb_T", "lgb_X", "cat_T", "ridge_S"]


# ----------------------------------------------------------------------------------------------------------- store / truth
def get_store(df: pd.DataFrame, seed: int = 0, folds: int = 3) -> dict:
    """Evaluation store: X (design + copy), w, y per outcome, truth per outcome (marginal and per copy level), fold strata."""
    X, cols = D.design_matrix(df)
    copy = df["copy_descriptive"].to_numpy(np.float32)
    X = np.concatenate([X, copy[:, None]], 1)
    s = {"X": X, "cols": cols + ["copy_descriptive"], "w": df["visual_room"].to_numpy(np.float32), "copy": copy,
         "cell": df["cell"].to_numpy(), "seed": seed, "folds": folds,
         "y": {"click": df[D.Y_CLICK].to_numpy(np.float32), "rev": df[D.Y_REV].to_numpy(np.float32)},
         "truth": {}, "truth_c": {}, "tau": {}, "tau_c": {}}
    for o, k in (("click", "y_click"), ("rev", "y_rev")):
        a = [df[f"{k}_c{c}"].to_numpy(np.float64) for c in range(4)]
        s["truth_c"][o] = (a[2] - a[0], a[3] - a[1])
        s["truth"][o] = 0.5 * (s["truth_c"][o][0] + s["truth_c"][o][1])
    s["group"] = df[["guest_segment", "device_type", "property_name", "campaign_type"]].astype(str).agg("|".join, axis=1).to_numpy()
    s["y_scale"] = {"click": 1.0, "rev": float(max(df[D.Y_REV].std(), 1e-6))}
    return s


def _with_copy(X: np.ndarray, c: float) -> np.ndarray:
    Z = X.copy()
    Z[:, -1] = c
    return Z


# ----------------------------------------------------------------------------------------------------------- base regressors
def _base(kind: str, seed: int, heavy: bool = False):
    if kind == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                                min_child_weight=40 if not heavy else 80, reg_lambda=10.0, random_state=seed, **xgb_params())
    if kind == "lgb":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=250, num_leaves=8, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 min_child_samples=80, reg_lambda=10.0, random_state=seed, n_jobs=8, **lightgbm_params())
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=10, random_seed=seed, verbose=0, **catboost_params())


def _fit(kind: str, X, y, seed: int, sw=None):
    m = _base(kind, seed)
    m.fit(X, y, sample_weight=sw) if sw is not None else m.fit(X, y)
    if kind == "xgb":
        try:
            m.get_booster().set_param({"device": "cpu"})      # never leave a CUDA booster behind
        except Exception:                                      # pragma: no cover
            pass
    return m


def _pred(m, X) -> np.ndarray:
    return np.asarray(m.predict(X), dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------- learners
def fit_learner(name: str, X, y, w, seed: int = 0):
    """Fit one meta-learner on (X, y, w); returns a callable cate(Xnew) -> CATE (y units) for rows that already carry the copy column."""
    kind, meta = name.split("_")
    if meta == "S" and kind == "ridge":
        mu, sd = X.mean(0), X.std(0) + 1e-6

        def feat(A, t):
            Z = (A - mu) / sd
            return np.concatenate([Z, t[:, None], Z * t[:, None]], 1)
        m = Ridge(alpha=300.0).fit(feat(X, w), y)
        return lambda A: m.predict(feat(A, np.ones(len(A), np.float32))) - m.predict(feat(A, np.zeros(len(A), np.float32)))
    if meta == "S":
        m = _fit(kind, np.concatenate([X, w[:, None]], 1), y, seed)
        return lambda A: _pred(m, np.c_[A, np.ones(len(A))]) - _pred(m, np.c_[A, np.zeros(len(A))])
    t1, t0 = w > 0, w <= 0
    if meta == "T":
        m1, m0 = _fit(kind, X[t1], y[t1], seed), _fit(kind, X[t0], y[t0], seed + 1)
        return lambda A: _pred(m1, A) - _pred(m0, A)
    if meta == "X":
        m1, m0 = _fit(kind, X[t1], y[t1], seed), _fit(kind, X[t0], y[t0], seed + 1)
        d1, d0 = y[t1] - _pred(m0, X[t1]), _pred(m1, X[t0]) - y[t0]
        g1, g0 = _fit(kind, X[t1], d1, seed + 2), _fit(kind, X[t0], d0, seed + 3)
        return lambda A: 0.5 * _pred(g1, A) + 0.5 * _pred(g0, A)             # known propensity 0.5
    if meta == "R":
        mhat = np.zeros(len(y))                                               # inner 2-fold OOF outcome nuisance
        for tr, te in StratifiedKFold(2, shuffle=True, random_state=seed).split(X, w):
            mhat[te] = _pred(_fit(kind, X[tr], y[tr], seed + 4), X[te])
        pseudo = (y - mhat) / (w - 0.5)                                       # weight (w-e)^2 is constant at e=0.5
        g = _fit(kind, X, pseudo, seed + 5)
        return lambda A: _pred(g, A)
    raise ValueError(name)


def predict_marginal(cate, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(CATE marginalised over copy, CATE at copy=0, CATE at copy=1)."""
    t0, t1 = cate(_with_copy(X, 0.0)), cate(_with_copy(X, 1.0))
    return 0.5 * (t0 + t1), t0, t1


def cross_fit_cate(s: dict, outcome: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold marginal / copy=0 / copy=1 CATE of `outcome` for learner `name` (original y units)."""
    sc = s["y_scale"][outcome]
    y = s["y"][outcome].astype(np.float64) / sc
    out = [np.zeros(len(y)) for _ in range(3)]
    for k, (tr, te) in enumerate(StratifiedKFold(s["folds"], shuffle=True, random_state=s["seed"]).split(s["X"], s["cell"])):
        cate = fit_learner(name, s["X"][tr], y[tr], s["w"][tr], s["seed"] + k)
        for o, v in zip(out, predict_marginal(cate, s["X"][te])):
            o[te] = v * sc
    return tuple(out)


# ----------------------------------------------------------------------------------------------------------- metrics
def qini(tau: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Observed Qini coefficient (area between the incremental-gain curve and the random line, per row) and AUUC; both in y units."""
    o = np.argsort(-tau)
    yt, yc = np.cumsum((y * w)[o]), np.cumsum((y * (1 - w))[o])
    nt, nc = np.cumsum(w[o]), np.cumsum(1 - w[o])
    q = yt - yc * np.where(nc > 0, nt / np.maximum(nc, 1), 0)
    q = np.concatenate([[0.0], q])
    n = len(y)
    rand = q[-1] * np.arange(n + 1) / n
    return {"qini_coef": float(np.mean(q - rand) / n), "auuc": float(np.mean(q) / n)}


def uplift_diff(y, w) -> tuple[float, float]:
    if w.sum() < 2 or (1 - w).sum() < 2:
        return 0.0, 0.0
    a, b = y[w > 0], y[w <= 0]
    return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def evaluate(tau, s: dict, outcome: str, tau_c=None) -> dict:
    """Recovery of the truth (Spearman, Pearson, RMSE = PEHE-like), observed Qini/AUUC, top-decile uplifts."""
    tr, y, w = s["truth"][outcome], s["y"][outcome].astype(np.float64), s["w"].astype(np.float64)
    k = len(tau) // 10
    top = np.argsort(-tau)[:k]
    bot = np.argsort(tau)[:k]
    obs_top, se_top = uplift_diff(y[top], w[top])
    obs_all, se_all = uplift_diff(y, w)
    res = {"spearman": _safe(spearmanr, tau, tr), "pearson": _safe(pearsonr, tau, tr),
           "pehe_rmse": float(np.sqrt(np.mean((tau - tr) ** 2))), "bias": float(np.mean(tau) - np.mean(tr)),
           "ate_est": float(np.mean(tau)), "ate_true": float(np.mean(tr)), "ate_observed": obs_all, "ate_observed_se": se_all,
           "top_decile_true_cate": float(tr[top].mean()), "bottom_decile_true_cate": float(tr[bot].mean()),
           "top_decile_observed_uplift": obs_top, "top_decile_observed_se": se_top,
           "oracle_top_decile_true_cate": float(np.sort(tr)[-k:].mean()), **qini(tau, y, w)}
    g = s.get("group")
    if g is not None:                                   # realised potential outcomes are binary draws -> also score at group level (denoised truth)
        gt = pd.Series(tr).groupby(g).transform("mean").to_numpy()
        gp = pd.Series(tau).groupby(g).transform("mean").to_numpy()
        ug = pd.DataFrame({"g": g, "t": gt, "p": gp}).drop_duplicates("g")
        res["group_spearman"] = _safe(spearmanr, ug["p"].to_numpy(), ug["t"].to_numpy())
        res["group_pearson"] = _safe(pearsonr, ug["p"].to_numpy(), ug["t"].to_numpy())
        res["group_rmse"] = float(np.sqrt(np.mean((ug["p"] - ug["t"]) ** 2)))
    if tau_c is not None:
        for c in (0, 1):
            res[f"spearman_copy{c}"] = _safe(spearmanr, tau_c[c], s["truth_c"][outcome][c])
            res[f"pehe_rmse_copy{c}"] = float(np.sqrt(np.mean((tau_c[c] - s["truth_c"][outcome][c]) ** 2)))
    return res


def _safe(f, a, b) -> float | None:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    v = float(f(a, b)[0])
    return v if np.isfinite(v) else None


# ----------------------------------------------------------------------------------------------------------- run
def run(df: pd.DataFrame, cfg: dict, store: dict | None = None, learners: list[str] | None = None) -> dict:
    s = store or get_store(df, cfg["seed"])
    names = learners or LEARNERS
    res: dict = {"learners": {}, "treatment": "visual_room (Room_Hero=1 vs Lifestyle=0), copy_descriptive as covariate, marginalised over copy",
                 "n_rows": int(len(df)), "folds": s["folds"]}
    t_all = time.time()
    for o in OUTCOMES:
        for nm in names:
            t0 = time.time()
            tau, t0c, t1c = cross_fit_cate(s, o, nm)
            s["tau"].setdefault(o, {})[nm] = tau
            s["tau_c"].setdefault(o, {})[nm] = (t0c, t1c)
            res["learners"][f"{o}/{nm}"] = {**evaluate(tau, s, o, (t0c, t1c)), "time_s": time.time() - t0}
            log.info("%s/%s %.1fs spearman=%s", o, nm, time.time() - t0, res["learners"][f"{o}/{nm}"]["spearman"])
    res["best"] = {}
    for o in OUTCOMES:
        rows = {n: res["learners"][f"{o}/{n}"] for n in names}
        ok = {n: r for n, r in rows.items() if r["spearman"] is not None}
        bs = max(ok, key=lambda n: ok[n].get("group_spearman") or -9)
        bq = max(rows, key=lambda n: rows[n]["qini_coef"])
        res["best"][o] = {"by_spearman": bs, "spearman": ok[bs]["spearman"], "group_spearman": ok[bs].get("group_spearman"), "by_qini": bq, "qini_coef": rows[bq]["qini_coef"],
                          "ate_true": rows[bs]["ate_true"], "ate_est_best": rows[bs]["ate_est"],
                          "shortfall": f"row-level Spearman {ok[bs]['spearman']:.2f} (capped: truth is a realised binary draw), group-level {ok[bs].get('group_spearman') or 0:.2f}"}
    res["time_s"] = time.time() - t_all
    res["caveats"] = ["SIMULATED data; truth available only because potential outcomes were generated.",
                      "Click is ~3% rare so per-guest CATE is mostly noise; revenue is a heavy-tailed hurdle outcome and is far harder.",
                      "Creative-encoder scores not used as features (they are functions of the assigned cell).",
                      "Observed Qini/top-decile uplifts carry sampling error (see *_se)."]
    return res


if __name__ == "__main__":
    import json
    from src.utils.gpu_backend import load_config
    d = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    out = run(d, load_config())
    print(json.dumps(out["best"], indent=1), out["time_s"])
