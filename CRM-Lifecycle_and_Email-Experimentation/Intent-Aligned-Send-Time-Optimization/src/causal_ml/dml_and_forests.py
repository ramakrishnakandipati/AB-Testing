"""Stage 6b - Double Machine Learning for the primary outcome (revenue per email, RPE) with EconML.

  * LinearDML       - CATE linear in the CRM features AFTER orthogonalisation, with a separate linear CATE per stream (stream-specific
                      intercept + slopes, because the three streams differ ~15x in scale).  Gives ATEs with valid CIs.
  * CausalForestDML - honest generalised random forest on the orthogonalised residuals (non-linear CATE), one forest PER STREAM (a pooled
                      forest smoothed the ~15x scale differences across streams and shrank the trigger effect by ~40%).

Nuisances: outcome model = XGBoost (CPU, shallow); treatment model = the known constant propensity (randomised 50/50), via a
prior-only classifier.  CATEs are CROSS-FITTED across guests; each fit (a LinearDML, or one stream's forest) trains on at most
`causal_ml.dml_max_n` rows (the causal forest does not scale linearly), and scores every held-out guest.  EconML runs on the CPU.

Result keys of `run`:
  models                 {dml_linear | dml_forest: {pooled: M, streams: {stream: M}, time_s, folds, train_rows_per_fit}}  (M as in
                         meta_learners: ATE_dr with CI vs ate_true, Spearman / Pearson / RMSE vs truth, Qini, uplift@k, deciles ...)
  econml_ate             {dml_linear | dml_forest: {pooled|stream: {ate, ci95, se, ate_true, covers_true, (n_fit)}}}   EconML's own inference
  linear_dml_top_coefs   per stream: largest |z| CATE coefficients (standardised features)
  forest_importance      {pooled: top-10 (stream-share weighted), streams: {stream: top-10}} CausalForest feature importances
  cate_by_segment        rows by stream x segment: n, true / observed / estimated mean CATE per model
  cate_by_fatigue        same, by contacts_last_30d band (the generator's unsubscribe / revenue harm sits in over-mailed guests)
  observed               model-free difference-in-means ATE per group
  notes                  honesty notes
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger, log_acceleration_status  # noqa: E402

log = get_logger("causal_ml.dml_and_forests")


def _y_model(seed: int):
    return xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                            reg_lambda=5.0, tree_method="hist", device="cpu", n_jobs=8, random_state=seed)


def _make(kind: str, seed: int):
    from econml.dml import CausalForestDML, LinearDML
    common = dict(model_y=_y_model(seed), model_t=DummyClassifier(strategy="prior"), discrete_treatment=True, random_state=seed)
    if kind == "linear":
        return LinearDML(cv=3, fit_cate_intercept=False, **common)
    return CausalForestDML(n_estimators=200, min_samples_leaf=40, max_samples=0.4, cv=2, n_jobs=8, **common)


def stream_blocks(s: dict) -> tuple[np.ndarray, list[str]]:
    """CATE features for LinearDML: one block per stream = [stream indicator, standardised numeric covariates, one segment dummy where the
    stream has two segments], zero outside the stream.  Equivalent to a separate linear CATE per stream, fitted jointly."""
    cols, X = s["cols"], s["X"]
    drop = {"hist_open_sun", "hist_open_night"}                    # each share family sums to 1: drop one of each (collinear with the intercept)
    num_ix = [i for i, c in enumerate(cols) if "=" not in c and not c.startswith("log_") and c not in drop]
    blocks, names = [], []
    for st in D.STREAMS:
        m = (s["stream"] == st).astype(np.float32)[:, None]
        segs = [g for g in D.SEGMENTS if D.NATIVE_STREAM[g] == st]
        use = num_ix + [cols.index(f"guest_segment={g}") for g in segs[:-1]]
        use = [i for i in use if X[m[:, 0] > 0][:, i].std() > 1e-6]            # e.g. cart value is 0 outside the recovery stream
        blocks += [m, X[:, use] * m]
        names += [f"{st}|intercept"] + [f"{st}|{cols[i]}" for i in use]
    return np.concatenate(blocks, 1).astype(np.float32), names


def cross_fit_linear(Xc: np.ndarray, y: np.ndarray, w: np.ndarray, strata: np.ndarray, folds: int, max_n: int, seed: int) -> np.ndarray:
    """Out-of-fold LinearDML CATE; each fold model is fitted on at most `max_n` rows drawn from the training folds."""
    tau = np.zeros(len(Xc))
    rng = np.random.default_rng(seed)
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xc, strata)):
        if len(tr) > max_n:
            tr = rng.choice(tr, max_n, replace=False)
        est = _make("linear", seed + k)
        est.fit(y[tr], w[tr].astype(int), X=Xc[tr])
        tau[te] = np.asarray(est.effect(Xc[te])).ravel()
    return tau


def cross_fit_forest(s: dict, folds: int, max_n: int, seed: int) -> tuple[np.ndarray, dict]:
    """Out-of-fold CausalForestDML CATE, one forest per stream and fold (each fit uses <= max_n rows of that stream's training folds).
    Returns the CATE vector and the fold-0 forest of each stream (reused for EconML inference and importances)."""
    tau, ests = np.zeros(len(s["w"])), {}
    rng = np.random.default_rng(seed)
    for st in D.STREAMS:
        ix = np.flatnonzero(s["stream"] == st)
        X, y, w = s["X"][ix], s["y"][ix], s["w"][ix]
        for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, w)):
            if len(tr) > max_n:
                tr = rng.choice(tr, max_n, replace=False)
            est = _make("forest", seed + k)
            est.fit(y[tr], w[tr].astype(int), X=X[tr])
            tau[ix[te]] = np.asarray(est.effect(X[te])).ravel()
            if k == 0:
                ests[st] = est
        log.info("forest %s done", st)
    return tau, ests


def forest_inference(ests: dict, s: dict, n_cap: int, seed: int) -> dict:
    """EconML ATE inference per stream (on <= n_cap rows) and a pooled estimate that weights the stream CIs by stream size (ignoring
    the covariance between independently fitted streams)."""
    out = {}
    for st in D.STREAMS:
        ix = np.flatnonzero(s["stream"] == st)
        ix = ix if len(ix) <= n_cap else np.random.default_rng(seed).choice(ix, n_cap, replace=False)
        inf = ests[st].ate_inference(s["X"][ix])
        lo, hi = inf.conf_int_mean()
        pt, lo, hi = float(np.ravel(inf.mean_point)[0]), float(np.ravel(lo)[0]), float(np.ravel(hi)[0])
        out[st] = {"ate": pt, "ci95": [lo, hi], "se": (hi - lo) / 3.92}
    shares = {st: float((s["stream"] == st).mean()) for st in D.STREAMS}
    pt = sum(shares[st] * out[st]["ate"] for st in D.STREAMS)
    se = float(np.sqrt(sum((shares[st] * out[st]["se"]) ** 2 for st in D.STREAMS)))
    out["pooled"] = {"ate": pt, "ci95": [pt - 1.96 * se, pt + 1.96 * se], "se": se}
    return out


def linear_inference(Xc: np.ndarray, y: np.ndarray, w: np.ndarray, s: dict, max_n: int, seed: int) -> tuple[dict, object]:
    """One LinearDML fit on <= max_n rows; EconML's HC-robust ATE inference pooled and per stream."""
    ix = np.random.default_rng(seed + 11).choice(len(Xc), min(len(Xc), max_n), replace=False)
    est = _make("linear", seed)
    est.fit(y[ix], w[ix].astype(int), X=Xc[ix])
    out = {}
    for g, m in ML.group_masks(s).items():
        inf = est.ate_inference(Xc[m])
        lo, hi = inf.conf_int_mean()
        pt, lo, hi = float(np.ravel(inf.mean_point)[0]), float(np.ravel(lo)[0]), float(np.ravel(hi)[0])
        out[g] = {"ate": pt, "ci95": [lo, hi], "se": (hi - lo) / 3.92, "n_fit": int(len(ix))}
    return out, est


def _top_coefs(est, names: list[str], k: int = 6) -> dict:
    coef = np.asarray(est.coef_).ravel()
    se = np.asarray(est.coef__inference().stderr).ravel()
    z = coef / np.where(se > 0, se, np.nan)
    out = {}
    for st in D.STREAMS:
        ix = [i for i, n in enumerate(names) if n.startswith(st + "|") and not n.endswith("|intercept") and np.isfinite(z[i])]
        ix = sorted(ix, key=lambda i: -abs(z[i]))[:k]
        out[st] = [{"feature": names[i].split("|", 1)[1], "coef": float(coef[i]), "se": float(se[i]), "z": float(z[i])} for i in ix]
    return out


def seg_table(df: pd.DataFrame, s: dict, models: dict[str, np.ndarray], by: list[str] | str, labels: pd.Series | None = None) -> list[dict]:
    """Estimated vs true mean CATE per group (+ the model-free difference-in-means with its SE)."""
    if labels is None:
        keys = by if isinstance(by, list) else [by]
        g = df[keys]
    else:
        keys = ["campaign_stream", "band"]
        g = pd.DataFrame({"campaign_stream": df.campaign_stream.to_numpy(), "band": labels.astype(str).to_numpy()})
    rows = []
    for key, ix in g.groupby(keys, sort=True).indices.items():
        key = key if isinstance(key, tuple) else (key,)
        u, se = ML._uplift(s["y"][ix], s["w"][ix])
        true = float(s["truth"]["rpe"][ix].mean())
        rows.append({**{k: v for k, v in zip(keys, key)}, "n": int(len(ix)), "true_cate": true, "observed_uplift": u, "observed_se": se,
                     "models": {n: {"est": float(t[ix].mean()), "abs_err": float(abs(t[ix].mean() - true))} for n, t in models.items()}})
    return rows


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    log_acceleration_status(__name__)
    s = ML.ensure_store(df, store)
    seed, max_n = cfg["experiment"]["seed"], cfg["causal_ml"]["dml_max_n"]
    Xc, names = stream_blocks(s)
    mu0 = ML.ref_mu0(s)
    res: dict = {"models": {}, "econml_ate": {}}
    notes: list[str] = []

    t0 = time.time()
    s["tau"]["dml_linear"] = cross_fit_linear(Xc, s["y"], s["w"], s["strata"], 3, max_n, seed)
    t_lin = time.time() - t0
    t0 = time.time()
    s["tau"]["dml_forest"], ests = cross_fit_forest(s, 2, max_n, seed)
    t_for = time.time() - t0
    for name, tt, folds in (("dml_linear", t_lin, 3), ("dml_forest", t_for, 2)):
        s["mu0"][name] = mu0 if mu0 is not None else np.zeros(len(s["w"]))
        res["models"][name] = {**ML.evaluate(s["tau"][name], s, mu0), "time_s": tt, "folds": folds,
                               "train_rows_per_fit": int(min(max_n, len(s["w"]) * (folds - 1) // folds))}
        log.info("%s cross-fit %.1fs", name, tt)

    t0 = time.time()
    try:
        res["econml_ate"]["dml_linear"], est = linear_inference(Xc, s["y"], s["w"], s, max_n, seed)
        res["linear_dml_top_coefs"] = _top_coefs(est, names)
    except Exception as e:                                                          # pragma: no cover
        res["econml_ate"]["dml_linear"] = {"error": str(e)}
        notes.append(f"EconML inference failed for dml_linear: {e}")
    try:
        res["econml_ate"]["dml_forest"] = forest_inference(ests, s, 6000, seed)
        imp = {st: np.asarray(ests[st].feature_importances_) for st in D.STREAMS}
        share = {st: float((s["stream"] == st).mean()) for st in D.STREAMS}
        top = lambda v: [{"feature": s["cols"][i], "importance": float(v[i])} for i in np.argsort(-v)[:10]]      # noqa: E731
        res["forest_importance"] = {"pooled": top(sum(share[st] * imp[st] for st in D.STREAMS)),
                                    "streams": {st: top(imp[st]) for st in D.STREAMS}}
    except Exception as e:                                                          # pragma: no cover
        res["econml_ate"]["dml_forest"] = {"error": str(e)}
        notes.append(f"EconML inference failed for dml_forest: {e}")
    log.info("EconML inference %.1fs", time.time() - t0)

    best_meta = max((k for k in s["tau"] if k.split("_")[0] in ML.LEARNERS and k in s["mu0"] and not k.startswith("dml")),
                    key=lambda k: ML.qini_coefficient(s["tau"][k], s["y"], s["w"])["qini_coef"])
    mods = {"dml_linear": s["tau"]["dml_linear"], "dml_forest": s["tau"]["dml_forest"], best_meta: s["tau"][best_meta]}
    band = pd.cut(df.contacts_last_30d, [-1, 2, 5, 7, 99], labels=["0-2 contacts", "3-5", "6-7", "8+"])
    for blk in res["econml_ate"].values():                                          # EconML CI vs the true sample ATE
        for g, m in ML.group_masks(s).items():
            if isinstance(blk.get(g), dict) and "ci95" in blk[g]:
                tt = float(s["truth"]["rpe"][m].mean())
                blk[g].update({"ate_true": tt, "covers_true": bool(blk[g]["ci95"][0] <= tt <= blk[g]["ci95"][1])})
    res.update({"observed": ML._obs_block(s), "best_meta_learner_by_qini": best_meta,
                "cate_by_segment": seg_table(df, s, mods, ["campaign_stream", "guest_segment"]),
                "cate_by_fatigue": seg_table(df, s, mods, "band", labels=band)})
    lin, frs = res["models"]["dml_linear"], res["models"]["dml_forest"]
    notes += [
        "SIMULATED data; DML targets the effect of the randomised STO policy on revenue per email (cate_rpe_true), averaged over the slot draw.",
        f"Within-stream Spearman vs truth - LinearDML: Leisure {lin['streams'][D.LEISURE]['spearman']:.2f}, F&B {lin['streams'][D.FNB]['spearman']:.2f}, "
        f"trigger {lin['streams'][D.TRIGGER]['spearman']:.2f}; CausalForestDML: {frs['streams'][D.LEISURE]['spearman']:.2f}, "
        f"{frs['streams'][D.FNB]['spearman']:.2f}, {frs['streams'][D.TRIGGER]['spearman']:.2f}.",
        f"Each fit uses <= {max_n} rows (forests do not scale linearly), i.e. 40-80% of a stream's training folds, so the forests are "
        "expected to lag the boosted meta-learners that use every training row.",
        "ate_dr (inside each model block) is the doubly-robust CI from out-of-fold predictions on all rows; econml_ate is EconML's own "
        "inference from one fit on the subsample (wider; the forest pooled CI ignores covariance between streams).",
    ]
    res["notes"] = notes
    return res
