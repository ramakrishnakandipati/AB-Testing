"""Serving bundle for `/predict-uplift`: trained on all rows, CPU-only at prediction time.

For each guest (raw CRM columns in) the bundle returns the effect of the randomised STO policy vs the uniform Thursday batch:

  cate_rpe           ensemble CATE of revenue per email, USD: mean of a ridge S-learner, an XGBoost S-learner and an XGBoost X-learner (the three
                     best pooled learners in the benchmark), fitted on revenue / stream scale, then SHRUNK by the observed calibration slope
                     (3-fold out-of-fold, `fatigue_policy.calibration_slope`) and re-anchored on the stream's randomised ATE:
                     anchor + slope * (raw - mean raw).  `cate_rpe_raw` is the unshrunk ensemble.
  cate_conversion    CATE of the booking probability (regularised logistic S-learner, probability points; unshrunk)
  cate_unsub         CATE of the unsubscribe probability (same estimator, re-anchored on each stream's randomised unsubscribe ATE but NOT
                     shrunk further - its observed calibration slope (0 to 0.2, se 0.25) is not identifiable; `cate_unsub_raw` is the plain model)
  net_value_usd      incremental net value of the STO send vs the batch = margin*cate_rpe - LTV*cate_unsub - send_cost (config `economics`)
  action             'STO_send' (net > 0) | 'suppress' (net <= 0 and cate_unsub > 0: a sleeping dog) | 'hold_to_batch' (net <= 0 otherwise)
  *_lo / *_hi        ROUGH band = 10th-90th percentile of a 30-resample bootstrap of the ridge component only, applied around the ensemble.  It
                     captures sampling uncertainty of the linear part, NOT the noise of an individual guest's revenue nor tree-model
                     uncertainty, so it is far narrower than an honest 80% interval for a single guest's true effect (the training log
                     records how often it contains the simulated truth: `meta.check_simulation_only.*.band_covers_true_share`).

Boosted models are trained on the GPU and then forced to CPU before they are stored; importing this module does not initialise CUDA
(CUDA boosters living inside FastAPI worker threads crash the process at thread-pool teardown on Windows).

API: train_bundle(df, cfg) -> path | load_bundle() -> dict | predict_uplift(bundle, row_df) -> dict | predict_uplift_batch(bundle, df) -> DataFrame
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import fatigue_policy as FP  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.serving")
BUNDLE_PATH = ROOT / "outputs" / "models" / "uplift_serving.joblib"
N_BOOT = 30
RIDGE_ALPHA = 300.0
LOGIT_C = 0.01


def _inter(X: np.ndarray, w) -> np.ndarray:
    w = np.broadcast_to(np.asarray(w, dtype=np.float32), (len(X),))
    return np.c_[X, w, X * w[:, None]].astype(np.float32)


def _fit_ridge(Xs: np.ndarray, ys: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Ridge S-learner with interactions: tau(x) = coef_w + x . coef_int."""
    m = Ridge(alpha=RIDGE_ALPHA).fit(_inter(Xs, w), ys)
    d = Xs.shape[1]
    return float(m.coef_[d]), m.coef_[d + 1:].astype(np.float64).copy()


def _fit_x_learner(Xs: np.ndarray, ys: np.ndarray, w: np.ndarray, seed: int) -> dict:
    t, c = w == 1, w == 0
    mu1 = ML.to_cpu(ML.make_model("xgb", False, seed).fit(Xs[t], ys[t]))           # CPU before any predict: no CUDA booster is kept
    mu0 = ML.to_cpu(ML.make_model("xgb", False, seed + 1).fit(Xs[c], ys[c]))
    d1 = ys[t] - mu0.predict(Xs[t])
    d0 = mu1.predict(Xs[c]) - ys[c]
    tau1 = ML.to_cpu(ML.make_model("xgb", False, seed + 2).fit(Xs[t], d1))
    tau0 = ML.to_cpu(ML.make_model("xgb", False, seed + 3).fit(Xs[c], d0))
    return {"mu0": mu0, "tau1": tau1, "tau0": tau0}


def _members(b: dict, Xs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-member CATE in scaled-revenue units (ridge, S-learner XGB, X-learner XGB) + the X-learner control prediction."""
    ridge = b["ridge_w"] + Xs @ b["ridge_int"]
    s = b["s_xgb"]
    s_tau = s.predict(_inter(Xs, 1.0)) - s.predict(_inter(Xs, 0.0))
    x = b["x_xgb"]
    x_tau = 0.5 * (x["tau0"].predict(Xs) + x["tau1"].predict(Xs))
    return {"ridge": ridge, "s_xgb": s_tau, "x_xgb": x_tau, "mu0": x["mu0"].predict(Xs)}


def _stream_arrays(b: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    st = df.campaign_stream.to_numpy()
    sc = np.array([b["stream_scale"].get(x, b["mean_scale"]) for x in st])
    ident = {"slope": 1.0, "center": 0.0, "anchor": 0.0}                       # unseen stream: no shrinkage, no re-anchoring (anchor = center)
    r = [b["shrink_rpe"].get(x, ident) for x in st]
    u = [b["shrink_unsub"].get(x, ident) for x in st]
    g = lambda rows, k: np.array([q[k] for q in rows])                         # noqa: E731
    return {"scale": sc, "slope": g(r, "slope"), "center": g(r, "center"), "anchor": g(r, "anchor"),
            "slope_u": g(u, "slope"), "center_u": g(u, "center"), "anchor_u": g(u, "anchor")}


# ---------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------
def train_bundle(df: pd.DataFrame, cfg: dict) -> str:
    """Fit every member on all rows (GPU allowed, boosters moved to CPU), calibrate on 3-fold out-of-fold predictions, bootstrap the ridge
    component for the rough band, and save the bundle to BUNDLE_PATH."""
    t0 = time.time()
    seed = cfg["experiment"]["seed"]
    s = ML.prepare(df)
    X, cols = D.design_matrix(df)
    mu, sd = X.mean(0), np.where(X.std(0) < 1e-6, 1.0, X.std(0))
    Xs = ((X - mu) / sd).astype(np.float32)
    w, scale = s["w"], s["y_scale"]
    ys = s["y"] / scale
    econ = FP.economics(cfg)

    # members on all rows
    ridge_w, ridge_int = _fit_ridge(Xs, ys, w)
    s_xgb = ML.to_cpu(ML.make_model("xgb", False, seed).fit(_inter(Xs, w), ys))
    x_xgb = _fit_x_learner(Xs, ys, w, seed + 10)
    rng = np.random.default_rng(seed)
    boot_w, boot_int = [], []
    for _ in range(N_BOOT):
        ix = rng.integers(0, len(Xs), len(Xs))
        bw, bi = _fit_ridge(Xs[ix], ys[ix], w[ix])
        boot_w.append(bw)
        boot_int.append(bi)

    # logistic S-learners for the probability outcomes
    logit = {}
    for key in ("y_conv", "y_unsub"):
        logit[key] = LogisticRegression(C=LOGIT_C, max_iter=500).fit(np.c_[Xs, w, Xs * w[:, None]], s[key])

    # out-of-fold ensemble (3 folds) -> calibration slopes per stream + a truth check (simulation only)
    folds = 3
    oof = [ML.cross_fit(l, k, Xs, s["y"], w, folds, seed, s["strata"], scale)[0] for l, k in (("linear", "ridge"), ("s", "xgb"), ("x", "xgb"))]
    tau_oof = np.mean(oof, 0)
    tau_u_oof = ML.logit_s_cate(Xs, s["y_unsub"], w, folds, seed + 101, s["strata"], LOGIT_C)
    sign = 4 * w - 2                                                       # IPW sign for a 0.5 propensity
    # The observed calibration slope of the unsubscribe CATE is not identifiable (0 to 0.2 +- 0.25 pooled over the three streams; clipped it
    # collapses to 0 in some fold structures, which would delete all individual variation and make 'suppress' unreachable).  The
    # logistic S-learner is already L2-regularised (C chosen by held-out log-loss), so it is served with slope 1 and re-anchored per stream.
    unsub_slope = FP.unsub_calibration(s, tau_u_oof)
    shrink_rpe, shrink_un, check = {}, {}, {}
    for st in D.STREAMS:
        m = s["stream"] == st
        shrink_rpe[st] = {"slope": FP.calibration_slope(sign[m] * s["y"][m], tau_oof[m]), "center": float(tau_oof[m].mean()),
                          "anchor": float((sign[m] * s["y"][m]).mean())}
        shrink_un[st] = {"slope": 1.0, "center": float(tau_u_oof[m].mean()), "anchor": float((sign[m] * s["y_unsub"][m]).mean())}
        check[st] = {"oof_spearman_vs_true_cate_rpe": float(stats.spearmanr(tau_oof[m], s["truth"]["rpe"][m]).statistic),
                     "oof_ate_rpe": float(tau_oof[m].mean()), "true_ate_rpe": float(s["truth"]["rpe"][m].mean()),
                     "observed_ate_rpe": shrink_rpe[st]["anchor"]}

    bundle = {"mean": mu, "std": sd, "cols": cols, "ridge_w": ridge_w, "ridge_int": ridge_int, "s_xgb": s_xgb, "x_xgb": x_xgb,
              "boot_w": np.array(boot_w), "boot_int": np.array(boot_int), "logit_conv": logit["y_conv"], "logit_unsub": logit["y_unsub"],
              "stream_scale": s["stream_scale"], "mean_scale": float(np.mean(list(s["stream_scale"].values()))),
              "shrink_rpe": shrink_rpe, "shrink_unsub": shrink_un, "economics": econ,
              "meta": {"trained_rows": int(len(df)), "train_seconds": round(time.time() - t0, 1), "oof_folds": folds, "n_boot": N_BOOT,
                       "members": ["ridge_s", "xgb_s", "xgb_x"], "check_simulation_only": check,
                       "unsub_observed_calibration_slope": unsub_slope,
                       "note": "SIMULATED data; economics are assumptions; interval is a rough ridge-bootstrap band; in the benchmark the thresholded "
                               "`action` does NOT beat sending everyone (the STO effect is positive for ~94% of guests and individual effects are "
                               "noisy) - read net_value_usd with its band rather than the action alone"}}
    # centre of the shrinkage = mean of the FULL-FIT raw prediction per stream (so a re-anchored in-sample ATE equals the randomised ATE)
    raw = predict_uplift_batch(bundle, df)
    for st in D.STREAMS:
        m = (s["stream"] == st)
        bundle["shrink_rpe"][st]["center"] = float(raw.cate_rpe_raw.to_numpy()[m].mean())
        bundle["shrink_unsub"][st]["center"] = float(raw.cate_unsub_raw.to_numpy()[m].mean())
    pred = predict_uplift_batch(bundle, df)                                         # in-sample sanity check of the band (simulation only)
    for st in D.STREAMS:
        m = (s["stream"] == st)
        t = s["truth"]["rpe"][m]
        check[st]["band_covers_true_share"] = float(((t >= pred.cate_rpe_lo.to_numpy()[m]) & (t <= pred.cate_rpe_hi.to_numpy()[m])).mean())
        check[st]["served_ate_rpe"] = float(pred.cate_rpe.to_numpy()[m].mean())
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    log.info("serving bundle saved -> %s (%.1fs)", BUNDLE_PATH, time.time() - t0)
    return str(BUNDLE_PATH)


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    return joblib.load(path)


# ---------------------------------------------------------------------------------------------------------------
# prediction (CPU only; never touches CUDA)
# ---------------------------------------------------------------------------------------------------------------
def predict_uplift_batch(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Uplift quantities for MANY guests at once (raw CRM columns in; one row of predictions per guest out, same index)."""
    X, _ = D.design_matrix(df)
    Xs = ((X - bundle["mean"]) / bundle["std"]).astype(np.float32)
    mem = _members(bundle, Xs)
    a = _stream_arrays(bundle, df)
    raw = np.mean([mem["ridge"], mem["s_xgb"], mem["x_xgb"]], 0) * a["scale"]                  # USD per email
    unseen = ~df.campaign_stream.isin(list(bundle["shrink_rpe"])).to_numpy()
    tau = np.where(unseen, raw, a["anchor"] + a["slope"] * (raw - a["center"]))
    # rough band: bootstrap spread of the ridge component, applied around the (shrunk) ensemble
    boot = (Xs @ bundle["boot_int"].T + bundle["boot_w"][None, :]) * a["scale"][:, None]
    ridge_pt = mem["ridge"] * a["scale"]
    lo_off, hi_off = np.quantile(boot, 0.10, axis=1) - ridge_pt, np.quantile(boot, 0.90, axis=1) - ridge_pt
    tau_lo, tau_hi = tau + a["slope"] * lo_off, tau + a["slope"] * hi_off

    A1, A0 = np.c_[Xs, np.ones(len(Xs)), Xs], np.c_[Xs, np.zeros(len(Xs)), np.zeros_like(Xs)]
    pc = bundle["logit_conv"]
    conv = pc.predict_proba(A1)[:, 1] - pc.predict_proba(A0)[:, 1]
    pu = bundle["logit_unsub"]
    un_raw = pu.predict_proba(A1)[:, 1] - pu.predict_proba(A0)[:, 1]
    un = np.where(unseen, un_raw, a["anchor_u"] + a["slope_u"] * (un_raw - a["center_u"]))

    econ = bundle["economics"]
    act, net = FP.decide(tau, un, econ)
    net_lo, net_hi = FP.net_value(tau_lo, un, econ), FP.net_value(tau_hi, un, econ)
    mu0 = np.maximum(mem["mu0"] * a["scale"], 0.0)
    return pd.DataFrame({"cate_rpe": tau, "cate_rpe_lo": tau_lo, "cate_rpe_hi": tau_hi, "cate_rpe_raw": raw,
                         "cate_conversion": conv, "cate_unsub": un, "cate_unsub_raw": un_raw,
                         "expected_rpe_batch": mu0, "expected_rpe_sto": mu0 + tau,
                         "margin_value_usd": econ["margin_rate"] * tau, "unsub_cost_usd": econ["unsub_ltv_loss_usd"] * un,
                         "send_cost_usd": econ["send_cost_usd"], "net_value_usd": net, "net_value_lo": net_lo, "net_value_hi": net_hi,
                         "action": act}, index=df.index)


def predict_uplift(bundle: dict, row: pd.DataFrame) -> dict:
    """Uplift decision for ONE guest (1-row DataFrame with the raw CRM columns, incl. campaign_stream and guest_segment)."""
    r = predict_uplift_batch(bundle, row).iloc[0]
    out = {k: (str(v) if k == "action" else float(v)) for k, v in r.items()}
    out["interval"] = {"kind": "bootstrap 10th-90th percentile band", "cate_rpe": [out["cate_rpe_lo"], out["cate_rpe_hi"]],
                       "net_value_usd": [out["net_value_lo"], out["net_value_hi"]],
                       "basis": "bootstrap of the ridge component only; excludes revenue noise and tree-model uncertainty, so NOT a calibrated 80% interval"}
    out["stream"] = str(row.campaign_stream.iloc[0])
    out["note"] = bundle["meta"]["note"]
    return out
