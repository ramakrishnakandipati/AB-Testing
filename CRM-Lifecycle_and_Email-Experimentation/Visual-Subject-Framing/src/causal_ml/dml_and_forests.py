"""Stage 6b - Double Machine Learning (EconML) for the Room-Hero vs Lifestyle effect on click (CTR) and revenue per email (RPE).

SIMULATED data.  Treatment = visual_room, copy_descriptive is a covariate (so the CATE can differ by copy level), known propensity 0.5
(prior-only treatment model).  Outcome nuisance = shallow XGBoost on CPU.  Two estimators per outcome:
  * LinearDML      - CATE linear in the (standardised) pre-campaign features + copy; valid ATE / group CIs from EconML.
  * CausalForestDML - honest forest on the orthogonalised residuals (non-linear CATE).
CATEs used for scoring are CROSS-FITTED (2 folds; each fit on <= `max_n` rows); EconML inference comes from one fit on a subsample.
Also fits the copy variant: effect of descriptive copy on OPEN (treatment = copy_descriptive, visual_room as covariate), LinearDML + forest.
Honest caveats: click is rare (~3%) and revenue is a heavy-tailed hurdle outcome, so CATE recovery is modest and CIs are wide; the forest
is subsampled for runtime; CIs from EconML ignore cross-fitting variance.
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
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.dml_and_forests")
GROUPS = ["guest_segment", "device_type", "property_name", "campaign_type"]


def _y_model(seed: int):
    return xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, min_child_weight=40,
                            reg_lambda=10.0, tree_method="hist", device="cpu", n_jobs=8, random_state=seed)


def _make(kind: str, seed: int, n_trees: int = 200):
    from econml.dml import CausalForestDML, LinearDML
    common = dict(model_y=_y_model(seed), model_t=DummyClassifier(strategy="prior"), discrete_treatment=True, random_state=seed)
    if kind == "linear":
        return LinearDML(cv=2, **common)
    return CausalForestDML(n_estimators=n_trees, min_samples_leaf=100, max_samples=0.4, cv=2, n_jobs=8, **common)


def linear_features(X: np.ndarray, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Standardised features for LinearDML: drop the last level of each one-hot family (collinear with the intercept)."""
    drop = {f"{c}={D.CAT_LEVELS[c][-1]}" for c in D.CAT_PRE}
    keep = [i for i, c in enumerate(cols) if c not in drop]
    Z = X[:, keep]
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    return ((Z - mu) / sd).astype(np.float32), [cols[i] for i in keep]


def _cross_fit(kind: str, Xf: np.ndarray, y: np.ndarray, w: np.ndarray, strata, max_n: int, seed: int, copy_ix: int | None,
               n_trees: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OOF (marginal, copy=0, copy=1) CATE.  copy_ix = column of the copy covariate in Xf (None: no marginalisation, all three equal)."""
    outs = [np.zeros(len(y)) for _ in range(3)]
    rng = np.random.default_rng(seed)
    for k, (tr, te) in enumerate(StratifiedKFold(2, shuffle=True, random_state=seed).split(Xf, strata)):
        if len(tr) > max_n:
            tr = rng.choice(tr, max_n, replace=False)
        est = _make(kind, seed + k, n_trees)
        est.fit(y[tr], w[tr].astype(int), X=Xf[tr])
        if copy_ix is None:
            t = np.asarray(est.effect(Xf[te])).ravel()
            for o in outs:
                o[te] = t
        else:
            ts = []
            for c in (0.0, 1.0):
                Z = Xf[te].copy()
                Z[:, copy_ix] = c if kind == "forest" else (c - COPY_MU) / COPY_SD
                ts.append(np.asarray(est.effect(Z)).ravel())
            outs[0][te], outs[1][te], outs[2][te] = 0.5 * (ts[0] + ts[1]), ts[0], ts[1]
    return tuple(outs)


COPY_MU, COPY_SD = 0.5, 0.5


def _infer(est, X: np.ndarray) -> dict:
    inf = est.ate_inference(X)
    lo, hi = inf.conf_int_mean()
    pt = float(np.ravel(inf.mean_point)[0])
    lo, hi = float(np.ravel(lo)[0]), float(np.ravel(hi)[0])
    return {"ate": pt, "ci95": [lo, hi], "se": (hi - lo) / 3.92}


def group_table(df: pd.DataFrame, s: dict, outcome: str, models: dict[str, np.ndarray], by: str) -> list[dict]:
    """Estimated vs true mean CATE per level of `by` (+ model-free difference-in-means and its SE)."""
    y, w, tr = s["y"][outcome].astype(float), s["w"].astype(float), s["truth"][outcome]
    rows = []
    for lv, ix in df.groupby(by, observed=True).indices.items():
        u, se = ML.uplift_diff(y[ix], w[ix])
        rows.append({by: str(lv), "n": int(len(ix)), "true_cate": float(tr[ix].mean()), "observed_uplift": u, "observed_se": se,
                     "models": {n: float(t[ix].mean()) for n, t in models.items()}})
    return rows


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None, max_n: int = 30000) -> dict:
    s = store or ML.get_store(df, cfg["seed"])
    seed = cfg["seed"]
    Xl, names = linear_features(s["X"], s["cols"])
    copy_l = names.index("copy_descriptive")
    copy_f = s["cols"].index("copy_descriptive")
    res: dict = {"models": {}, "econml_ate": {}, "group_tables": {}, "caveats": []}
    t_all = time.time()
    for o in ML.OUTCOMES:
        y = s["y"][o].astype(np.float64) / s["y_scale"][o]
        tau_o: dict[str, np.ndarray] = {}
        for kind, Xf, cix in (("linear", Xl, copy_l), ("forest", s["X"], copy_f)):
            t0 = time.time()
            nm = f"dml_{kind}"
            tau, t0c, t1c = _cross_fit(kind, Xf, y, s["w"], s["cell"], max_n, seed, cix)
            tau, t0c, t1c = tau * s["y_scale"][o], t0c * s["y_scale"][o], t1c * s["y_scale"][o]
            tau_o[nm] = tau
            s["tau"].setdefault(o, {})[nm] = tau
            s["tau_c"].setdefault(o, {})[nm] = (t0c, t1c)
            res["models"][f"{o}/{nm}"] = {**ML.evaluate(tau, s, o, (t0c, t1c)), "time_s": time.time() - t0, "train_rows_per_fit": max_n}
            log.info("%s/%s %.1fs", o, nm, time.time() - t0)
            # EconML inference: one fit on a subsample, ATE pooled and within each copy level
            t0 = time.time()
            ix = np.random.default_rng(seed + 3).choice(len(y), min(len(y), max_n if kind == "forest" else 60000), replace=False)
            est = _make(kind, seed)
            est.fit(y[ix], s["w"][ix].astype(int), X=Xf[ix])
            inf: dict = {}
            sub = np.random.default_rng(seed + 4).choice(len(y), 8000, replace=False) if kind == "forest" else np.arange(len(y))
            for lab, c in (("pooled", None), ("copy_vague", 0.0), ("copy_descriptive", 1.0)):
                Z = Xf[sub].copy()
                if c is not None:
                    Z[:, cix] = c if kind == "forest" else (c - COPY_MU) / COPY_SD
                r = _infer(est, Z)
                for k2 in ("ate", "ci95", "se"):
                    r[k2] = [v * s["y_scale"][o] for v in r[k2]] if k2 == "ci95" else r[k2] * s["y_scale"][o]
                if c is None:
                    tru = float(s["truth"][o].mean())
                else:
                    tru = float(s["truth_c"][o][int(c)].mean())
                r["ate_true"], r["covers_true"] = tru, bool(r["ci95"][0] <= tru <= r["ci95"][1])
                inf[lab] = r
            res["econml_ate"][f"{o}/{nm}"] = inf
            log.info("%s/%s inference %.1fs", o, nm, time.time() - t0)
        for by in GROUPS:
            res["group_tables"].setdefault(o, {})[by] = group_table(df, s, o, tau_o, by)
    # copy variant: descriptive copy -> open (treatment = copy, visual as covariate)
    t0 = time.time()
    keep = [i for i, c in enumerate(s["cols"]) if c != "copy_descriptive"]
    Xc = np.concatenate([s["X"][:, keep], s["w"][:, None]], 1)
    yo = df[D.Y_OPEN].to_numpy(np.float64)
    wc = s["copy"]
    truth = 0.5 * ((df["y_open_c1"] - df["y_open_c0"]) + (df["y_open_c3"] - df["y_open_c2"])).to_numpy()
    xl, _ = linear_features(Xc, [s["cols"][i] for i in keep] + ["visual_room"])
    out_c = {}
    for kind, Xf in (("linear", xl), ("forest", Xc)):
        rng = np.random.default_rng(seed)
        est = _make(kind, seed)
        ix = rng.choice(len(yo), min(len(yo), 40000 if kind == "linear" else 20000), replace=False)
        est.fit(yo[ix], wc[ix].astype(int), X=Xf[ix])
        tau = np.zeros(len(yo))
        te = np.setdiff1d(np.arange(len(yo)), ix)
        tau[te] = np.asarray(est.effect(Xf[te])).ravel()
        tau[ix] = np.asarray(est.effect(Xf[ix])).ravel()          # in-sample for the training slice; scored on held-out rows below
        sub = np.random.default_rng(seed + 9).choice(te, min(len(te), 8000), replace=False)
        inf = _infer(est, Xf[sub])
        inf["ate_true"] = float(truth.mean())
        inf["covers_true"] = bool(inf["ci95"][0] <= inf["ate_true"] <= inf["ci95"][1])
        inf["held_out_spearman_vs_truth"] = ML._safe(ML.spearmanr, tau[te], truth[te])
        inf["held_out_group_spearman"] = _group_corr(df.iloc[te], tau[te], truth[te])
        out_c[f"dml_{kind}"] = inf
    res["copy_on_open"] = {**out_c, "time_s": time.time() - t0,
                           "observed_ate": ML.uplift_diff(yo, wc.astype(float))[0]}
    res["time_s"] = time.time() - t_all
    best = {}
    for o in ML.OUTCOMES:
        ms = {k.split("/")[1]: v for k, v in res["models"].items() if k.startswith(o)}
        best[o] = max(ms, key=lambda n: ms[n].get("group_spearman") or -9)
    res["best_by_group_spearman"] = best
    res["caveats"] = ["SIMULATED data; click ~3% and revenue heavy-tailed -> wide CIs, modest CATE recovery.",
                      "Forest fits use a subsample (<= max_n rows) for runtime.",
                      "EconML CIs treat nuisance estimates as fixed (no cross-fitting variance).",
                      "Cells 2 and 3 of the generator are derived assumptions, so the true room effect is itself an assumption."]
    return res


def _group_corr(d: pd.DataFrame, tau: np.ndarray, tr: np.ndarray) -> float | None:
    g = d[["guest_segment", "device_type", "property_name", "campaign_type"]].astype(str).agg("|".join, axis=1).to_numpy()
    t = pd.DataFrame({"g": g, "p": tau, "t": tr}).groupby("g").mean()
    return ML._safe(ML.spearmanr, t["p"].to_numpy(), t["t"].to_numpy())


if __name__ == "__main__":
    import json
    from src.utils.gpu_backend import load_config
    d = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    r = run(d, load_config())
    print(json.dumps({k: r[k] for k in ("best_by_group_spearman", "time_s", "econml_ate", "copy_on_open")}, indent=1, default=str))
