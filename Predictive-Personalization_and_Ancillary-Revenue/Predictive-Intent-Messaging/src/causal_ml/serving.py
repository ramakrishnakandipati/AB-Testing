"""Serving bundle for /predict-uplift: every causal learner refit on the full experiment and queried per visitor.

CVR CATE  (probability points): S / T / X / R meta-learners (XGBoost), CausalForestDML, DragonNet (PyTorch).
ADR CATE  (USD per booking)   : S / T / X meta-learners (XGBoost regressors on bookers) and CausalForestDML on bookers.
Inference runs on the CPU so the API needs no GPU.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from src import domain as D
from src.causal_ml import deep_uplift as DU
from src.causal_ml import dml_and_forests as DML
from src.causal_ml import meta_learners as ML
from src.utils.gpu_backend import get_device, get_logger

log = get_logger("causal_ml.serving")
ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = ROOT / "outputs" / "models" / "uplift_serving.joblib"


def _reg_fit(X, y, seed=0):
    m = ML._reg(seed).fit(X, y)
    m.get_booster().set_param({"device": "cpu"})
    return m


def train_bundle(df: pd.DataFrame, cfg: dict, path: Path = BUNDLE_PATH, n_trees: int = 200) -> dict:
    warnings.filterwarnings("ignore")
    from econml.dml import CausalForestDML
    X = D.design_matrix(df)
    y, w = df.booked.to_numpy(float), df.variant.to_numpy(int)
    b = {"columns": D.design_columns(), "cvr": {}, "adr": {}}
    c = b["cvr"]
    # ---- CVR meta-learners
    c["s"] = ML._Prob("xgboost").fit(np.column_stack([X, w]), y)
    c["t1"], c["t0"] = ML._Prob("xgboost").fit(X[w == 1], y[w == 1]), ML._Prob("xgboost").fit(X[w == 0], y[w == 0])
    d1 = y[w == 1] - c["t0"].prob(X[w == 1])
    d0 = c["t1"].prob(X[w == 0]) - y[w == 0]
    c["x1"], c["x0"] = _reg_fit(X[w == 1], d1, 1), _reg_fit(X[w == 0], d0, 2)
    from sklearn.model_selection import KFold
    m_oof = np.zeros(len(X))
    for a, v in KFold(3, shuffle=True, random_state=7).split(X):
        m_oof[v] = ML._Prob("xgboost").fit(X[a], y[a]).prob(X[v])
    rw = w - ML.E_PROP
    c["r"] = ML._reg(3).fit(X, (y - m_oof) / rw, sample_weight=rw ** 2)
    c["r"].get_booster().set_param({"device": "cpu"})
    # ---- CausalForestDML (CVR)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(X), min(40000, len(X)), replace=False)
    cf = CausalForestDML(model_y=DML._model_y(0), model_t=DummyClassifier(strategy="prior"), discrete_treatment=True,
                         cv=3, n_estimators=n_trees, min_samples_leaf=60, max_depth=10, max_samples=0.4, honest=True,
                         random_state=0, n_jobs=-1)
    cf.fit(y[sub], w[sub], X=X[sub])
    c["forest"] = cf
    # ---- DragonNet (CVR)
    dev = get_device()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    tr, va = train_test_split(np.arange(len(X)), test_size=0.15, random_state=0, stratify=w * 2 + y.astype(int))
    Z = lambda idx: (X[idx] - mu) / sd                                   # noqa: E731
    net = DU._train(Z(tr), w[tr], y[tr].astype(np.float32), Z(va), w[va], y[va].astype(np.float32), True, dev, 40, 0)
    b["dragonnet"] = {"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd, "d_in": X.shape[1]}
    # ---- ADR learners on bookers
    bk = df.booked.to_numpy() == 1
    Xb, ab, wb = X[bk], df.adr_usd.to_numpy(float)[bk], w[bk]
    a = b["adr"]
    a["s"] = _reg_fit(np.column_stack([Xb, wb]), ab)
    a["t1"], a["t0"] = _reg_fit(Xb[wb == 1], ab[wb == 1], 1), _reg_fit(Xb[wb == 0], ab[wb == 0], 2)
    e1 = ab[wb == 1] - a["t0"].predict(Xb[wb == 1])
    e0 = a["t1"].predict(Xb[wb == 0]) - ab[wb == 0]
    a["x1"], a["x0"] = _reg_fit(Xb[wb == 1], e1, 3), _reg_fit(Xb[wb == 0], e0, 4)
    a["p_t"] = float(wb.mean())
    cfa = CausalForestDML(model_y=DML._model_y_adr(0), model_t=DML._model_t_cls(0), discrete_treatment=True, cv=3,
                          n_estimators=n_trees, min_samples_leaf=15, max_depth=8, max_samples=0.5, honest=True,
                          random_state=0, n_jobs=-1)
    cfa.fit(ab, wb, X=Xb)
    a["forest"] = cfa
    b["mean_room_revenue"] = {k: float(v) for k, v in df[df.booked == 1].groupby("brand").room_revenue_usd.mean().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, path)
    log.info("uplift serving bundle saved -> %s", path)
    return b


def predict_all(b: dict, X: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """CATE of every learner for design-matrix rows X.  Returns {"cvr": {...}, "adr": {...}}."""
    n = len(X)
    c, a = b["cvr"], b["adr"]
    cvr = {"s_learner": c["s"].prob(np.column_stack([X, np.ones(n)])) - c["s"].prob(np.column_stack([X, np.zeros(n)])),
           "t_learner": c["t1"].prob(X) - c["t0"].prob(X),
           "x_learner": ML.E_PROP * c["x0"].predict(X) + (1 - ML.E_PROP) * c["x1"].predict(X),
           "r_learner": c["r"].predict(X), "causal_forest_dml": np.ravel(c["forest"].effect(X))}
    d = b["dragonnet"]
    net = DU._Net(d["d_in"], dragon=True)
    net.load_state_dict(d["state"])
    net.eval()
    with torch.no_grad():
        l0, l1, _ = net(torch.as_tensor((X - d["mu"]) / d["sd"], dtype=torch.float32))
    cvr["dragonnet"] = (torch.sigmoid(l1) - torch.sigmoid(l0)).numpy()
    adr = {"s_learner": a["s"].predict(np.column_stack([X, np.ones(n)])) - a["s"].predict(np.column_stack([X, np.zeros(n)])),
           "t_learner": a["t1"].predict(X) - a["t0"].predict(X),
           "x_learner": (1 - a["p_t"]) * a["x1"].predict(X) + a["p_t"] * a["x0"].predict(X),
           "causal_forest_dml": np.ravel(a["forest"].effect(X))}
    return {"cvr": {k: np.asarray(v, float) for k, v in cvr.items()}, "adr": {k: np.asarray(v, float) for k, v in adr.items()}}
