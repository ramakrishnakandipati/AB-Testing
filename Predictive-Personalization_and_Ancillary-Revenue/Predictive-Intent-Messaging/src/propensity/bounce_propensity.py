"""Stage 1 - real-time bounce / abandonment propensity: P(bounce without booking | session telemetry).

Four classifiers are trained on CONTROL sessions only (no message ever shown, so the label is the natural bounce and is
never contaminated by the treatment):  GPU XGBoost (hist, cuda), GPU CatBoost, LightGBM, and a PyTorch (CUDA) deep
tabular residual MLP with entity embeddings.  Features are pre-trigger telemetry + pre-experiment covariates only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
import lightgbm as lgb

from src import domain as D
from src.utils.gpu_backend import (catboost_params, get_device, get_logger, lightgbm_params, load_config,
                                   log_acceleration_status, xgb_params)

log = get_logger("propensity.bounce_propensity")
LABEL = "bounced"
MODELS = ["xgboost_gpu", "catboost_gpu", "lightgbm", "deep_tabular_mlp"]


# ------------------------------------------------------------------------------------------------ tree models
def make_xgb(seed: int = 0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, min_child_weight=20, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=5, random_state=seed, **xgb_params())


def make_catboost(seed: int = 0) -> CatBoostClassifier:
    return CatBoostClassifier(iterations=500, depth=6, learning_rate=0.06, l2_leaf_reg=5, verbose=0, random_seed=seed,
                              **catboost_params())


def make_lgbm(seed: int = 0) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=seed,
                              **lightgbm_params())


def fit_tree(kind: str, X: np.ndarray, y: np.ndarray, seed: int = 0):
    m = {"xgboost_gpu": make_xgb, "catboost_gpu": make_catboost, "lightgbm": make_lgbm}[kind](seed)
    m.fit(X, y)
    if kind == "xgboost_gpu":
        m.get_booster().set_param({"device": "cpu"})      # fitted on CUDA; serve/predict on host arrays
    return m


# ------------------------------------------------------------------------------------------------ deep tabular MLP
class ResBlock(nn.Module):
    def __init__(self, d: int, p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, d), nn.Dropout(p), nn.BatchNorm1d(d),
                                 nn.ReLU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.net(x)


class DeepTabular(nn.Module):
    """Entity embeddings for brand/channel/loyalty/device + standardised numerics -> residual MLP -> logit."""

    def __init__(self, n_num: int, cards: list[int], emb: int = 6, hidden: int = 96, blocks: int = 3):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(c, emb) for c in cards)
        self.inp = nn.Linear(n_num + emb * len(cards), hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(blocks)])
        self.out = nn.Sequential(nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xn, xc):
        e = torch.cat([m(xc[:, i]) for i, m in enumerate(self.embs)], 1)
        return self.out(self.blocks(self.inp(torch.cat([xn, e], 1)))).squeeze(1)


_LEVELS = [D.BRANDS, D.CHANNELS, D.LOYALTY, D.DEVICES]
_CAT_COLS = ["brand", "referrer_channel", "user_loyalty_status", "device_type"]


def tabular_arrays(df: pd.DataFrame, stats: tuple | None = None):
    num = df[D.CONTEXT_NUM].to_numpy(np.float64)
    num = np.log1p(np.clip(num, 0, None))
    if stats is None:
        stats = (num.mean(0), num.std(0) + 1e-6)
    xn = ((num - stats[0]) / stats[1]).astype(np.float32)
    xc = np.stack([df[c].map({v: i for i, v in enumerate(lv)}).to_numpy() for c, lv in zip(_CAT_COLS, _LEVELS)], 1)
    return xn, xc.astype(np.int64), stats


class MLPClassifier:
    """sklearn-style wrapper around DeepTabular trained on the GPU with early stopping."""

    def __init__(self, epochs: int = 30, lr: float = 2e-3, bs: int = 2048, seed: int = 0, patience: int = 5):
        self.epochs, self.lr, self.bs, self.seed, self.patience = epochs, lr, bs, seed, patience
        self.dev = get_device()

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        torch.manual_seed(self.seed)
        tr, va = train_test_split(np.arange(len(df)), test_size=0.15, random_state=self.seed, stratify=y)
        xn, xc, self.stats = tabular_arrays(df)
        T = lambda a, dt: torch.as_tensor(a, dtype=dt, device=self.dev)    # noqa: E731
        Xn, Xc, Y = T(xn, torch.float32), T(xc, torch.long), T(y, torch.float32)
        self.net = DeepTabular(xn.shape[1], [len(lv) for lv in _LEVELS]).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epochs * (len(tr) // self.bs + 1))
        tr_t, best, bad, state = T(tr, torch.long), 1e9, 0, None
        va_t = T(va, torch.long)
        for ep in range(self.epochs):
            self.net.train()
            perm = tr_t[torch.randperm(len(tr_t), device=self.dev)]
            for i in range(0, len(perm), self.bs):
                b = perm[i:i + self.bs]
                if len(b) < 2:
                    continue
                loss = nn.functional.binary_cross_entropy_with_logits(self.net(Xn[b], Xc[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            self.net.eval()
            with torch.no_grad():
                vl = nn.functional.binary_cross_entropy_with_logits(self.net(Xn[va_t], Xc[va_t]), Y[va_t]).item()
            if vl < best - 1e-5:
                best, bad, state = vl, 0, {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.val_loss = best
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        xn, xc, _ = tabular_arrays(df, self.stats)
        self.net.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.as_tensor(xn, device=self.dev), torch.as_tensor(xc, device=self.dev)))
        return p.cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------------ evaluation
def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    tab = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((tab.n / tab.n.sum() * (tab.y - tab.p).abs()).sum())


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    tab = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return {"mean_pred": tab.p.round(4).tolist(), "frac_pos": tab.y.round(4).tolist(), "n": tab.n.tolist()}


def _down(a: np.ndarray, k: int = 150) -> list[float]:
    idx = np.unique(np.linspace(0, len(a) - 1, k).astype(int))
    return np.asarray(a)[idx].round(5).tolist()


def score_block(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "roc_curve": {"fpr": _down(fpr), "tpr": _down(tpr)}, "pr_curve": {"recall": _down(rc[::-1]),
                                                                            "precision": _down(pr[::-1])}}


def split_control(df: pd.DataFrame, cfg: dict, seed: int = 0):
    """Train / calibration / test split of CONTROL sessions (stratified on the label)."""
    ctrl = df[df.variant == 0].reset_index(drop=True)
    y = ctrl[LABEL].to_numpy()
    p = cfg["propensity"]
    rest, te = train_test_split(np.arange(len(ctrl)), test_size=p["test_size"], random_state=seed, stratify=y)
    tr, ca = train_test_split(rest, test_size=p["calibration_frac"], random_state=seed + 1, stratify=y[rest])
    return ctrl, tr, ca, te


def train_all(df: pd.DataFrame, cfg: dict | None = None, seed: int = 0) -> dict:
    """Fit the four models; return fitted models and raw probabilities on calibration and test folds."""
    cfg = cfg or load_config()
    log_acceleration_status("propensity.bounce_propensity")
    ctrl, tr, ca, te = split_control(df, cfg, seed)
    X = D.design_matrix(ctrl)
    y = ctrl[LABEL].to_numpy()
    models, p_ca, p_te = {}, {}, {}
    for kind in ("xgboost_gpu", "catboost_gpu", "lightgbm"):
        m = fit_tree(kind, X[tr], y[tr], seed)
        models[kind] = m
        p_ca[kind], p_te[kind] = m.predict_proba(X[ca])[:, 1], m.predict_proba(X[te])[:, 1]
        log.info("%-16s test AUC %.4f", kind, roc_auc_score(y[te], p_te[kind]))
    mlp = MLPClassifier(seed=seed).fit(ctrl.iloc[tr], y[tr])
    models["deep_tabular_mlp"] = mlp
    p_ca["deep_tabular_mlp"], p_te["deep_tabular_mlp"] = mlp.predict_proba(ctrl.iloc[ca]), mlp.predict_proba(ctrl.iloc[te])
    log.info("%-16s test AUC %.4f", "deep_tabular_mlp", roc_auc_score(y[te], p_te["deep_tabular_mlp"]))
    return {"models": models, "ctrl": ctrl, "idx": {"train": tr, "cal": ca, "test": te}, "y": y, "p_cal": p_ca,
            "p_test": p_te}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Benchmark all four models (raw scores).  Calibration + threshold live in calibration_optimizer."""
    from src.propensity import calibration_optimizer as CO
    cfg = cfg or load_config()
    return CO.run(df, cfg)
