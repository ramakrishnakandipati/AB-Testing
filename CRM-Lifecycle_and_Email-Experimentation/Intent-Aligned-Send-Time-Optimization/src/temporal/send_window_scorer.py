"""Stage 1 - multi-horizon send-window scorer: a guest x (day, daypart) surface of P(open) and P(click | open) (CTOR).

Training data = the TREATED Leisure and F&B emails (their send slot was drawn uniformly at random over the 28 = 7 days x 4 dayparts,
so slot effects are unconfounded).  Targets: `opened` (all treated emails) and `clicked` (openers only = CTOR).  Features:
`domain.design_matrix` (pre-campaign covariates only) + slot features (`domain.slot_features` sin / cos of day and hour, day and
daypart one-hots).  Three learners per target, all K-fold cross-fitted (`cfg["temporal"]["scorer_folds"]`):
  * xgboost   (hist + cuda for training, moved to CPU before predicting)
  * lightgbm  (CPU)
  * mlp       small PyTorch MLP on the GPU
The best learner per target is chosen by held-out (out-of-fold) log-loss.  The chosen models predict the full 28-slot surface for every
Leisure / F&B guest (treated guests: the fold model that never saw them; control guests: the all-data model) and the surface is scored
against the SIMULATOR TRUTH SURFACE (`truth_surface.npz` `open` / `ctor` for the guest's own stream) - evaluation only.

Result dict (`run`):
  models              per target (open / ctor): {chosen, per-model oof_logloss, oof_auc, baseline_logloss, time_s}
  surface_eval        per stream x target ('open', 'ctor', 'rpe_index' vs truth rpe) x subset ('all', 'treated_oof', 'control_heldout'):
                      {spearman_mean, top1_hit, top3_hit, top1_baseline (1/28), regret_abs, regret_rel, day_rmse, slot_rmse, n} for the
                      personalised surface, and the same for the guest-agnostic stream-mean surface ('global'), the truth-best fixed slot
                      ('best_fixed_truth'), a random slot and the Thursday-10:00 control slot
  model_comparison    the same headline metrics for every learner (open target), chosen flagged
  best_day            per stream: predicted best-day share (argmax of each guest's surface), mean predicted open by day, truth by day
  heatmaps            per stream: 7x4 mean predicted open / ctor / rpe_index and the truth 7x4 open / ctor (rows Mon..Sun, cols dayparts)
  notes               honesty notes
  artifact            CPU-only serving model path (`MODEL_PATH`)
Serving: `load_model()` and `predict_surface(model, guest_df, stream) -> {"open": (n,28), "ctor": (n,28), "rpe_index": (n,28)}`.
`rpe_index` = open x ctor (clicks per delivered email), a unitless engagement proxy for relative ranking of slots, NOT dollars.

    python -m src.temporal.send_window_scorer
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, lightgbm_params, log_acceleration_status, xgb_params  # noqa: E402

log = get_logger("temporal.send_window_scorer")
MODEL_PATH = ROOT / "outputs" / "models" / "send_window_scorer.joblib"
TRUTH_PATH = ROOT / "data" / "truth_surface.npz"
SLOT_HOURS = [8, 13, 18, 1]                    # representative local hour of Morning / Midday / Evening / Night (21-05 -> 01)
MODEL_NAMES = ["xgboost", "lightgbm", "mlp"]
SCORED_STREAMS = [D.LEISURE, D.FNB]
N_JOBS = max(2, min(8, (os.cpu_count() or 4) // 2))


# ---------------------------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------------------------
def _slot_block(day: np.ndarray, hour: np.ndarray, part: np.ndarray) -> np.ndarray:
    """Slot features: sin / cos of day and hour (4) + day one-hot (7) + daypart one-hot (4) = 15 float32 columns."""
    return np.concatenate([D.slot_features(day, hour), np.eye(D.N_DAYS, dtype=np.float32)[np.asarray(day, int)],
                           np.eye(D.N_PARTS, dtype=np.float32)[np.asarray(part, int)]], 1)


SLOT_DAY = np.repeat(np.arange(D.N_DAYS), D.N_PARTS)
SLOT_PART = np.tile(np.arange(D.N_PARTS), D.N_DAYS)
SLOT_BLOCK = _slot_block(SLOT_DAY, np.array(SLOT_HOURS)[SLOT_PART], SLOT_PART)             # (28, 15), one row per slot_id


def _guest_matrix(df: pd.DataFrame, stream: str | None = None) -> np.ndarray:
    """Pre-campaign design matrix; `stream` overrides the guest's campaign_stream (to score a guest for the other stream)."""
    d = df if stream is None else df.assign(campaign_stream=stream)
    return D.design_matrix(d)[0]


def _expand(Xg: np.ndarray) -> np.ndarray:
    """(m, d) guest rows -> (m * 28, d + 15): every guest crossed with every slot (guest-major order)."""
    return np.concatenate([np.repeat(Xg, D.N_SLOTS, 0), np.tile(SLOT_BLOCK, (len(Xg), 1))], 1)


def _logged_matrix(df: pd.DataFrame) -> np.ndarray:
    day = df.send_day_of_week.map(D.DAYS.index).to_numpy()
    part = df.send_daypart.map(D.DAYPARTS.index).to_numpy()
    return np.concatenate([_guest_matrix(df), _slot_block(day, df.send_hour_local.to_numpy(), part)], 1)


# ---------------------------------------------------------------------------------------------------------------
# learners (each exposes .predict(X) -> P(y=1) as float32 numpy, CPU)
# ---------------------------------------------------------------------------------------------------------------
class XGBLearner:
    def __init__(self, target: str, seed: int) -> None:
        import xgboost as xgb
        small = target == "ctor"
        self.m = xgb.XGBClassifier(**xgb_params(), n_estimators=160 if small else 300, max_depth=3 if small else 4, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0, random_state=seed,
                                   objective="binary:logistic", eval_metric="logloss", verbosity=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBLearner":
        self.m.fit(X, y)
        self.m.get_booster().set_param({"device": "cpu"})              # CUDA boosters must not predict inside server threads
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(X)[:, 1].astype(np.float32)

    def export(self) -> dict:
        return {"type": "xgboost", "raw": bytes(self.m.get_booster().save_raw("ubj"))}


class LGBLearner:
    def __init__(self, target: str, seed: int) -> None:
        import lightgbm as lgb
        small = target == "ctor"
        self.m = lgb.LGBMClassifier(**lightgbm_params(), n_estimators=160 if small else 300, num_leaves=8 if small else 15,
                                    learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=40,
                                    reg_lambda=5.0, random_state=seed, n_jobs=N_JOBS)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LGBLearner":
        self.m.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(X)[:, 1].astype(np.float32)

    def export(self) -> dict:
        return {"type": "lightgbm", "model_str": self.m.booster_.model_to_string()}


class MLPLearner:
    """Small PyTorch MLP (GPU for training and in-run prediction); `export()` hands numpy weights to the CPU serving object."""

    def __init__(self, target: str, seed: int) -> None:
        self.target, self.seed = target, seed
        self.dev = get_device()
        self.net: torch.nn.Sequential | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPLearner":
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), np.where(X.std(0) < 1e-6, 1.0, X.std(0))
        Xt = torch.as_tensor(((X - self.mu) / self.sd).astype(np.float32), device=self.dev)
        yt = torch.as_tensor(y.astype(np.float32), device=self.dev)
        nn = torch.nn
        small = self.target == "ctor"
        self.net = nn.Sequential(nn.Linear(X.shape[1], 64 if small else 128), nn.ReLU(), nn.Dropout(0.2 if small else 0.1),
                                 nn.Linear(64 if small else 128, 32 if small else 64), nn.ReLU(), nn.Linear(32 if small else 64, 1)).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-3 if small else 1e-4)
        bs, epochs, n = 512, (20 if small else 25), len(Xt)
        for _ in range(epochs):
            self.net.train()
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, bs):
                ix = perm[i:i + bs]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(Xt[ix]).squeeze(1), yt[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 400_000):
                xb = torch.as_tensor(((X[i:i + 400_000] - self.mu) / self.sd).astype(np.float32), device=self.dev)
                out.append(torch.sigmoid(self.net(xb).squeeze(1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def export(self) -> dict:
        lin = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        return {"type": "mlp", "mu": self.mu, "sd": self.sd, "W": [m.weight.detach().cpu().numpy() for m in lin],
                "b": [m.bias.detach().cpu().numpy() for m in lin]}


LEARNERS = {"xgboost": XGBLearner, "lightgbm": LGBLearner, "mlp": MLPLearner}


# ---------------------------------------------------------------------------------------------------------------
# CPU serving learners (rebuilt from `export()`)
# ---------------------------------------------------------------------------------------------------------------
class _ServeXGB:
    def __init__(self, spec: dict) -> None:
        import xgboost as xgb
        self.b = xgb.Booster()
        self.b.load_model(bytearray(spec["raw"]))
        self.b.set_param({"device": "cpu"})
        self._xgb = xgb

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b.predict(self._xgb.DMatrix(X)).astype(np.float32)


class _ServeLGB:
    def __init__(self, spec: dict) -> None:
        import lightgbm as lgb
        self.b = lgb.Booster(model_str=spec["model_str"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.b.predict(X, num_threads=2), dtype=np.float32)


class _ServeMLP:
    def __init__(self, spec: dict) -> None:
        self.s = spec

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = ((X - self.s["mu"]) / self.s["sd"]).astype(np.float32)
        W, b = self.s["W"], self.s["b"]
        for i in range(len(W) - 1):
            h = np.maximum(h @ W[i].T + b[i], 0.0)
        z = (h @ W[-1].T + b[-1]).squeeze(1)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _serve_learner(spec: dict):
    return {"xgboost": _ServeXGB, "lightgbm": _ServeLGB, "mlp": _ServeMLP}[spec["type"]](spec)


class SendWindowModel:
    """CPU-only frozen scorer: open and CTOR learners, applied to every guest x slot."""

    def __init__(self, open_spec: dict, ctor_spec: dict, meta: dict) -> None:
        self.open_model, self.ctor_model = _serve_learner(open_spec), _serve_learner(ctor_spec)
        self.meta = meta

    def surface(self, df: pd.DataFrame, stream: str, chunk: int = 4000) -> dict[str, np.ndarray]:
        Xg = _guest_matrix(df, stream)
        po, pc = [], []
        for i in range(0, len(Xg), chunk):
            Xe = _expand(Xg[i:i + chunk])
            po.append(self.open_model.predict(Xe).reshape(-1, D.N_SLOTS))
            pc.append(self.ctor_model.predict(Xe).reshape(-1, D.N_SLOTS))
        op, ct = np.concatenate(po), np.concatenate(pc)
        return {"open": op, "ctor": ct, "rpe_index": op * ct}


def load_model(path: Path = MODEL_PATH) -> SendWindowModel:
    """Load the CPU serving artifact."""
    a = joblib.load(path)
    return SendWindowModel(a["open"], a["ctor"], a["meta"])


def predict_surface(model: SendWindowModel, guest_df: pd.DataFrame, stream: str) -> dict[str, np.ndarray]:
    """28-slot (slot_id = day * 4 + daypart) predicted P(open), CTOR and the open x CTOR index for each guest if sent `stream`'s email."""
    return model.surface(guest_df, stream)


# ---------------------------------------------------------------------------------------------------------------
# surface scoring against the simulator truth
# ---------------------------------------------------------------------------------------------------------------
def _spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1)).clip(1e-12)


def surface_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Score predicted (n, 28) against true (n, 28): rank agreement, hit-rates, regret of the predicted-best slot, RMSEs."""
    bp, bt = pred.argmax(1), truth.argmax(1)
    tv = truth[np.arange(len(truth)), bt]
    pv = truth[np.arange(len(truth)), bp]
    top3 = np.argsort(-pred, 1)[:, :3]
    day_p, day_t = pred.reshape(-1, D.N_DAYS, D.N_PARTS).mean(2), truth.reshape(-1, D.N_DAYS, D.N_PARTS).mean(2)
    rho = _spearman_rows(pred, truth)
    return {"n": int(len(pred)), "spearman_mean": float(np.nanmean(rho)), "top1_hit": float((bp == bt).mean()),
            "top3_hit": float((top3 == bt[:, None]).any(1).mean()), "top1_baseline": 1.0 / D.N_SLOTS, "top3_baseline": 3.0 / D.N_SLOTS,
            "regret_abs": float((tv - pv).mean()), "regret_rel": float(((tv - pv) / tv.clip(1e-9)).mean()),
            "best_slot_true_value": float(tv.mean()), "pred_best_slot_true_value": float(pv.mean()),
            "day_rmse": float(np.sqrt(((day_p - day_t) ** 2).mean())), "slot_rmse": float(np.sqrt(((pred - truth) ** 2).mean())),
            "mean_pred": float(pred.mean()), "mean_true": float(truth.mean())}


def _fixed_metrics(slot: np.ndarray | int, truth: np.ndarray) -> dict:
    """Value of a non-personalised choice (one slot for everyone, or a given slot per guest) vs the guest-wise true best."""
    s = np.broadcast_to(np.asarray(slot), (len(truth),))
    tv, pv = truth.max(1), truth[np.arange(len(truth)), s]
    return {"regret_abs": float((tv - pv).mean()), "regret_rel": float(((tv - pv) / tv.clip(1e-9)).mean()), "value": float(pv.mean())}


def _matrix(v: np.ndarray) -> list[list[float]]:
    return v.reshape(D.N_DAYS, D.N_PARTS).tolist()


# ---------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------
def _fit_cross(Xtr: np.ndarray, y: np.ndarray, target: str, folds: list[tuple[np.ndarray, np.ndarray]], seed: int) -> dict:
    """K-fold cross-fit of the three learners: returns fold models, an all-data model and OOF probabilities per learner."""
    out: dict = {}
    for name, cls in LEARNERS.items():
        t0 = time.time()
        oof = np.zeros(len(y), dtype=np.float32)
        fold_models = []
        for k, (tr, te) in enumerate(folds):
            m = cls(target, seed + k).fit(Xtr[tr], y[tr])
            oof[te] = m.predict(Xtr[te])
            fold_models.append(m)
        full = cls(target, seed + 99).fit(Xtr, y)
        base = float(log_loss(y, np.full(len(y), y.mean())))
        out[name] = {"oof": oof, "folds": fold_models, "full": full, "oof_logloss": float(log_loss(y, oof.clip(1e-6, 1 - 1e-6))),
                     "oof_auc": float(roc_auc_score(y, oof)), "baseline_logloss": base, "time_s": time.time() - t0}
        log.info("%s/%-8s OOF logloss %.5f (baseline %.5f)  AUC %.4f  [%.1fs]", target, name, out[name]["oof_logloss"], base, out[name]["oof_auc"],
                 out[name]["time_s"])
    return out


def _surfaces(model_set: dict, name: str, Xg: np.ndarray, fold_of: np.ndarray, chunk: int = 3000) -> np.ndarray:
    """(n, 28) surface of learner `name`: guests with fold_of = k use fold model k (never trained on them); fold_of = -1 use the all-data model."""
    out = np.zeros((len(Xg), D.N_SLOTS), dtype=np.float32)
    for k in sorted(set(fold_of.tolist())):
        idx = np.nonzero(fold_of == k)[0]
        m = model_set[name]["full"] if k < 0 else model_set[name]["folds"][k]
        for i in range(0, len(idx), chunk):
            sel = idx[i:i + chunk]
            out[sel] = m.predict(_expand(Xg[sel])).reshape(-1, D.N_SLOTS)
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Train / cross-fit the open and CTOR learners on the random-slot treated emails and score the 28-slot surface against the truth."""
    log_acceleration_status("temporal.send_window_scorer")
    t_start = time.time()
    seed, K = cfg["experiment"]["seed"], int(cfg["temporal"]["scorer_folds"])
    truth = np.load(TRUTH_PATH)
    t_open, t_ctor, t_rpe = truth["open"], truth["ctor"], truth["rpe"]

    own = df.campaign_stream.isin(SCORED_STREAMS).to_numpy()
    trt = own & (df[M.ARM] == 1).to_numpy()
    tr_idx = np.nonzero(trt)[0]
    Xtr = _logged_matrix(df.iloc[tr_idx])
    y_open = df.opened.to_numpy()[tr_idx].astype(int)
    y_click = df.clicked.to_numpy()[tr_idx].astype(int)
    strat = df.campaign_stream.to_numpy()[tr_idx].astype(str) + "_" + y_open.astype(str)
    folds = list(StratifiedKFold(K, shuffle=True, random_state=seed).split(Xtr, strat))
    fold_of_tr = np.zeros(len(tr_idx), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_of_tr[te] = k

    # ---- cross-fit: open on every treated email; CTOR on the openers (clicks / opens) --------------------------------------
    open_set = _fit_cross(Xtr, y_open, "open", folds, seed)
    op_ix = np.nonzero(y_open == 1)[0]
    pos = np.full(len(y_open), -1)
    pos[op_ix] = np.arange(len(op_ix))
    folds_c = [(pos[np.intersect1d(tr, op_ix)], pos[np.intersect1d(te, op_ix)]) for tr, te in folds]
    ctor_set = _fit_cross(Xtr[op_ix], y_click[op_ix], "ctor", folds_c, seed + 7)
    best_open = min(MODEL_NAMES, key=lambda m: open_set[m]["oof_logloss"])
    best_ctor = min(MODEL_NAMES, key=lambda m: ctor_set[m]["oof_logloss"])
    log.info("chosen by OOF log-loss: open=%s ctor=%s", best_open, best_ctor)

    # ---- surfaces for every Leisure / F&B guest ---------------------------------------------------------------------------
    sc_idx = np.nonzero(own)[0]
    fold_of = np.full(len(df), -1)
    fold_of[tr_idx] = fold_of_tr
    Xg = _guest_matrix(df.iloc[sc_idx])
    fo = fold_of[sc_idx]
    stream_sc = df.campaign_stream.to_numpy()[sc_idx]
    arm0 = np.where(stream_sc == D.LEISURE, D.ARM_LEISURE0, D.ARM_FNB0)
    cols = arm0[:, None] + np.arange(D.N_SLOTS)[None]
    rows = sc_idx[:, None]
    T_open, T_ctor, T_rpe = t_open[rows, cols], t_ctor[rows, cols], t_rpe[rows, cols]
    surf_open = {m: _surfaces(open_set, m, Xg, fo) for m in MODEL_NAMES}
    surf_ctor = {m: _surfaces(ctor_set, m, Xg, fo) for m in MODEL_NAMES}
    P_open, P_ctor = surf_open[best_open], surf_ctor[best_ctor]
    P_rpe = P_open * P_ctor
    is_trt = fo >= 0

    # ---- scoring -------------------------------------------------------------------------------------------------------------
    subsets = {"all": np.ones(len(sc_idx), bool), "treated_oof": is_trt, "control_heldout": ~is_trt}
    rng = np.random.default_rng(seed)
    surface_eval: dict = {}
    for s in SCORED_STREAMS:
        ms = stream_sc == s
        ev: dict = {}
        for tgt, P, T in (("open", P_open, T_open), ("ctor", P_ctor, T_ctor), ("rpe_index", P_rpe, T_rpe)):
            ev[tgt] = {}
            for sub, msk in subsets.items():
                m = ms & msk
                if not m.any():
                    continue
                pers = surface_metrics(P[m], T[m])
                glob = surface_metrics(np.broadcast_to(P[ms].mean(0), P[m].shape).copy(), T[m])
                if tgt == "rpe_index":                         # the index is not in dollars: level errors are meaningless, only ranks / regret are
                    for dct in (pers, glob):
                        dct.update(day_rmse=float("nan"), slot_rmse=float("nan"), mean_pred=float("nan"))
                best_fixed = int(T[ms].mean(0).argmax())
                ev[tgt][sub] = {"personalised": pers, "global_stream_mean": glob,
                                "best_fixed_truth": {**_fixed_metrics(best_fixed, T[m]), "slot": best_fixed, "slot_name": D.slot_name(best_fixed)},
                                "random_slot": _fixed_metrics(rng.integers(0, D.N_SLOTS, m.sum()), T[m]),
                                "control_thursday_10": _fixed_metrics(D.CONTROL_SLOT, T[m])}
        surface_eval[s] = ev
    model_comparison: dict = {}
    for s in SCORED_STREAMS:
        ms = stream_sc == s
        model_comparison[s] = {}
        for m_name in MODEL_NAMES:
            mt = surface_metrics(surf_open[m_name][ms], T_open[ms])
            mc = surface_metrics(surf_ctor[m_name][ms], T_ctor[ms])
            model_comparison[s][m_name] = {"open": mt, "ctor": mc, "chosen_open": m_name == best_open, "chosen_ctor": m_name == best_ctor}

    best_day: dict = {}
    heat: dict = {}
    for s in SCORED_STREAMS:
        ms = stream_sc == s
        day_mean = P_open[ms].reshape(-1, D.N_DAYS, D.N_PARTS).mean(2)
        argday = day_mean.argmax(1)
        tday = T_open[ms].reshape(-1, D.N_DAYS, D.N_PARTS).mean(2)
        best_day[s] = {"predicted_best_day_share": {d: float((argday == i).mean()) for i, d in enumerate(D.DAYS)},
                       "predicted_mean_open_by_day": {d: float(v) for d, v in zip(D.DAYS, day_mean.mean(0))},
                       "true_mean_open_by_day": {d: float(v) for d, v in zip(D.DAYS, tday.mean(0))},
                       "true_best_day_share": {d: float((tday.argmax(1) == i).mean()) for i, d in enumerate(D.DAYS)},
                       "predicted_top_day": D.DAYS[int(day_mean.mean(0).argmax())], "true_top_day": D.DAYS[int(tday.mean(0).argmax())],
                       "predicted_top2_days": [D.DAYS[i] for i in np.argsort(-day_mean.mean(0))[:2]]}
        heat[s] = {"open": _matrix(P_open[ms].mean(0)), "ctor": _matrix(P_ctor[ms].mean(0)), "rpe_index": _matrix(P_rpe[ms].mean(0)),
                   "true_open": _matrix(T_open[ms].mean(0)), "true_ctor": _matrix(T_ctor[ms].mean(0)),
                   "days": list(D.DAYS), "dayparts": list(D.DAYPARTS)}

    # ---- serving artifact (all-data learners, CPU) -------------------------------------------------------------------------------
    meta = {"slot_hours": SLOT_HOURS, "chosen": {"open": best_open, "ctor": best_ctor}, "n_train_open": int(len(y_open)), "n_train_ctor": int(len(op_ix))}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"open": open_set[best_open]["full"].export(), "ctor": ctor_set[best_ctor]["full"].export(), "meta": meta}, MODEL_PATH)
    srv = load_model()
    chk = np.random.default_rng(seed).choice(len(sc_idx), 300, replace=False)
    ref = _surfaces(open_set, best_open, Xg[chk], np.full(len(chk), -1))
    got = np.concatenate([srv.surface(df.iloc[sc_idx[chk[i:i + 100]]], stream=D.LEISURE)["open"] for i in range(0, 300, 100)])
    ref_l = open_set[best_open]["full"].predict(_expand(_guest_matrix(df.iloc[sc_idx[chk]], D.LEISURE))).reshape(-1, D.N_SLOTS)
    serving_max_abs_diff = float(np.abs(got - ref_l).max())

    def _mrows(sub: str) -> dict:
        return {s: {t: surface_eval[s][t][sub]["personalised"] for t in ("open", "ctor", "rpe_index")} for s in SCORED_STREAMS}

    h = _mrows("all")
    notes = [
        "Surface scored vs the simulator truth (truth_surface.npz open / ctor, guest's own stream): evaluation only, never a feature or target.",
        "Treated guests are scored with the fold model that never saw them; control guests (never in training) with the all-data model.",
        "The day-of-week / daypart MAIN effects are large and the guest-specific tilt is modest by design, so most of the Spearman / top-1 "
        "hit-rate comes from the population surface; see 'global_stream_mean' vs 'personalised' for what per-guest personalisation adds.",
        "rpe_index = open x CTOR (clicks per delivered email) is a unitless proxy: bookings are too sparse to model a per-slot RPE surface here.",
        f"CTOR is learned from {len(op_ix):,} treated openers only ({int(y_click[op_ix].sum()):,} clicks) - its surface is much noisier than the open surface.",
    ]
    for s in SCORED_STREAMS:
        for t in ("open", "ctor"):
            e = surface_eval[s][t]["all"]
            if e["personalised"]["regret_abs"] > e["global_stream_mean"]["regret_abs"]:
                notes.append(f"{s} {t}: the per-guest surface has HIGHER regret ({e['personalised']['regret_abs']:.4f}) than the guest-agnostic "
                             f"stream-mean surface ({e['global_stream_mean']['regret_abs']:.4f}) - personalisation adds noise there.")
        if h[s]["open"]["top1_hit"] < 3 * h[s]["open"]["top1_baseline"]:
            notes.append(f"{s}: top-1 slot hit-rate {h[s]['open']['top1_hit']:.3f} is less than 3x the 1/28 random baseline.")
    return {"n_train_open": int(len(y_open)), "n_train_ctor": int(len(op_ix)), "n_scored_guests": int(len(sc_idx)), "folds": K,
            "models": {"open": {"chosen": best_open, **{m: {k: open_set[m][k] for k in ("oof_logloss", "oof_auc", "baseline_logloss", "time_s")}
                                                        for m in MODEL_NAMES}},
                       "ctor": {"chosen": best_ctor, **{m: {k: ctor_set[m][k] for k in ("oof_logloss", "oof_auc", "baseline_logloss", "time_s")}
                                                        for m in MODEL_NAMES}}},
            "surface_eval": surface_eval, "model_comparison": model_comparison, "best_day": best_day, "heatmaps": heat,
            "serving_max_abs_diff": serving_max_abs_diff, "notes": notes, "artifact": str(MODEL_PATH), "time_s": time.time() - t_start}


if __name__ == "__main__":
    import json
    import warnings
    warnings.filterwarnings("ignore")
    data = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    r = run(data, __import__("src.utils.gpu_backend", fromlist=["load_config"]).load_config())
    print(json.dumps({"models": r["models"], "best_day": {s: {k: v for k, v in b.items() if k.endswith("top_day")} for s, b in r["best_day"].items()}},
                     indent=1, default=float))
