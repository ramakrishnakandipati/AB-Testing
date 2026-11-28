"""Real-time visitor persona classifier from LIVE telemetry only (no segment label, no loyalty tier), plus GPU KMeans
intent clusters.  XGBoost runs with tree_method=hist on CUDA; clustering runs in torch on CUDA."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status, xgb_params

log = get_logger("segmentation.behavioral_classifier")
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "outputs" / "models" / "persona_classifier.joblib"

LIVE_NUMERIC = ["time_on_site_sec", "pages_viewed", "scroll_depth_pct", "exit_intent_detected", "cart_value_usd",
                "member_login_or_search"]
LIVE_CAT = ["device_type", "funnel_stage"]          # never audience_segment / loyalty_tier


def live_matrix(df: pd.DataFrame) -> np.ndarray:
    return D.design_matrix(df, LIVE_CAT, LIVE_NUMERIC)


def train(df: pd.DataFrame, seed: int = 0, save: bool = True) -> dict:
    """Fit on a 75/25 split; returns a model bundle with held-out metrics."""
    y = df.audience_segment.map(D.SEGMENTS.index).to_numpy()
    X = live_matrix(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = xgb.XGBClassifier(n_estimators=250, learning_rate=0.08, max_depth=5, subsample=0.9, colsample_bytree=0.9,
                            objective="multi:softprob", num_class=len(D.SEGMENTS), random_state=seed, **xgb_params())
    clf.fit(Xtr, ytr)
    clf.get_booster().set_param({"device": "cpu"})      # single-row serving on host arrays
    pred = clf.predict(Xte)
    model = {"clf": clf, "classes": D.SEGMENTS, "cat": LIVE_CAT, "num": LIVE_NUMERIC,
             "metrics": {"accuracy": float(accuracy_score(yte, pred)),
                         "macro_f1": float(f1_score(yte, pred, average="macro")),
                         "confusion_matrix": confusion_matrix(yte, pred).tolist(), "labels": D.SEGMENTS,
                         "n_test": int(len(yte))}}
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
    return model


def load_model(path: Path | None = None) -> dict:
    return joblib.load(path or MODEL_PATH)


def predict(model: dict, row: dict) -> dict:
    """Classify a single live session (dict of telemetry) -> persona + class probabilities."""
    r = {"member_login_or_search": 0, "cart_value_usd": 0.0, **row}
    df = pd.DataFrame([r])
    proba = model["clf"].predict_proba(live_matrix(df))[0]
    i = int(np.argmax(proba))
    return {"persona": model["classes"][i], "confidence": float(proba[i]),
            "probabilities": {c: float(p) for c, p in zip(model["classes"], proba)}}


def latency_ms(model: dict, df: pd.DataFrame, n: int = 200) -> dict:
    rows = df.sample(n, random_state=1)[LIVE_NUMERIC + LIVE_CAT].to_dict("records")
    times = []
    for r in rows:
        t0 = time.perf_counter()
        predict(model, r)
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)), "n": n}


def gpu_kmeans(X: torch.Tensor, k: int, iters: int = 60, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd's algorithm with k-means++ style seeding on CUDA."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    cent = X[torch.randint(0, len(X), (1,), generator=g, device=X.device)]
    for _ in range(k - 1):
        d2 = torch.cdist(X, cent).min(1).values ** 2
        cent = torch.cat([cent, X[torch.multinomial(d2 / d2.sum(), 1, generator=g)]])
    for _ in range(iters):
        lab = torch.cdist(X, cent).argmin(1)
        new = torch.stack([X[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
        if torch.allclose(new, cent, atol=1e-5):
            break
        cent = new
    return lab, cent


def intent_clusters(df: pd.DataFrame, k: int = 4) -> dict:
    dev = get_device()
    cols = ["time_on_site_sec", "pages_viewed", "scroll_depth_pct", "exit_intent_detected", "cart_value_usd"]
    X = df[cols].to_numpy(np.float32)
    X[:, 0] = np.log1p(X[:, 0])
    X[:, 4] = np.log1p(X[:, 4])
    Xs = torch.tensor((X - X.mean(0)) / X.std(0).clip(1e-6), device=dev)
    lab, _ = gpu_kmeans(Xs, k)
    lab = lab.cpu().numpy()
    d = df.assign(cluster=lab)
    prof = d.groupby("cluster").agg(n=("booked", "size"), time_on_site=("time_on_site_sec", "mean"),
                                    pages=("pages_viewed", "mean"), scroll=("scroll_depth_pct", "mean"),
                                    exit_intent=("exit_intent_detected", "mean"), cart_value=("cart_value_usd", "mean"),
                                    cvr=("booked", "mean"))
    mix = pd.crosstab(d.cluster, d.audience_segment, normalize="index")
    # name clusters by their dominant behaviour
    names = {}
    for c, r in prof.iterrows():
        names[int(c)] = ("High-intent cart" if r.cart_value > 100 else "Engaged explorer" if r.time_on_site > prof.time_on_site.median()
                         and r.scroll > prof.scroll.median() else "Hesitant exiter" if r.exit_intent > prof.exit_intent.median()
                         else "Casual skimmer")
    return {"k": k, "device": str(dev),
            "profiles": [{"cluster": int(c), "label": names[int(c)], **{kk: float(v) for kk, v in r.items()},
                          "segment_mix": {s: float(mix.loc[c].get(s, 0.0)) for s in D.SEGMENTS}}
                         for c, r in prof.iterrows()]}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("segmentation.behavioral_classifier")
    model = train(df)
    out = {"classifier": model["metrics"], "latency": latency_ms(model, df), "clusters": intent_clusters(df),
           "features": LIVE_NUMERIC + LIVE_CAT, "model_path": str(MODEL_PATH)}
    log.info("persona accuracy %.3f macro-F1 %.3f | latency %.1f ms (p95 %.1f)", out["classifier"]["accuracy"],
             out["classifier"]["macro_f1"], out["latency"]["mean_ms"], out["latency"]["p95_ms"])
    return out
