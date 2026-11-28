"""Synthetic booking-engine session generator with funnel telemetry and CATE ground truth.

Funnel (nested Bernoulli chain):  session_start -> date_selected -> room_viewed -> checkout_initiated -> booking_confirmed
Each layout effect is a log-odds shift on every stage (heterogeneous in x); a scalar ``s`` is solved by
bisection so mean(p1) hits the target treatment CVR, and a baseline shift hits the control CVR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEVICES = ["mobile", "desktop", "tablet"]
SOURCES = ["organic", "paid_search", "metasearch", "direct", "email"]
SEGMENTS = ["family_multi_room", "couple", "solo_business", "group"]

NUMERIC_FEATURES = ["lead_time_days", "length_of_stay", "is_returning_guest", "is_international",
                    "page_load_ms", "pre_session_pageviews", "seasonality_index", "browser_viewport_width"]
CATEGORICAL_FEATURES = {"device_type": DEVICES, "traffic_source": SOURCES, "traveler_segment": SEGMENTS}

# stage baseline log-odds (product ~ 0.23%) and share of the layout effect each stage receives
STAGE_BASE = np.array([-0.85, -1.10, -1.35, -1.75])
STAGE_W = np.array([0.20, 0.25, 0.25, 0.30])
STEP_NAMES = ["session_start", "date_selected", "room_viewed", "checkout_initiated"]


def feature_columns() -> list[str]:
    """Model input columns after one-hot encoding (pre-treatment only; no leakage)."""
    cols = list(NUMERIC_FEATURES)
    for c, levels in CATEGORICAL_FEATURES.items():
        cols += [f"{c}={l}" for l in levels]
    return cols


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode with fixed vocabularies so train / API / app share identical columns."""
    out = df[NUMERIC_FEATURES].astype("float32").copy()
    for c, levels in CATEGORICAL_FEATURES.items():
        for l in levels:
            out[f"{c}={l}"] = (df[c] == l).astype("float32")
    return out[feature_columns()]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _effect_vector(df: pd.DataFrame, e: dict) -> np.ndarray:
    """Un-scaled log-odds uplift e(x) of Vertical vs Horizontal (the ground-truth heterogeneity)."""
    peak = (df["seasonality_index"].values > 1.15).astype(float)
    desk_biz = ((df["device_type"] == "desktop") & (df["traveler_segment"] == "solo_business")).astype(float).values
    return (e["base"]
            + e["mobile"] * (df["device_type"] == "mobile").values
            + e["tablet"] * (df["device_type"] == "tablet").values
            + e["family_multi_room"] * (df["traveler_segment"] == "family_multi_room").values
            + e["group"] * (df["traveler_segment"] == "group").values
            + e["international"] * df["is_international"].values
            + e["peak_season"] * peak
            + e["returning_guest"] * df["is_returning_guest"].values
            + e["desktop_solo_business"] * desk_biz)


def _stage_probs(base_logit: np.ndarray, shift: float, eff: np.ndarray, s: float) -> np.ndarray:
    """(n,4) stage probabilities for logit_k = base_k + (shift if k==0) + s*w_k*eff."""
    z = base_logit + s * STAGE_W[None, :] * eff[:, None]
    z[:, 0] += shift
    return _sigmoid(z)


def _bisect(f, lo, hi, target, iters=60):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_sessions(cfg: dict, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    d = cfg["data"]
    n = int(n or d["n_sessions"])
    rng = np.random.default_rng(cfg.get("seed", 42) if seed is None else seed)

    device = rng.choice(DEVICES, n, p=[0.58, 0.34, 0.08])
    source = rng.choice(SOURCES, n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    segment = rng.choice(SEGMENTS, n, p=[0.28, 0.34, 0.22, 0.16])
    returning = (rng.random(n) < np.where(source == "direct", 0.45, np.where(source == "email", 0.55, 0.15))).astype(int)
    international = (rng.random(n) < np.where(source == "metasearch", 0.5, 0.25)).astype(int)
    season = np.clip(rng.normal(1.0, 0.25, n) + 0.1 * (segment == "family_multi_room"), 0.4, 1.8)
    lead = np.clip(rng.gamma(2.2, 22, n) * (1 + 0.3 * international), 0, 365).round().astype(int)
    los = np.clip(1 + rng.poisson(np.where(segment == "solo_business", 1.0, np.where(segment == "couple", 2.2, 3.5)) * (0.8 + 0.3 * season)), 1, 21)
    viewport = np.where(device == "mobile", rng.normal(390, 30, n),
                        np.where(device == "tablet", rng.normal(820, 60, n), rng.normal(1500, 260, n))).clip(300, 2560).round().astype(int)
    load_ms = np.clip(rng.lognormal(np.where(device == "mobile", 7.7, 7.2), 0.45, n), 300, 15000).round().astype(int)
    engagement = rng.gamma(2.0, 0.5, n) * (1 + 0.5 * returning)          # latent intent
    pre_pv = rng.poisson(np.clip(1.2 + 2.0 * engagement, 0.1, None)).astype(int)

    df = pd.DataFrame(dict(
        device_type=device, traffic_source=source, traveler_segment=segment, lead_time_days=lead,
        length_of_stay=los, is_returning_guest=returning, is_international=international,
        page_load_ms=load_ms, pre_session_pageviews=pre_pv, seasonality_index=season.round(3),
        browser_viewport_width=viewport))

    # ---- stage-1 baseline log-odds depends on features + latent engagement -------------
    xb = (0.45 * (engagement - engagement.mean()) + 0.12 * np.log1p(pre_pv) - 0.00006 * (load_ms - 1800)
          - 0.10 * (device == "mobile") + 0.15 * (source == "email") + 0.12 * (source == "direct")
          + 0.20 * returning + 0.15 * (season - 1.0) - 0.25 * (source == "paid_search") * (1 - returning))
    base = np.tile(STAGE_BASE, (n, 1)).astype(float)
    base[:, 0] += xb
    base[:, 3] += 0.20 * (returning) + 0.1 * (segment == "solo_business")
    eff = _effect_vector(df, d["effect"])

    # calibrate: control shift on stage 1; effect scale s for the treated arm
    shift = _bisect(lambda c: _stage_probs(base.copy(), c, eff, 0.0).prod(1).mean(), -6, 6, d["target_cvr_control"])
    s = _bisect(lambda a: _stage_probs(base.copy(), shift, eff, a).prod(1).mean(), 0, 10, d["target_cvr_treatment"])
    P0 = _stage_probs(base.copy(), shift, eff, 0.0)
    P1 = _stage_probs(base.copy(), shift, eff, s)
    p0, p1 = P0.prod(1), P1.prod(1)

    T = (rng.random(n) < d["treatment_share"]).astype(int)
    P = np.where(T[:, None] == 1, P1, P0)
    U = rng.random((n, 4))
    passed = (U < P).astype(int)
    cum = np.cumprod(passed, axis=1)                                      # nested funnel
    s1, s2, s3, conv = cum[:, 0], cum[:, 1], cum[:, 2], cum[:, 3]

    # first failed stage index (0..3) for non-converted; "none" for converted
    first_fail = np.where(cum.min(1) == 1, -1, np.argmin(cum, axis=1))
    drop_names = np.array(STEP_NAMES + ["booking_confirmed"], dtype=object)
    abandon = np.where(first_fail < 0, "booking_confirmed", drop_names[np.clip(first_fail, 0, 3)])

    # ---- value, time, friction ----------------------------------------------------------
    adr = (rng.lognormal(np.log(d["adr_mean_usd"]), 0.25, n) * (0.9 + 0.2 * season)
           * np.where(segment == "family_multi_room", 1.35, np.where(segment == "group", 1.2, 1.0))
           * np.where(segment == "solo_business", 0.95, 1.0))
    booking_value = np.where(conv == 1, adr * los, 0.0).round(2)
    potential_value = (adr * los).round(2)   # ground truth only (what a booking would be worth)

    friction = np.clip(0.35 + 0.25 * (device == "mobile") + 0.10 * (segment == "family_multi_room")
                       + 0.08 * (segment == "group") + 0.10 * (season > 1.15) + 0.07 * international
                       + 0.00001 * load_ms - 0.12 * returning + rng.normal(0, 0.08, n)
                       - T * (0.10 + 0.12 * (eff - eff.mean()) / (eff.std() + 1e-9) * 0.5), 0, 1)
    t_book = np.where(conv == 1, np.clip(rng.lognormal(np.log(260) + 0.5 * friction - 0.18 * T, 0.35, n), 40, 3600), np.nan)

    df["layout_variant"] = T
    df["step1_date_selected"] = s1
    df["step2_room_selected"] = s2
    df["step3_checkout_started"] = s3
    df["converted"] = conv
    df["booking_value_usd"] = booking_value
    df["time_to_book_sec"] = np.round(t_book, 1)
    df["cognitive_friction_score"] = friction.round(4)
    df["cognitive_abandonment_step"] = abandon
    df["true_cate"] = p1 - p0
    df["p0_true"] = p0
    df["p1_true"] = p1
    df["potential_value_usd"] = potential_value
    df.attrs["calibration"] = dict(shift=float(shift), effect_scale=float(s))
    return df


def true_ate(df: pd.DataFrame) -> float:
    return float(df["true_cate"].mean())


def save_sessions(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_sessions(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
