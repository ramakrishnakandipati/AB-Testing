"""Stage 6d - personalised creative-assignment policy (Room Hero where the estimated CATE > 0, else Lifestyle) with a fatigue guardrail.

SIMULATED data.  Policy: for each email, given its (already chosen) copy level, send Room Hero if the estimated click CATE for that copy level is
> `threshold` (default 0), else Lifestyle.  Fatigue guardrail: guests with contacts_last_30d >= cfg guardrails.fatigue_contacts_30d are
SUPPRESSED (no creative sent; value counted as 0 click / $0 for that email, which is what suppression costs).
Evaluation (CATEs are out-of-fold, so no row is scored by a model that saw it):
  * ground-truth value  = mean of the generator's potential outcome under the policy's creative (only possible in simulation);
  * IPW value           = mean[ 1(policy creative == randomised creative) * y / 0.5 ], the model-free off-policy estimate;
  * both vs `send Room Hero to everyone` and `Lifestyle to everyone`, with bootstrap 95% intervals on the DIFFERENCE.
`beats_baseline` is True only if the lower interval bound of the ground-truth value difference vs Room-Hero-to-everyone is > 0 (reported for the
guardrail-free policy; the guardrail variant is reported separately because suppression trades value for fatigue protection).
Serving: `predict_uplift(features_dict)` is CPU-only (ridge S + LightGBM T trained on CPU, joblib bundle at outputs/models/vsf_uplift_bundle.joblib);
it never touches CUDA.  Caveats: the true room effect is positive on average, so the policy can only gain by withholding Room Hero from weak-effect
guests (e.g. Family, Desktop), a small and noisy prize.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.creative_policy")
BUNDLE_PATH = ROOT / "outputs" / "models" / "vsf_uplift_bundle.joblib"


# ----------------------------------------------------------------------------------------------------------- evaluation
def _boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Mean of a - b with a paired row-bootstrap 95% interval."""
    d = a - b
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def policy_value(df: pd.DataFrame, s: dict, room: np.ndarray, suppress: np.ndarray, n_boot: int = 200, seed: int = 0) -> dict:
    """Ground-truth and IPW value of a creative assignment `room` (bool) with a `suppress` mask, vs the two uniform baselines."""
    cell = 2 * room.astype(int) + df["copy_descriptive"].to_numpy()
    out: dict = {}
    for o, k in (("click", "y_click"), ("rev", "y_rev")):
        P = np.stack([df[f"{k}_c{c}"].to_numpy(np.float64) for c in range(4)], 1)
        cp = df["copy_descriptive"].to_numpy()
        pol = np.where(suppress, 0.0, P[np.arange(len(df)), cell])
        room_all, life_all = P[np.arange(len(df)), 2 + cp], P[np.arange(len(df)), cp]
        oracle = np.maximum(room_all, life_all)
        y, w = s["y"][o].astype(np.float64), s["w"]
        match = (room.astype(float) == w) & ~suppress                  # randomised creative == policy creative
        ipw = match * y / 0.5
        ipw_room, ipw_life = w * y / 0.5, (1 - w) * y / 0.5
        out[o] = {"policy_value": float(pol.mean()), "room_hero_all_value": float(room_all.mean()),
                  "lifestyle_all_value": float(life_all.mean()), "oracle_value": float(oracle.mean()),
                  "vs_room_hero_all": _boot_diff(pol, room_all, n_boot, seed), "vs_lifestyle_all": _boot_diff(pol, life_all, n_boot, seed + 1),
                  "policy_value_ci95": _boot_diff(pol, np.zeros_like(pol), n_boot, seed + 2)["ci95"],
                  "ipw_policy_value": float(ipw.mean()), "ipw_vs_room_hero_all": _boot_diff(ipw, ipw_room, n_boot, seed + 3),
                  "ipw_vs_lifestyle_all": _boot_diff(ipw, ipw_life, n_boot, seed + 4)}
    return out


def fallback_cate(s: dict) -> dict:
    """Independent CATE for the policy: mean of cross-fitted ridge S-learner and XGBoost X-learner; returns {outcome: (tau_copy0, tau_copy1)}."""
    out = {}
    for o in ML.OUTCOMES:
        parts = [ML.cross_fit_cate(s, o, n) for n in ("ridge_S", "xgb_X")]
        out[o] = (np.mean([p[1] for p in parts], 0), np.mean([p[2] for p in parts], 0))
    return out


def run(df: pd.DataFrame, cfg: dict, store: dict | None = None, tau_c: dict | None = None, threshold: float = 0.0) -> dict:
    """tau_c: optional {outcome: (cate_copy0, cate_copy1)} from other modules (e.g. `store['tau_c']['click']['dml_forest']`); else fallback."""
    s = store or ML.get_store(df, cfg["seed"])
    src = "provided" if tau_c is not None else "fallback ensemble (ridge_S + xgb_X, cross-fitted)"
    tau_c = tau_c or fallback_cate(s)
    copy = df["copy_descriptive"].to_numpy().astype(int)
    pick = lambda o: np.where(copy == 1, tau_c[o][1], tau_c[o][0])            # noqa: E731  CATE at the row's actual copy level
    cate_click, cate_rev = pick("click"), pick("rev")
    cap = cfg["guardrails"]["fatigue_contacts_30d"]
    suppress = df["contacts_last_30d"].to_numpy() >= cap
    room = cate_click > threshold
    none = np.zeros(len(df), bool)
    seed = cfg["seed"]
    v_free = policy_value(df, s, room, none, seed=seed)
    v_guard = policy_value(df, s, room, suppress, seed=seed)
    v_rev = policy_value(df, s, cate_rev > threshold, none, seed=seed)
    lo = v_free["click"]["vs_room_hero_all"]["ci95"][0]
    # unsubscribe guardrail on the suppressed group (observed, cannot be evaluated counterfactually)
    unsub_supp = float(df.loc[suppress, D.Y_UNSUB].mean()) if suppress.any() else None
    res = {"cate_source": src, "threshold": threshold, "share_room_hero": float(room.mean()), "share_suppressed": float(suppress.mean()),
           "fatigue_cap_contacts_30d": int(cap),
           "policy_no_guardrail": v_free, "policy_with_fatigue_guardrail": v_guard, "policy_rpe_rule": v_rev,
           "beats_baseline": bool(lo > 0),
           "beats_baseline_detail": {"metric": "ground-truth CTR, policy minus Room-Hero-to-everyone", **v_free["click"]["vs_room_hero_all"]},
           "guardrail_cost_click": v_guard["click"]["policy_value"] - v_free["click"]["policy_value"],
           "unsub_rate_of_suppressed_observed": unsub_supp, "unsub_rate_overall_observed": float(df[D.Y_UNSUB].mean()),
           "room_hero_share_by_segment": {k: float(v) for k, v in pd.Series(room).groupby(df["guest_segment"].astype(str).to_numpy()).mean().items()},
           "caveats": ["SIMULATED; ground-truth value uses generated potential outcomes, IPW value is the realistic off-policy estimate.",
                       "The average room effect is positive, so withholding Room Hero from weak-effect guests gains little; read the interval, "
                       "and `beats_baseline` is False when the lower bound is <= 0.",
                       "Suppression is assumed to forgo that email's click/revenue; its benefit (less unsubscribing) is not identified here.",
                       "Cells 2 and 3 are derived assumptions, so the Room Hero effect itself is an assumption."]}
    return res


# ----------------------------------------------------------------------------------------------------------- serving (CPU only)
def train_bundle(df: pd.DataFrame, cfg: dict, path: Path = BUNDLE_PATH, n_boot: int = 20) -> Path:
    """Fit the small CPU serving models on all rows and save them (ridge S + LightGBM T for click, ridge S for revenue)."""
    import joblib
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    s = ML.get_store(df, cfg["seed"])
    X, w, seed = s["X"], s["w"], cfg["seed"]
    mu, sd = X.mean(0), X.std(0) + 1e-6

    def feat(A, t):
        Z = (A - mu) / sd
        return np.concatenate([Z, t[:, None], Z * t[:, None]], 1)

    def ridge(y, idx=None, alpha=300.0):
        i = np.arange(len(y)) if idx is None else idx
        return Ridge(alpha=alpha).fit(feat(X[i], w[i]), y[i])
    yc, yr = s["y"]["click"].astype(np.float64), s["y"]["rev"].astype(np.float64)
    boots = np.random.default_rng(seed).integers(0, len(yc), (n_boot, len(yc)))
    lg = lambda: lgb.LGBMRegressor(n_estimators=250, num_leaves=8, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,  # noqa: E731
                                   min_child_samples=80, reg_lambda=10.0, random_state=seed, n_jobs=4, verbose=-1)
    bundle = {"mu": mu, "sd": sd, "ridge_click": ridge(yc), "ridge_rev": ridge(yr, alpha=1000.0),
              "ridge_click_boot": [ridge(yc, b) for b in boots], "lgb1": lg().fit(X[w > 0], yc[w > 0]), "lgb0": lg().fit(X[w <= 0], yc[w <= 0]),
              "fatigue_cap": int(cfg["guardrails"]["fatigue_contacts_30d"]), "cols": s["cols"], "n_train": int(len(yc))}
    # segment / device notes from the in-sample ensemble CATE (descriptive only)
    tau = _cate_click(bundle, X)
    d = df[["guest_segment", "device_type", "property_name", "campaign_type"]].astype(str).copy()
    d["tau"] = tau
    bundle["notes_table"] = {c: d.groupby(c)["tau"].mean().to_dict() for c in d.columns if c != "tau"}
    bundle["overall_cate"] = float(tau.mean())
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def _feat(b: dict, A: np.ndarray, t: float) -> np.ndarray:
    Z = (A - b["mu"]) / b["sd"]
    tt = np.full((len(A), 1), t, np.float32)
    return np.concatenate([Z, tt, Z * tt], 1)


def _ridge_cate(b: dict, m, A) -> np.ndarray:
    return m.predict(_feat(b, A, 1.0)) - m.predict(_feat(b, A, 0.0))


def _cate_click(b: dict, A: np.ndarray) -> np.ndarray:
    return 0.5 * _ridge_cate(b, b["ridge_click"], A) + 0.5 * (b["lgb1"].predict(A) - b["lgb0"].predict(A))


@lru_cache(maxsize=1)
def load_bundle(path: str | None = None) -> dict:
    import joblib
    return joblib.load(path or BUNDLE_PATH)


def predict_uplift(features: dict, bundle: dict | None = None) -> dict:
    """CPU-only serving.  `features`: raw CRM columns (property_name, campaign_type, guest_segment, device_type, booked_room_tier, days_to_checkin,
    historical_open_rate, historical_ctr, pre_campaign_rpe_usd, past_stays_count, contacts_last_30d), optionally copy_descriptive (0/1; if absent
    the CATE is averaged over both copy levels).  Returns {cate_ctr, cate_ctr_lo, cate_ctr_hi, cate_rpe, recommended_visual, suppress, segment_notes}.
    cate_* = estimated effect of Room Hero minus Lifestyle (CTR in probability points, RPE in USD); the lo/hi band is a ROUGH 10-90 percentile
    bootstrap of the ridge component only."""
    b = bundle or load_bundle()
    row = pd.DataFrame([features])
    for c in D.NUM_PRE:
        if c not in row:
            row[c] = {"days_to_checkin": 30, "historical_open_rate": 0.2, "historical_ctr": 0.02, "pre_campaign_rpe_usd": 4.0,
                      "past_stays_count": 1, "contacts_last_30d": 3}[c]
    Xb, _ = D.design_matrix(row)
    copies = [float(features["copy_descriptive"])] if features.get("copy_descriptive") is not None else [0.0, 1.0]
    outs = []
    for c in copies:
        A = np.concatenate([Xb, np.full((1, 1), c, np.float32)], 1)
        ctr = float(_cate_click(b, A)[0])
        rpe = float(_ridge_cate(b, b["ridge_rev"], A)[0])
        bs = np.array([_ridge_cate(b, m, A)[0] for m in b["ridge_click_boot"]])
        lg = float(b["lgb1"].predict(A)[0] - b["lgb0"].predict(A)[0])
        outs.append((ctr, rpe, 0.5 * np.percentile(bs, 10) + 0.5 * lg, 0.5 * np.percentile(bs, 90) + 0.5 * lg))
    ctr, rpe, lo, hi = (float(np.mean([o[i] for o in outs])) for i in range(4))
    suppress = float(row["contacts_last_30d"].iloc[0]) >= b["fatigue_cap"]
    notes = []
    for col in ("guest_segment", "device_type", "property_name", "campaign_type"):
        v = str(features.get(col))
        m = b["notes_table"].get(col, {}).get(v)
        if m is not None:
            notes.append(f"{col}={v}: average estimated room-framing CTR effect {m * 100:+.2f} pp (overall {b['overall_cate'] * 100:+.2f} pp)")
    if suppress:
        notes.append(f"contacts_last_30d >= {b['fatigue_cap']}: fatigue guardrail suppresses this send")
    return {"cate_ctr": ctr, "cate_ctr_lo": lo, "cate_ctr_hi": hi, "cate_rpe": rpe,
            "recommended_visual": "Room_Hero" if ctr > 0 else "Lifestyle", "suppress": bool(suppress), "segment_notes": notes}


def ensure_bundle(df: pd.DataFrame, cfg: dict) -> Path:
    if not BUNDLE_PATH.exists():
        train_bundle(df, cfg)
    return BUNDLE_PATH
