"""Multi-objective Learning-to-Rank for the checkout add-on slate (top-3 of 8 candidates).

Models (all trained on a simulated full-information impression log built from the calibrated environment):
  * GPU XGBoost ``rank:ndcg`` LambdaMART        - relevance = purchase x (1 + high-margin)
  * PyTorch Two-Tower ranker (CUDA)            - context tower . add-on tower, BCE on purchase
  * XGBoost refund classifier                  - P(refund | purchased item, weather)
Serving score:  P(purchase) * price * margin - lambda * P(purchase) * P(refund)   (revenue vs on-site refund risk).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.simulator import BUNDLES, CTX_DIM, CheckoutEnv, context_features  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status, xgb_params  # noqa: E402

log = get_logger("ranking.checkout_ranker")
MODEL_DIR = ROOT / "outputs" / "models"
ITEM_FEATS = np.column_stack([np.eye(D.N_ITEMS), D.PRICES / 100.0, D.MARGIN, D.OUTDOOR.astype(float)]).astype(np.float32)
ITEM_DIM = ITEM_FEATS.shape[1]
BUNDLE_LOOKUP = {tuple(b): i for i, b in enumerate(BUNDLES.tolist())}


def pair_features(X: np.ndarray) -> np.ndarray:
    """[n,24] contexts -> [n*8, 24+11+5*3] rows: context | item feats | weather x (outdoor, price, margin)."""
    n = len(X)
    ctx = np.repeat(X, D.N_ITEMS, axis=0)
    items = np.tile(ITEM_FEATS, (n, 1))
    wx = ctx[:, :5]
    inter = np.concatenate([wx * items[:, -1:], wx * items[:, -3:-2], wx * items[:, -2:-1]], 1)
    return np.concatenate([ctx, items, inter], 1).astype(np.float32)


def simulate_impressions(env: CheckoutEnv, seed: int = 0) -> dict:
    """Full-information log: purchase/refund outcome for every (session, item), with hidden idiosyncratic taste."""
    cal, g = env.cal, torch.Generator(device=env.dev).manual_seed(seed)
    n = len(env.X)
    true_fit = env.sysfit + 0.35 * torch.randn(n, D.N_ITEMS, device=env.dev, generator=g)
    p = torch.sigmoid(cal["a_attach"] + cal["beta"] * true_fit + env.cov[:, None])
    buy = (torch.rand(n, D.N_ITEMS, device=env.dev, generator=g) < p).float()
    unsuit = torch.relu(0.8 - env.W[env.cond])
    p_ref = torch.sigmoid(env.r_ref + cal["refund_gamma"] * unsuit)
    ref = (torch.rand(n, D.N_ITEMS, device=env.dev, generator=g) < p_ref).float()
    hi = torch.as_tensor((D.PRICES * D.MARGIN >= 50).astype(np.float32), device=env.dev)
    rel = (buy * (1 + hi[None, :])).long()
    return {"X": env.X.cpu().numpy(), "buy": buy.cpu().numpy(), "ref": ref.cpu().numpy(), "rel": rel.cpu().numpy(),
            "p": p.cpu().numpy()}


class TwoTower(nn.Module):
    def __init__(self, d_ctx: int = CTX_DIM, d_item: int = ITEM_DIM, k: int = 32):
        super().__init__()
        self.u = nn.Sequential(nn.Linear(d_ctx, 128), nn.ReLU(), nn.Linear(128, k))
        self.i = nn.Sequential(nn.Linear(d_item + 5 * 3, 64), nn.ReLU(), nn.Linear(64, k))
        self.b = nn.Parameter(torch.tensor(-1.5))

    def forward(self, x: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """x:[n,d], items:[m,di] (shared) -> logits [n,m]; interaction feats are context-independent here."""
        return self.u(x) @ self.i(items).T + self.b


def _item_tower_input() -> torch.Tensor:
    wx_free = np.zeros((D.N_ITEMS, 15), dtype=np.float32)          # placeholder: tower is context-free by design
    return torch.as_tensor(np.concatenate([ITEM_FEATS, wx_free], 1))


def ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 3) -> float:
    order = np.argsort(-scores, axis=1)[:, :k]
    gains = np.take_along_axis(rel, order, 1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (gains * disc).sum(1)
    ideal = (np.sort(rel, axis=1)[:, ::-1][:, :k] * disc).sum(1)
    ok = ideal > 0
    return float((dcg[ok] / ideal[ok]).mean())


def train_all(df: pd.DataFrame, cfg: dict | None = None, n_sessions: int = 40000, save: bool = True) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("ranking.checkout_ranker")
    dev, lam = get_device(), float(cfg["ranking"]["refund_penalty_usd"])
    env = CheckoutEnv(df.sample(min(n_sessions, len(df)), random_state=3), seed=3)
    log_ = simulate_impressions(env)
    X, rel, buy, ref = log_["X"], log_["rel"], log_["buy"], log_["ref"]
    n = len(X)
    tr, te = np.arange(n) < int(0.8 * n), np.arange(n) >= int(0.8 * n)
    F = pair_features(X).reshape(n, D.N_ITEMS, -1)
    out: dict = {"n_train_sessions": int(tr.sum()), "n_test_sessions": int(te.sum())}

    # --- LambdaMART (GPU) -----------------------------------------------------------------------
    rk = xgb.XGBRanker(objective="rank:ndcg", n_estimators=250, learning_rate=0.08, max_depth=5, subsample=0.8,
                       colsample_bytree=0.8, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=4,
                       eval_metric="ndcg@3", **xgb_params())
    rk.fit(F[tr].reshape(-1, F.shape[2]), rel[tr].reshape(-1), group=[D.N_ITEMS] * int(tr.sum()))
    rk.set_params(device="cpu")
    s_xgb = rk.predict(F[te].reshape(-1, F.shape[2])).reshape(-1, D.N_ITEMS)

    # --- Two-tower (CUDA) -------------------------------------------------------------------------
    tt = TwoTower().to(dev)
    opt = torch.optim.Adam(tt.parameters(), lr=3e-3)
    Xt, Yt = torch.as_tensor(X[tr], device=dev), torch.as_tensor(buy[tr], device=dev)
    items = _item_tower_input().to(dev)
    # item tower sees only static item descriptors; weather x item interactions are learned through the dot product
    for ep in range(40):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 2048):
            b = perm[i:i + 2048]
            loss = nn.functional.binary_cross_entropy_with_logits(tt(Xt[b], items), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    tt.eval()
    with torch.no_grad():
        s_tt = tt(torch.as_tensor(X[te], device=dev), items).cpu().numpy()
    tt.cpu()

    # --- refund classifier + multi-objective blend ------------------------------------------------
    Fr = F[tr].reshape(-1, F.shape[2])
    sel = buy[tr].reshape(-1) == 1
    rc = xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, **xgb_params())
    rc.fit(Fr[sel], ref[tr].reshape(-1)[sel])
    rc.set_params(device="cpu")
    p_ref = rc.predict_proba(F[te].reshape(-1, F.shape[2]))[:, 1].reshape(-1, D.N_ITEMS)
    p_buy = 1 / (1 + np.exp(-s_tt))
    s_mo = p_buy * (D.PRICES[None] * D.MARGIN[None] - lam * p_ref)

    # --- evaluation -------------------------------------------------------------------------------
    rel_te = rel[te]
    rng = np.random.default_rng(0)
    static = np.zeros((te.sum(), D.N_ITEMS)); static[:, D.STATIC_MENU] = [3, 2, 1]
    scores = {"static_menu": static, "random": rng.random(static.shape), "xgb_lambdamart": s_xgb,
              "two_tower": s_tt, "multi_objective": s_mo, "oracle": log_["p"][te]}
    env_te = CheckoutEnv(env.df.iloc[np.where(te)[0]], seed=5)
    idx = torch.arange(te.sum(), device=env_te.dev)
    out["metrics"] = {}
    for name, s in scores.items():
        top = np.sort(np.argsort(-s, axis=1)[:, :3], axis=1)
        b_idx = torch.as_tensor([BUNDLE_LOOKUP[tuple(r)] for r in top.tolist()], device=env_te.dev)
        val = float(env_te.expected(idx, b_idx).mean())
        out["metrics"][name] = {"ndcg@3": ndcg_at_k(s, rel_te, 3), "expected_slate_value_usd": val,
                                "expected_purchases_in_top3": float(np.mean(np.take_along_axis(log_["p"][te], np.argsort(-s, 1)[:, :3], 1).sum(1)))}
    base = out["metrics"]["static_menu"]["expected_slate_value_usd"]
    for m in out["metrics"].values():
        m["value_lift_vs_static_pct"] = 100 * (m["expected_slate_value_usd"] / base - 1)

    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"ranker": rk, "refund": rc, "lambda": lam}, MODEL_DIR / "ranker_xgb.joblib")
        torch.save(tt.state_dict(), MODEL_DIR / "ranker_two_tower.pt")
    out["latency_ms"] = measure_latency(env.df, load(None) if save else {"ranker": rk, "refund": rc, "lambda": lam, "tt": tt})
    log.info("NDCG@3 xgb=%.3f two-tower=%.3f | slate value lift vs static: mo=%.1f%% | latency p95=%.2f ms",
             out["metrics"]["xgb_lambdamart"]["ndcg@3"], out["metrics"]["two_tower"]["ndcg@3"],
             out["metrics"]["multi_objective"]["value_lift_vs_static_pct"], out["latency_ms"]["p95"])
    return out


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    return train_all(df, cfg)


# --------------------------------------------------------------------------- serving
def load(path: Path | None = None) -> dict:
    bundle = joblib.load(MODEL_DIR / "ranker_xgb.joblib")
    tt = TwoTower()
    tt.load_state_dict(torch.load(MODEL_DIR / "ranker_two_tower.pt", map_location="cpu"))
    tt.eval()
    bundle["tt"] = tt
    for k in ("ranker", "refund"):
        bundle[k].set_params(n_jobs=1)              # single-thread: lowest tail latency for 8-row requests
    torch.set_num_threads(1)
    return bundle


@torch.no_grad()
def rank_items(bundle: dict, record: dict, k: int = 3) -> list[dict]:
    """Score the 8 add-ons for one checkout context and return the top-k with per-objective diagnostics."""
    from src.causal_ml.meta_learners import DEFAULTS
    row = pd.DataFrame([{**DEFAULTS, **record}])
    x = context_features(row)
    F = pair_features(x)
    p_buy = torch.sigmoid(bundle["tt"](torch.as_tensor(x), _item_tower_input())).numpy()[0]
    s_rank = bundle["ranker"].predict(F)
    p_ref = bundle["refund"].predict_proba(F)[:, 1]
    score = p_buy * (D.PRICES * D.MARGIN - bundle["lambda"] * p_ref)
    order = np.argsort(-score)[:k]
    return [{"item_id": int(i), "name": D.ITEM_NAMES[i], "price_usd": float(D.PRICES[i]), "score": float(score[i]),
             "p_purchase": float(p_buy[i]), "p_refund": float(p_ref[i]), "ltr_score": float(s_rank[i]),
             "kind": "outdoor" if D.OUTDOOR[i] else "indoor"} for i in order]


def measure_latency(df: pd.DataFrame, bundle: dict, n: int = 200) -> dict:
    recs = df.sample(n, random_state=0)[["property_type", "guest_segment", "forecast_condition", "length_of_stay_nights",
                                         "base_room_cart_usd", "lead_time_days", "historical_ancillary_spend_usd",
                                         "pre_checkout_browse_score", "precipitation_prob", "temp_high_f", "uv_index"]].to_dict("records")
    for r in recs[:10]:
        rank_items(bundle, r)                                    # warm-up
    ts = []
    for r in recs:
        t0 = time.perf_counter(); rank_items(bundle, r); ts.append((time.perf_counter() - t0) * 1e3)
    return {"mean": float(np.mean(ts)), "p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
            "p99": float(np.percentile(ts, 99)), "n": n}


if __name__ == "__main__":
    import json
    r = train_all(pd.read_parquet(ROOT / "data" / "sessions.parquet"))
    print(json.dumps(r, indent=1))
