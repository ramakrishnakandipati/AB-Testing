"""Stage 1 - GPU behavioural micro-segmentation with a hard audience cap (< 5,000 contacts per segment).

Methods (all return one integer label per guest, then `enforce_size_cap` guarantees max segment size < cap):
  * kmeans_gpu       torch K-Means (k-means++ init, Lloyd on CUDA); cuML KMeans is used instead if RAPIDS is importable
  * gmm_gpu          torch diagonal-covariance Gaussian Mixture (EM on CUDA), initialised from K-Means
  * hdbscan          cuML HDBSCAN if importable, otherwise sklearn HDBSCAN on a subsample + GPU nearest-centroid propagation
  * dec_autoencoder  PyTorch autoencoder + Deep Embedded Clustering (Student-t soft assignment, KL to the sharpened target)

Segments are scored UNSUPERVISED (silhouette, Davies-Bouldin) and the production segmenter is chosen from those scores;
agreement with the generator's latent archetypes (ARI / NMI / purity) is reported for transparency only.

    python -m src.segmentation.micro_segmenter
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, homogeneity_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("segmentation.micro_segmenter")
MODEL_PATH = ROOT / "outputs" / "models" / "segmenter.joblib"
LOG_COLS = ["past_stays_count", "historical_room_spend_usd", "anc_to_room", "historical_booking_lead_time_days",
            "contacts_last_30d"]
_LOG_IDX = [D.SEGMENT_COLUMNS.index(c) for c in LOG_COLS]


def _have_cuml() -> bool:
    try:
        import cuml  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------
# feature scaling (fit on the tier's CRM base, re-applied at serving time)
# ---------------------------------------------------------------------------------------------------------------
class Scaler:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @staticmethod
    def _tf(X: np.ndarray) -> np.ndarray:
        X = X.copy()
        X[:, _LOG_IDX] = np.log1p(np.clip(X[:, _LOG_IDX], 0, None))
        return X

    def fit(self, X: np.ndarray) -> "Scaler":
        Z = self._tf(X)
        self.mean, self.std = Z.mean(0), np.where(Z.std(0) < 1e-9, 1.0, Z.std(0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((self._tf(X) - self.mean) / self.std).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# GPU K-Means
# ---------------------------------------------------------------------------------------------------------------
def _kmeanspp(X: torch.Tensor, k: int, g: torch.Generator) -> torch.Tensor:
    n = X.shape[0]
    C = X[torch.randint(0, n, (1,), generator=g, device=X.device)]
    d2 = torch.cdist(X, C).squeeze(1).pow(2)
    for _ in range(1, k):
        idx = torch.multinomial(d2 / d2.sum().clamp_min(1e-12), 1, generator=g)
        C = torch.cat([C, X[idx]], 0)
        d2 = torch.minimum(d2, torch.cdist(X, X[idx]).squeeze(1).pow(2))
    return C


def kmeans_gpu(X: torch.Tensor, k: int, n_iter: int = 80, n_init: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd's algorithm on the GPU.  Returns (labels, centers) of the best of `n_init` restarts."""
    if _have_cuml():                                                            # RAPIDS path (Linux)
        try:
            from cuml.cluster import KMeans
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed, max_iter=n_iter).fit(X.cpu().numpy())
            return (torch.as_tensor(km.labels_, device=X.device).long(),
                    torch.as_tensor(km.cluster_centers_, device=X.device, dtype=X.dtype))
        except Exception as e:                                                  # pragma: no cover
            log.warning("cuML KMeans failed (%s); using torch K-Means", e)
    g = torch.Generator(device=X.device).manual_seed(seed)
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, g)
        for _ in range(n_iter):
            lab = torch.cdist(X, C).argmin(1)
            cnt = torch.bincount(lab, minlength=k).to(X.dtype)
            newC = torch.zeros_like(C).index_add_(0, lab, X) / cnt.clamp_min(1)[:, None]
            empty = cnt == 0
            if empty.any():                                                     # re-seed empty clusters at far points
                far = torch.cdist(X, newC).min(1).values.topk(int(empty.sum())).indices
                newC[empty] = X[far]
            shift = (newC - C).abs().max().item()
            C = newC
            if shift < 1e-5:
                break
        d = torch.cdist(X, C)
        lab = d.argmin(1)
        inertia = d.min(1).values.pow(2).sum().item()
        if best is None or inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


# ---------------------------------------------------------------------------------------------------------------
# GPU Gaussian mixture (diagonal covariance)
# ---------------------------------------------------------------------------------------------------------------
def gmm_gpu(X: torch.Tensor, k: int, n_iter: int = 80, seed: int = 0) -> tuple[torch.Tensor, dict]:
    n, d = X.shape
    lab0, mu = kmeans_gpu(X, k, n_iter=30, n_init=1, seed=seed)
    var = torch.ones(k, d, device=X.device, dtype=X.dtype)
    w = torch.bincount(lab0, minlength=k).to(X.dtype).clamp_min(1) / n
    for j in range(k):
        m = lab0 == j
        if m.sum() > 2:
            var[j] = X[m].var(0).clamp_min(1e-3)
    const = d * np.log(2 * np.pi)
    prev = -np.inf
    for _ in range(n_iter):
        lp = -0.5 * (((X[:, None, :] - mu[None]) ** 2 / var[None]).sum(2) + torch.log(var).sum(1)[None] + const) + torch.log(w)[None]
        ll = torch.logsumexp(lp, 1)
        resp = torch.exp(lp - ll[:, None])
        nk = resp.sum(0).clamp_min(1e-6)
        mu = (resp.T @ X) / nk[:, None]
        var = ((resp.T @ (X * X)) / nk[:, None] - mu * mu).clamp_min(1e-3)
        w = nk / n
        cur = ll.mean().item()
        if abs(cur - prev) < 1e-5:
            break
        prev = cur
    n_par = k * (2 * d + 1) - 1
    return resp.argmax(1), {"loglik": cur * n, "bic": -2 * cur * n + n_par * np.log(n)}


# ---------------------------------------------------------------------------------------------------------------
# HDBSCAN (cuML on RAPIDS, else sklearn on a subsample + GPU propagation)
# ---------------------------------------------------------------------------------------------------------------
def hdbscan_labels(X: torch.Tensor, cfg: dict, seed: int = 0) -> tuple[torch.Tensor, str]:
    seg = cfg["segmentation"]
    Xn = X.cpu().numpy()
    backend = "sklearn"
    if _have_cuml():
        try:
            from cuml.cluster import HDBSCAN as CuHDBSCAN
            lab = np.asarray(CuHDBSCAN(min_cluster_size=seg["hdbscan_min_cluster_size"]).fit_predict(Xn))
            backend = "cuml"
            idx = np.arange(len(Xn))
        except Exception as e:                                                  # pragma: no cover
            log.warning("cuML HDBSCAN failed (%s); using sklearn", e)
    if backend == "sklearn":
        from sklearn.cluster import HDBSCAN
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Xn), size=min(seg["hdbscan_sample"], len(Xn)), replace=False)
        lab = HDBSCAN(min_cluster_size=max(20, int(seg["hdbscan_min_cluster_size"] * len(idx) / 12000)),
                      min_samples=10).fit_predict(Xn[idx])
    ok = lab >= 0
    if ok.sum() == 0 or len(np.unique(lab[ok])) < 2:
        return torch.zeros(len(Xn), dtype=torch.long, device=X.device), backend
    ids = np.unique(lab[ok])
    cent = np.stack([Xn[idx][lab == c].mean(0) for c in ids]).astype(np.float32)
    full = torch.cdist(X, torch.as_tensor(cent, device=X.device)).argmin(1)     # propagate to every guest (and noise)
    return full, backend


# ---------------------------------------------------------------------------------------------------------------
# Deep Embedded Clustering
# ---------------------------------------------------------------------------------------------------------------
class _AE(torch.nn.Module):
    def __init__(self, d: int, e: int) -> None:
        super().__init__()
        nn = torch.nn
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, e))
        self.dec = nn.Sequential(nn.Linear(e, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z)


def dec_labels(X: torch.Tensor, k: int, cfg: dict, seed: int = 0) -> tuple[torch.Tensor, dict]:
    seg = cfg["segmentation"]
    torch.manual_seed(seed)
    n, d = X.shape
    ae = _AE(d, seg["dec_embed_dim"]).to(X.device)
    opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
    bs = 4096
    for _ in range(seg["dec_pretrain_epochs"]):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            xb = X[perm[i:i + bs]]
            _, rec = ae(xb)
            loss = torch.nn.functional.mse_loss(rec, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        recon = float(torch.nn.functional.mse_loss(ae(X)[1], X).item())
        Z = ae.enc(X)
    _, C0 = kmeans_gpu(Z, k, n_init=2, seed=seed)
    mu = torch.nn.Parameter(C0.clone())
    opt2 = torch.optim.Adam(list(ae.enc.parameters()) + [mu], lr=5e-4)

    def soft(z: torch.Tensor) -> torch.Tensor:
        q = 1.0 / (1.0 + torch.cdist(z, mu).pow(2))
        return q / q.sum(1, keepdim=True)

    kl = float("nan")
    for _ in range(seg["dec_cluster_epochs"]):
        with torch.no_grad():
            q = soft(ae.enc(X))
            p = q.pow(2) / q.sum(0, keepdim=True)
            p = p / p.sum(1, keepdim=True)
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            ix = perm[i:i + bs]
            qb = soft(ae.enc(X[ix]))
            loss = torch.nn.functional.kl_div(qb.clamp_min(1e-9).log(), p[ix], reduction="batchmean")
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            kl = float(loss.item())
    with torch.no_grad():
        lab = soft(ae.enc(X)).argmax(1)
    return lab, {"recon_mse": recon, "final_kl": kl}


# ---------------------------------------------------------------------------------------------------------------
# audience cap
# ---------------------------------------------------------------------------------------------------------------
def _relabel(lab: torch.Tensor) -> torch.Tensor:
    _, inv = torch.unique(lab, return_inverse=True)
    return inv


def enforce_size_cap(X: torch.Tensor, lab: torch.Tensor, cap: int, min_size: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """Recursively bisect every segment with >= cap members, then merge slivers (< min_size) into their nearest
    neighbour when the merged segment stays below the cap.  Guarantees max size < cap."""
    lab = _relabel(lab.clone())
    n_split = n_merge = 0
    for _ in range(60):
        sizes = torch.bincount(lab)
        big = torch.nonzero(sizes >= cap).squeeze(1)
        if len(big) == 0:
            break
        nxt = int(lab.max()) + 1
        for c in big.tolist():
            idx = torch.nonzero(lab == c).squeeze(1)
            sub, _ = kmeans_gpu(X[idx], 2, n_iter=40, n_init=2, seed=seed + c)
            if sub.sum() in (0, len(idx)):                                      # degenerate: split along the first PC
                xc = X[idx] - X[idx].mean(0)
                pc = torch.linalg.svd(xc, full_matrices=False)[2][0]
                proj = xc @ pc
                sub = (proj > proj.median()).long()
            lab[idx[sub == 1]] = nxt
            nxt += 1
            n_split += 1
    for _ in range(200):
        lab = _relabel(lab)
        sizes = torch.bincount(lab)
        small = torch.nonzero(sizes < min_size).squeeze(1)
        if len(small) == 0:
            break
        k = len(sizes)
        cent = torch.zeros(k, X.shape[1], device=X.device, dtype=X.dtype).index_add_(0, lab, X) / sizes.clamp_min(1)[:, None].to(X.dtype)
        merged = False
        for c in small[sizes[small].argsort()].tolist():
            d = torch.cdist(cent[c:c + 1], cent).squeeze(0)
            d[c] = float("inf")
            for tgt in d.argsort().tolist()[:5]:
                if sizes[tgt] + sizes[c] < cap and sizes[c] > 0 and sizes[tgt] > 0:
                    lab[lab == c] = tgt
                    n_merge += 1
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    lab = _relabel(lab)
    sizes = torch.bincount(lab)
    assert int(sizes.max()) < cap, f"size cap violated: {int(sizes.max())} >= {cap}"
    return lab, {"n_splits": n_split, "n_merges": n_merge}


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def silhouette_gpu(X: torch.Tensor, lab: torch.Tensor, n_sample: int = 8000, seed: int = 0) -> float:
    g = torch.Generator(device=X.device).manual_seed(seed)
    ix = torch.randperm(X.shape[0], generator=g, device=X.device)[:n_sample]
    xs, ls = X[ix], _relabel(lab[ix])
    m = int(ls.max()) + 1
    if m < 2:
        return float("nan")
    Dm = torch.cdist(xs, xs)
    onehot = torch.nn.functional.one_hot(ls, m).to(xs.dtype)
    cnt = onehot.sum(0)
    sums = Dm @ onehot
    own = ls
    a = sums[torch.arange(len(ls)), own] / (cnt[own] - 1).clamp_min(1)
    means = sums / cnt.clamp_min(1)[None]
    means[torch.arange(len(ls)), own] = float("inf")
    b = means.min(1).values
    s = (b - a) / torch.maximum(a, b).clamp_min(1e-9)
    s[cnt[own] <= 1] = 0
    return float(s.mean().item())


def _score(X: torch.Tensor, lab: torch.Tensor, truth: np.ndarray | None, min_size: int, cap: int) -> dict:
    sizes = torch.bincount(lab).cpu().numpy()
    ix = torch.randperm(X.shape[0], device=X.device)[:12000]
    out = {"n_segments": int(len(sizes)), "max_size": int(sizes.max()), "min_size": int(sizes.min()),
           "median_size": float(np.median(sizes)), "all_below_cap": bool(sizes.max() < cap),
           "share_in_viable_segments": float(sizes[sizes >= min_size].sum() / sizes.sum()),
           "silhouette": silhouette_gpu(X, lab)}
    try:
        out["davies_bouldin"] = float(davies_bouldin_score(X[ix].cpu().numpy(), lab[ix].cpu().numpy()))
    except Exception:
        out["davies_bouldin"] = float("nan")
    if truth is not None:
        l = lab.cpu().numpy()
        out["ari_vs_archetype"] = float(adjusted_rand_score(truth, l))
        out["nmi_vs_archetype"] = float(normalized_mutual_info_score(truth, l))
        out["archetype_purity"] = float(homogeneity_score(truth, l))
    return out


# ---------------------------------------------------------------------------------------------------------------
# per-tier fit
# ---------------------------------------------------------------------------------------------------------------
def fit_tier(df_t: pd.DataFrame, cfg: dict, tier: str) -> dict:
    """Run every method on one tier's CRM base.  Returns metrics per method and the winning labels / centroids."""
    seg, cap = cfg["segmentation"], cfg["experiment"]["micro_cap"]
    dev, seed = get_device(), cfg["experiment"]["seed"]
    scaler = Scaler().fit(D.segment_matrix(df_t))
    X = torch.as_tensor(scaler.transform(D.segment_matrix(df_t)), device=dev)
    truth = df_t["archetype_true"].to_numpy() if "archetype_true" in df_t else None
    n = len(df_t)

    # choose k for K-Means by silhouette over the grid (cheap on GPU), reuse for GMM / DEC
    grid = [k for k in seg["k_grid"][tier] if k < n // 50]
    sil = {}
    for k in grid:
        lab_k, _ = kmeans_gpu(X, k, n_iter=40, n_init=1, seed=seed)
        sil[k] = silhouette_gpu(X, lab_k, 5000, seed)
    best_sil = max(v for v in sil.values() if np.isfinite(v))
    k_star = min(k for k, v in sil.items() if np.isfinite(v) and v >= best_sil - seg["k_silhouette_tol"])
    log.info("%s: k grid silhouette %s -> k=%d", tier, {k: round(v, 3) for k, v in sil.items()}, k_star)

    raw: dict[str, tuple[torch.Tensor, dict]] = {}
    t0 = time.time()
    lab, _ = kmeans_gpu(X, k_star, seed=seed)
    raw["kmeans_gpu"] = (lab, {"k": k_star, "backend": "cuml" if _have_cuml() else "torch", "time_s": time.time() - t0})
    t0 = time.time()
    lab, info = gmm_gpu(X, k_star, seed=seed)
    raw["gmm_gpu"] = (lab, {"k": k_star, **info, "time_s": time.time() - t0})
    t0 = time.time()
    lab, backend = hdbscan_labels(X, cfg, seed)
    raw["hdbscan"] = (lab, {"backend": backend, "time_s": time.time() - t0})
    t0 = time.time()
    lab, info = dec_labels(X, k_star, cfg, seed)
    raw["dec_autoencoder"] = (lab, {"k": k_star, **info, "time_s": time.time() - t0})

    methods, finals = {}, {}
    for name, (lab, info) in raw.items():
        raw_sizes = torch.bincount(lab)
        capped, cinfo = enforce_size_cap(X, lab, cap, seg["min_segment_size"], seed)
        finals[name] = capped
        methods[name] = {**info, "n_segments_raw": int(len(raw_sizes)), "max_size_raw": int(raw_sizes.max()),
                         **cinfo, **_score(X, capped, truth, seg["min_segment_size"], cap)}
    # production segmenter: best unsupervised silhouette among methods whose segments are all viable
    # Ties (within `k_silhouette_tol`) go to K-Means first: its decision rule IS nearest-centroid, i.e. exactly what the
    # serving `Segmenter` does, so serving reproduces training labels.  Truth-based scores are never used to choose.
    ok = {m: v for m, v in methods.items() if v["all_below_cap"] and np.isfinite(v["silhouette"])}
    top = max(v["silhouette"] for v in ok.values())
    pref = ["kmeans_gpu", "gmm_gpu", "dec_autoencoder", "hdbscan"]
    best = next(m for m in pref if m in ok and ok[m]["silhouette"] >= top - seg["k_silhouette_tol"])
    return {"scaler": scaler, "X": X, "labels": finals[best].cpu().numpy(), "all_labels": {m: v.cpu().numpy() for m, v in finals.items()},
            "methods": methods, "best": best, "k_star": k_star, "silhouette_grid": sil}


# ---------------------------------------------------------------------------------------------------------------
# serving object
# ---------------------------------------------------------------------------------------------------------------
class Segmenter:
    """Frozen tier segmenter: scaler + leaf centroids + names.  Assignment = nearest centroid."""

    def __init__(self, tier: str, scaler: Scaler, centroids: np.ndarray, seg_ids: list[str], profile: pd.DataFrame) -> None:
        self.tier, self.scaler, self.centroids, self.seg_ids, self.profile = tier, scaler, centroids, seg_ids, profile

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = self.scaler.transform(D.segment_matrix(df))
        d = np.sqrt(((Z[:, None, :] - self.centroids[None]) ** 2).sum(2))
        return d.argmin(1), d.min(1)


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Stage 1 entry point.  Adds `segment_hat` (popped by the runner) and saves the serving artifact."""
    from src.segmentation import cohort_profiler as CP
    log_acceleration_status("segmentation")
    cap = cfg["experiment"]["micro_cap"]
    out: dict = {"cap": cap, "tiers": {}}
    seg_hat = pd.Series("", index=df.index, dtype=object)
    artifact: dict = {}
    for tier in D.TIERS:
        d_t = df[df.property_cohort == tier]
        if d_t.empty:
            continue
        prefix = "WAI" if tier == D.WAILEA else "REV"
        res = fit_tier(d_t, cfg, tier)
        lab = res["labels"]
        sizes_order = np.argsort(-np.bincount(lab))                           # SEG-01 = largest
        remap = {int(old): i for i, old in enumerate(sizes_order)}
        lab = np.array([remap[int(x)] for x in lab])
        seg_ids = [f"{prefix}-S{i + 1:02d}" for i in range(len(sizes_order))]
        seg_hat.loc[d_t.index] = [seg_ids[i] for i in lab]
        prof = CP.profile(d_t.assign(segment_hat=[seg_ids[i] for i in lab]), seg_ids, cfg)
        Xs = res["X"].cpu().numpy()
        cent = np.stack([Xs[lab == i].mean(0) for i in range(len(seg_ids))]).astype(np.float32)
        sg = Segmenter(tier, res["scaler"], cent, seg_ids, prof)
        artifact[tier] = {"scaler_mean": res["scaler"].mean, "scaler_std": res["scaler"].std, "centroids": cent,
                          "seg_ids": seg_ids, "profile": prof, "best_method": res["best"]}
        # held-out check: segmenter predictions on the same rows must reproduce the stored labels (nearest centroid)
        pred, _ = sg.predict(d_t.head(5000))
        agree = float((pred == lab[:5000]).mean())
        lift = M.segment_table(d_t.assign(segment_hat=[seg_ids[i] for i in lab]), "segment_hat")
        lift["name"] = lift.segment_hat.map(dict(zip(prof.segment_id, prof.name)))
        out["tiers"][tier] = {
            "n_guests": int(len(d_t)), "k_star": res["k_star"], "silhouette_grid": res["silhouette_grid"],
            "best_method": res["best"], "methods": res["methods"],
            "n_segments": len(seg_ids), "max_segment_size": int(np.bincount(lab).max()),
            "min_segment_size": int(np.bincount(lab).min()), "all_below_cap": bool(np.bincount(lab).max() < cap),
            "centroid_assignment_agreement": agree,
            "naming_accuracy_vs_archetype": CP.naming_accuracy(prof, d_t.assign(segment_hat=[seg_ids[i] for i in lab])),
            "segments": prof.to_dict("records"), "segment_lift": lift.to_dict("records")}
        log.info("%s best=%s: %d segments, max size %d (<%d)", tier, res["best"], len(seg_ids), np.bincount(lab).max(), cap)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    out["segment_hat"] = seg_hat.to_numpy()
    out["artifact"] = str(MODEL_PATH)
    return out


def load_segmenters(path: Path = MODEL_PATH) -> dict[str, Segmenter]:
    art = joblib.load(path)
    res = {}
    for tier, a in art.items():
        sc = Scaler()
        sc.mean, sc.std = a["scaler_mean"], a["scaler_std"]
        res[tier] = Segmenter(tier, sc, a["centroids"], a["seg_ids"], a["profile"])
    return res


if __name__ == "__main__":
    import json
    import warnings
    warnings.filterwarnings("ignore")
    cfg0 = load_config()
    data = pd.read_parquet(ROOT / "data" / "crm_sends.parquet")
    r = run(data, cfg0)
    r.pop("segment_hat")
    for t, v in r["tiers"].items():
        print(t, "best:", v["best_method"], "segments:", v["n_segments"], "max:", v["max_segment_size"])
        print(pd.DataFrame(v["methods"]).T[["n_segments_raw", "max_size_raw", "n_segments", "max_size", "silhouette",
                                             "davies_bouldin", "ari_vs_archetype", "archetype_purity", "time_s"]].round(3).to_string())
        print("naming accuracy:", v["naming_accuracy_vs_archetype"], "| centroid agreement:", round(v["centroid_assignment_agreement"], 3))
