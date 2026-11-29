"""Stage 1 - unsupervised guest clustering on the GPU, as TWO clusterings of the same `domain.horizon_matrix` (columns `domain.HORIZON_COLUMNS`):

  (a) HORIZON clusters (production; the top level of the result dict, `cluster_hat`, `assign_guest`): led by INTENT features - log decision
      horizon, log distance, historical open rate / CTOR (engagement) and contacts last 30 d (fatigue) = the first 5 horizon columns,
      standardised.  Each cluster is labelled from its mean horizon and distance (Real-time / Short-window local / Mid-horizon /
      Long-horizon fly-in planner), so the decision-horizon distinction is what the clusters show.
  (b) TIMING clusters (`timing_clusters`): led by the 11 historical open-timing shares (7 days + 4 dayparts) and their 4 cyclic (sin, cos)
      columns, i.e. WHEN a guest opens (preferred day / daypart).  Scored against the generator's latent best day / daypart
      (`tilt_day_true`, `tilt_part_true`: EVALUATION ONLY).

No segment / stream label and no truth column ever enters a model.  Methods per clustering (k chosen per method by silhouette over
`cfg["temporal"]["k_grid"]` with the parsimony tolerance `k_silhouette_tol`, i.e. the smallest k within the tolerance of the best):
  kmeans_gpu             torch K-Means (k-means++ init, Lloyd on CUDA); cuML KMeans is used instead if RAPIDS is importable
  gmm_gpu                torch diagonal-covariance Gaussian mixture (EM on CUDA), initialised from K-Means
  temporal_autoencoder   torch autoencoder (`ae_epochs`) on the clustering's own feature block (embedding `ae_embed_dim` for timing,
                         min(`ae_embed_dim`, 3) for the 5 intent features), then K-Means in the embedding.  The key name is kept for
                         backward compatibility; in the horizon clustering the autoencoder sees the intent block.
  kmeans_gpu_horizon_distance  (horizon clustering only; REPORTED ALTERNATIVE, never the production method) K-Means on log horizon and
                         log distance alone - the purest decision-horizon view, without the engagement / fatigue columns.
The production method of each clustering is chosen UNSUPERVISED (silhouette in the common standardised space of that clustering; ties go to
K-Means, whose decision rule - nearest centroid - is what the CPU serving object does).  ARI / NMI against `guest_segment` and NMI against
`tilt_day_true` / `tilt_part_true` are reported for transparency only and never used to choose.

Result dict (`run`) - the top level is the production HORIZON clustering (backward compatible):
  methods{method: {k, k_grid_silhouette, silhouette (own space), silhouette_common, davies_bouldin_common, cluster_sizes, ari_vs_segment,
          nmi_vs_segment, nmi_vs_tilt_day, nmi_vs_tilt_part, time_s, ...}}, best_method, k, k_grid, feature_columns, profile[], serving_agreement,
  cluster_hat (int array: HORIZON cluster id, popped by the runner), notes[], artifact, time_s,
  horizon_clusters   the same horizon block as one dict (methods / best_method / k / profile / notes / feature_columns)
  timing_clusters    the same structure for the timing clustering (profile rows: label "Sun morning openers", preferred day / daypart, shares,
                     stream / segment mix, control-vs-treated open rate and RPE, randomised-slot alignment lift) + its own notes
  crosstab_horizon_timing  guests per (horizon cluster, timing cluster)
Profile rows: cluster, label, name, n, share, mean / median decision horizon, mean distance, preferred_day / daypart (+ shares), stream_mix,
segment_mix, open / RPE for control and treated (raw and stream-mix adjusted), treated open by send day / daypart, alignment.
Serving (CPU numpy only; importing this module and `assign_guest` never touch CUDA): `load_segmenters()` -> {"horizon": Segmenter,
"timing": Segmenter}; `assign_guest(models, row_df)` -> {cluster, label, decision_horizon_class, preferred_day, preferred_daypart (from the
TIMING cluster), timing_cluster, timing_label, guest_history_day, guest_history_daypart}.

    python -m src.temporal.horizon_clusterer
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("temporal.horizon_clusterer")
MODEL_PATH = ROOT / "outputs" / "models" / "horizon_clusterer.joblib"
N_INTENT = 5                                                  # log horizon, log distance, open rate, CTOR, contacts
INTENT_IDX = list(range(N_INTENT))
TIMING_IDX = list(range(N_INTENT, len(D.HORIZON_COLUMNS)))   # 7 + 4 open-timing shares and their 4 cyclic columns
HORIZON_DISTANCE_IDX = [0, 1]                                 # log horizon, log distance
ARTIFACT_VERSION = 2


def _have_cuml() -> bool:
    try:
        import cuml  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------------------------
def horizon_class(days: float, miles: float = 0.0) -> str:
    """Human label of a cluster from its mean decision horizon (days) and mean distance (miles)."""
    if days <= 3.5:
        return "Real-time"
    if days <= 12.0:
        return "Short-window local" if miles < 200 else "Short-window traveller"
    if days <= 40.0:
        return "Mid-horizon"
    return "Long-horizon fly-in planner" if miles >= 300 else "Long-horizon planner"


# ---------------------------------------------------------------------------------------------------------------
# scaling
# ---------------------------------------------------------------------------------------------------------------
class Scaler:
    """Z-score scaler for a block of the raw horizon matrix (fit on the CRM base, re-applied at serving time)."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Scaler":
        self.mean = X.mean(0)
        sd = X.std(0)
        self.std = np.where(sd < 1e-9, 1.0, sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)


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
    """Lloyd's algorithm with k-means++ seeding on the GPU.  Returns (labels, centers) of the best of `n_init` restarts."""
    if _have_cuml():                                                            # RAPIDS path (Linux), optional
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
# GPU Gaussian mixture (diagonal covariance, EM)
# ---------------------------------------------------------------------------------------------------------------
def gmm_gpu(X: torch.Tensor, k: int, n_iter: int = 80, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """Diagonal-covariance Gaussian mixture by EM on the GPU, initialised from K-Means.  Returns (labels, info incl. BIC)."""
    n, d = X.shape
    lab0, mu = kmeans_gpu(X, k, n_iter=30, n_init=1, seed=seed)
    var = torch.ones(k, d, device=X.device, dtype=X.dtype)
    w = torch.bincount(lab0, minlength=k).to(X.dtype).clamp_min(1) / n
    for j in range(k):
        m = lab0 == j
        if m.sum() > 2:
            var[j] = X[m].var(0).clamp_min(1e-3)
    const = d * np.log(2 * np.pi)
    prev, cur = -np.inf, -np.inf
    resp = torch.zeros(n, k, device=X.device, dtype=X.dtype)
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
    return resp.argmax(1), {"loglik": float(cur * n), "bic": float(-2 * cur * n + n_par * np.log(n))}


# ---------------------------------------------------------------------------------------------------------------
# autoencoder
# ---------------------------------------------------------------------------------------------------------------
class _AE(torch.nn.Module):
    def __init__(self, d: int, e: int) -> None:
        super().__init__()
        nn = torch.nn
        self.enc = nn.Sequential(nn.Linear(d, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, e))
        self.dec = nn.Sequential(nn.Linear(e, 24), nn.ReLU(), nn.Linear(24, 48), nn.ReLU(), nn.Linear(48, d))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z)


def temporal_autoencoder(X: torch.Tensor, embed_dim: int, epochs: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """Train an autoencoder on the (standardised) feature block `X` and return (embedding, info)."""
    torch.manual_seed(seed)
    Xt = X.contiguous()
    n, d = Xt.shape
    ae = _AE(d, embed_dim).to(X.device)
    opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
    bs = 4096
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            xb = Xt[perm[i:i + bs]]
            loss = torch.nn.functional.mse_loss(ae(xb)[1], xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        Z = ae.enc(Xt)
        recon = float(torch.nn.functional.mse_loss(ae.dec(Z), Xt).item())
    return Z, {"recon_mse": recon, "embed_dim": embed_dim, "epochs": epochs, "input_dim": d}


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def _relabel(lab: torch.Tensor) -> torch.Tensor:
    return torch.unique(lab, return_inverse=True)[1]


def silhouette_gpu(X: torch.Tensor, lab: torch.Tensor, n_sample: int = 8000, seed: int = 0) -> float:
    """Mean silhouette on a random subsample, exact pairwise distances on the GPU."""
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
    a = sums[torch.arange(len(ls)), ls] / (cnt[ls] - 1).clamp_min(1)
    means = sums / cnt.clamp_min(1)[None]
    means[torch.arange(len(ls)), ls] = float("inf")
    b = means.min(1).values
    s = (b - a) / torch.maximum(a, b).clamp_min(1e-9)
    s[cnt[ls] <= 1] = 0
    return float(s.mean().item())


def choose_k(X: torch.Tensor, grid: list[int], tol: float, seed: int) -> tuple[int, dict[int, float]]:
    """Smallest k whose K-Means silhouette is within `tol` of the best over the grid (parsimony)."""
    sil = {k: silhouette_gpu(X, kmeans_gpu(X, k, n_iter=40, n_init=1, seed=seed)[0], 6000, seed) for k in grid}
    best = max(v for v in sil.values() if np.isfinite(v))
    return min(k for k, v in sil.items() if np.isfinite(v) and v >= best - tol), sil


def _eval(lab: np.ndarray, df: pd.DataFrame) -> dict:
    """Agreement with the generator's latent structure: EVALUATION ONLY."""
    out = {"ari_vs_segment": float(adjusted_rand_score(df["guest_segment"], lab)),
           "nmi_vs_segment": float(normalized_mutual_info_score(df["guest_segment"], lab)),
           "nmi_vs_stream": float(normalized_mutual_info_score(df["campaign_stream"], lab))}
    for col, key in (("tilt_day_true", "nmi_vs_tilt_day"), ("tilt_part_true", "nmi_vs_tilt_part")):
        out[key] = float(normalized_mutual_info_score(df[col], lab)) if col in df.columns else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------
# cluster profile
# ---------------------------------------------------------------------------------------------------------------
def _rates(a: pd.DataFrame) -> tuple[float, float]:
    return (float(a.opened.mean()), float(a.revenue_usd.mean())) if len(a) else (float("nan"), float("nan"))


def _mix_adjusted(d: pd.DataFrame, arm: int, weights: dict[str, float]) -> tuple[float, float]:
    """Open rate / RPE of one arm re-weighted to the cluster's own stream mix (so control and treated share the same mix)."""
    o = r = wsum = 0.0
    for s, w in weights.items():
        a = d[(d.campaign_stream == s) & (d[M.ARM] == arm)]
        if len(a):
            o += w * a.opened.mean()
            r += w * a.revenue_usd.mean()
            wsum += w
    return (o / wsum, r / wsum) if wsum else (float("nan"), float("nan"))


def profile_clusters(df: pd.DataFrame, lab: np.ndarray, k: int, kind: str) -> list[dict]:
    """Per-cluster table: intent, preferred timing, stream mix and control-vs-treated response.  `kind` = "horizon" | "timing" (naming)."""
    d = df
    hdays = d.decision_horizon_days.to_numpy(float)
    dow = d[D.HIST_DOW].to_numpy(float)
    prt = d[D.HIST_PART].to_numpy(float)
    rows = []
    for c in range(k):
        m = lab == c
        if not m.any():
            continue
        g = d[m]
        mean_h, mean_mi = float(hdays[m].mean()), float(g.distance_to_resort_miles.mean())
        day_share, part_share = dow[m].mean(0), prt[m].mean(0)
        pref_day, pref_part = int(day_share.argmax()), int(part_share.argmax())
        mix = g.campaign_stream.value_counts(normalize=True)
        weights = {s: float(mix.get(s, 0.0)) for s in D.STREAMS}
        ctrl, trt = g[g[M.ARM] == 0], g[g[M.ARM] == 1]
        oc, rc = _rates(ctrl)
        ot, rt = _rates(trt)
        oca, rca = _mix_adjusted(g, 0, weights)
        ota, rta = _mix_adjusted(g, 1, weights)
        # randomised-slot response of the treated emails (Leisure + F&B): does sending on the cluster's preferred day pay off?
        rs = trt[trt.campaign_stream != D.TRIGGER]
        by_day = {dn: (float(rs[rs.send_day_of_week == dn].opened.mean()) if (rs.send_day_of_week == dn).any() else float("nan")) for dn in D.DAYS}
        by_part = {p: (float(rs[rs.send_daypart == p].opened.mean()) if (rs.send_daypart == p).any() else float("nan")) for p in D.DAYPARTS}
        pd_mask = (rs.send_day_of_week == D.DAYS[pref_day]).to_numpy()
        pp_mask = (rs.send_daypart == D.DAYPARTS[pref_part]).to_numpy()
        ro = rs.opened.to_numpy()
        al = {"n_preferred_day": int(pd_mask.sum()), "open_preferred_day": float(ro[pd_mask].mean()) if pd_mask.any() else float("nan"),
              "open_other_days": float(ro[~pd_mask].mean()) if (~pd_mask).any() else float("nan"),
              "open_preferred_daypart": float(ro[pp_mask].mean()) if pp_mask.any() else float("nan"),
              "open_other_dayparts": float(ro[~pp_mask].mean()) if (~pp_mask).any() else float("nan")}
        cls = horizon_class(mean_h, mean_mi)
        if kind == "horizon":
            label, name = cls, f"{cls} ({mean_h:.0f} d horizon, {mean_mi:.0f} mi)"
        else:
            label = name = f"{D.DAYS[pref_day][:3]} {D.DAYPARTS[pref_part].lower()} openers"
        rows.append({
            "cluster": int(c), "label": label, "name": name, "decision_horizon_class": cls,
            "n": int(m.sum()), "share": float(m.mean()),
            "mean_decision_horizon_days": mean_h, "median_decision_horizon_days": float(np.median(hdays[m])),
            "mean_distance_miles": mean_mi, "median_distance_miles": float(g.distance_to_resort_miles.median()),
            "mean_historical_open_rate": float(g.historical_open_rate.mean()), "mean_contacts_last_30d": float(g.contacts_last_30d.mean()),
            "preferred_day": D.DAYS[pref_day], "preferred_day_share": float(day_share[pref_day]),
            "preferred_daypart": D.DAYPARTS[pref_part], "preferred_daypart_share": float(part_share[pref_part]),
            "day_shares": {dn: float(v) for dn, v in zip(D.DAYS, day_share)},
            "daypart_shares": {pn: float(v) for pn, v in zip(D.DAYPARTS, part_share)},
            "stream_mix": {s: float(mix.get(s, 0.0)) for s in D.STREAMS},
            "segment_mix": {s: float(v) for s, v in g.guest_segment.value_counts(normalize=True).items()},
            "n_control": int(len(ctrl)), "n_treated": int(len(trt)),
            "open_control": oc, "open_treated": ot, "rpe_control": rc, "rpe_treated": rt,
            "open_control_mix_adj": oca, "open_treated_mix_adj": ota, "rpe_control_mix_adj": rca, "rpe_treated_mix_adj": rta,
            "open_lift_mix_adj": (ota / oca - 1) if oca and np.isfinite(oca) else float("nan"),
            "rpe_lift_mix_adj": (rta / rca - 1) if rca and np.isfinite(rca) else float("nan"),
            "treated_open_by_day": by_day, "treated_open_by_daypart": by_part, "alignment": al})
    seen: dict[str, int] = {}                                                  # keep display names unique
    for r in rows:
        seen[r["name"]] = seen.get(r["name"], 0) + 1
        if seen[r["name"]] > 1:
            r["name"] += f" #{seen[r['name']]}"
    return rows


# ---------------------------------------------------------------------------------------------------------------
# serving object (CPU / numpy only)
# ---------------------------------------------------------------------------------------------------------------
class Segmenter:
    """Frozen clusterer: scaler + centroids + cluster descriptors over a block `cols` of the horizon matrix.  Assignment = nearest centroid."""

    def __init__(self, scaler: Scaler, centroids: np.ndarray, profile: list[dict], method: str, cols: list[int] | None = None) -> None:
        self.scaler, self.centroids, self.profile, self.method = scaler, centroids, profile, method
        self.cols = list(range(len(D.HORIZON_COLUMNS))) if cols is None else list(cols)
        self.by_id = {int(p["cluster"]): p for p in profile}

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = self.scaler.transform(D.horizon_matrix(df)[:, self.cols])
        d = np.sqrt(((Z[:, None, :] - self.centroids[None]) ** 2).sum(2))
        return d.argmin(1), d.min(1)


def _segmenter(a: dict) -> Segmenter:
    sc = Scaler()
    sc.mean, sc.std = a["scaler_mean"], a["scaler_std"]
    return Segmenter(sc, a["centroids"], a["profile"], a["best_method"], a.get("cols"))


def load_segmenters(path: Path = MODEL_PATH) -> dict[str, Segmenter]:
    """Load the CPU serving artifact: {"horizon": Segmenter, "timing": Segmenter} (a legacy single-clustering artifact gives "horizon" only)."""
    a = joblib.load(path)
    if "version" not in a:                                                      # legacy artifact: one clustering on all 20 columns
        return {"horizon": _segmenter(a)}
    return {"horizon": _segmenter(a["horizon"]), "timing": _segmenter(a["timing"])}


def assign_guest(models: dict[str, Segmenter], row_df: pd.DataFrame) -> dict:
    """Cluster assignment of one guest (one-row frame with the pre-campaign covariates), CPU only.

    `cluster` / `label` / `decision_horizon_class` come from the HORIZON clustering; `preferred_day` / `preferred_daypart` from the TIMING
    cluster the guest falls in (the horizon cluster's mean preference when no timing model is loaded)."""
    row = row_df.head(1)
    hs = models["horizon"]
    hc, _ = hs.predict(row)
    hp = hs.by_id[int(hc[0])]
    out = {"cluster": int(hc[0]), "label": hp["name"], "decision_horizon_class": hp["label"],
           "preferred_day": hp["preferred_day"], "preferred_daypart": hp["preferred_daypart"]}
    if "timing" in models:
        ts = models["timing"]
        tc, _ = ts.predict(row)
        tp = ts.by_id[int(tc[0])]
        out.update({"preferred_day": tp["preferred_day"], "preferred_daypart": tp["preferred_daypart"],
                    "timing_cluster": int(tc[0]), "timing_label": tp["label"]})
    out["guest_history_day"] = D.DAYS[int(row[D.HIST_DOW].to_numpy(float)[0].argmax())]
    out["guest_history_daypart"] = D.DAYPARTS[int(row[D.HIST_PART].to_numpy(float)[0].argmax())]
    return out


# ---------------------------------------------------------------------------------------------------------------
# one clustering (horizon or timing)
# ---------------------------------------------------------------------------------------------------------------
def _fit_block(df: pd.DataFrame, cfg: dict, kind: str, cols: list[int], embed_dim: int, extra: dict[str, list[int]] | None = None) -> dict:
    """Run every method on one feature block, choose the production method, rank the clusters, profile them and build the serving artifact."""
    tc = cfg["temporal"]
    dev, seed = get_device(), cfg["experiment"]["seed"]
    grid, tol = [int(k) for k in tc["k_grid"]], float(tc["k_silhouette_tol"])
    t_blk = time.time()
    Hm = D.horizon_matrix(df)
    scaler = Scaler().fit(Hm[:, cols])
    Xnp = scaler.transform(Hm[:, cols])
    X = torch.as_tensor(Xnp, device=dev)
    methods: dict[str, dict] = {}
    labels: dict[str, torch.Tensor] = {}
    spaces: dict[str, torch.Tensor] = {}
    space_name = "standardised intent features" if kind == "horizon" else "standardised open-timing features"

    t0 = time.time()
    k_km, sil_km = choose_k(X, grid, tol, seed)
    labels["kmeans_gpu"], spaces["kmeans_gpu"] = kmeans_gpu(X, k_km, seed=seed)[0], X
    methods["kmeans_gpu"] = {"k": k_km, "backend": "cuml" if _have_cuml() else "torch", "space": space_name,
                             "k_grid_silhouette": {str(k): v for k, v in sil_km.items()}, "time_s": time.time() - t0}

    t0 = time.time()
    sil_g, bics = {}, {}
    for k in grid:
        lg, info = gmm_gpu(X, k, n_iter=60, seed=seed)
        sil_g[k], bics[k] = silhouette_gpu(X, lg, 6000, seed), info["bic"]
    best = max(v for v in sil_g.values() if np.isfinite(v))
    k_g = min(k for k, v in sil_g.items() if np.isfinite(v) and v >= best - tol)
    lab, info = gmm_gpu(X, k_g, n_iter=100, seed=seed)
    labels["gmm_gpu"], spaces["gmm_gpu"] = lab, X
    methods["gmm_gpu"] = {"k": k_g, "space": space_name, "k_grid_silhouette": {str(k): v for k, v in sil_g.items()},
                          "k_grid_bic": {str(k): v for k, v in bics.items()}, **info, "time_s": time.time() - t0}

    t0 = time.time()
    Z, ae_info = temporal_autoencoder(X, embed_dim, int(tc["ae_epochs"]), seed)
    k_ae, sil_ae = choose_k(Z, grid, tol, seed)
    labels["temporal_autoencoder"], spaces["temporal_autoencoder"] = kmeans_gpu(Z, k_ae, seed=seed)[0], Z
    methods["temporal_autoencoder"] = {"k": k_ae, "space": f"autoencoder embedding ({embed_dim}-d) of the {space_name}",
                                       "k_grid_silhouette": {str(k): v for k, v in sil_ae.items()}, **ae_info, "time_s": time.time() - t0}

    for name, sub in (extra or {}).items():                                    # reported alternatives (never production candidates)
        t0 = time.time()
        Xs = X[:, sub].contiguous()
        k_a, sil_a = choose_k(Xs, grid, tol, seed)
        labels[name], spaces[name] = kmeans_gpu(Xs, k_a, seed=seed)[0], Xs
        methods[name] = {"k": k_a, "space": "standardised log horizon + log distance", "production_candidate": False,
                         "k_grid_silhouette": {str(k): v for k, v in sil_a.items()}, "time_s": time.time() - t0}

    rng_ix = torch.randperm(X.shape[0], generator=torch.Generator(device=X.device).manual_seed(seed), device=X.device)[:12000].cpu().numpy()
    np_labels: dict[str, np.ndarray] = {}
    for name, lab in labels.items():
        l_np = lab.cpu().numpy()
        np_labels[name] = l_np
        sizes = np.bincount(l_np)
        try:
            dbi = float(davies_bouldin_score(Xnp[rng_ix], l_np[rng_ix]))
        except Exception:
            dbi = float("nan")
        methods[name].update({"silhouette": silhouette_gpu(spaces[name], lab, 8000, seed), "silhouette_common": silhouette_gpu(X, lab, 8000, seed),
                              "davies_bouldin_common": dbi, "n_clusters": int(len(sizes)), "cluster_sizes": sizes.tolist(),
                              "min_cluster_share": float(sizes.min() / sizes.sum()), **_eval(l_np, df)})
        m = methods[name]
        log.info("[%s] %-27s k=%d sil(own)=%.3f sil(common)=%.3f | ARI seg %.3f NMI seg %.3f | NMI tilt day %.3f part %.3f | %.1fs", kind, name, m["k"],
                 m["silhouette"], m["silhouette_common"], m["ari_vs_segment"], m["nmi_vs_segment"], m["nmi_vs_tilt_day"], m["nmi_vs_tilt_part"], m["time_s"])

    pref = ["kmeans_gpu", "gmm_gpu", "temporal_autoencoder"]
    top = max(methods[m]["silhouette_common"] for m in pref if np.isfinite(methods[m]["silhouette_common"]))
    best_m = next(m for m in pref if methods[m]["silhouette_common"] >= top - tol)
    lab = np_labels[best_m]
    k = int(lab.max()) + 1
    # rank the cluster ids: horizon clusters by mean decision horizon (0 = shortest); timing clusters by preferred day then daypart
    if kind == "horizon":
        key = [df.decision_horizon_days.to_numpy(float)[lab == c].mean() if (lab == c).any() else np.inf for c in range(k)]
    else:
        dow, prt = df[D.HIST_DOW].to_numpy(float), df[D.HIST_PART].to_numpy(float)
        key = [(dow[lab == c].mean(0).argmax() * D.N_PARTS + prt[lab == c].mean(0).argmax()) if (lab == c).any() else 1e9 for c in range(k)]
    rank = np.argsort(np.argsort(key))
    lab = rank[lab]
    prof = profile_clusters(df, lab, k, kind)
    cent = np.stack([Xnp[lab == c].mean(0) for c in range(k)]).astype(np.float32)
    art = {"scaler_mean": scaler.mean, "scaler_std": scaler.std, "cols": cols, "centroids": cent, "profile": prof, "best_method": best_m}
    pred, _ = _segmenter(art).predict(df.head(8000))
    agree = float((pred == lab[:8000]).mean())
    pb = methods[best_m]
    notes = [f"Production method '{best_m}' chosen by silhouette in the common {space_name} space (tolerance {tol}); serving = nearest centroid "
             f"(agreement with the stored labels on 8,000 guests: {agree:.3f}). ARI / NMI vs guest_segment, tilt_day_true and tilt_part_true are evaluation-only."]
    return {"methods": methods, "best_method": best_m, "k": k, "k_grid": grid, "n_guests": int(len(df)),
            "feature_columns": [D.HORIZON_COLUMNS[i] for i in cols], "profile": prof, "serving_agreement": agree, "labels": lab,
            "artifact_part": art, "notes": notes, "headline": {kk: pb[kk] for kk in ("silhouette_common", "ari_vs_segment", "nmi_vs_segment", "nmi_vs_tilt_day",
                                                                                      "nmi_vs_tilt_part")}, "time_s": time.time() - t_blk}


# ---------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------
def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Stage 1 entry point: horizon (intent-led, production) and timing clusterings; saves the CPU serving artifact."""
    log_acceleration_status("temporal.horizon_clusterer")
    t_start = time.time()
    df = df.reset_index(drop=True)
    embed = int(cfg["temporal"]["ae_embed_dim"])
    hz = _fit_block(df, cfg, "horizon", INTENT_IDX, min(embed, 3), extra={"kmeans_gpu_horizon_distance": HORIZON_DISTANCE_IDX})
    tm = _fit_block(df, cfg, "timing", TIMING_IDX, embed)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": ARTIFACT_VERSION, "horizon": hz["artifact_part"], "timing": tm["artifact_part"]}, MODEL_PATH)

    hb = hz["methods"][hz["best_method"]]
    hz["notes"] += [
        "Horizon clusters are led by decision horizon, distance, engagement and fatigue (the 5 intent columns); open timing is the separate timing clustering.",
        f"Alignment with guest_segment is only moderate (ARI {hb['ari_vs_segment']:.2f}, NMI {hb['nmi_vs_segment']:.2f}): intent overlaps across segments "
        "(VIP, cart abandoners and some destination planners share mid-range horizons) and the engagement / fatigue columns add within-segment noise; "
        "the horizon-and-distance-only alternative 'kmeans_gpu_horizon_distance' is reported for comparison.",
    ]
    classes = {p["decision_horizon_class"] for p in hz["profile"]}
    if "Real-time" not in classes:
        hz["notes"].append("No cluster has a mean horizon <= 3.5 d at this k, so no cluster is labelled Real-time (the shortest-horizon guests sit inside the "
                           "Short-window cluster); the labels follow the cluster means, not a forced taxonomy.")
    tb = tm["methods"][tm["best_method"]]
    tm["notes"] += [
        "Timing clusters group guests by WHEN they open (preferred day / daypart); they are essentially unrelated to guest_segment "
        f"(ARI {tb['ari_vs_segment']:.2f}), by design.",
        f"NMI vs the generator's latent best day {tb['nmi_vs_tilt_day']:.2f} / best daypart {tb['nmi_vs_tilt_part']:.2f} (evaluation only; the daypart tilt is binary "
        "Morning / Night and the day tilt takes 5 values in the data, so the NMI ceiling is below 1).",
    ]
    cross = np.zeros((hz["k"], tm["k"]), dtype=int)
    np.add.at(cross, (hz["labels"], tm["labels"]), 1)
    hz_out = {k: v for k, v in hz.items() if k not in ("labels", "artifact_part")}
    tm_out = {k: v for k, v in tm.items() if k not in ("labels", "artifact_part")}
    return {**hz_out, "cluster_hat": hz["labels"].astype(int), "horizon_clusters": hz_out, "timing_clusters": tm_out,
            "crosstab_horizon_timing": {"horizon_labels": [p["name"] for p in hz["profile"]], "timing_labels": [p["name"] for p in tm["profile"]],
                                        "counts": cross.tolist()},
            "artifact": str(MODEL_PATH), "time_s": time.time() - t_start}


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    data = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    res = run(data, load_config())
    res.pop("cluster_hat")
    cols = ["k", "silhouette", "silhouette_common", "ari_vs_segment", "nmi_vs_segment", "nmi_vs_tilt_day", "nmi_vs_tilt_part", "time_s"]
    for kind in ("horizon_clusters", "timing_clusters"):
        print(kind, res[kind]["best_method"])
        print(pd.DataFrame(res[kind]["methods"]).T[cols].round(3).to_string())
        print(pd.DataFrame(res[kind]["profile"])[["cluster", "name", "n", "mean_decision_horizon_days", "mean_distance_miles", "preferred_day", "preferred_daypart",
                                                   "open_control_mix_adj", "open_treated_mix_adj", "rpe_control_mix_adj", "rpe_treated_mix_adj"]].round(3).to_string())
