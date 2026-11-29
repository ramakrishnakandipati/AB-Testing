"""Stage 3b - hierarchical Bayesian pooling across micro-campaigns (borrowing strength between small cohorts).

For cohort j and arm a:   k_ja ~ Binomial(n_ja, sigmoid(alpha_j + a * delta_j))
    alpha_j ~ N(mu_a, sigma_a^2)        cohort baseline (control) log-odds
    delta_j = mu_d + sigma_d * z_j      cohort lift in log-odds (non-centred), z_j ~ N(0, 1)
    mu_a ~ N(logit(pooled control rate), 1.5^2), mu_d ~ N(0, 1.5^2), sigma_a, sigma_d ~ HalfNormal(1)

Fitted with a hand-written FULL-RANK Gaussian SVI (reparameterised, Adam) on the GPU.  Full rank matters: a mean-field family
drops the posterior correlation between sigma_d and the cohort effects and over-shrinks the small cohorts.  A Pyro
`AutoMultivariateNormal` fit of the same model cross-checks the hyper-parameters.  Evaluated three ways against no-pooling and complete pooling:
  1. RMSE of the per-cohort log rate-ratio vs the generator's TRUE cohort ratio (small cohorts are the interesting ones),
  2. held-out predictive log-likelihood on a random half of each cohort's contacts,
  3. shrinkage of the per-cohort estimates toward the global lift.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger  # noqa: E402

log = get_logger("bayesian.hierarchical_crm")
ARM = M.ARM
F64 = torch.float64
TRUTH = {"open_rate": ("p_open0", "p_open1"), "primary_rate": ("p0", "p1"), "unsub_rate": ("p_unsub0", "p_unsub1")}


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def fit_svi(k0, n0, k1, n1, steps: int = 1500, n_mc: int = 16, lr: float = 0.03, seed: int = 0) -> dict:
    """Full-rank Gaussian SVI.  Returns a dict with a `sample(S)` closure over the fitted variational posterior."""
    dev = get_device()
    torch.manual_seed(seed)
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev, dtype=F64)       # noqa: E731
    k0, n0, k1, n1 = t(k0), t(n0), t(k1), t(n1)
    K = len(k0)
    center = _logit(float(k0.sum() / n0.sum()))
    dim = 4 + 2 * K                                           # mu_a, mu_d, log_sa, log_sd, alpha_j, z_j
    loc = torch.zeros(dim, device=dev, dtype=F64)
    loc[0], loc[4:4 + K] = center, center
    loc.requires_grad_(True)
    tril = torch.tril_indices(dim, dim, -1, device=dev)
    off = torch.zeros(tril.shape[1], device=dev, dtype=F64, requires_grad=True)
    raw = torch.full((dim,), -2.0, device=dev, dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([loc, raw, off], lr=lr)

    def chol() -> torch.Tensor:
        L = torch.zeros(dim, dim, device=dev, dtype=F64)
        L[tril[0], tril[1]] = off
        return L + torch.diag(F.softplus(raw))

    def log_joint(th: torch.Tensor) -> torch.Tensor:
        mu_a, mu_d, ls_a, ls_d = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
        a, z = th[:, 4:4 + K], th[:, 4 + K:]
        sa, sd = ls_a.exp(), ls_d.exp()
        lp = (-0.5 * ((mu_a - center) / 1.5) ** 2) + (-0.5 * (mu_d / 1.5) ** 2)
        lp = lp + (-0.5 * sa ** 2 + ls_a) + (-0.5 * sd ** 2 + ls_d)                       # HalfNormal(1) + Jacobian
        lp = lp + (-0.5 * ((a - mu_a[:, None]) / sa[:, None]) ** 2 - ls_a[:, None]).sum(1) + (-0.5 * z ** 2).sum(1)
        e0, e1 = a, a + mu_d[:, None] + sd[:, None] * z
        lik = (k0 * F.logsigmoid(e0) + (n0 - k0) * F.logsigmoid(-e0) + k1 * F.logsigmoid(e1) + (n1 - k1) * F.logsigmoid(-e1)).sum(1)
        return lp + lik

    elbo = float("nan")
    for _ in range(steps):
        L = chol()
        th = loc + torch.randn(n_mc, dim, device=dev, dtype=F64) @ L.T
        loss = -(log_joint(th).mean() + torch.log(torch.diagonal(L)).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        elbo = -float(loss.detach())
    loc_f, L_f = loc.detach(), chol().detach()

    def sample(S: int) -> dict:
        th = loc_f + torch.randn(S, dim, device=dev, dtype=F64) @ L_f.T
        a, z = th[:, 4:4 + K], th[:, 4 + K:]
        delta = th[:, 1:2] + th[:, 3:4].exp() * z
        return {"mu_a": th[:, 0], "mu_d": th[:, 1], "sigma_a": th[:, 2].exp(), "sigma_d": th[:, 3].exp(), "alpha": a, "delta": delta}

    return {"sample": sample, "elbo": elbo, "K": K}


def _pyro_check(k0, n0, k1, n1, steps: int = 1500, seed: int = 0) -> dict:
    """Same model in Pyro with a full-rank AutoMultivariateNormal guide (CPU).  Returns posterior means of mu_d and sigma_d."""
    import pyro
    import pyro.distributions as dist
    from pyro.infer import SVI, Trace_ELBO
    from pyro.infer.autoguide import AutoMultivariateNormal, init_to_value

    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))                  # noqa: E731
    k0, n0, k1, n1 = t(k0), t(n0), t(k1), t(n1)
    K = len(k0)
    center = _logit(float(k0.sum() / n0.sum()))

    def model():
        mu_a = pyro.sample("mu_a", dist.Normal(center, 1.5))
        mu_d = pyro.sample("mu_d", dist.Normal(0.0, 1.5))
        s_a = pyro.sample("s_a", dist.HalfNormal(1.0))
        s_d = pyro.sample("s_d", dist.HalfNormal(1.0))
        with pyro.plate("cohort", K):
            a = pyro.sample("a", dist.Normal(mu_a, s_a))
            z = pyro.sample("z", dist.Normal(0.0, 1.0))
            pyro.sample("y0", dist.Binomial(n0, logits=a), obs=k0)
            pyro.sample("y1", dist.Binomial(n1, logits=a + mu_d + s_d * z), obs=k1)

    lr0 = float(np.log(((k1.sum() + .5) / n1.sum()) / ((k0.sum() + .5) / n0.sum())))
    init = {"mu_a": torch.tensor(center), "mu_d": torch.tensor(lr0), "s_a": torch.tensor(0.5), "s_d": torch.tensor(0.5),
            "a": torch.full((K,), center), "z": torch.zeros(K)}
    guide = AutoMultivariateNormal(model, init_loc_fn=init_to_value(values=init), init_scale=0.05)
    svi = SVI(model, guide, pyro.optim.Adam({"lr": 0.02}), Trace_ELBO(num_particles=4))
    for _ in range(steps):
        svi.step()
    from pyro.infer import Predictive
    s = Predictive(model, guide=guide, num_samples=1000, return_sites=("mu_d", "s_d"))()
    return {"mu_d_mean": float(s["mu_d"].mean()), "sigma_d_mean": float(s["s_d"].mean())}


def _counts(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(["cohort_id", ARM])[col].agg(["sum", "count"]).unstack(ARM)
    return pd.DataFrame({"k0": g[("sum", 0)], "n0": g[("count", 0)], "k1": g[("sum", 1)], "n1": g[("count", 1)]}).astype(float)


def _truth_log_ratio(d: pd.DataFrame, name: str) -> pd.Series | None:
    if name not in TRUTH:
        return None
    a, b = TRUTH[name]
    g = d.groupby("cohort_id")[[a, b]].mean()
    return np.log(g[b] / g[a])


def _bb_logpmf(k: np.ndarray, n: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.special import betaln, gammaln
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b)


def _binom_logpmf(k, n, p):
    from scipy.special import gammaln
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log1p(-p)


def analyze_metric(d: pd.DataFrame, col: str, name: str, cfg: dict, seed: int) -> dict:
    steps = cfg["bayesian"]["svi_steps"]
    c = _counts(d, col)
    K = len(c)
    fit = fit_svi(c.k0, c.n0, c.k1, c.n1, steps=steps, seed=seed)
    s = fit["sample"](2000)
    r0, r1 = torch.sigmoid(s["alpha"]), torch.sigmoid(s["alpha"] + s["delta"])
    ratio = (r1 / r0).cpu().numpy()                                      # (S, K)
    log_ratio_h = np.log(ratio).mean(0)
    nopool = np.log(((c.k1 + 0.5) / (c.n1 + 1)) / ((c.k0 + 0.5) / (c.n0 + 1))).to_numpy()
    glob_ratio = float(np.exp(s["mu_d"].mean().item()))
    pooled = np.full(K, np.log((c.k1.sum() / c.n1.sum()) / (c.k0.sum() / c.n0.sum())))
    audience = d[d[ARM] == 1].groupby("cohort_id").campaign_audience_size.first().reindex(c.index).to_numpy()
    out = {"global": {"mu_d_mean": float(s["mu_d"].mean()), "mu_d_sd": float(s["mu_d"].std()),
                      "sigma_d_mean": float(s["sigma_d"].mean()), "sigma_a_mean": float(s["sigma_a"].mean()),
                      "odds_ratio_global": glob_ratio, "elbo": fit["elbo"]},
           "n_cohorts": K}
    # shrinkage: how far the hierarchical estimate sits from the raw one, toward the pooled lift
    out["shrinkage"] = {"mean_abs_shift_log_ratio": float(np.abs(log_ratio_h - nopool).mean()),
                        "sd_log_ratio_nopool": float(np.std(nopool)), "sd_log_ratio_hier": float(np.std(log_ratio_h)),
                        "variance_ratio_hier_over_nopool": float(np.var(log_ratio_h) / max(np.var(nopool), 1e-12))}
    tr = _truth_log_ratio(d, name)
    if tr is not None:
        tl = tr.reindex(c.index).to_numpy()
        small = audience <= np.quantile(audience, 1 / 3)
        rmse = lambda est, m=slice(None): float(np.sqrt(np.mean((est[m] - tl[m]) ** 2)))        # noqa: E731
        out["rmse_vs_truth"] = {"all": {"no_pooling": rmse(nopool), "complete_pooling": rmse(pooled), "hierarchical": rmse(log_ratio_h)},
                                "small_cohorts": {"n": int(small.sum()), "max_audience": int(audience[small].max()),
                                                  "no_pooling": rmse(nopool, small), "complete_pooling": rmse(pooled, small),
                                                  "hierarchical": rmse(log_ratio_h, small)}}
    # held-out predictive log-likelihood (random half of each cohort-arm for training)
    rng = np.random.default_rng(seed + 9)
    ntr = lambda n: np.floor(n / 2)                                                              # noqa: E731
    n0t, n1t = ntr(c.n0.to_numpy()), ntr(c.n1.to_numpy())
    k0t = rng.hypergeometric(c.k0.to_numpy().astype(int), (c.n0 - c.k0).to_numpy().astype(int), n0t.astype(int)).astype(float)
    k1t = rng.hypergeometric(c.k1.to_numpy().astype(int), (c.n1 - c.k1).to_numpy().astype(int), n1t.astype(int)).astype(float)
    k0e, n0e, k1e, n1e = c.k0.to_numpy() - k0t, c.n0.to_numpy() - n0t, c.k1.to_numpy() - k1t, c.n1.to_numpy() - n1t
    f2 = fit_svi(k0t, n0t, k1t, n1t, steps=steps, seed=seed + 1)
    s2 = f2["sample"](600)
    p0s, p1s = torch.sigmoid(s2["alpha"]).cpu().numpy(), torch.sigmoid(s2["alpha"] + s2["delta"]).cpu().numpy()     # (S, K)
    from scipy.special import logsumexp
    ll_h = (logsumexp(_binom_logpmf(k0e[None], n0e[None], p0s), 0) - np.log(len(p0s))
            + logsumexp(_binom_logpmf(k1e[None], n1e[None], p1s), 0) - np.log(len(p1s)))
    ll_np = _bb_logpmf(k0e, n0e, 0.5 + k0t, 0.5 + n0t - k0t) + _bb_logpmf(k1e, n1e, 0.5 + k1t, 0.5 + n1t - k1t)
    ll_cp = (_binom_logpmf(k0e, n0e, k0t.sum() / n0t.sum()) + _binom_logpmf(k1e, n1e, k1t.sum() / n1t.sum()))
    nte = n0e + n1e
    small = audience <= np.quantile(audience, 1 / 3)
    out["heldout_loglik_per_contact"] = {
        "all": {"no_pooling": float(ll_np.sum() / nte.sum()), "complete_pooling": float(ll_cp.sum() / nte.sum()),
                "hierarchical": float(ll_h.sum() / nte.sum())},
        "small_cohorts": {"no_pooling": float(ll_np[small].sum() / nte[small].sum()), "complete_pooling": float(ll_cp[small].sum() / nte[small].sum()),
                          "hierarchical": float(ll_h[small].sum() / nte[small].sum())}}
    out["cohorts"] = [{"cohort_id": cid, "audience_size": int(audience[i]), "k_control": int(c.k0.iloc[i]), "k_treatment": int(c.k1.iloc[i]),
                       "ratio_no_pooling": float(np.exp(nopool[i])), "ratio_hierarchical": float(np.exp(log_ratio_h[i])),
                       "ratio_hier_ci": [float(np.quantile(ratio[:, i], 0.025)), float(np.quantile(ratio[:, i], 0.975))],
                       "ratio_truth": float(np.exp(tr.reindex(c.index).to_numpy()[i])) if tr is not None else None}
                      for i, cid in enumerate(c.index)]
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res: dict = {"tiers": {}}
    seed = cfg["experiment"]["seed"]
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if d.empty:
            continue
        cols = {"open_rate": "opened", "ctr": "clicked", "primary_rate": D.PRIMARY[tier], "unsub_rate": "unsubscribed"}
        blk = {name: analyze_metric(d, col, name, cfg, seed) for name, col in cols.items()}
        try:                                                                   # Pyro cross-check on the CTR model
            c = _counts(d, "clicked")
            py = _pyro_check(c.k0, c.n0, c.k1, c.n1, steps=min(cfg["bayesian"]["svi_steps"], 800), seed=seed)
            mine = blk["ctr"]["global"]
            blk["pyro_crosscheck_ctr"] = {"hand_written": {"mu_d": mine["mu_d_mean"], "sigma_d": mine["sigma_d_mean"]}, "pyro": py,
                                          "abs_diff_mu_d": abs(mine["mu_d_mean"] - py["mu_d_mean"])}
        except Exception as e:                                                  # pragma: no cover
            blk["pyro_crosscheck_ctr"] = {"error": str(e)}
        res["tiers"][tier] = blk
    return res
