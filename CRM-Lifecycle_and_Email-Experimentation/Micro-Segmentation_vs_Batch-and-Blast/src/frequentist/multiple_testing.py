"""Stage 2d - multiplicity across micro-campaigns.

Each micro-campaign (cohort) is tested against its own look-alike control group on four metrics.  Procedures compared:
raw alpha, Bonferroni, Holm (FWER), Benjamini-Hochberg (FDR) and e-BH on mSPRT e-values (valid under arbitrary
dependence).  A permutation-null study (arm labels reshuffled inside each cohort via the hypergeometric law) shows the
false rejections each procedure lets through when there is no effect at all.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("frequentist.multiple_testing")
ARM = M.ARM


def two_prop_p(k1, n1, k0, n0) -> np.ndarray:
    """Vectorised pooled two-sided two-proportion z-test p-values."""
    k1, n1, k0, n0 = (np.asarray(x, dtype=float) for x in (k1, n1, k0, n0))
    pp = (k1 + k0) / (n1 + n0)
    se = np.sqrt(np.clip(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-18, None))
    return 2 * stats.norm.sf(np.abs((k1 / n1 - k0 / n0) / se))


def e_values(k1, n1, k0, n0, frac: float) -> np.ndarray:
    """Gaussian-mixture likelihood ratio (valid e-value) for H0: no difference, per cohort."""
    k1, n1, k0, n0 = (np.asarray(x, dtype=float) for x in (k1, n1, k0, n0))
    pbar = (k1 + k0) / (n1 + n0)
    V = np.clip(pbar * (1 - pbar) * (1 / n1 + 1 / n0), 1e-18, None)
    tau2 = np.clip(frac ** 2 * pbar * (1 - pbar), 1e-18, None)
    theta = k1 / n1 - k0 / n0
    return np.exp(0.5 * np.log(V / (V + tau2)) + theta ** 2 * tau2 / (2 * V * (V + tau2)))


def _unsort(mask_sorted: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask_sorted)
    np.put_along_axis(out, order, mask_sorted, axis=1)
    return out


def correct(P: np.ndarray, E: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    """Multiplicity procedures on a (R, K) matrix of p-values / e-values (R replicates of K hypotheses; R=1 for the data).
    Holm (FWER, step-down), Benjamini-Hochberg (FDR, step-up) and e-BH (Wang & Ramdas 2022: reject the k* largest e-values,
    k* = max{k : e_(k) >= K / (alpha k)}, valid under arbitrary dependence)."""
    P, E = np.atleast_2d(P), np.atleast_2d(E)
    R, K = P.shape
    i = np.arange(1, K + 1)
    order = np.argsort(P, axis=1)
    ps = np.take_along_axis(P, order, 1)
    holm = _unsort(np.cumprod(ps <= alpha / (K - i + 1), axis=1).astype(bool), order)
    ok = ps <= alpha * i / K
    kstar = np.where(ok.any(1), K - np.argmax(ok[:, ::-1], axis=1), 0)
    bh = _unsort(i[None] <= kstar[:, None], order)
    eorder = np.argsort(-E, axis=1)
    oke = np.take_along_axis(E, eorder, 1) >= K / (alpha * i)
    ek = np.where(oke.any(1), K - np.argmax(oke[:, ::-1], axis=1), 0)
    ebh = _unsort(i[None] <= ek[:, None], eorder)
    return {"raw": P < alpha, "bonferroni": P < alpha / K, "holm": holm, "bh": bh, "e_bh": ebh}


def _cohort_counts(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.groupby(["cohort_id", ARM])[col].agg(["sum", "count"]).unstack(ARM)
    return pd.DataFrame({"k0": g[("sum", 0)], "n0": g[("count", 0)], "k1": g[("sum", 1)], "n1": g[("count", 1)]}).astype(float)


def tier_block(d: pd.DataFrame, tier: str, cfg: dict, n_perm: int = 400) -> dict:
    alpha, frac = cfg["experiment"]["alpha"], cfg["sequential"]["mixing_sd_frac"]
    rng = np.random.default_rng(cfg["experiment"]["seed"] + 21)
    cols = {"open": "opened", "ctr": "clicked", "primary": D.PRIMARY[tier], "unsub": "unsubscribed"}
    names = d.groupby("cohort_id").cohort_name.first()
    size = d[d[ARM] == 1].groupby("cohort_id").campaign_audience_size.first()
    summary, tables, null = {}, {}, {}
    for key, col in cols.items():
        c = _cohort_counts(d, col)
        p = two_prop_p(c.k1, c.n1, c.k0, c.n0)
        e = e_values(c.k1, c.n1, c.k0, c.n0, frac)
        rej = {m: r[0] for m, r in correct(p, e, alpha).items()}
        q = multipletests(p, alpha, "fdr_bh")[1]
        summary[key] = {"n_tests": int(len(c)), **{m: int(r.sum()) for m, r in rej.items()}}
        tables[key] = [{"cohort_id": cid, "cohort_name": names[cid], "audience_size": int(size.get(cid, 0)),
                        "rate_control": float(c.k0[cid] / c.n0[cid]), "rate_treatment": float(c.k1[cid] / c.n1[cid]),
                        "k_control": int(c.k0[cid]), "k_treatment": int(c.k1[cid]), "p_value": float(p[i]), "q_value_bh": float(q[i]),
                        "e_value": float(e[i]), **{f"reject_{m}": bool(r[i]) for m, r in rej.items()}}
                       for i, cid in enumerate(c.index)]
        # permutation null: reshuffle arms inside every cohort -> k1 ~ Hypergeometric(total successes, rest, n1)
        tot, N, n1v, n0v = (c.k0 + c.k1).to_numpy(), (c.n0 + c.n1).to_numpy(), c.n1.to_numpy(), c.n0.to_numpy()
        k1p = rng.hypergeometric(tot.astype(int)[None].repeat(n_perm, 0), (N - tot).astype(int)[None].repeat(n_perm, 0),
                                 n1v.astype(int)[None].repeat(n_perm, 0))
        k0p = tot[None] - k1p
        fpm = correct(two_prop_p(k1p, n1v[None], k0p, n0v[None]), e_values(k1p, n1v[None], k0p, n0v[None], frac), alpha)
        fp = {m: r.sum(1) for m, r in fpm.items()}
        null[key] = {m: {"mean_false_rejections": float(np.mean(v)), "p_any_false_rejection": float(np.mean(np.array(v) > 0))}
                     for m, v in fp.items()}
        null[key]["n_tests"] = int(len(c))
    return {"summary": summary, "cohorts": tables, "null_study": null, "n_permutations": n_perm}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    res = {"tiers": {}}
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        if len(d):
            res["tiers"][tier] = tier_block(d, tier, cfg)
    return res
