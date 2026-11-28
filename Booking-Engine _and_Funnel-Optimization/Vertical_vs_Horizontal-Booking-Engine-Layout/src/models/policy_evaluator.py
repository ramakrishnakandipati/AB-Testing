"""CATE ranking quality (PEHE, Qini, AUUC, Uplift@K) and Offline Policy Evaluation (IPS/SNIPS/DM/DR)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------
# Accuracy / ranking metrics
# ----------------------------------------------------------------------------------------
def pehe(tau_hat, tau_true) -> float:
    return float(np.sqrt(np.mean((np.asarray(tau_hat) - np.asarray(tau_true)) ** 2)))


def qini_curve(score, T, Y, n_points: int = 101):
    """Return x (fraction targeted) and Q(x) = [Y_T(k) - Y_C(k) N_T(k)/N_C(k)] / N  (incremental conversions per user)."""
    score, T, Y = np.asarray(score), np.asarray(T), np.asarray(Y, float)
    order = np.argsort(-score, kind="stable")
    Ts, Ys = T[order], Y[order]
    cT, cC = np.cumsum(Ts), np.cumsum(1 - Ts)
    yT, yC = np.cumsum(Ts * Ys), np.cumsum((1 - Ts) * Ys)
    n = len(Y)
    ks = np.unique(np.linspace(1, n, n_points).astype(int))
    q = np.array([(yT[k - 1] - (yC[k - 1] * cT[k - 1] / cC[k - 1] if cC[k - 1] > 0 else 0.0)) / n for k in ks])
    return np.r_[0.0, ks / n], np.r_[0.0, q]


def qini_metrics(score, T, Y) -> dict:
    x, q = qini_curve(score, T, Y)
    auuc = float(np.trapezoid(q, x))
    rand = float(np.trapezoid(q[-1] * x, x))            # random-targeting line to the same endpoint
    return dict(auuc=auuc, qini=auuc - rand, curve_x=x, curve_q=q)


def uplift_at_k(score, T, Y, frac: float, tau_true=None) -> dict:
    score, T, Y = np.asarray(score), np.asarray(T), np.asarray(Y, float)
    k = int(len(score) * frac)
    idx = np.argsort(-score, kind="stable")[:k]
    t, y = T[idx], Y[idx]
    obs = y[t == 1].mean() - y[t == 0].mean() if (t == 1).any() and (t == 0).any() else np.nan
    out = dict(observed=float(obs))
    if tau_true is not None:
        out["true"] = float(np.asarray(tau_true)[idx].mean())
    return out


# ----------------------------------------------------------------------------------------
# Offline policy evaluation
# ----------------------------------------------------------------------------------------
def ope(pi1, T, R, mu0, mu1, e1) -> dict:
    """Value of stochastic policy pi (pi1 = P(assign Vertical | x)) from logged data.
    pi1, mu0, mu1, e1 (logging prob of Vertical) are arrays; R the reward (conversion or revenue)."""
    pi1, T, R = np.asarray(pi1, float), np.asarray(T), np.asarray(R, float)
    prob_pi = np.where(T == 1, pi1, 1 - pi1)
    prob_log = np.where(T == 1, e1, 1 - e1)
    w = prob_pi / prob_log
    mu_T = np.where(T == 1, mu1, mu0)
    dm_terms = pi1 * mu1 + (1 - pi1) * mu0
    return dict(IPS=float(np.mean(w * R)), SNIPS=float(np.sum(w * R) / np.sum(w)), DM=float(np.mean(dm_terms)),
                DR=float(np.mean(dm_terms + w * (R - mu_T))))


def true_policy_value(pi1, df: pd.DataFrame) -> dict:
    """Ground-truth expected conversion rate and revenue per session under policy pi (uses DGP truth)."""
    pc = pi1 * df["p1_true"].values + (1 - pi1) * df["p0_true"].values
    return dict(conversion=float(pc.mean()), revenue=float((pc * df["potential_value_usd"].values).mean()))


def evaluate_policies(tau_hat, df_test: pd.DataFrame, mu0_c, mu1_c, mu0_r, mu1_r, e1: float = 0.5,
                      threshold: float = 0.0, top_frac: float | None = None) -> dict:
    """Compare 100% Horizontal vs 100% Vertical vs CATE-personalised routing on the held-out set."""
    n = len(df_test)
    T, C, R = df_test["layout_variant"].values, df_test["converted"].values, df_test["booking_value_usd"].values
    if top_frac is not None:
        cut = np.quantile(tau_hat, 1 - top_frac)
        pers = (tau_hat >= cut).astype(float)
    else:
        pers = (tau_hat > threshold).astype(float)
    pols = {"all_horizontal": np.zeros(n), "all_vertical": np.ones(n), "personalized": pers}
    e = np.full(n, e1)
    res = {}
    for name, pi in pols.items():
        res[name] = dict(share_vertical=float(pi.mean()),
                         ope_conversion=ope(pi, T, C, mu0_c, mu1_c, e),
                         ope_revenue=ope(pi, T, R, mu0_r, mu1_r, e),
                         truth=true_policy_value(pi, df_test))
    base = res["all_horizontal"]
    for name in res:
        for key, k2 in (("ope_revenue", "revenue"), ("ope_conversion", "conversion")):
            res[name][f"incremental_{k2}_per_1k_sessions_DR"] = 1000 * (res[name][key]["DR"] - base[key]["DR"])
        res[name]["incremental_revenue_per_1k_sessions_true"] = 1000 * (res[name]["truth"]["revenue"] - base["truth"]["revenue"])
    return res


# ----------------------------------------------------------------------------------------
# Unified benchmark row
# ----------------------------------------------------------------------------------------
def bootstrap_ci(x, n_boot: int = 200, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def evaluate_cate_model(name: str, family: str, tau_hat, df_test: pd.DataFrame, cfg: dict, policy: dict | None = None) -> dict:
    tau_hat = np.asarray(tau_hat, float)
    T, Y = df_test["layout_variant"].values, df_test["converted"].values
    true = df_test["true_cate"].values
    ctrl = Y[T == 0].mean()
    lo, hi = bootstrap_ci(tau_hat, cfg["policy"]["n_bootstrap"], cfg["seed"])
    q = qini_metrics(tau_hat, T, Y)
    row = dict(model=name, family=family, ate_est=tau_hat.mean(), ci_low=lo, ci_high=hi,
               rel_lift_pct=100 * tau_hat.mean() / ctrl if ctrl > 0 else np.nan,
               ate_bias=tau_hat.mean() - true.mean(), pehe=pehe(tau_hat, true),
               corr_true_cate=float(np.corrcoef(tau_hat, true)[0, 1]) if tau_hat.std() > 0 else 0.0,
               auuc=q["auuc"], qini=q["qini"])
    for f in cfg["policy"]["top_fracs"]:
        u = uplift_at_k(tau_hat, T, Y, f, true)
        row[f"uplift_top{int(f * 100)}_obs"] = u["observed"]
        row[f"uplift_top{int(f * 100)}_true"] = u["true"]
    if policy:
        row["policy_share_vertical"] = policy["personalized"]["share_vertical"]
        row["incr_revenue_per_1k_personalized_DR"] = policy["personalized"]["incremental_revenue_per_1k_sessions_DR"]
        row["incr_revenue_per_1k_personalized_true"] = policy["personalized"]["incremental_revenue_per_1k_sessions_true"]
        row["incr_revenue_per_1k_all_vertical_true"] = policy["all_vertical"]["incremental_revenue_per_1k_sessions_true"]
    return row, q


def ate_row(name: str, family: str, est: float, lo: float, hi: float, ctrl_rate: float, true_ate: float) -> dict:
    return dict(model=name, family=family, ate_est=est, ci_low=lo, ci_high=hi, rel_lift_pct=100 * est / ctrl_rate,
                ate_bias=est - true_ate)
