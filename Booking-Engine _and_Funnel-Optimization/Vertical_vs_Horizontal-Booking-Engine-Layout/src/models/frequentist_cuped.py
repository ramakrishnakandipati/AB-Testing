"""Frequentist tests, CUPED variance reduction and mSPRT always-valid sequential monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def two_proportion_ztest(y, t, alpha: float = 0.05) -> dict:
    y, t = np.asarray(y, float), np.asarray(t)
    y0, y1 = y[t == 0], y[t == 1]
    n0, n1 = len(y0), len(y1)
    p0, p1 = y0.mean(), y1.mean()
    diff = p1 - p0
    pp = y.mean()
    se_pool = np.sqrt(pp * (1 - pp) * (1 / n0 + 1 / n1))
    z = diff / se_pool
    se = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    zc = stats.norm.ppf(1 - alpha / 2)
    return dict(test="two_proportion_z", control_rate=p0, treatment_rate=p1, n_control=n0, n_treatment=n1,
                conversions_control=int(y0.sum()), conversions_treatment=int(y1.sum()),
                ate=diff, se=se, ci_low=diff - zc * se, ci_high=diff + zc * se,
                rel_lift=diff / p0 if p0 > 0 else np.nan, z=z, p_value=2 * (1 - stats.norm.cdf(abs(z))))


def chi_square_test(y, t) -> dict:
    tab = pd.crosstab(np.asarray(t), np.asarray(y)).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    return dict(test="chi_square", chi2=chi2, dof=dof, p_value=p)


def welch_ttest(y, t, alpha: float = 0.05) -> dict:
    y, t = np.asarray(y, float), np.asarray(t)
    a, b = y[t == 1], y[t == 0]
    res = stats.ttest_ind(a, b, equal_var=False)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    zc = stats.norm.ppf(1 - alpha / 2)
    return dict(test="welch_t", ate=diff, se=se, ci_low=diff - zc * se, ci_high=diff + zc * se,
                t=float(res.statistic), p_value=float(res.pvalue))


def cuped(y, t, x, alpha: float = 0.05) -> dict:
    """CUPED: Y_adj = Y - theta (X - mean(X)), theta = Cov(Y,X)/Var(X) pooled over both arms.

    Returns raw vs adjusted estimates with variance-reduction %.
    """
    y, t = np.asarray(y, float), np.asarray(t)
    x = np.asarray(x, float).reshape(len(y), -1)
    xc = x - x.mean(0)
    # multivariate theta via OLS on centred covariates (pooled)
    theta, *_ = np.linalg.lstsq(xc, y - y.mean(), rcond=None)
    y_adj = y - xc @ theta
    raw = welch_ttest(y, t, alpha)
    adj = welch_ttest(y_adj, t, alpha)
    var_red = 1 - (adj["se"] ** 2) / (raw["se"] ** 2)
    corr = float(np.sqrt(max(0.0, 1 - np.var(y_adj) / np.var(y)))) if np.var(y) > 0 else 0.0
    return dict(test="cuped", theta=theta.tolist(), raw=raw, adjusted=adj, variance_reduction=float(var_red),
                ci_width_raw=raw["ci_high"] - raw["ci_low"], ci_width_adj=adj["ci_high"] - adj["ci_low"],
                multiple_corr=corr)


def msprt_trajectory(y, t, tau: float = 0.002, alpha: float = 0.05, n_checkpoints: int = 75,
                     min_per_arm: int = 500) -> pd.DataFrame:
    """Mixture SPRT (normal mixing over the CVR difference, N(0, tau^2)).

    Sessions are processed in arrival order; at each checkpoint the always-valid p-value is
    p_n = min(1, min_{k<=n} 1/Lambda_k) with
    Lambda_n = sqrt(V/(V+tau^2)) * exp(tau^2 * theta^2 / (2 V (V+tau^2))),  V = Var(theta_hat).
    """
    y, t = np.asarray(y, float), np.asarray(t)
    n = len(y)
    cp = np.unique(np.linspace(2 * min_per_arm, n, n_checkpoints).astype(int))
    c1, c0 = np.cumsum(t * y), np.cumsum((1 - t) * y)
    n1, n0 = np.cumsum(t), np.cumsum(1 - t)
    rows, p_run = [], 1.0
    for k in cp:
        a, b = n1[k - 1], n0[k - 1]
        if a < 1 or b < 1:
            continue
        p1, p0 = c1[k - 1] / a, c0[k - 1] / b
        V = max(p1 * (1 - p1) / a + p0 * (1 - p0) / b, 1e-12)
        th = p1 - p0
        lam = np.sqrt(V / (V + tau**2)) * np.exp(tau**2 * th**2 / (2 * V * (V + tau**2)))
        p_run = min(p_run, 1.0 / lam)
        # always-valid confidence sequence (Johari et al.)
        rad = np.sqrt(V * (V + tau**2) / tau**2 * np.log((V + tau**2) / (V * alpha**2)))
        rows.append(dict(n=int(k), diff=th, rel_lift=th / p0 if p0 > 0 else np.nan, lambda_=lam,
                         p_always_valid=min(1.0, p_run),
                         p_fixed_horizon=2 * (1 - stats.norm.cdf(abs(th / np.sqrt(V)))),
                         ci_low=th - rad, ci_high=th + rad))
    df = pd.DataFrame(rows)
    df["significant"] = df["p_always_valid"] < alpha
    return df


def first_stop(traj: pd.DataFrame, alpha: float = 0.05) -> dict:
    hit = traj[traj["p_always_valid"] < alpha]
    hit_fixed = traj[traj["p_fixed_horizon"] < alpha]
    return dict(msprt_first_significant_n=int(hit["n"].iloc[0]) if len(hit) else None,
                naive_peeking_first_significant_n=int(hit_fixed["n"].iloc[0]) if len(hit_fixed) else None,
                final_p_always_valid=float(traj["p_always_valid"].iloc[-1]),
                final_p_fixed=float(traj["p_fixed_horizon"].iloc[-1]))


def run_frequentist(df: pd.DataFrame, cfg: dict) -> dict:
    a = cfg["stats"]["alpha"]
    y, t = df["converted"].values, df["layout_variant"].values
    z = two_proportion_ztest(y, t, a)
    chi = chi_square_test(y, t)
    cov = df[["pre_session_pageviews"]].assign(log_pv=np.log1p(df["pre_session_pageviews"]),
                                               ret=df["is_returning_guest"]).values
    cup = cuped(y, t, cov, a)
    cup_rev = cuped(df["booking_value_usd"].values, t, cov, a)
    traj = msprt_trajectory(y, t, cfg["stats"]["msprt_tau"], a, cfg["stats"]["n_checkpoints"])
    return dict(z_test=z, chi_square=chi, cuped_conversion=cup, cuped_revenue=cup_rev,
                revenue_welch=welch_ttest(df["booking_value_usd"].values, t, a),
                msprt=first_stop(traj, a)), traj
