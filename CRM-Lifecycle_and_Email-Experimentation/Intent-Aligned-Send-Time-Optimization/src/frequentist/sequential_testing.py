"""Stage 2c - sequential monitoring of the peak-vs-control RPE difference over the 21 enrolment-day looks.

Look k uses the cumulative data of `enroll_day` <= k (control rows + the stream's aligned peak cell).  Estimator: difference in mean
revenue per email, theta_k = mean_peak - mean_control, with the Welch variance V_k = s1^2 / n1 + s0^2 / n0 and z_k = theta_k / sqrt(V_k).
Three stopping rules are compared:
  * naive daily z-test       stop the first day |z_k| > 1.96 (ignores that the data are looked at 21 times),
  * mSPRT                    mixture SPRT with a normal mixing density N(0, tau^2), tau = mixing_sd_frac x sd(outcome); the always-valid
                             p-value is the running minimum of 1 / Lambda_k (Johari et al.), stop when it falls below alpha,
  * O'Brien-Fleming          Lan-DeMets alpha-spending, alpha(t) = 2 x [2 - 2 Phi(z_{alpha/4} / sqrt(t))] (sfLDOF convention, alpha/2 per tail), boundaries solved by recursive
                             numerical integration (Armitage-McPherson-Rowe) at the information fractions t_k = I_k / I_K, I_k = 1 / (1/n1_k + 1/n0_k).
A look is only eligible to stop the test once each arm has >= min_payers_per_arm (cfg sequential.min_payers_per_arm, default 10) paying
emails - with fewer, the Welch z of this zero-inflated outcome is degenerate / non-normal (the A/A shows it).  An A/A study (random arm-label permutations of the CONTROL rows, same number of 'treated' labels as the real peak cell, monitored at all 21
looks) measures the Type-I error of each rule: fixed horizon, naive peeking, mSPRT and OBF.

Result dict
  alpha, n_looks, mixing_sd_frac, min_payers_per_arm, notes
  obf_check          boundary sanity check against published group-sequential values
  streams[stream]    n_peak, n_control, sd_outcome, mixing_sd,
      looks          day[], n_treated[], n_control[], theta[], se[], z[], p_naive[], p_msprt[] (always valid), p_msprt_raw[], e_value[],
                     obf_bound[] (|z| boundary), obf_alpha_spent[], info_fraction[], cs_lower[], cs_upper[] (mSPRT confidence sequence), valid[]
      stop_day       {naive, msprt, obf}  first look each rule would have stopped (null = never)
      final          z, p_naive, p_msprt, theta, ci_fixed
  aa[stream]         n_reps, n_treated_labels, fixed_horizon_fpr, naive_peeking_fpr, msprt_fpr, obf_fpr, mc_se, cumulative_fpr_by_day{}
  aa_pooled          mean of the per-stream A/A rates
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("frequentist.sequential_testing")
ARM = M.ARM
F64 = torch.float64


# ---------------------------------------------------------------------------------------------------------------
# group-sequential building blocks
# ---------------------------------------------------------------------------------------------------------------
def obf_spending(t: np.ndarray, alpha: float) -> np.ndarray:
    """Lan-DeMets O'Brien-Fleming-type cumulative (two-sided, total) alpha spent at information fraction t: each tail spends
    2 - 2 Phi(z_{alpha/4} / sqrt(t)) (alpha / 2 per tail in total), the gsDesign / rpact `sfLDOF` convention."""
    return 2 * (2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 4) / np.sqrt(np.clip(t, 1e-12, 1))))


def _trap_weights(grid: np.ndarray) -> np.ndarray:
    h = np.diff(grid)
    w = np.zeros_like(grid)
    w[:-1] += h / 2
    w[1:] += h / 2
    return w


def obf_boundaries(t_frac: np.ndarray, alpha: float, n_grid: int = 1601) -> np.ndarray:
    """Two-sided Lan-DeMets O'Brien-Fleming z boundaries b_k at information fractions t_1 < ... < t_K = 1.
    Solves P(first crossing at look k) = alpha(t_k) - alpha(t_{k-1}) by propagating the sub-density of the Brownian motion B(t_k)
    (variance t_k) over the continuation region [-b_k sqrt(t_k), b_k sqrt(t_k)] on a fixed grid."""
    t = np.asarray(t_frac, dtype=np.float64)
    inc = np.diff(np.r_[0.0, obf_spending(t, alpha)])
    K = len(t)
    b = np.empty(K)
    b[0] = stats.norm.isf(max(inc[0], 1e-300) / 2)
    c = b[0] * np.sqrt(t[0])
    grid = np.linspace(-c, c, n_grid)
    f = stats.norm.pdf(grid, scale=np.sqrt(t[0]))
    for k in range(1, K):
        sig = np.sqrt(max(t[k] - t[k - 1], 1e-12))
        fw = f * _trap_weights(grid)

        def crossing(ck: float) -> float:
            return float((fw * (stats.norm.sf((ck - grid) / sig) + stats.norm.cdf((-ck - grid) / sig))).sum())

        target = max(inc[k], 1e-300)
        hi = 14.0 * np.sqrt(t[k]) + 2.0
        fn = lambda x: np.log(crossing(x) + 1e-300) - np.log(target)                                # noqa: E731
        ck = optimize.brentq(fn, 1e-6, hi, xtol=1e-10, maxiter=200) if fn(hi) < 0 else hi           # no root below hi: boundary ~ infinite
        b[k] = ck / np.sqrt(t[k])
        new = np.linspace(-ck, ck, n_grid)
        f = (stats.norm.pdf((new[:, None] - grid[None, :]) / sig) / sig) @ fw
        grid = new
    return b


def msprt_log_lambda(theta: torch.Tensor, V: torch.Tensor, tau2: float | torch.Tensor) -> torch.Tensor:
    """log of the normal-mixture likelihood ratio for H0: effect = 0 given theta_hat ~ N(effect, V), effect ~ N(0, tau2)."""
    tau2 = torch.as_tensor(tau2, dtype=theta.dtype, device=theta.device)
    return 0.5 * torch.log(V / (V + tau2)) + theta ** 2 * tau2 / (2 * V * (V + tau2))


def msprt_cs_halfwidth(V: torch.Tensor, tau2: float, alpha: float) -> torch.Tensor:
    """Half-width of the (1 - alpha) mSPRT confidence sequence around theta_hat."""
    return torch.sqrt(V * (V + tau2) / tau2 * (2 * np.log(1 / alpha) + torch.log((V + tau2) / V)))


def look_stats(nT, sT, qT, zT, nC, sC, qC, zC, min_payers: int = 10):
    """Cumulative (along the last dim) Welch statistics from per-day row counts n, sums s, sums of squares q and counts of non-zero
    outcomes z.  A look is VALID only when each arm has >= 2 rows and >= `min_payers` paying emails: with fewer, the Welch z of a zero-inflated
    outcome is degenerate (a zero-variance arm) and non-normal; invalid looks return z = 0 and may not stop the test.
    Returns (theta, V, z, valid, n1, n0)."""
    n1, s1, q1, p1, n0, s0, q0, p0 = (x.cumsum(-1) for x in (nT, sT, qT, zT, nC, sC, qC, zC))
    valid = (n1 >= 2) & (n0 >= 2) & (p1 >= min_payers) & (p0 >= min_payers)
    a1, a0 = n1.clamp_min(2), n0.clamp_min(2)
    m1, m0 = s1 / a1, s0 / a0
    v1, v0 = ((q1 - a1 * m1 ** 2) / (a1 - 1)).clamp_min(0), ((q0 - a0 * m0 ** 2) / (a0 - 1)).clamp_min(0)
    V = (v1 / a1 + v0 / a0).clamp_min(1e-18)
    theta = m1 - m0
    z = torch.where(valid, theta / V.sqrt(), torch.zeros_like(theta))
    return theta, V, z, valid, n1, n0


def _info_fraction(n1: np.ndarray, n0: np.ndarray) -> np.ndarray:
    """Information fraction t_k = I_k / I_K with I_k = 1 / (1 / n1_k + 1 / n0_k) (sample-size information; the noisy, heavy-tailed variance
    estimates of early looks are deliberately NOT used), strictly increasing with t_K = 1."""
    info = 1.0 / (1.0 / np.maximum(n1, 1) + 1.0 / np.maximum(n0, 1))
    t = np.maximum.accumulate(np.clip(info / info[-1], 1e-6, 1.0)) + np.arange(len(info)) * 1e-7
    return t / t[-1]


def _first(mask: np.ndarray) -> int | None:
    return int(np.argmax(mask) + 1) if mask.any() else None


# ---------------------------------------------------------------------------------------------------------------
# one stream
# ---------------------------------------------------------------------------------------------------------------
def monitor(y: np.ndarray, arm: np.ndarray, day: np.ndarray, n_days: int, alpha: float, frac: float, min_payers: int = 10) -> dict:
    """Sequential analysis of one comparison (arm 1 = peak cell, arm 0 = control) with `day` in 1..n_days."""
    dev = get_device()
    yt = torch.as_tensor(y, dtype=F64, device=dev)
    dt = torch.as_tensor(day - 1, device=dev)
    at = torch.as_tensor(arm == 1, device=dev)

    def per_day(mask: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.bincount(dt[mask], weights=w[mask], minlength=n_days).to(F64)

    ones = torch.ones_like(yt)
    parts = [per_day(m, w) for m in (at, ~at) for w in (ones, yt, yt * yt, (yt > 0).to(F64))]
    theta, V, z, valid, n1, n0 = look_stats(*parts, min_payers=min_payers)
    sd_y = float(np.std(y, ddof=1))
    tau2 = (frac * sd_y) ** 2
    loglam = torch.where(valid, msprt_log_lambda(theta, V, tau2), torch.zeros_like(theta))
    p_raw = torch.exp(-loglam).clamp(max=1.0)
    p_av = torch.cummin(p_raw, 0).values
    hw = msprt_cs_halfwidth(V, tau2, alpha)
    th, Vn, zn = theta.cpu().numpy(), V.cpu().numpy(), z.cpu().numpy()
    t_frac = _info_fraction(n1.cpu().numpy(), n0.cpu().numpy())
    bound = obf_boundaries(t_frac, alpha)
    p_naive = 2 * stats.norm.sf(np.abs(zn))
    pav = p_av.cpu().numpy()
    zc = stats.norm.ppf(1 - alpha / 2)
    ok = valid.cpu().numpy()
    stop = {"naive": _first(ok & (np.abs(zn) > zc)), "msprt": _first(ok & (pav < alpha)), "obf": _first(ok & (np.abs(zn) >= bound))}
    return {"looks": {"day": list(range(1, n_days + 1)), "n_treated": n1.cpu().numpy().tolist(), "n_control": n0.cpu().numpy().tolist(),
                      "theta": th.tolist(), "se": np.sqrt(Vn).tolist(), "z": zn.tolist(), "p_naive": p_naive.tolist(), "p_msprt": pav.tolist(),
                      "p_msprt_raw": p_raw.cpu().numpy().tolist(), "e_value": torch.exp(loglam).cpu().numpy().tolist(),
                      "obf_bound": bound.tolist(), "obf_alpha_spent": obf_spending(t_frac, alpha).tolist(), "info_fraction": t_frac.tolist(),
                      "cs_lower": (theta - hw).cpu().numpy().tolist(), "cs_upper": (theta + hw).cpu().numpy().tolist(),
                      "valid": ok.tolist()},
            "stop_day": stop, "sd_outcome": sd_y, "mixing_sd": float(np.sqrt(tau2)),
            "final": {"z": float(zn[-1]), "p_naive": float(p_naive[-1]), "p_msprt": float(pav[-1]), "theta": float(th[-1]),
                      "ci_fixed": [float(th[-1] - zc * np.sqrt(Vn[-1])), float(th[-1] + zc * np.sqrt(Vn[-1]))],
                      "obf_final_bound": float(bound[-1])}}


def aa_study(y_ctrl: np.ndarray, day_ctrl: np.ndarray, m_treated: int, n_days: int, alpha: float, frac: float, n_rep: int, seed: int,
             min_payers: int = 10, chunk: int = 250) -> dict:
    """Type-I error under the null: the CONTROL rows are randomly re-labelled (m_treated 'treated' labels, the rest 'control'), the
    RPE difference is monitored at every look, and we count how often each rule ever rejects.  GPU, `chunk` replicates at a time."""
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(int(seed))
    y = torch.as_tensor(y_ctrl, dtype=F64, device=dev)
    n = len(y)
    onehot = torch.nn.functional.one_hot(torch.as_tensor(day_ctrl - 1, device=dev), n_days).to(F64)          # (n, days)
    tot = [onehot.T @ w for w in (torch.ones_like(y), y, y * y, (y > 0).to(F64))]
    tau2 = (frac * float(y.std())) ** 2
    zc = stats.norm.ppf(1 - alpha / 2)
    Z, PAV, TFR = [], [], []
    for lo in range(0, n_rep, chunk):
        r = min(chunk, n_rep - lo)
        idx = torch.rand(r, n, generator=g, device=dev, dtype=F64).topk(m_treated, dim=1).indices
        A = torch.zeros(r, n, dtype=F64, device=dev)
        A.scatter_(1, idx, 1.0)
        nT, sT, qT, zT = A @ onehot, (A * y) @ onehot, (A * y * y) @ onehot, (A * (y > 0).to(F64)) @ onehot
        theta, V, z, valid, n1c, n0c = look_stats(nT, sT, qT, zT, tot[0] - nT, tot[1] - sT, tot[2] - qT, tot[3] - zT, min_payers=min_payers)
        ll = torch.where(valid, msprt_log_lambda(theta, V, tau2), torch.zeros_like(theta))
        PAV.append(torch.cummin(torch.exp(-ll).clamp(max=1.0), 1).values)
        Z.append(z)
        info = 1.0 / (1.0 / n1c.clamp_min(1) + 1.0 / n0c.clamp_min(1))
        TFR.append(info / info[:, -1:])
        del A, idx
    z, pav, tfr = torch.cat(Z), torch.cat(PAV), torch.cat(TFR)
    t_frac = tfr.mean(0).cpu().numpy()
    t_frac = np.maximum.accumulate(np.clip(t_frac, 1e-6, 1.0)) + np.arange(len(t_frac)) * 1e-7
    t_frac = t_frac / t_frac[-1]
    bound = obf_boundaries(t_frac, alpha)
    az = z.abs().cpu().numpy()
    naive = az > zc
    obf = az >= bound[None]
    ms = (pav < alpha).cpu().numpy()
    cum = lambda m: np.maximum.accumulate(m, axis=1).mean(0).tolist()                              # noqa: E731
    rate = lambda m: float(m.any(1).mean())                                                        # noqa: E731
    res = {"n_reps": int(n_rep), "min_payers_per_arm": int(min_payers), "n_treated_labels": int(m_treated), "n_rows": int(n), "alpha": alpha,
           "fixed_horizon_fpr": float(naive[:, -1].mean()), "naive_peeking_fpr": rate(naive), "msprt_fpr": rate(ms), "obf_fpr": rate(obf),
           "cumulative_fpr_by_day": {"naive": cum(naive), "msprt": cum(ms), "obf": cum(obf)}, "obf_bound": bound.tolist()}
    res["mc_se_at_alpha"] = float(np.sqrt(alpha * (1 - alpha) / n_rep))
    return res


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Sequential analysis + A/A peeking simulation per stream (see the module docstring)."""
    log_acceleration_status(__name__)
    alpha, frac = cfg["experiment"]["alpha"], cfg["sequential"]["mixing_sd_frac"]
    n_days = cfg["sequential"]["n_looks"]
    n_rep = int(cfg["sequential"].get("aa_reps", 1000))
    min_payers = int(cfg["sequential"].get("min_payers_per_arm", 10))
    seed = cfg["experiment"]["seed"]
    chk = obf_boundaries(np.arange(1, 6) / 5, alpha)
    res: dict = {"alpha": alpha, "n_looks": n_days, "mixing_sd_frac": frac, "min_payers_per_arm": min_payers, "streams": {}, "aa": {}, "notes": [],
                 "obf_check": {"five_equal_looks_two_sided_0.05": chk.tolist(), "published_gsDesign_sfLDOF": [4.877, 3.357, 2.680, 2.290, 2.031]}}
    for i, s in enumerate(D.STREAMS):
        d = df[df.campaign_stream == s]
        keep = (d[ARM] == 0) | M.peak_mask(df, s, cfg)[d.index]
        k = d[keep]
        res["streams"][s] = {"n_peak": int((k[ARM] == 1).sum()), "n_control": int((k[ARM] == 0).sum()),
                             **monitor(k.revenue_usd.to_numpy(dtype=np.float64), k[ARM].to_numpy(), k.enroll_day.to_numpy(), n_days, alpha, frac, min_payers)}
        c = k[k[ARM] == 0]
        res["aa"][s] = aa_study(c.revenue_usd.to_numpy(dtype=np.float64), c.enroll_day.to_numpy(), int((k[ARM] == 1).sum()), n_days, alpha, frac, n_rep,
                                seed + 17 + i, min_payers)
    keys = ("fixed_horizon_fpr", "naive_peeking_fpr", "msprt_fpr", "obf_fpr")
    res["aa_pooled"] = {k: float(np.mean([res["aa"][s][k] for s in D.STREAMS])) for k in keys}
    res["aa_pooled"]["n_reps_per_stream"] = n_rep
    ap = res["aa_pooled"]
    res["notes"].append(f"A/A (no true effect, {n_rep} label permutations per stream, 21 looks, alpha {alpha}): naive daily peeking rejects in {100 * ap['naive_peeking_fpr']:.1f}% "
                        f"of runs (fixed horizon {100 * ap['fixed_horizon_fpr']:.1f}%), mSPRT {100 * ap['msprt_fpr']:.1f}%, O'Brien-Fleming {100 * ap['obf_fpr']:.1f}% "
                        f"(Monte-Carlo SE about {100 * res['aa'][D.STREAMS[0]]['mc_se_at_alpha']:.1f} points at 5%).")
    for s, b in res["streams"].items():
        sd = b["stop_day"]
        res["notes"].append(f"{D.STREAM_SHORT[s]}: first stop day naive {sd['naive']}, mSPRT {sd['msprt']}, OBF {sd['obf']}; final z {b['final']['z']:.2f}.")
    for s, a in res["aa"].items():
        bad = [f"{lab} {100 * a[k]:.1f}%" for lab, k in (("fixed-horizon", "fixed_horizon_fpr"), ("mSPRT", "msprt_fpr"), ("OBF", "obf_fpr"))
               if a[k] > alpha + 3 * a["mc_se_at_alpha"]]
        if bad:
            res["notes"].append(f"{D.STREAM_SHORT[s]} A/A Type-I error above nominal even with the min-payers guard ({', '.join(bad)} vs {100 * alpha:.0f}%): "
                                "the heavy-tailed RPE Welch z is not exactly normal at these sample sizes.")
    res["notes"].append("RPE is heavy-tailed (most emails earn $0); the normal approximation behind the Welch z, mSPRT and OBF is checked by the A/A rows, not assumed. "
                        f"Looks need >= {min_payers} paying emails per arm to be eligible (without that guard the Welch z is degenerate early on and the Leisure A/A inflates). "
                        "mSPRT mixing sd = mixing_sd_frac x the outcome sd (tuned to small effects); the OBF boundary is very wide at the first looks (almost no alpha spent).")
    return _jsonable(res)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o
