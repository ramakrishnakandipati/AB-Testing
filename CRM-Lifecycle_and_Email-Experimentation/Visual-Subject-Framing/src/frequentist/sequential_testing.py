"""Stage 2c - sequential monitoring: mSPRT always-valid p-values and a Lan-DeMets O'Brien-Fleming alpha-spending plan.

SIMULATED data replayed in a random arrival order (seeded permutation of the rows of the two arms being compared), so "looks" are
cumulative snapshots of that stream. Tests: Room Hero vs Lifestyle on CTOR (clicks/opens, delta-method variance), Descriptive vs Vague
on open rate, plus a harder, low-power case (Room vs Lifestyle on booking CVR).
 * mSPRT: normal-mixture likelihood ratio on the estimated effect (Johari et al. asymptotic form, mixing sd tau = 0.25 x control rate);
   always-valid p_n = min(1, 1 / max_{m<=n} Lambda_m). Stop at the first look with p_n < alpha.
 * O'Brien-Fleming: Lan-DeMets spending alpha*(t) = 2 - 2 Phi(z_{a/2}/sqrt t) with 5 equally spaced looks; boundaries solved by
   numerical integration over the surviving density.
 * An A/A simulation (shuffled arm labels) checks type-I error of mSPRT vs naive peeking.
Caveats: replay order is a simulation device; with effects this large, stopping occurs at the first look, which says little about
power for subtle effects (see the CVR case). mSPRT is asymptotic; tau is a tuning choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.utils.gpu_backend import get_device, get_logger

log = get_logger("sequential_testing")


def _cum(df: pd.DataFrame, arm: np.ndarray, metric: str, idx: np.ndarray) -> dict:
    """Cumulative (est, var) per arm at look indices `idx` (row counts) for rows already in arrival order."""
    out = {}
    for a in (1, 0):
        m = arm == a
        n = np.cumsum(m)[idx - 1].astype(float)
        if metric == "ctor":
            c, o = df.clicked.to_numpy(float) * m, df.opened.to_numpy(float) * m
            nc, no = np.cumsum(c)[idx - 1], np.cumsum(o)[idx - 1]
            r = nc / np.maximum(no, 1)
            ss = nc * (1 - 2 * r) + r ** 2 * no          # sum (c - r o)^2 for binary c<=o
            out[a] = (r, ss / np.maximum(no, 1) ** 2)
        else:
            y = df[{"open": "opened", "cvr": "booked", "ctr": "clicked"}[metric]].to_numpy(float) * m
            k = np.cumsum(y)[idx - 1]
            p = k / np.maximum(n, 1)
            out[a] = (p, np.maximum(p * (1 - p), 1e-12) / np.maximum(n, 1))
    return out


def msprt_log_lambda(theta: np.ndarray, var: np.ndarray, tau2: float) -> np.ndarray:
    """log of the normal-mixture likelihood ratio for H0: effect = 0 with N(0, tau2) mixing prior, estimate theta ~ N(effect, var)."""
    return 0.5 * np.log(var / (var + tau2)) + tau2 * theta ** 2 / (2 * var * (var + tau2))


def always_valid_p(log_lam: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.exp(-np.maximum.accumulate(log_lam)))


def obf_bounds(n_looks: int = 5, alpha: float = 0.05, grid: int = 2001) -> dict:
    """Two-sided Lan-DeMets O'Brien-Fleming-type bounds on the standard-normal scale via recursive numerical integration."""
    t = np.arange(1, n_looks + 1) / n_looks
    spend = 2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t))
    inc = np.diff(np.concatenate([[0.0], spend]))
    s = np.linspace(-9, 9, grid)
    ds = s[1] - s[0]
    dens = None
    bounds = []
    for k in range(n_looks):
        dt = t[k] - (t[k - 1] if k else 0.0)
        if k == 0:
            dens = stats.norm.pdf(s, scale=np.sqrt(dt))
        else:
            K = stats.norm.pdf(s[:, None] - s[None, :], scale=np.sqrt(dt))      # transition from s' (cols) to s (rows)
            dens = K @ (dens * ds)
        tail = lambda b: float(dens[np.abs(s) >= b * np.sqrt(t[k])].sum() * ds)
        lo, hi = 0.5, 12.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if tail(mid) > inc[k] else (lo, mid)
        b = (lo + hi) / 2
        bounds.append(b)
        dens = dens * (np.abs(s) < b * np.sqrt(t[k]))
    return {"info_fraction": t.tolist(), "z_bounds": bounds, "cumulative_alpha_spent": spend.tolist(), "alpha": alpha}


def monitor(df: pd.DataFrame, arm_col: str, arms: tuple[int, int], metric: str, seed: int, alpha: float = 0.05, n_mix_looks: int = 200,
            n_obf: int = 5) -> dict:
    """Replay the stream of rows from the two arms and evaluate mSPRT (many looks) and OBF (n_obf looks)."""
    sub = df[df[arm_col].isin(arms)].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    arm = (sub[arm_col].to_numpy() == arms[0]).astype(int)
    N = len(sub)
    idx = np.unique(np.linspace(N // n_mix_looks, N, n_mix_looks).astype(int))
    c = _cum(sub, arm, metric, idx)
    theta, var = c[1][0] - c[0][0], c[1][1] + c[0][1]
    tau2 = (0.25 * float(c[0][0][-1])) ** 2
    ll = msprt_log_lambda(theta, var, tau2)
    p_av = always_valid_p(ll)
    hit = np.where(p_av < alpha)[0]
    first = int(hit[0]) if len(hit) else None
    # O'Brien-Fleming
    ob = obf_bounds(n_obf, alpha)
    oidx = np.array([int(round(N * f)) for f in ob["info_fraction"]])
    co = _cum(sub, arm, metric, oidx)
    th_o, v_o = co[1][0] - co[0][0], co[1][1] + co[0][1]
    z = th_o / np.sqrt(v_o)
    stop_k = next((k for k in range(n_obf) if abs(z[k]) >= ob["z_bounds"][k]), None)
    return {
        "metric": metric, "contrast": f"{arm_col}={arms[0]} vs {arms[1]}", "n_total": N, "tau": float(np.sqrt(tau2)),
        "msprt": {"stop_look": None if first is None else first + 1, "n_mix_looks": len(idx),
                  "stop_n": None if first is None else int(idx[first]), "stop_fraction": None if first is None else float(idx[first] / N),
                  "final_always_valid_p": float(p_av[-1]), "final_effect": float(theta[-1]),
                  "final_ci_naive": [float(theta[-1] - 1.96 * np.sqrt(var[-1])), float(theta[-1] + 1.96 * np.sqrt(var[-1]))],
                  "trajectory": [{"n": int(idx[i]), "effect": float(theta[i]), "p_always_valid": float(p_av[i])}
                                 for i in np.unique(np.linspace(0, len(idx) - 1, 25).astype(int))]},
        "obrien_fleming": {"looks": [{"look": k + 1, "n": int(oidx[k]), "info_fraction": ob["info_fraction"][k], "z": float(z[k]),
                                      "bound": ob["z_bounds"][k], "crossed": bool(abs(z[k]) >= ob["z_bounds"][k])} for k in range(n_obf)],
                           "stopping_look": None if stop_k is None else stop_k + 1, "alpha_spent": ob["cumulative_alpha_spent"]},
    }


def aa_simulation(df: pd.DataFrame, seed: int, reps: int = 400, n: int = 20000, looks: int = 40, alpha: float = 0.05, tau_rel: float = 0.25) -> dict:
    """Type-I error under H0 (shuffled arm labels, open rate): mSPRT vs naive z-test peeked at every look vs a single final look. GPU."""
    dev = get_device()
    g = torch.Generator(device="cpu").manual_seed(seed)
    y_all = torch.as_tensor(df.opened.to_numpy(), dtype=torch.float32)
    idx = torch.randint(0, len(y_all), (reps, n), generator=g)
    y = y_all[idx].to(dev)
    arm = (torch.rand(reps, n, generator=g) < 0.5).float().to(dev)
    pts = torch.linspace(n / looks, n, looks).long() - 1
    k1, n1 = torch.cumsum(y * arm, 1)[:, pts], torch.cumsum(arm, 1)[:, pts]
    k0, n0 = torch.cumsum(y * (1 - arm), 1)[:, pts], torch.cumsum(1 - arm, 1)[:, pts]
    p1, p0 = k1 / n1, k0 / n0
    var = (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0).clamp_min(1e-12)
    th = (p1 - p0).double()
    tau2 = (tau_rel * float(y_all.mean())) ** 2
    ll = 0.5 * torch.log(var.double() / (var.double() + tau2)) + tau2 * th ** 2 / (2 * var.double() * (var.double() + tau2))
    cm = torch.cummax(ll, 1).values
    msprt_rej = (cm > np.log(1 / alpha)).any(1).float().mean().item()
    zn = (th / var.double().sqrt()).abs()
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"reps": reps, "n_per_rep": n, "looks": looks, "alpha": alpha, "msprt_false_positive_rate": msprt_rej,
            "naive_peeking_false_positive_rate": float((zn > zc).any(1).float().mean()), "single_look_false_positive_rate": float((zn[:, -1] > zc).float().mean())}


def run(df: pd.DataFrame, cfg: dict) -> dict:
    alpha, seed = cfg["experiment"]["alpha"], int(cfg["seed"])
    tests = {"room_vs_lifestyle_ctor": monitor(df, "visual_room", (1, 0), "ctor", seed, alpha),
             "descriptive_vs_vague_open": monitor(df, "copy_descriptive", (1, 0), "open", seed + 1, alpha),
             "room_vs_lifestyle_cvr_hard_case": monitor(df, "visual_room", (1, 0), "cvr", seed + 2, alpha)}
    aa = aa_simulation(df, seed, alpha=alpha)
    head = {k: {"msprt_stop_look": v["msprt"]["stop_look"], "msprt_stop_fraction": v["msprt"]["stop_fraction"],
                "obf_stopping_look": v["obrien_fleming"]["stopping_look"], "final_always_valid_p": v["msprt"]["final_always_valid_p"]}
            for k, v in tests.items()}
    return {"alpha": alpha, "tests": tests, "obf_plan": obf_bounds(5, alpha), "aa_type1": aa, "headline": head,
            "caveats": ["SIMULATED data replayed in a seeded random arrival order; real traffic arrives in time order with day-of-week effects.",
                        "Large true effects in this generator make early stopping near-certain; the CVR case shows a harder, slower decision.",
                        "mSPRT is the asymptotic normal-mixture form; the mixing sd tau is a tuning choice (0.25 x control rate).",
                        "OBF bounds are Lan-DeMets spending bounds, so looks need not be exactly equally spaced but the plan assumes 5 equal looks.",
                        "Always-valid p-values are conservative relative to a fixed-horizon test."]}
