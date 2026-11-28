"""Always-valid inference: mixture SPRT (mSPRT) and O'Brien-Fleming alpha spending."""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from src.utils.gpu_backend import get_device


def msprt_always_valid(y_c: np.ndarray, y_t: np.ndarray, tau2: float, n_peeks: int = 50,
                       alpha: float = 0.05) -> dict:
    """Normal-mixture SPRT on the running difference of means (Johari et al.).

    Lambda_n = sqrt(V/(V+tau2)) * exp(tau2 * d^2 / (2 V (V+tau2))), V = variance of the mean difference.
    The always-valid p-value is p_n = min_{k<=n} min(1, 1/Lambda_k), so peeking never inflates Type-I error.
    """
    dev = get_device()
    m = min(len(y_c), len(y_t))
    c = torch.as_tensor(np.asarray(y_c[:m], float), dtype=torch.float64, device=dev)
    t = torch.as_tensor(np.asarray(y_t[:m], float), dtype=torch.float64, device=dev)
    idx = torch.unique(torch.linspace(50, m, n_peeks, device=dev).long())
    n = idx.double()
    cs_c, cs_t = torch.cumsum(c, 0)[idx - 1], torch.cumsum(t, 0)[idx - 1]
    cs2_c, cs2_t = torch.cumsum(c ** 2, 0)[idx - 1], torch.cumsum(t ** 2, 0)[idx - 1]
    mean_c, mean_t = cs_c / n, cs_t / n
    var_c = (cs2_c / n - mean_c ** 2).clamp_min(1e-12)
    var_t = (cs2_t / n - mean_t ** 2).clamp_min(1e-12)
    V = (var_c + var_t) / n
    d = mean_t - mean_c
    log_lam = 0.5 * torch.log(V / (V + tau2)) + tau2 * d ** 2 / (2 * V * (V + tau2))
    lam = torch.exp(log_lam.clamp(max=700))
    p_seq = torch.cummin((1.0 / lam).clamp(max=1.0), 0).values.cpu().numpy()
    hit = np.nonzero(p_seq < alpha)[0]
    idx_np = idx.cpu().numpy()
    return {"n": idx_np, "diff": d.cpu().numpy(), "always_valid_p": p_seq, "lambda": lam.cpu().numpy(),
            "stopped": bool(len(hit)), "stop_n": int(idx_np[hit[0]]) if len(hit) else None}


def obrien_fleming_boundaries(n_looks: int = 5, alpha: float = 0.05) -> dict:
    """Lan-DeMets O'Brien-Fleming-type spending: alpha*(t) = 2 - 2*Phi(z_{alpha/2}/sqrt(t))."""
    t = np.arange(1, n_looks + 1) / n_looks
    zb = stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)
    cum = 2 - 2 * stats.norm.cdf(zb)
    spend = np.diff(np.concatenate([[0], cum]))
    return {"information_fraction": t.tolist(), "cumulative_alpha": cum.tolist(), "alpha_spent": spend.tolist(),
            "z_boundary_approx": zb.tolist()}


def naive_peeking_fpr(n_sims: int = 2000, n: int = 5000, n_peeks: int = 20, alpha: float = 0.05,
                      tau2: float = 4e-4, p: float = 0.05, seed: int = 0) -> dict:
    """A/A simulation on GPU: false-positive rate of repeated z-tests vs. mSPRT."""
    dev = get_device()
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    x = (torch.rand(n_sims, 2, n, generator=g, device=dev) < p).double()
    idx = torch.linspace(n // n_peeks, n, n_peeks, device=dev).long()
    cs = torch.cumsum(x, 2)[:, :, idx - 1]
    k = idx.double()
    pc, pt = cs[:, 0] / k, cs[:, 1] / k
    pool = (pc + pt) / 2
    z = (pt - pc) / torch.sqrt(2 * pool * (1 - pool) / k + 1e-12)
    naive = (z.abs() > stats.norm.ppf(1 - alpha / 2)).any(1).double().mean().item()
    V = (pc * (1 - pc) + pt * (1 - pt)) / k + 1e-12
    d = pt - pc
    lam = torch.exp((0.5 * torch.log(V / (V + tau2)) + tau2 * d ** 2 / (2 * V * (V + tau2))).clamp(max=700))
    msprt = (lam > 1 / alpha).any(1).double().mean().item()
    return {"naive_peeking_fpr": naive, "msprt_fpr": msprt, "n_peeks": n_peeks, "nominal_alpha": alpha}
