"""Discrete-time hazard model of leaving the site, used to choose the modal trigger delay.

Person-period data over 5-second bins of `time_on_site_sec`: event = exit at that bin (censored if the visitor
booked or reached the 600s horizon).  A logistic hazard h(t | x) with covariates (segment, device, exit intent,
scroll, pages, bin) is fit by torch on CUDA.

Trigger objective (per segment), for a popup fired at delay t:

    value(t) = S(t | x) * g(t)        S(t) = P(visitor still on site at t) = prod_{s<t} (1 - h(s))
                                      g(t) = persuasion readiness = 1 - exp(-t / tau_seg), saturating with
                                             engagement (an earlier popup lands before intent has formed).

tau_seg is the segment's median observed time-on-site / 3; the recommended delay is argmax_t value(t), and the
blanket 3s modal and the 35s browser rule are scored with the same function for comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("survival.modal_timing_hazard")
BIN = 5
HORIZON = 600
NB = HORIZON // BIN


def _cov(df: pd.DataFrame) -> np.ndarray:
    return D.design_matrix(df, ["audience_segment", "device_type"],
                           ["exit_intent_detected", "scroll_depth_pct", "pages_viewed"]).astype(np.float32)


def person_period(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row index, bin index, event) for the expanded person-period set."""
    T = df.time_on_site_sec.to_numpy()
    exit_bin = np.minimum((T - 1) // BIN, NB - 1)                   # bin during which the visitor leaves
    event = ((df.booked.to_numpy() == 0) & (T < HORIZON)).astype(np.float32)
    reps = exit_bin + 1
    rows = np.repeat(np.arange(len(df)), reps)
    bins = np.concatenate([np.arange(r) for r in reps])
    ev = np.zeros(len(rows), dtype=np.float32)
    last = np.cumsum(reps) - 1
    ev[last] = event
    return rows, bins, ev


def fit_hazard(df: pd.DataFrame, epochs: int = 150, seed: int = 0) -> dict:
    dev = get_device()
    torch.manual_seed(seed)
    X = _cov(df)
    mu, sd = X.mean(0), X.std(0).clip(1e-6)
    Xs = (X - mu) / sd
    rows, bins, ev = person_period(df)
    Xt = torch.tensor(Xs, device=dev)
    rt, bt, et = (torch.tensor(a, device=dev) for a in (rows, bins, ev))
    nb_basis = 12                                                    # piecewise-linear time basis
    knots = torch.linspace(0, NB - 1, nb_basis, device=dev)
    def basis(b: torch.Tensor) -> torch.Tensor:
        return torch.relu(1 - torch.abs(b.float()[:, None] - knots[None]) / (knots[1] - knots[0]))
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    v = torch.full((nb_basis,), -3.0, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, v], lr=0.05)
    bs = basis(bt)
    for _ in range(epochs):                                          # full-batch (fits in GPU memory)
        opt.zero_grad()
        logit = Xt[rt] @ w + bs @ v
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, et)
        loss.backward()
        opt.step()
    return {"w": w.detach(), "v": v.detach(), "mu": mu, "sd": sd, "basis": basis, "dev": dev, "loss": float(loss),
            "n_person_period": int(len(rows))}


def survival_curve(m: dict, Xrows: np.ndarray) -> np.ndarray:
    """Mean S(t) at the start of each bin over the given covariate rows -> shape (NB + 1,)."""
    dev = m["dev"]
    Xs = torch.tensor((Xrows - m["mu"]) / m["sd"], device=dev)
    base = (Xs @ m["w"])[:, None]
    tb = m["basis"](torch.arange(NB, device=dev)) @ m["v"]
    h = torch.sigmoid(base + tb[None])
    S = torch.cumprod(1 - h, dim=1)
    S = torch.cat([torch.ones(len(Xs), 1, device=dev), S], dim=1).mean(0)
    return S.cpu().numpy()


def readiness(t: np.ndarray, tau: float) -> np.ndarray:
    return 1 - np.exp(-t / tau)


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("survival.modal_timing_hazard")
    sub = df.sample(min(len(df), 60000), random_state=0).reset_index(drop=True)   # keeps person-period set small
    m = fit_hazard(sub)
    tgrid = np.arange(0, HORIZON + 1, BIN, dtype=float)
    X = _cov(df)
    out: dict = {"bin_sec": BIN, "n_person_period": m["n_person_period"], "final_loss": m["loss"], "by_segment": {}}
    for seg in D.SEGMENTS:
        mask = (df.audience_segment == seg).to_numpy()
        S = survival_curve(m, X[mask])
        tau = max(float(df.loc[mask, "time_on_site_sec"].median()) / 3.0, 1.0)
        value = S * readiness(tgrid, tau)
        value[0] = 0.0
        best = int(np.argmax(value))

        def score(sec: float) -> float:
            i = int(min(round(sec / BIN), len(tgrid) - 1))
            return float(value[i])
        out["by_segment"][seg] = {
            "n": int(mask.sum()), "tau_sec": tau,
            "median_survival_sec": float(tgrid[np.argmax(S < 0.5)]) if (S < 0.5).any() else None,
            "survival_at": {str(s): float(S[int(s / BIN)]) for s in (3, 15, 35, 60, 120)},
            "recommended_delay_sec": float(tgrid[best]), "value_at_recommended": float(value[best]),
            "value_blanket_3s": score(3), "value_rule_35s": score(35),
            "gain_vs_blanket_pct": float(100 * (value[best] / max(score(3), 1e-9) - 1)),
            "gain_vs_35s_pct": float(100 * (value[best] / max(score(35), 1e-9) - 1)),
            "curve_t": tgrid[::2].tolist(), "curve_survival": S[::2].round(5).tolist(),
            "curve_value": value[::2].round(5).tolist()}
        r = out["by_segment"][seg]
        log.info("%s: S(35s)=%.2f | recommended delay %.0fs | value %.3f vs 3s blanket %.3f vs 35s %.3f", seg,
                 r["survival_at"]["35"], r["recommended_delay_sec"], r["value_at_recommended"], r["value_blanket_3s"],
                 r["value_rule_35s"])
    out["objective"] = "value(t) = S(t) * (1 - exp(-t/tau_seg)); tau_seg = median time on site / 3"
    return out
