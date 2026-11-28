"""GPU discrete-time hazard over scroll-depth bins + Cox PH on time-to-CTA-click."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status

log = get_logger("survival.time_to_register")
N_BINS = 20


def person_period(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Expand to person-period rows: one per 5% scroll bin the user was at risk in."""
    depth = df.max_scroll_depth_pct.values
    last_bin = np.minimum((depth // 5).astype(int), N_BINS - 1)
    click = df.cta_clicked.values == 1
    cbin = np.where(click, np.minimum((np.nan_to_num(df.cta_click_depth_pct.values) // 5).astype(int), last_bin), -1)
    end = np.where(click, cbin, last_bin)
    counts = end + 1
    pid = np.repeat(np.arange(len(df)), counts)
    b = np.concatenate([np.arange(c) for c in counts])
    ev = (click[pid] & (b == end[pid])).astype(np.float32)
    return {"pid": pid, "bin": b, "event": ev, "trt": df.variant.values[pid].astype(np.float32),
            "compact": df.is_compact_viewport.values[pid].astype(np.float32)}


def fit_discrete_hazard(pp: dict, epochs: int = 400) -> dict:
    dev = get_device()
    b = torch.tensor(pp["bin"], device=dev)
    trt = torch.tensor(pp["trt"], device=dev)
    y = torch.tensor(pp["event"], device=dev)
    # logit h = alpha[bin] + delta[bin]*trt  (per-bin treatment effect; smoothed by L2 on diffs)
    alpha = torch.full((N_BINS,), -3.5, device=dev, requires_grad=True)
    delta = torch.zeros(N_BINS, device=dev, requires_grad=True)
    opt = torch.optim.Adam([alpha, delta], lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        logit = alpha[b] + delta[b] * trt
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum") / len(y)
        loss = loss + 1e-6 * ((delta[1:] - delta[:-1]) ** 2).sum() + 1e-7 * (delta ** 2).sum()
        loss.backward()
        opt.step()
    return {"alpha": alpha.detach().cpu().numpy(), "delta": delta.detach().cpu().numpy(),
            "loss": float(loss.detach())}


def empirical_hazard(pp: dict) -> dict[int, np.ndarray]:
    out = {}
    for v in (0, 1):
        m = pp["trt"] == v
        ev = np.bincount(pp["bin"][m], weights=pp["event"][m], minlength=N_BINS)
        risk = np.bincount(pp["bin"][m], minlength=N_BINS)
        out[v] = ev / np.maximum(risk, 1)
    return out


def cox_gpu(time: np.ndarray, event: np.ndarray, x: np.ndarray, epochs: int = 150) -> np.ndarray:
    """Breslow partial likelihood via sorted cumulative logsumexp on GPU (LBFGS)."""
    dev = get_device()
    order = np.argsort(-time)  # descending: risk set = prefix
    t = torch.tensor(x[order], dtype=torch.float32, device=dev)
    e = torch.tensor(event[order], dtype=torch.float32, device=dev)
    beta = torch.zeros(t.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=0.5, max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        eta = t @ beta
        loss = -((eta - torch.logcumsumexp(eta, 0)) * e).sum() / e.sum()
        loss.backward()
        return loss
    opt.step(closure)
    return beta.detach().cpu().numpy()


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("survival.time_to_register")
    pp = person_period(df)
    log.info("Person-period rows: %d", len(pp["bin"]))
    fit = fit_discrete_hazard(pp)
    emp = empirical_hazard(pp)
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    h0 = sig(fit["alpha"]); h1 = sig(fit["alpha"] + fit["delta"])
    surv0, surv1 = np.cumprod(1 - h0), np.cumprod(1 - h1)
    # hazard ratio early vs late
    hr = h1 / h0
    centers = (np.arange(N_BINS) * 5 + 2.5).tolist()
    late = slice(10, 17)
    out = {
        "hazard_ratio_by_bin": hr.tolist(),
        "mean_hazard_ratio_0_50": float(np.mean(hr[:10])),
        "mean_hazard_ratio_50_85": float(np.mean(hr[10:17])),
        "control_hazard_0_50": float(np.mean(emp[0][:10])),
        "control_hazard_50_85": float(np.mean(emp[0][late])),
        "treatment_hazard_50_85": float(np.mean(emp[1][late])),
        "control_hazard_drop_past_50": bool(np.mean(emp[0][late]) < np.mean(emp[0][:10])),
        "treatment_vs_control_late_hazard_ratio": float(np.mean(emp[1][late]) / max(np.mean(emp[0][late]), 1e-9)),
    }
    # Cox PH on time-to-click
    time = df.time_to_cta_click_sec.values.astype(float)
    ev = df.cta_event_observed.values.astype(float)
    X = np.column_stack([df.variant.values, df.intent_score.values - df.intent_score.mean()]).astype(float)
    beta = cox_gpu(time, ev, X)
    out["cox"] = {"treatment_log_hr": float(beta[0]), "treatment_hr": float(np.exp(beta[0])),
                  "intent_log_hr": float(beta[1])}
    try:
        from lifelines import CoxPHFitter
        cph = CoxPHFitter()
        d = pd.DataFrame({"T": time, "E": ev, "variant": X[:, 0], "intent": X[:, 1]})
        cph.fit(d.sample(min(len(d), 40000), random_state=0), "T", "E")
        out["cox"]["lifelines_treatment_log_hr"] = float(cph.params_["variant"])
    except Exception as e:  # pragma: no cover
        log.warning("lifelines cross-check failed: %s", e)
    out["plot_data"] = {"bin_centers_pct": centers,
                        "empirical_hazard_control": emp[0].tolist(), "empirical_hazard_treatment": emp[1].tolist(),
                        "model_hazard_control": h0.tolist(), "model_hazard_treatment": h1.tolist(),
                        "survival_control": surv0.tolist(), "survival_treatment": surv1.tolist()}
    return out
