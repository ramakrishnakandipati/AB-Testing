"""Stage 5 - time-to-event modelling of inbox engagement: (A) open-decay and (B) abandonment recovery.

(A) INBOX OPEN-DECAY.  `hours_to_open` / `open_event`, right-censored at 72 h, for every stream x send daypart (the Thursday-10:00 control is
    its own group).  Per group: Kaplan-Meier cumulative open curve, the median time-to-open among openers, the half-life of opens (hours
    until 50% of the opens that eventually happen inside the 72 h window have happened) and the share of opens inside 1 h / 4 h / 24 h.
    The KM median itself is undefined when fewer than half of the emails are ever opened (S(72 h) > 0.5) and is then NaN; because the only
    censoring is administrative at 72 h, the half-life of opens equals the median time-to-open among openers.  Two GPU models
    on covariates = `domain.design_matrix` (reference levels dropped) + deployment_mode + send daypart:
      * Cox proportional hazards (Breslow ties, L2, L-BFGS, sorted-time partial likelihood) -> a held-out concordance index
        (`cfg["survival"]["test_size"]`, ridge `l2`) and hazard ratios with Hessian-based 95% CIs from a near-unpenalised refit on all rows
        (ridge `HR_L2` = 1e-5, because the config ridge shrinks binary effects by ~8% in log-HR);
      * discrete-time hazard network (person-period expansion on `cfg["survival"]["interval_h"]` bins, `epochs` Adam steps) -> held-out
        concordance of P(open within 72 h), calibration of the predicted open curve against KM per group.
    A lifelines CoxPH on a subsample cross-checks the GPU implementation.

(B) ABANDONMENT RECOVERY (booking-recovery trigger stream).  Time since abandonment to booking: `hours_since_abandon_to_convert` rebuilt
    explicitly as `abandon_to_send_hours + hours_to_convert` (event `conv_event`), right-censored at `abandon_to_send_hours + 168`.
    Per arm (Thursday batch vs trigger lags 15 / 60 / 240 / 1440 min): KM cumulative recovery by window since abandonment (15 min, 1 h, 4 h,
    24 h, 72 h) and since send, Cox hazard ratio of each lag vs the batch (with covariates), the conversion-by-lag decay curve vs the
    calibrated pooled <= 1 h headline, and a recommended trigger lag per decision-horizon band (short <= 7 d, medium 8-30 d, long > 30 d)
    from a cross-fitted discrete-time hazard network, compared with the truth surface (arms 56-59, evaluation only) and with the
    model-free randomised estimates.  Bookings counted are the EMAIL-ATTRIBUTED ones (booking within 7 days of an open); organic bookings
    are not in the data, so a batch email that has not yet been sent has recovered nothing by construction.

Result dict (`run`): {"open_decay": {...}, "abandonment_recovery": {...}, "notes": [...], "time_s": float}; curves are plain lists.
    open_decay: grid_h, groups[...], by_stream[...], cox{c_index_test, coefficients[...HR + CI], daypart / deployment hazard ratios},
                discrete_time{c_index_test, interval_edges_h, calibration, hazards}, lifelines_check
    abandonment_recovery: windows_h, arms{label: {n, n_conv, conv_rate, cum_recovery_since_abandon{window: {est, lo, hi}},
                cum_recovery_since_send, km_curve{grid_h, cif}}}, cox_since_abandon / cox_since_send {lag: {hr, lo, hi}},
                decay, headline, bands{short / medium / long: {...recommended lag, truth, empirical}}, lag_model_cv

    python -m src.survival.engagement_hazard
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("survival.engagement_hazard")
TRUTH_PATH = ROOT / "data" / "truth_surface.npz"
ARM = M.ARM
F64 = torch.float64
GRID_H = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0, 60.0, 72.0]
RECOVERY_WINDOWS_H = [0.25, 1.0, 4.0, 24.0, 72.0]
SEND_WINDOWS_H = [1.0, 4.0, 24.0, 72.0, 168.0]
BANDS = {"short": (1, 7), "medium": (8, 30), "long": (31, 10 ** 6)}
BAND_LABEL = {"short": "short (<= 7 d)", "medium": "medium (8-30 d)", "long": "long (> 30 d)"}
HR_L2 = 1e-5      # near-unpenalised ridge for the inferential hazard-ratio tables (cfg survival.l2 = 0.01 shrinks binary effects by ~8% in log-HR)


# ---------------------------------------------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------------------------------------------
def survival_design(d: pd.DataFrame, extra: pd.DataFrame | None = None) -> tuple[np.ndarray, list[str]]:
    """Pre-campaign design matrix with one reference level per factor / simplex dropped (a Cox model is not identified with a full one-hot
    set or with open-timing shares that sum to one) and constant columns removed; optional extra columns are appended."""
    X, cols = D.design_matrix(d)
    drop = {"campaign_stream=" + D.LEISURE, "guest_segment=" + D.SEGMENTS[0], "hist_open_sun", "hist_open_night"}
    keep = [i for i, c in enumerate(cols) if c not in drop and X[:, i].std() > 1e-9]
    X, cols = X[:, keep], [cols[i] for i in keep]
    if extra is not None:
        X = np.concatenate([X, extra.to_numpy(dtype=np.float32)], 1)
        cols = cols + list(extra.columns)
    return X, cols


def open_covariates(d: pd.DataFrame) -> pd.DataFrame:
    """deployment_mode and the send daypart (Morning is the reference level)."""
    out = pd.DataFrame({"deployment_mode": d[ARM].to_numpy(dtype=np.float32)}, index=d.index)
    for p in D.DAYPARTS[1:]:
        out[f"send_daypart={p}"] = (d.send_daypart == p).to_numpy(dtype=np.float32)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Kaplan-Meier
# ---------------------------------------------------------------------------------------------------------------
def km_cif(t: np.ndarray, e: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
    """Kaplan-Meier cumulative incidence F = 1 - S on `grid` with Greenwood 95% CI.  Also returns the event-time step function."""
    order = np.argsort(t, kind="stable")
    t, e = t[order], e[order]
    ev_t = t[e > 0]
    ut = np.unique(ev_t)
    if len(ut) == 0:
        z = np.zeros(len(grid))
        return {"cif": z, "lo": z, "hi": z, "times": ut, "cif_steps": np.array([])}
    n_at = len(t) - np.searchsorted(t, ut, side="left")
    d_ = np.bincount(np.searchsorted(ut, ev_t), minlength=len(ut)).astype(float)
    S = np.cumprod(1.0 - d_ / n_at)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(np.where(n_at > d_, d_ / (n_at * (n_at - d_)), 0.0))
    idx = np.searchsorted(ut, grid, side="right") - 1
    S_g = np.where(idx >= 0, S[np.clip(idx, 0, None)], 1.0)
    se = np.where(idx >= 0, S[np.clip(idx, 0, None)] * np.sqrt(gw[np.clip(idx, 0, None)]), 0.0)
    cif = 1 - S_g
    return {"cif": cif, "lo": np.clip(cif - 1.96 * se, 0, 1), "hi": np.clip(cif + 1.96 * se, 0, 1), "times": ut, "cif_steps": 1 - S}


def _q(a: np.ndarray) -> list[float]:
    return [float(x) for x in a]


# ---------------------------------------------------------------------------------------------------------------
# GPU Cox PH (Breslow ties, sorted-time partial likelihood)
# ---------------------------------------------------------------------------------------------------------------
def cox_nll(beta: torch.Tensor, X: torch.Tensor, t: torch.Tensor, e: torch.Tensor, l2: float) -> torch.Tensor:
    """Breslow-tied negative log partial likelihood (mean per event) + L2.  Subjects sorted by time descending so the risk set of each
    tie group is a prefix and log-sum-exp over it is one `logcumsumexp`."""
    order = torch.argsort(t, descending=True)
    eta, ts, es = (X @ beta)[order], t[order], e[order]
    cum = torch.logcumsumexp(eta, 0)
    _, counts = torch.unique_consecutive(ts, return_counts=True)
    ends = torch.cumsum(counts, 0) - 1
    gid = torch.repeat_interleave(torch.arange(len(counts), device=t.device), counts)
    risk = cum[ends][gid]                                                 # the risk set includes every subject tied at that time
    return -((eta - risk) * es).sum() / es.sum() + l2 * (beta ** 2).sum()


class GPUCox:
    """Cox PH fitted by full-batch L-BFGS on the GPU; Hessian-based standard errors."""

    def __init__(self, l2: float = 0.01) -> None:
        self.l2, self.beta, self.se = l2, None, None

    def fit(self, X: torch.Tensor, t: torch.Tensor, e: torch.Tensor, with_se: bool = False) -> "GPUCox":
        beta = torch.zeros(X.shape[1], device=X.device, dtype=X.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=150, tolerance_grad=1e-8, tolerance_change=1e-11, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = cox_nll(beta, X, t, e, self.l2)
            loss.backward()
            return loss
        opt.step(closure)
        self.beta = beta.detach()
        if with_se:
            n_ev = float((e > 0).sum())
            H = torch.autograd.functional.hessian(lambda b: cox_nll(b, X, t, e, self.l2), self.beta) * n_ev
            self.se = torch.sqrt(torch.diag(torch.linalg.inv(H)).clamp_min(1e-18))
        return self

    def risk(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.beta


def concordance_gpu(risk: torch.Tensor, t: torch.Tensor, e: torch.Tensor, chunk: int = 384) -> float:
    """Harrell's C over comparable pairs (i has the event and t_i < t_j): share with risk_i > risk_j (ties count 0.5), chunked over events."""
    ev = torch.nonzero(e > 0).squeeze(1)
    num = den = 0.0
    for i in range(0, len(ev), chunk):
        ix = ev[i:i + chunk]
        comp = t[ix][:, None] < t[None, :]
        r_i = risk[ix][:, None]
        num += float(((r_i > risk[None, :]) & comp).sum()) + 0.5 * float(((r_i == risk[None, :]) & comp).sum())
        den += float(comp.sum())
    return num / max(den, 1.0)


def cox_table(cox: GPUCox, names: list[str]) -> list[dict]:
    b, se = cox.beta.cpu().numpy(), cox.se.cpu().numpy()
    rows = [{"feature": n, "coef": float(c), "se": float(s), "hazard_ratio": float(np.exp(c)), "hr_lo": float(np.exp(c - 1.96 * s)),
             "hr_hi": float(np.exp(c + 1.96 * s)), "z": float(c / s)} for n, c, s in zip(names, b, se)]
    return sorted(rows, key=lambda r: -abs(r["z"]))


# ---------------------------------------------------------------------------------------------------------------
# discrete-time hazard network
# ---------------------------------------------------------------------------------------------------------------
class DTHazard(torch.nn.Module):
    def __init__(self, dim: int, n_int: int, hidden: tuple[int, int] = (64, 32)) -> None:
        super().__init__()
        self.n_int = n_int
        self.net = torch.nn.Sequential(torch.nn.Linear(dim + n_int, hidden[0]), torch.nn.ReLU(), torch.nn.Linear(hidden[0], hidden[1]),
                                       torch.nn.ReLU(), torch.nn.Linear(hidden[1], 1))

    def forward(self, x: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, F.one_hot(j, self.n_int).to(x.dtype)], 1)).squeeze(1)

    def hazards(self, X: torch.Tensor, chunk: int = 20000) -> torch.Tensor:
        """(n, J) per-interval hazards."""
        out = []
        for i in range(0, X.shape[0], chunk):
            xb = X[i:i + chunk]
            j = torch.arange(self.n_int, device=X.device).repeat(len(xb))
            out.append(torch.sigmoid(self(xb.repeat_interleave(self.n_int, 0), j)).reshape(len(xb), self.n_int))
        return torch.cat(out)


def person_period(t: torch.Tensor, e: torch.Tensor, edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand subjects to (subject index, interval index, event-in-interval) rows; interval j = (edges[j], edges[j+1]]."""
    n_int = len(edges) - 1
    last = (torch.searchsorted(edges, t.clamp_min(1e-9), right=False) - 1).clamp(0, n_int - 1)      # interval containing t
    reps = last + 1
    gid = torch.repeat_interleave(torch.arange(len(t), device=t.device), reps)
    starts = torch.cumsum(reps, 0) - reps
    jj = torch.arange(int(reps.sum()), device=t.device) - torch.repeat_interleave(starts, reps)
    y = ((jj == last[gid]) & (e[gid] > 0)).float()
    return gid, jj, y


def fit_dt(X: torch.Tensor, t: torch.Tensor, e: torch.Tensor, edges: list[float], steps: int, seed: int, wd: float = 1e-4,
           hidden: tuple[int, int] = (64, 32)) -> DTHazard:
    torch.manual_seed(seed)
    dev = X.device
    ed = torch.as_tensor(edges, device=dev, dtype=t.dtype)
    gid, jj, y = person_period(t, e, ed)
    Xp = X[gid]
    model = DTHazard(X.shape[1], len(edges) - 1, hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(steps):
        perm = torch.randperm(len(y), device=dev)[:262144]
        loss = F.binary_cross_entropy_with_logits(model(Xp[perm], jj[perm]), y[perm])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


def cum_from_hazard(h: torch.Tensor) -> torch.Tensor:
    """Cumulative event probability at the end of each interval."""
    return 1 - torch.cumprod(1 - h, 1)


# ---------------------------------------------------------------------------------------------------------------
# (A) inbox open-decay
# ---------------------------------------------------------------------------------------------------------------
def _group_stats(d: pd.DataFrame, win: float) -> dict:
    t, e = d.hours_to_open.to_numpy(float), d.open_event.to_numpy(int)
    km = km_cif(t, e, np.array(GRID_H))
    ut, steps = km["times"], km["cif_steps"]
    total = float(km["cif"][-1]) if len(e) else float("nan")
    ft = lambda h: float(km_cif(t, e, np.array([h]))["cif"][0])                          # noqa: E731
    half = float(ut[np.searchsorted(steps, 0.5 * steps[-1])]) if len(ut) else float("nan")
    s_last = 1 - float(steps[-1]) if len(ut) else 1.0
    km_median = float(ut[np.searchsorted(steps, 0.5)]) if len(ut) and steps[-1] >= 0.5 else float("nan")
    ope = t[e > 0]
    return {"n": int(len(d)), "n_open": int(e.sum()), "open_rate": float(e.mean()), "median_time_to_open_h": float(np.median(ope)) if len(ope) else float("nan"),
            "km_median_time_to_open_h": km_median, "survival_at_72h": s_last, "half_life_of_opens_h": half,
            "share_of_opens_within_1h": ft(1.0) / total if total > 0 else float("nan"), "share_of_opens_within_4h": ft(4.0) / total if total > 0 else float("nan"),
            "share_of_opens_within_24h": ft(24.0) / total if total > 0 else float("nan"),
            "cif": _q(km["cif"]), "cif_lo": _q(km["lo"]), "cif_hi": _q(km["hi"])}


def open_decay(df: pd.DataFrame, cfg: dict) -> dict:
    sv, ex = cfg["survival"], cfg["experiment"]
    dev, seed = get_device(), ex["seed"]
    win = float(ex["open_window_h"])
    edges = [0.0] + [float(x) for x in sv["interval_h"]]
    if edges[-1] < win:
        edges.append(win)
    t0 = time.time()
    # ---- Kaplan-Meier by stream x daypart (control = its own group) -------------------------------------------------------------
    groups, by_stream = [], {}
    for s in D.STREAMS:
        ds = df[df.campaign_stream == s]
        c, tr = ds[ds[ARM] == 0], ds[ds[ARM] == 1]
        groups.append({"stream": s, "group": "Control (Thu 10:00 batch)", "daypart": "Control", "deployment_mode": 0, **_group_stats(c, win)})
        for p in D.DAYPARTS:
            a = tr[tr.send_daypart == p]
            if len(a):
                groups.append({"stream": s, "group": f"Treated {p}", "daypart": p, "deployment_mode": 1, **_group_stats(a, win)})
        by_stream[s] = {"control": _group_stats(c, win), "treated_all": _group_stats(tr, win)}
    log.info("KM groups done (%.1fs)", time.time() - t0)

    # ---- covariates, split ----------------------------------------------------------------------------------------------------
    Xn, cols = survival_design(df, open_covariates(df))
    rng = np.random.default_rng(seed)
    test = np.zeros(len(df), bool)
    for _, g in df.groupby(["campaign_stream", ARM, "open_event"]):
        ix = g.index.to_numpy()
        test[rng.choice(ix, int(round(sv["test_size"] * len(ix))), replace=False)] = True
    mu, sd = Xn[~test].mean(0), np.where(Xn[~test].std(0) < 1e-9, 1.0, Xn[~test].std(0))
    is_bin = np.array([set(np.unique(Xn[:, j])) <= {0.0, 1.0} for j in range(Xn.shape[1])])
    mu, sd = np.where(is_bin, 0.0, mu), np.where(is_bin, 1.0, sd)                      # binary columns stay in natural units (HR per level)
    Xs = (Xn - mu) / sd
    tt = torch.as_tensor(df.hours_to_open.to_numpy(), device=dev, dtype=F64)
    ee = torch.as_tensor(df.open_event.to_numpy(), device=dev, dtype=F64)
    XX = torch.as_tensor(Xs, device=dev, dtype=F64)
    tr_m, te_m = torch.as_tensor(~test, device=dev), torch.as_tensor(test, device=dev)

    # ---- GPU Cox -----------------------------------------------------------------------------------------------------------------------
    t0 = time.time()
    cox_tr = GPUCox(sv["l2"]).fit(XX[tr_m], tt[tr_m], ee[tr_m])
    c_cox = concordance_gpu(cox_tr.risk(XX[te_m]), tt[te_m], ee[te_m])
    cox_all = GPUCox(HR_L2).fit(XX, tt, ee, with_se=True)                                 # inferential HR table (near-unpenalised)
    tab = cox_table(cox_all, cols)
    by_name = {r["feature"]: r for r in tab}
    key = {k: {a: by_name[k][a] for a in ("hazard_ratio", "hr_lo", "hr_hi")} for k in
           ["deployment_mode", "send_daypart=Midday", "send_daypart=Evening", "send_daypart=Night", "campaign_stream=" + D.FNB,
            "campaign_stream=" + D.TRIGGER, "historical_open_rate"] if k in by_name}
    log.info("Cox: C-index(test) %.4f | HR deployment %.3f | %.1fs", c_cox, key["deployment_mode"]["hazard_ratio"], time.time() - t0)

    # ---- lifelines cross-check (subsample) ---------------------------------------------------------------------------------------
    ll: dict = {}
    try:
        from lifelines import CoxPHFitter
        sub = rng.choice(np.nonzero(~test)[0], 20000, replace=False)
        fr = pd.DataFrame(Xs[sub], columns=cols)
        fr["T"], fr["E"] = df.hours_to_open.to_numpy()[sub], df.open_event.to_numpy()[sub]
        cph = CoxPHFitter(penalizer=1e-4).fit(fr, "T", "E")
        g_sub = GPUCox(HR_L2).fit(XX[torch.as_tensor(sub, device=dev)], tt[torch.as_tensor(sub, device=dev)], ee[torch.as_tensor(sub, device=dev)])
        cl, cg = cph.params_.reindex(cols).to_numpy(), g_sub.beta.cpu().numpy()
        ll = {"n": int(len(sub)), "coef_correlation_with_gpu_cox": float(np.corrcoef(cl, cg)[0, 1]),
              "deployment_hr_lifelines": float(np.exp(cph.params_["deployment_mode"])), "deployment_hr_gpu_same_rows": float(np.exp(g_sub.beta[cols.index("deployment_mode")].item()))}
    except Exception as ex_:                                                              # pragma: no cover
        ll = {"error": str(ex_)}

    # ---- discrete-time hazard network ---------------------------------------------------------------------------------------------------
    t0 = time.time()
    XF = XX.float()
    model = fit_dt(XF[tr_m], tt[tr_m].float(), ee[tr_m].float(), edges, int(sv["epochs"]), seed)
    with torch.no_grad():
        h_te = model.hazards(XF[te_m])
        c_dt = concordance_gpu(cum_from_hazard(h_te)[:, -1], tt[te_m], ee[te_m])
        h_all = model.hazards(XF)
        cif_all = cum_from_hazard(h_all).cpu().numpy()
    # calibration: predicted cumulative open probability at each bin edge vs KM, per group (held-out rows only)
    te_idx = np.nonzero(test)[0]
    cal_rows, hz = [], {}
    cif_te = cif_all[te_idx]
    t_te, e_te = df.hours_to_open.to_numpy(float)[te_idx], df.open_event.to_numpy(int)[te_idx]
    for s in D.STREAMS:
        for lab in ["Control"] + D.DAYPARTS:
            full = ((df.campaign_stream == s) & ((df[ARM] == 0) if lab == "Control" else ((df[ARM] == 1) & (df.send_daypart == lab)))).to_numpy()
            m = full[te_idx]
            if m.sum() < 50:
                continue
            obs = km_cif(t_te[m], e_te[m], np.array(edges[1:]))["cif"]
            pred = cif_te[m].mean(0)
            cal_rows.append({"stream": s, "group": lab, "n": int(m.sum()), "pred_cif": _q(pred), "observed_km_cif": _q(obs),
                             "mae": float(np.abs(pred - obs).mean())})
            hz[f"{s}|{lab}"] = _q(h_all[torch.as_tensor(full, device=dev)].mean(0).cpu().numpy())
    log.info("DT hazard: C-index(test) %.4f | %.1fs", c_dt, time.time() - t0)
    return {"window_h": win, "grid_h": GRID_H, "groups": groups, "by_stream": by_stream,
            "cox": {"c_index_test": c_cox, "l2": sv["l2"], "hr_table_l2": HR_L2, "test_size": sv["test_size"], "n_train": int((~test).sum()), "n_test": int(test.sum()),
                    "coefficients": tab, "key_hazard_ratios": key,
                    "note": "hazard of opening: HR > 1 = opens sooner / more often; continuous covariates are per SD, binary per level"},
            "discrete_time": {"c_index_test": c_dt, "interval_edges_h": edges, "calibration": cal_rows, "mean_hazard_by_group": hz,
                              "steps": int(sv["epochs"])},
            "lifelines_check": ll}


# ---------------------------------------------------------------------------------------------------------------
# (B) abandonment recovery
# ---------------------------------------------------------------------------------------------------------------
def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    return M.wilson_ci(k, n, z)


def _arm_label(lag: float | None) -> str:
    return "Thursday batch (control)" if lag is None or np.isnan(lag) else f"Trigger {int(lag)} min"


def _window_table(t: np.ndarray, e: np.ndarray, windows: list[float]) -> dict:
    km = km_cif(t, e, np.array(windows))
    return {f"{w:g}h": {"est": float(c), "lo": float(lo), "hi": float(hi)} for w, c, lo, hi in zip(windows, km["cif"], km["lo"], km["hi"])}


def abandonment_recovery(df: pd.DataFrame, cfg: dict) -> dict:
    sv, ex = cfg["survival"], cfg["experiment"]
    dev, seed = get_device(), ex["seed"]
    conv_win = float(ex["conv_window_h"])
    tr = df[df.campaign_stream == D.TRIGGER].reset_index(drop=True)
    # explicit time-since-abandonment clock: booking at abandon_to_send + hours_to_convert, censored at abandon_to_send + 168
    ab = tr.abandon_to_send_hours.to_numpy(float)
    ev = tr.conv_event.to_numpy(int)
    t_ab = np.where(ev == 1, ab + tr.hours_to_convert.to_numpy(float), ab + conv_win)
    chk = float(np.abs(t_ab - tr.hours_since_abandon_to_convert.to_numpy(float)).max())
    t_send = tr.hours_to_convert.to_numpy(float)
    lag = tr.trigger_lag_minutes.to_numpy(float)
    arms = [("batch", tr[ARM].to_numpy() == 0)] + [(f"lag_{int(l)}", lag == l) for l in D.LAGS]
    labels = {"batch": _arm_label(None), **{f"lag_{l}": _arm_label(l) for l in D.LAGS}}
    out_arms: dict = {}
    grid = np.array([0.0, 0.25, 0.5, 1, 2, 4, 8, 12, 24, 48, 72, 120, 168, 240])
    for k, m in arms:
        n, nc = int(m.sum()), int(ev[m].sum())
        km = km_cif(t_ab[m], ev[m], grid)
        lo, hi = _wilson(nc, n)
        out_arms[k] = {"label": labels[k], "n": n, "n_conv": nc, "conv_rate": nc / n, "conv_rate_ci": [lo, hi],
                       "median_abandon_to_send_h": float(np.median(ab[m])),
                       "cum_recovery_since_abandon": _window_table(t_ab[m], ev[m], RECOVERY_WINDOWS_H),
                       "cum_recovery_since_send": _window_table(t_send[m], ev[m], SEND_WINDOWS_H),
                       "median_hours_to_book_since_abandon": float(np.median(t_ab[m][ev[m] == 1])) if nc else float("nan"),
                       "km_curve": {"grid_h": _q(grid), "cif": _q(km["cif"]), "lo": _q(km["lo"]), "hi": _q(km["hi"])}}

    # ---- Cox: hazard ratio of each lag vs the batch ---------------------------------------------------------------------------------
    extra = pd.DataFrame({f"lag_{int(l)}min_vs_batch": (lag == l).astype(np.float32) for l in D.LAGS})
    Xn, cols = survival_design(tr, extra)
    is_bin = np.array([set(np.unique(Xn[:, j])) <= {0.0, 1.0} for j in range(Xn.shape[1])])
    mu, sd = Xn.mean(0), np.where(Xn.std(0) < 1e-9, 1.0, Xn.std(0))
    Xs = (Xn - np.where(is_bin, 0.0, mu)) / np.where(is_bin, 1.0, sd)
    XX = torch.as_tensor(Xs, device=dev, dtype=F64)
    cox_out = {}
    for lab, tt_np in (("cox_since_abandon", t_ab), ("cox_since_send", t_send)):
        cx = GPUCox(HR_L2).fit(XX, torch.as_tensor(tt_np, device=dev, dtype=F64), torch.as_tensor(ev, device=dev, dtype=F64), with_se=True)
        tab = {r["feature"]: r for r in cox_table(cx, cols)}
        cox_out[lab] = {f"{int(l)}": {k: tab[f"lag_{int(l)}min_vs_batch"][k2] for k, k2 in (("hr", "hazard_ratio"), ("lo", "hr_lo"), ("hi", "hr_hi"), ("z", "z"))}
                        for l in D.LAGS}
        cox_out[lab]["c_index_train"] = concordance_gpu(cx.risk(XX), torch.as_tensor(tt_np, device=dev, dtype=F64), torch.as_tensor(ev, device=dev, dtype=F64))
    log.info("recovery Cox HR (since abandon) %s", {k: round(v["hr"], 2) for k, v in cox_out["cox_since_abandon"].items() if isinstance(v, dict)})

    # ---- decay curve vs the pooled <= 1 h headline ---------------------------------------------------------------------------------------
    cb = out_arms["batch"]["conv_rate"]
    fast = np.isin(lag, cfg.get("fast_lags_min", [15, 60]))
    nf, kf = int(fast.sum()), int(ev[fast].sum())
    pooled = kf / nf
    plo, phi = _wilson(kf, nf)
    decay = []
    for l in D.LAGS:
        a = out_arms[f"lag_{l}"]
        decay.append({"lag_min": int(l), "conv_rate": a["conv_rate"], "ci": a["conv_rate_ci"], "open_rate": float(tr.opened[lag == l].mean()),
                      "ctor": float(tr.clicked[lag == l].sum() / max(tr.opened[lag == l].sum(), 1)), "rpe_usd": float(tr.revenue_usd[lag == l].mean()),
                      "retained_share_of_fast_effect": (a["conv_rate"] - cb) / (pooled - cb), "multiple_of_batch": a["conv_rate"] / cb})
    truth = np.load(TRUTH_PATH)
    t_conv_all = truth["conv"][:, D.ARM_TRIG0:]
    in_tr = np.nonzero((df.campaign_stream == D.TRIGGER).to_numpy())[0]
    for r, tcv, trp in zip(decay, t_conv_all[in_tr].mean(0), truth["rpe"][in_tr][:, D.ARM_TRIG0:].mean(0)):
        r["truth_conv_rate"], r["truth_rpe_usd"] = float(tcv), float(trp)
    half_lag = float("nan")
    for a, b in zip(decay[1:], decay[2:]):                                                # first lag where the retained share crosses 50%
        if a["retained_share_of_fast_effect"] >= 0.5 > b["retained_share_of_fast_effect"]:
            f = (a["retained_share_of_fast_effect"] - 0.5) / (a["retained_share_of_fast_effect"] - b["retained_share_of_fast_effect"])
            half_lag = float(np.exp(np.log(a["lag_min"]) + f * (np.log(b["lag_min"]) - np.log(a["lag_min"]))))
            break
    headline = {"pooled_le_1h_conv_rate": pooled, "pooled_ci": [plo, phi], "target_conv_rate": float(cfg["targets"][D.TRIGGER]["peak"]["conv"]),
                "batch_conv_rate": cb, "pooled_vs_batch_multiple": pooled / cb, "effect_half_life_lag_min": half_lag}

    # ---- recommended lag per decision-horizon band (cross-fitted discrete-time hazard network) ----------------------------------------------
    edges = [0.0] + [float(x) for x in sv["interval_h"]] + [conv_win]
    horizon = tr.decision_horizon_days.to_numpy(float)
    lh = (np.log(horizon) - np.log(horizon).mean()) / np.log(horizon).std()
    Xb = Xs[:, :len(cols) - len(D.LAGS)]
    treated = tr[ARM].to_numpy() == 1
    lag_idx = np.where(treated, np.searchsorted(D.LAGS, np.nan_to_num(lag, nan=15.0)), 0)

    def feats(Xbase: np.ndarray, lh_: np.ndarray, li: np.ndarray) -> np.ndarray:
        oh = np.eye(D.N_LAGS, dtype=np.float32)[li]
        return np.concatenate([Xbase, oh, oh * lh_[:, None]], 1).astype(np.float32)

    K = 3
    folds = np.random.default_rng(seed).integers(0, K, len(tr))
    p_all = np.zeros((len(tr), D.N_LAGS), dtype=np.float32)                              # predicted P(booking within 168 h of send) for every lag
    cv_pred, cv_obs, cv_lag = [], [], []
    t_tt = torch.as_tensor(t_send, device=dev, dtype=torch.float32)
    t_ee = torch.as_tensor(ev, device=dev, dtype=torch.float32)
    for k in range(K):
        fit_ix = np.nonzero(treated & (folds != k))[0]
        Xf = torch.as_tensor(feats(Xb[fit_ix], lh[fit_ix], lag_idx[fit_ix]), device=dev)
        mdl = fit_dt(Xf, t_tt[torch.as_tensor(fit_ix, device=dev)], t_ee[torch.as_tensor(fit_ix, device=dev)], edges, int(sv["epochs"]), seed + k, wd=1e-3)
        pred_ix = np.nonzero(folds == k)[0]
        with torch.no_grad():
            for li in range(D.N_LAGS):
                Xq = torch.as_tensor(feats(Xb[pred_ix], lh[pred_ix], np.full(len(pred_ix), li)), device=dev)
                p_all[pred_ix, li] = cum_from_hazard(mdl.hazards(Xq))[:, -1].cpu().numpy()
        te_t = pred_ix[treated[pred_ix]]
        cv_pred.append(p_all[te_t, lag_idx[te_t]])
        cv_obs.append(ev[te_t])
        cv_lag.append(lag_idx[te_t])
    cvp, cvo, cvl = np.concatenate(cv_pred), np.concatenate(cv_obs), np.concatenate(cv_lag)
    base = np.array([cvo[cvl == i].mean() for i in range(D.N_LAGS)])[cvl]               # per-lag base rate (no covariates)
    ll_fn = lambda p, y: float(-(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))).mean())   # noqa: E731
    from sklearn.metrics import roc_auc_score
    lag_cv = {"n_treated": int(len(cvo)), "auc_heldout": float(roc_auc_score(cvo, cvp)), "logloss_model": ll_fn(cvp, cvo), "logloss_lag_base_rate": ll_fn(base, cvo),
              "mean_pred_conv": float(cvp.mean()), "observed_conv": float(cvo.mean())}
    lag_cv["adds_signal_beyond_lag_means"] = bool(lag_cv["logloss_model"] < lag_cv["logloss_lag_base_rate"])
    bands: dict = {}
    for b, (lo_d, hi_d) in BANDS.items():
        m = (horizon >= lo_d) & (horizon <= hi_d)
        mt = m & treated
        g_idx = in_tr[m]
        t_conv = truth["conv"][g_idx][:, D.ARM_TRIG0:].mean(0)
        t_rpe = truth["rpe"][g_idx][:, D.ARM_TRIG0:].mean(0)
        pm = p_all[m].mean(0)
        emp = [(int(ev[mt & (lag == l)].sum()), int((mt & (lag == l)).sum())) for l in D.LAGS]
        emp_rate = [k_ / max(n_, 1) for k_, n_ in emp]
        bands[b] = {"label": BAND_LABEL[b], "n_guests": int(m.sum()), "n_treated": int(mt.sum()),
                    "model_pred_conv_by_lag": {f"{l}": float(v) for l, v in zip(D.LAGS, pm)},
                    "empirical_conv_by_lag": {f"{l}": {"rate": r, "n": n_, "n_conv": k_, "ci": list(_wilson(k_, n_))} for l, r, (k_, n_) in zip(D.LAGS, emp_rate, emp)},
                    "truth_conv_by_lag": {f"{l}": float(v) for l, v in zip(D.LAGS, t_conv)},
                    "truth_rpe_by_lag": {f"{l}": float(v) for l, v in zip(D.LAGS, t_rpe)},
                    "recommended_lag_model": int(D.LAGS[int(pm.argmax())]), "recommended_lag_empirical": int(D.LAGS[int(np.argmax(emp_rate))]),
                    "truth_best_lag_conv": int(D.LAGS[int(t_conv.argmax())]), "truth_best_lag_rpe": int(D.LAGS[int(t_rpe.argmax())]),
                    "model_matches_truth_conv": bool(pm.argmax() == t_conv.argmax()), "model_matches_truth_rpe": bool(pm.argmax() == t_rpe.argmax()),
                    "truth_conv_regret_of_model_choice": float(t_conv.max() - t_conv[int(pm.argmax())]),
                    "truth_rpe_regret_of_model_choice": float(t_rpe.max() - t_rpe[int(pm.argmax())]),
                    "model_gap_to_runner_up": float(np.sort(pm)[-1] - np.sort(pm)[-2]), "truth_conv_gap_to_runner_up": float(np.sort(t_conv)[-1] - np.sort(t_conv)[-2])}
    return {"time_since_abandon_check_max_abs_diff_h": chk, "censor_rule": "abandon_to_send_hours + 168", "windows_h": RECOVERY_WINDOWS_H,
            "send_windows_h": SEND_WINDOWS_H, "n_guests": int(len(tr)), "arms": out_arms, **cox_out, "decay": decay, "headline": headline,
            "bands": bands, "lag_model_cv": lag_cv,
            "cox_note": "Cox PH on time since abandonment: the batch email goes out ~86 h after abandonment on average, so lag-vs-batch HRs are dominated by "
                        "timing and the proportional-hazards assumption does not hold; 'cox_since_send' resets the clock at the send for a per-email comparison."}


# ---------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------
def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Stage 5 entry point: (A) open-decay survival analysis and (B) abandonment-recovery survival analysis."""
    log_acceleration_status("survival.engagement_hazard")
    t0 = time.time()
    df = df.reset_index(drop=True)
    a = open_decay(df, cfg)
    t1 = time.time()
    b = abandonment_recovery(df, cfg)
    notes = [
        "Time-to-open is right-censored at 72 h and only 14-25% of emails are ever opened, so the Kaplan-Meier median is undefined (NaN); the "
        "median time-to-open is reported among openers and the half-life is the time to reach half of the eventual opens.",
        "Bookings are EMAIL-ATTRIBUTED (a booking within 7 days of an open). Organic bookings after an abandonment are not observed, so the batch "
        "arm's early recovery windows are ~0 mechanically (its email is sent ~86 h after abandonment).",
        "Proportional hazards is a convenience here: the open-decay shape differs by daypart (night sends wait for the morning) and the lag arms have "
        "different timing; the discrete-time hazard network is the non-proportional model.",
    ]
    if not b["lag_model_cv"]["adds_signal_beyond_lag_means"]:
        notes.append("The lag-recommendation hazard network does NOT beat per-lag base rates on held-out log-loss: treat the per-band model recommendation as weak.")
    for k, v in b["bands"].items():
        if not v["model_matches_truth_rpe"]:
            notes.append(f"Band {v['label']}: model recommends {v['recommended_lag_model']} min, the truth-surface RPE-best lag is {v['truth_best_lag_rpe']} min "
                         f"(RPE regret ${v['truth_rpe_regret_of_model_choice']:.2f} per email).")
    return {"open_decay": a, "abandonment_recovery": b, "notes": notes, "time_open_decay_s": t1 - t0, "time_recovery_s": time.time() - t1,
            "time_s": time.time() - t0}


if __name__ == "__main__":
    import json
    import warnings
    warnings.filterwarnings("ignore")
    from src.utils.gpu_backend import load_config
    data = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
    r = run(data, load_config())
    print(json.dumps({"cox": r["open_decay"]["cox"]["key_hazard_ratios"], "c": r["open_decay"]["cox"]["c_index_test"],
                      "dt_c": r["open_decay"]["discrete_time"]["c_index_test"], "headline": r["abandonment_recovery"]["headline"]}, indent=1, default=float))
