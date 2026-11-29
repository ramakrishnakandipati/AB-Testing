"""Stage 5 - time-to-repeat-booking modelling (Hotel Wailea) to time each guest's micro-campaign.

  * GPU Cox proportional hazards (Breslow ties, L2, full-batch L-BFGS on CUDA) - hazard ratios, C-index, baseline hazard.
  * GPU discrete-time hazard network: person-period expansion (15-day intervals), MLP over [CRM features, interval, arm]
    so the hazard may PEAK in a guest-specific window (non-proportional) - the object needed to time a send.
  * lifelines CoxPHFitter as an independent cross-check of the GPU Cox model.
  * Timing evaluation: predicted optimal send day = argmax of the predicted booking-time density (treated scenario) minus the
    nurture lead; judged by how many actual repeat bookings land inside the response window after the send, against a fixed
    day-30 schedule, random timing and the oracle (generator's true window).
Observation window is 365 days with administrative censoring only (non-bookers are censored at 365).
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

log = get_logger("survival.repeat_booking_hazard")
ARM = M.ARM
F64 = torch.float64


# ---------------------------------------------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------------------------------------------
def survival_design(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Pre-campaign CRM covariates with constant columns and one reference level per factor dropped (Cox is not identified
    with a full one-hot set)."""
    X, cols = D.design_matrix(d)
    drop = {c for c in cols if c.startswith("property_cohort=")} | {"preferred_season_quarter=Q1_Winter", "last_suite_category=Garden_Studio"}
    keep = [i for i, c in enumerate(cols) if c not in drop and X[:, i].std() > 1e-9]
    return X[:, keep], [cols[i] for i in keep]


# ---------------------------------------------------------------------------------------------------------------
# GPU Cox PH (Breslow)
# ---------------------------------------------------------------------------------------------------------------
def cox_nll(beta: torch.Tensor, X: torch.Tensor, t: torch.Tensor, e: torch.Tensor, l2: float) -> torch.Tensor:
    """Breslow-tied negative log partial likelihood (mean per event) + L2."""
    order = torch.argsort(t, descending=True)
    eta, ts, es = (X @ beta)[order], t[order], e[order]
    cum = torch.logcumsumexp(eta, 0)
    _, counts = torch.unique_consecutive(ts, return_counts=True)
    ends = torch.cumsum(counts, 0) - 1                                   # last index of each tie group in the descending order
    gid = torch.repeat_interleave(torch.arange(len(counts), device=t.device), counts)
    risk = cum[ends][gid]                                                # risk set includes every tied subject
    return -((eta - risk) * es).sum() / es.sum() + l2 * (beta ** 2).sum()


class GPUCox:
    def __init__(self, l2: float = 0.01) -> None:
        self.l2, self.beta = l2, None

    def fit(self, X: torch.Tensor, t: torch.Tensor, e: torch.Tensor) -> "GPUCox":
        beta = torch.zeros(X.shape[1], device=X.device, dtype=X.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = cox_nll(beta, X, t, e, self.l2)
            loss.backward()
            return loss
        opt.step(closure)
        self.beta = beta.detach()
        # Breslow baseline cumulative hazard on the unique event times
        eta = (X @ self.beta)
        times = torch.unique(t[e > 0])
        order = torch.argsort(t)
        ts, w = t[order], torch.exp(eta[order])
        tail = torch.flip(torch.cumsum(torch.flip(w, [0]), 0), [0])         # sum of exp(eta) over {t_i >= ts[k]}
        first = torch.searchsorted(ts, times)
        d_j = torch.stack([((t == u) & (e > 0)).sum() for u in times]).to(X.dtype)
        self.times, self.H0 = times, torch.cumsum(d_j / tail[first], 0)
        return self

    def risk(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.beta

    def cif(self, X: torch.Tensor, day: float) -> torch.Tensor:
        k = int((self.times <= day).sum().item()) - 1
        H = self.H0[k] if k >= 0 else torch.zeros((), device=X.device, dtype=X.dtype)
        return 1 - torch.exp(-H * torch.exp(self.risk(X)))


def concordance_gpu(risk: torch.Tensor, t: torch.Tensor, e: torch.Tensor) -> float:
    """Harrell's C: among comparable pairs (i has an event and t_i < t_j) the share where risk_i > risk_j (ties = 0.5)."""
    comp = (t[:, None] < t[None, :]) & (e[:, None] > 0)
    hi = (risk[:, None] > risk[None, :]) & comp
    tie = (risk[:, None] == risk[None, :]) & comp
    return float((hi.sum() + 0.5 * tie.sum()) / comp.sum().clamp_min(1))


# ---------------------------------------------------------------------------------------------------------------
# discrete-time hazard network
# ---------------------------------------------------------------------------------------------------------------
class DTHazard(torch.nn.Module):
    def __init__(self, dim: int, n_int: int) -> None:
        super().__init__()
        self.n_int = n_int
        self.net = torch.nn.Sequential(torch.nn.Linear(dim + n_int, 96), torch.nn.ReLU(), torch.nn.Linear(96, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, F.one_hot(j, self.n_int).to(x.dtype)], 1)).squeeze(1)

    def hazards(self, X: torch.Tensor) -> torch.Tensor:
        """(n, J) per-interval hazards."""
        n = X.shape[0]
        j = torch.arange(self.n_int, device=X.device).repeat(n)
        return torch.sigmoid(self(X.repeat_interleave(self.n_int, 0), j)).reshape(n, self.n_int)


def fit_dt(X: torch.Tensor, t: torch.Tensor, e: torch.Tensor, n_int: int, step: float, epochs: int, seed: int) -> DTHazard:
    torch.manual_seed(seed)
    dev = X.device
    last = torch.clamp((t - 1) // step, 0, n_int - 1).long()              # interval in which the guest exits the risk set
    reps = last + 1
    gid = torch.repeat_interleave(torch.arange(len(t), device=dev), reps)
    jj = torch.cat([torch.arange(int(r), device=dev) for r in reps.tolist()])
    y = ((jj == last[gid]) & (e[gid] > 0)).float()
    Xp = X[gid]
    model = DTHazard(X.shape[1], n_int).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    pw = torch.tensor(1.0, device=dev)
    for ep in range(epochs):
        perm = torch.randperm(len(y), device=dev)[:262144]
        loss = F.binary_cross_entropy_with_logits(model(Xp[perm], jj[perm]), y[perm], pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def survival_from_hazard(h: torch.Tensor) -> torch.Tensor:
    return torch.cumprod(1 - h, 1)                                         # S at the end of each interval


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
def km_curve(t: np.ndarray, e: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival evaluated on `grid` (integer days)."""
    S, out = 1.0, []
    ut = np.unique(t[e > 0])
    surv = {}
    for u in ut:
        at_risk = (t >= u).sum()
        S *= 1 - ((t == u) & (e > 0)).sum() / at_risk
        surv[u] = S
    keys = np.array(sorted(surv))
    vals = np.array([surv[k] for k in keys])
    idx = np.searchsorted(keys, grid, side="right") - 1
    return np.where(idx >= 0, vals[np.clip(idx, 0, None)], 1.0)


def rmst(S: np.ndarray, grid: np.ndarray) -> float:
    return float(np.trapezoid(S, grid))


def timing_hit_rate(send: np.ndarray, book_day: np.ndarray, window: float) -> float:
    return float(((book_day >= send) & (book_day <= send + window)).mean())


# ---------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------
def run(df: pd.DataFrame, cfg: dict) -> dict:
    sv, gen = cfg["survival"], cfg["generator"]
    dev, seed = get_device(), cfg["experiment"]["seed"]
    d = df[df.property_cohort == D.WAILEA].reset_index(drop=True)
    horizon, step = cfg["experiment"]["horizon_days"], sv["interval_days"]
    n_int = int(np.ceil(horizon / step))
    rng = np.random.default_rng(seed)
    test = np.zeros(len(d), dtype=bool)
    for (a, ev), g in d.groupby([ARM, "repeat_booking"]):                 # stratified split by arm x event
        ix = g.index.to_numpy()
        test[rng.choice(ix, int(round(sv["test_size"] * len(ix))), replace=False)] = True
    Xn, cols = survival_design(d)
    mu, sd = Xn[~test].mean(0), np.where(Xn[~test].std(0) < 1e-9, 1.0, Xn[~test].std(0))
    Xs = (Xn - mu) / sd
    arm = d[ARM].to_numpy().astype(np.float64)
    Xa = np.concatenate([Xs, arm[:, None]], 1)
    names = cols + ["campaign_type=Micro-Segment"]
    tt = torch.as_tensor(d.days_to_repeat.to_numpy(), device=dev, dtype=F64)
    ee = torch.as_tensor(d.repeat_booking.to_numpy(), device=dev, dtype=F64)
    XX = torch.as_tensor(Xa, device=dev, dtype=F64)
    tr, te = torch.as_tensor(~test, device=dev), torch.as_tensor(test, device=dev)

    # ---- GPU Cox --------------------------------------------------------------------------------------------
    cox = GPUCox(sv["l2"]).fit(XX[tr], tt[tr], ee[tr])
    c_cox = concordance_gpu(cox.risk(XX[te]), tt[te], ee[te])
    coefs = cox.beta.cpu().numpy()
    arm_hr = float(np.exp(coefs[-1]))
    order = np.argsort(-np.abs(coefs))
    # ---- full-data Cox for the treatment hazard ratio (and a bootstrap CI on the GPU) ----------------------------
    cox_all = GPUCox(sv["l2"]).fit(XX, tt, ee)
    hr_all = float(np.exp(cox_all.beta[-1].item()))
    g = torch.Generator(device=dev).manual_seed(seed)
    boots = []
    for _ in range(40):
        ix = torch.randint(0, len(tt), (len(tt),), generator=g, device=dev)
        boots.append(float(torch.exp(GPUCox(sv["l2"]).fit(XX[ix], tt[ix], ee[ix]).beta[-1])))
    hr_ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    # ---- lifelines cross-check ---------------------------------------------------------------------------------
    ll: dict = {}
    try:
        from lifelines import CoxPHFitter
        frame = pd.DataFrame(Xa, columns=names)
        frame["T"], frame["E"] = d.days_to_repeat.to_numpy(), d.repeat_booking.to_numpy()
        cph = CoxPHFitter(penalizer=0.002).fit(frame[~test], "T", "E")
        coef_ll = cph.params_.reindex(names).to_numpy()
        ll = {"c_index_test": float(cph.score(frame[test], scoring_method="concordance_index")),
              "arm_hr": float(np.exp(cph.params_["campaign_type=Micro-Segment"])),
              "coef_correlation_with_gpu_cox": float(np.corrcoef(coef_ll, coefs)[0, 1])}
    except Exception as e:                                                  # pragma: no cover
        ll = {"error": str(e)}

    # ---- discrete-time hazard network --------------------------------------------------------------------------
    XF = XX.float()                                                        # the network runs in float32, Cox in float64
    model = fit_dt(XF[tr], tt[tr], ee[tr], n_int, step, sv["epochs"], seed)
    model.eval()
    with torch.no_grad():
        h_te = model.hazards(XF[te])
        S_te = survival_from_hazard(h_te)
        risk_dt = 1 - S_te[:, -1]
        c_dt = concordance_gpu(risk_dt, tt[te], ee[te])
        # scenario predictions: same guests, treated vs control
        Xt, Xc = XF.clone(), XF.clone()
        Xt[:, -1], Xc[:, -1] = 1.0, 0.0
        h_t, h_c = model.hazards(Xt), model.hazards(Xc)
        S_t, S_c = survival_from_hazard(h_t), survival_from_hazard(h_c)
    grid_days = np.arange(0, horizon + 1)
    ends = np.minimum((np.arange(n_int) + 1) * step, horizon)

    # calibration: predicted P(event by T) vs Kaplan-Meier by predicted-risk decile, on the held-out guests
    t_te, e_te, arm_te = tt[te].cpu().numpy(), ee[te].cpu().numpy(), arm[test]
    calib = {}
    for tgt in (90, 180, 365):
        j = int(np.searchsorted(ends, tgt))
        j = min(j, n_int - 1)
        pred = (1 - S_te[:, j]).cpu().numpy()
        dec = pd.qcut(pd.Series(pred).rank(method="first"), 10, labels=False).to_numpy()
        rows = []
        for q in range(10):
            m = dec == q
            obs = 1 - km_curve(t_te[m], e_te[m], np.array([tgt]))[0]
            rows.append({"decile": q + 1, "pred": float(pred[m].mean()), "observed_km": float(obs), "n": int(m.sum())})
        tab = pd.DataFrame(rows)
        calib[str(tgt)] = {"table": rows, "mae": float((tab.pred - tab.observed_km).abs().mean()),
                           "observed_overall": float(1 - km_curve(t_te, e_te, np.array([tgt]))[0]), "predicted_overall": float(pred.mean())}

    # ---- timing policy -----------------------------------------------------------------------------------------
    # density of the booking time under the TREATED scenario: f_j = S_{j-1} h_j ; peak interval centre -> booking day
    dens_t = torch.cat([torch.ones(len(XF), 1, device=dev), S_t[:, :-1]], 1) * h_t
    peak = dens_t.argmax(1).cpu().numpy()
    peak_day = np.minimum((peak + 0.5) * step, horizon - 1)
    # primary rule = the PEAK of the predicted booking-time density (the guest's "optimal re-booking window", fixed a priori).
    # Variant: the conditional median of the booking day.  Which of the two wins depends on how well the network is trained
    # (undertrained, the median regressed toward mid-horizon; fully trained it has the lower send-day error but a slightly lower
    # hit rate) - both are reported, neither is hidden.
    cdf = torch.cumsum(dens_t, 1) / dens_t.sum(1, keepdim=True).clamp_min(1e-12)
    med = (cdf < 0.5).sum(1).clamp(max=n_int - 1).cpu().numpy()
    median_day = np.minimum((med + 0.5) * step, horizon - 1)
    pred_book_day = peak_day
    send_model = np.clip(peak_day - gen["nurture_lead_days"], 1, None)
    send_median = np.clip(median_day - gen["nurture_lead_days"], 1, None)
    ev = (d.repeat_booking.to_numpy() == 1) & test                         # held-out repeat bookers
    book = d.days_to_repeat.to_numpy()[ev]
    win = sv["response_window_days"]
    oracle_send = d.optimal_send_day_true.to_numpy()[ev]
    arm_ev = d[ARM].to_numpy()[ev]
    rand_send = rng.uniform(1, horizon - win, ev.sum())
    out_hit = {}
    for lab, sel in (("all", np.ones(ev.sum(), bool)), ("micro_segment_arm", arm_ev == 1), ("blast_arm", arm_ev == 0)):
        out_hit[lab] = {"n_events": int(sel.sum()),
                        "model_timed": timing_hit_rate(send_model[ev][sel], book[sel], win),
                        "model_timed_median_variant": timing_hit_rate(send_median[ev][sel], book[sel], win),
                        "fixed_day_30": timing_hit_rate(np.full(sel.sum(), float(sv["fixed_send_day"])), book[sel], win),
                        "random": timing_hit_rate(rand_send[sel], book[sel], win),
                        "oracle": timing_hit_rate(oracle_send[sel], book[sel], win)}
    truth_win = d.window_day_true.to_numpy()
    mae = {"model": float(np.abs(pred_book_day[test] - truth_win[test]).mean()),
           "median_variant": float(np.abs(median_day[test] - truth_win[test]).mean()), "fixed_day_30": float(np.abs(sv["fixed_send_day"] + gen["nurture_lead_days"] - truth_win[test]).mean()),
           "corr_pred_vs_true_window": float(np.corrcoef(pred_book_day[test], truth_win[test])[0, 1])}

    # ---- treatment effect on timing: KM and RMST ---------------------------------------------------------------
    t_all, e_all = d.days_to_repeat.to_numpy(), d.repeat_booking.to_numpy()
    km = {"grid": grid_days[::5].tolist()}
    S_arm = {}
    for a, lab in ((0, "blast"), (1, "micro_segment")):
        m = d[ARM].to_numpy() == a
        S_arm[lab] = km_curve(t_all[m], e_all[m], grid_days)
        km[lab] = S_arm[lab][::5].tolist()
    mean_S_t = np.concatenate([[1.0], S_t.mean(0).cpu().numpy()])
    mean_S_c = np.concatenate([[1.0], S_c.mean(0).cpu().numpy()])
    xs = np.concatenate([[0], ends])
    km["pred_grid"] = xs.tolist()
    km["pred_micro_segment"], km["pred_blast"] = mean_S_t.tolist(), mean_S_c.tolist()
    # cohort hazard curves (treated scenario, mean over the cohort's guests)
    haz = {}
    for cid, g_ in d.groupby("cohort_id"):
        ix = g_.index.to_numpy()
        haz[cid] = {"name": g_.cohort_name.iloc[0], "hazard": h_t[ix].mean(0).cpu().numpy().tolist()}
    return {"n_guests": int(len(d)), "n_events": int(e_all.sum()), "n_test": int(test.sum()), "interval_days": step, "n_intervals": n_int,
            "cox_gpu": {"c_index_test": c_cox, "arm_hazard_ratio_train": arm_hr, "arm_hazard_ratio_all": hr_all,
                        "arm_hazard_ratio_ci_bootstrap": hr_ci,
                        "top_coefficients": [{"feature": names[i], "coef": float(coefs[i]), "hazard_ratio_per_sd": float(np.exp(coefs[i]))} for i in order[:10]],
                        "l2": sv["l2"]},
            "lifelines_check": ll,
            "discrete_time": {"c_index_test": c_dt, "calibration": calib},
            "timing": {"response_window_days": win, "hit_rate": out_hit, "mae_days_vs_true_window": mae,
                       "mean_predicted_send_day": float(send_model.mean()), "mean_true_optimal_send_day": float(d.optimal_send_day_true.mean())},
            "rmst_365": {"blast": rmst(S_arm["blast"], grid_days), "micro_segment": rmst(S_arm["micro_segment"], grid_days),
                         "diff_days_earlier": rmst(S_arm["blast"], grid_days) - rmst(S_arm["micro_segment"], grid_days)},
            "km_curves": km, "cohort_hazard_curves": haz, "interval_ends": ends.tolist()}


# ---------------------------------------------------------------------------------------------------------------
# serving
# ---------------------------------------------------------------------------------------------------------------
def fit_serving(df: pd.DataFrame, cfg: dict) -> dict:
    """Train the discrete-time hazard network on ALL Wailea guests and return a CPU-only, joblib-able bundle."""
    sv, dev, seed = cfg["survival"], get_device(), cfg["experiment"]["seed"]
    d = df[df.property_cohort == D.WAILEA].reset_index(drop=True)
    horizon, step = cfg["experiment"]["horizon_days"], sv["interval_days"]
    n_int = int(np.ceil(horizon / step))
    Xn, cols = survival_design(d)
    mu, sd = Xn.mean(0), np.where(Xn.std(0) < 1e-9, 1.0, Xn.std(0))
    XF = torch.as_tensor(np.c_[(Xn - mu) / sd, d[ARM].to_numpy()], device=dev, dtype=torch.float32)
    model = fit_dt(XF, torch.as_tensor(d.days_to_repeat.to_numpy(), device=dev, dtype=F64),
                   torch.as_tensor(d.repeat_booking.to_numpy(), device=dev, dtype=F64), n_int, step, sv["epochs"], seed)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {"state_dict": state, "mu": mu, "sd": sd, "cols": cols, "n_int": n_int, "step": step, "dim": int(XF.shape[1]),
            "horizon": horizon, "nurture_lead_days": cfg["generator"]["nurture_lead_days"]}


def predict_send_days(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predicted booking day (peak of the treated-scenario booking-time density) and optimal send day, for MANY guests on CPU."""
    X, cols = D.design_matrix(df)
    idx = [cols.index(c) for c in bundle["cols"]]
    x = np.c_[(X[:, idx] - bundle["mu"]) / bundle["sd"], np.ones(len(X))].astype(np.float32)
    net = DTHazard(bundle["dim"], bundle["n_int"])
    net.load_state_dict(bundle["state_dict"])
    net.eval()
    with torch.no_grad():
        h = net.hazards(torch.as_tensor(x))
        dens = torch.cat([torch.ones(len(x), 1), survival_from_hazard(h)[:, :-1]], 1) * h
    peak = dens.argmax(1).numpy()
    book = np.minimum((peak + 0.5) * bundle["step"], bundle["horizon"] - 1)
    return book, np.maximum(book - bundle["nurture_lead_days"], 1)


def predict_send_day(bundle: dict, row: pd.DataFrame) -> dict:
    """Optimal send day for one guest (treated scenario) on CPU: peak of the predicted booking-time density minus the lead."""
    book, send = predict_send_days(bundle, row)
    # the hazard network is used for TIMING only; the repeat probability comes from the uplift model (one probability per response)
    return {"predicted_booking_day": float(book[0]), "optimal_send_day": float(send[0])}
