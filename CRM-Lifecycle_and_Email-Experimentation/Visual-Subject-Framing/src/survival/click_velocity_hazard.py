"""Stage 5 - click-velocity survival analysis: how FAST do creatives get clicked (hourly discrete-time hazard, 72 h horizon).

Model: PyTorch (GPU) discrete-time proportional-hazards model with a complementary log-log link, h_it = 1 - exp(-exp(g_t + x_i'b)), 72 hourly
baseline effects g_t (second-difference smoothed) + cell dummies (vs control cell 0) + standardised pre-campaign covariates.  With the cloglog
link exp(b_cell) is the grouped-data hazard ratio.  The likelihood is evaluated on a N x 72 matrix (no person-period expansion).  Standard errors
come from the penalised Hessian.  Cross-checks: lifelines CoxPH on the same data, and a Cox model on CLICKERS ONLY (pure speed, free of the click
propensity effect).  Non-clickers are right-censored at 72 h.

What is SIMULATED / honest caveats:
  * hours_to_click exists only for clickers (generator draws a truncated lognormal for them); there is no timing information on non-clickers, so
    the all-sends hazard ratio is dominated by the click-propensity (CTR) effect and is NOT a pure speed effect - use `speed_among_clickers`.
  * There is no booking timestamp in the data, so time-to-booking is not estimable; only click-time of bookers vs other clickers is reported.
  * Cell 2 / 3 timing (share clicking within 2h 46% / 58%) is a derived assumption, as are their outcome rates.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from src import domain as D
from src.utils.gpu_backend import get_device, get_logger

log = get_logger("survival")
T = 72


def _bins(df: pd.DataFrame):
    h = df[D.T_CLICK].to_numpy(float)
    ev = df[D.Y_CLICK].to_numpy(int) == 1
    e = np.where(ev, np.clip(np.ceil(np.nan_to_num(h, nan=T)), 1, T), T).astype(int)
    return e, ev


def _features(df: pd.DataFrame):
    X, cols = D.design_matrix(df)
    keep, seen = [], set()
    for i, c in enumerate(cols):
        if "=" in c:
            g = c.split("=")[0]
            if g not in seen:                      # drop the first level of every categorical
                seen.add(g)
                continue
        keep.append(i)
    X, names = X[:, keep], [cols[i] for i in keep]
    X = (X - X.mean(0)) / np.where(X.std(0) < 1e-6, 1, X.std(0))
    cell = np.eye(4, dtype=np.float32)[df["cell"].to_numpy()][:, 1:]
    return np.concatenate([cell, X.astype(np.float32)], 1), ["cell1", "cell2", "cell3"] + names


def _fit_discrete(Xn: np.ndarray, e: np.ndarray, ev: np.ndarray, dev, lam: float = 5.0, cidx: np.ndarray | None = None):
    import torch
    X = torch.tensor(Xn, device=dev)
    N, p = X.shape
    ee = torch.tensor(e, device=dev)
    evt = torch.tensor(ev, device=dev)
    t = torch.arange(1, T + 1, device=dev)[None, :]
    pre = (t < ee[:, None]).float()                       # survived bins before the event/censor bin
    atrisk_end = ((t == ee[:, None]) & evt[:, None]).float()
    cens = (~evt)[:, None].float() * (t == T).float()      # censored at T: also survived the final bin
    surv_mask = pre + cens
    # initial baseline from marginal hazard
    p0 = max(float(ev.mean()) / T, 1e-6)
    K = 1 if cidx is None else 4                          # K baselines: one common, or one per cell (time-varying cell effect)
    ci = torch.zeros(N, dtype=torch.long, device=dev) if cidx is None else torch.tensor(cidx, device=dev)
    theta = torch.zeros(K * T + p, device=dev)
    theta[:K * T] = math.log(-math.log(1 - p0))
    theta.requires_grad_()

    def nll(th, pen=True):
        G, b = th[:K * T].view(K, T), th[K * T:]
        eta = (X @ b)[:, None] + G[ci]
        ex = torch.exp(eta.clamp(max=20))
        ll = -(ex * surv_mask).sum() + (torch.log1p(-torch.exp(-ex).clamp(max=1 - 1e-7)) * atrisk_end).sum()
        out = -ll
        if pen:
            out = out + lam * ((G[:, 2:] - 2 * G[:, 1:-1] + G[:, :-2]) ** 2).sum() + 1e-3 * (b ** 2).sum()
        return out

    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=200, tolerance_grad=1e-5, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = nll(theta)
        l.backward()
        return l

    for _ in range(4):
        opt.step(closure)
    th = theta.detach().clone()
    H = torch.autograd.functional.hessian(lambda z: nll(z), th)
    cov = torch.linalg.inv(H.double() + 1e-6 * torch.eye(len(th), device=dev, dtype=torch.float64))
    se = torch.sqrt(torch.diag(cov)).float()
    G, b = th[:K * T].view(K, T), th[K * T:]
    g = G[0]
    # cumulative incidence per guest (N x T)
    eta = (X @ b)[:, None] + G[ci]
    F = 1 - torch.exp(-torch.cumsum(torch.exp(eta), 1))
    return b.cpu().numpy(), se[K * T:].cpu().numpy(), g.cpu().numpy(), F, float(nll(th, False))


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def _cond_median(Fc: np.ndarray) -> float | None:
    """Median of the click-time distribution given a click, from conditional CI at hour ends 1..72 (linear interpolation)."""
    hrs = np.arange(1, T + 1)
    i = int(np.searchsorted(Fc, 0.5))
    if i >= T:
        return None
    x0, y0 = (0.0, 0.0) if i == 0 else (hrs[i - 1], Fc[i - 1])
    return round(float(x0 + (0.5 - y0) / max(Fc[i] - y0, 1e-12) * (hrs[i] - x0)), 3)


def _cox(df: pd.DataFrame, e: np.ndarray, ev: np.ndarray, covs: pd.DataFrame | None, clickers_only: bool):
    from lifelines import CoxPHFitter
    d = pd.DataFrame({"dur": np.where(ev, df[D.T_CLICK].fillna(T).to_numpy(float), float(T)), "ev": ev.astype(int)})
    for c in (1, 2, 3):
        d[f"cell{c}"] = (df["cell"].to_numpy() == c).astype(int)
    if covs is not None:
        d = pd.concat([d.reset_index(drop=True), covs.reset_index(drop=True)], axis=1)
    if clickers_only:
        d = d[d["ev"] == 1]
    d["dur"] = d["dur"].clip(lower=1e-3)
    m = CoxPHFitter().fit(d, "dur", "ev")
    s = m.summary
    return {c: dict(hr=round(float(s.loc[c, "exp(coef)"]), 4), ci95=[round(float(s.loc[c, "exp(coef) lower 95%"]), 4), round(float(s.loc[c, "exp(coef) upper 95%"]), 4)],
                    p=float(s.loc[c, "p"])) for c in ("cell1", "cell2", "cell3")}, float(m.concordance_index_)


def run(df: pd.DataFrame, cfg: dict) -> dict:
    import torch
    t0 = time.time()
    dev = get_device()
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    e, ev = _bins(df)
    Xn, names = _features(df)
    b, se, g, F_ph, nll = _fit_discrete(Xn, e, ev, dev)             # proportional-hazards fit: cell dummies -> hazard ratios
    _, _, _, F, nll_tv = _fit_discrete(Xn[:, 3:], e, ev, dev, cidx=df["cell"].to_numpy())   # cell-specific time shape -> timing curves
    cell = df["cell"].to_numpy()
    out: dict = dict(horizon_hours=T, n=int(len(df)), n_clickers=int(ev.sum()), device=str(dev), link="cloglog", neg_loglik_ph=nll, neg_loglik_time_varying=nll_tv,
               note="HRs from the proportional-hazards fit; curves / within-2h / medians from the cell-specific-baseline fit (the PH shape cannot reproduce faster clicking).")

    # hazard ratios vs control
    hr = {}
    for c in (1, 2, 3):
        i = names.index(f"cell{c}")
        hr[str(c)] = dict(cell=D.CELL_NAMES[c], hr=round(float(math.exp(b[i])), 4),
                          ci95=[round(float(math.exp(b[i] - 1.96 * se[i])), 4), round(float(math.exp(b[i] + 1.96 * se[i])), 4)])
    out["hazard_ratio_vs_control_discrete_time"] = hr
    # Cox cross-checks
    sdf = df.copy()
    covs = pd.DataFrame(Xn[:, 3:], columns=names[3:])
    covs = covs[[c for c in covs.columns if c in D.NUM_PRE or c.startswith("guest_segment=") or c.startswith("device_type=")]]
    try:
        cox_all, cidx = _cox(df, e, ev, covs, False)
        out["hazard_ratio_vs_control_cox"] = {k[-1]: v for k, v in cox_all.items()}
        out["cox_concordance"] = round(cidx, 4)
        cox_spd, _ = _cox(df, e, ev, None, True)
        out["speed_among_clickers"] = dict(
            description="Cox on clickers only: hazard ratio of click TIME given a click (>1 = clicks sooner than control); free of the CTR effect.",
            hr_vs_control={k[-1]: v for k, v in cox_spd.items()})
    except Exception as ex:                                    # pragma: no cover
        out["cox_error"] = str(ex)[:200]
        out["speed_among_clickers"] = {}

    Fn = F.cpu().numpy()
    per_cell = {}
    hrs = np.arange(1, T + 1)
    rng = np.random.default_rng(seed)
    for c in range(4):
        m = cell == c
        mc = m & ev
        Fm = Fn[m].mean(0)                                          # model cumulative incidence per send
        Fcond = Fm / max(Fm[-1], 1e-12)
        obs_t = df.loc[mc, D.T_CLICK].to_numpy(float)
        ci_obs = np.array([(obs_t <= h).sum() / m.sum() for h in hrs])   # observed cumulative incidence per send
        k2, n2 = int((obs_t <= 2).sum()), int(mc.sum())
        bs = [np.median(rng.choice(obs_t, len(obs_t))) for _ in range(300)]
        per_cell[str(c)] = dict(
            name=D.CELL_NAMES[c], n_sends=int(m.sum()), n_clicks=n2,
            click_within_2h_share_observed=round(k2 / max(n2, 1), 4), click_within_2h_share_observed_ci95=_wilson(k2, n2),
            click_within_2h_share_model=round(float(Fcond[1]), 4),
            click_within_2h_per_send_observed=round(k2 / m.sum(), 5), click_within_2h_per_send_model=round(float(Fm[1]), 5),
            median_hours_to_click_observed=round(float(np.median(obs_t)), 3),
            median_hours_to_click_observed_ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
            median_hours_to_click_model=_cond_median(Fcond),
            cum_incidence_observed=[round(float(v), 5) for v in ci_obs], cum_incidence_model=[round(float(v), 5) for v in Fm],
            km_survival_observed=[round(float(1 - v), 5) for v in ci_obs])
    out["by_cell"] = per_cell
    out["hours_axis"] = [int(h) for h in hrs]
    out["max_abs_error_share_within_2h"] = round(max(abs(v["click_within_2h_share_observed"] - v["click_within_2h_share_model"]) for v in per_cell.values()), 4)
    # time-to-booking: not available
    bk = df["booked"].to_numpy() == 1
    ck = ev
    out["time_to_booking"] = dict(
        feasible=False, reason="no booking timestamp in the data; bookings are per-send flags (booked implies clicked)",
        proxy_median_hours_to_click_bookers=round(float(np.median(df.loc[bk & ck, D.T_CLICK])), 3) if (bk & ck).any() else None,
        proxy_median_hours_to_click_nonbooking_clickers=round(float(np.median(df.loc[(~bk) & ck, D.T_CLICK])), 3),
        n_bookers=int(bk.sum()))
    out["headline"] = dict(
        hr_full_vs_control=hr["3"]["hr"], hr_full_vs_control_ci95=hr["3"]["ci95"],
        share_within_2h_observed={k: v["click_within_2h_share_observed"] for k, v in per_cell.items()},
        share_within_2h_model={k: v["click_within_2h_share_model"] for k, v in per_cell.items()},
        median_hours_observed={k: v["median_hours_to_click_observed"] for k, v in per_cell.items()})
    out["caveats"] = [
        "Click times are simulated and exist only for clickers; non-clickers are censored at 72 h with no timing information.",
        "All-sends hazard ratios mostly reflect click propensity (CTR), not speed; the clickers-only Cox is the speed effect.",
        "No booking timestamps: time-to-booking is not estimable (proxy = click time of bookers).",
        "Cells 2 and 3 timing and rates are derived assumptions (only cells 0 and 1 were user-quoted).",
    ]
    out["runtime_s"] = round(time.time() - t0, 1)
    return out
