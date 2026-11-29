"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with two examples per email stream (Leisure Stay Offers, F&B / Spa local offers, booking-recovery triggers) - all on SIMULATED
data calibrated to the stated benchmark figures:

  A. Email journeys - six real simulated emails traced through the programme (guest -> CRM profile -> horizon cluster -> send plan -> delivery and
     time-to-open -> open -> click -> booking -> unsubscribe guardrail -> causal uplift -> revenue -> ground truth), each step shown next to the
     population rate of the same cell.
  B. Analysis pipeline - one send window per scenario (two per stream: an aligned window and a contrasting one) pushed through 13 analysis stages
     (the six pipeline stages and their sub-methods), each reporting the metrics its own method produces, ending in a ship / hold decision.

`global_metrics` and `stage_metrics` give the experiment-wide metrics.  Everything runs on the CPU (serving models, numpy statistics), so the
Streamlit process never initialises CUDA.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import serving as SV  # noqa: E402
from src.temporal import horizon_clusterer as HC  # noqa: E402
from src.temporal import send_window_scorer as SW  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

L, F, T = D.LEISURE, D.FNB, D.TRIGGER
SN = D.STREAM_SHORT
ARM = M.ARM
FATIGUE_CONTACTS = 6                                  # contacts_last_30d at which extra mail starts to annoy (config generator.fatigue_contacts)
HORIZON_BANDS = (("short", 1, 7), ("medium", 8, 30), ("long", 31, 120))

PIPELINE = [
    ("1 Data & randomisation", "Cell size, SRM, slot-allocation check, covariate balance"),
    ("2 Horizon clusters", "Stage 1: unsupervised decision-horizon clusters (GPU-trained, CPU-served)"),
    ("3 Send plan", "Stage 1: send-window surface (Leisure, F&B) or trigger-lag plan (recovery)"),
    ("4 Frequentist", "Stage 2: z-tests, delta-method CTOR ratio, Welch / bootstrap RPE"),
    ("5 Variance reduction", "Stage 2: CUPED on the cell (historical open rate, pre-campaign RPE)"),
    ("6 Sequential", "Stage 2: mSPRT always-valid p and O'Brien-Fleming over 21 days"),
    ("7 Multiplicity", "Stage 2: BH / Holm across the 84 stream x day x daypart cells"),
    ("8 Bayesian", "Stage 3: Beta-Binomial and hurdle-LogNormal RPE posteriors"),
    ("9 Hierarchical", "Stage 3: day-of-week partial pooling and P(best day)"),
    ("10 Bandit value", "Stage 4: expected RPE of the cell's slot vs the Thursday batch and the per-guest oracle"),
    ("11 Survival", "Stage 5: inbox open-decay and abandonment-recovery window"),
    ("12 Causal uplift", "Stage 6: serving-model uplift, unsubscribe uplift, net value"),
    ("13 Decision", "Incremental revenue, guardrails, ship / hold"),
]
SCENARIOS = {
    "Leisure Stay Offer - Wednesday window, Destination planners (fly-in, long horizon)": dict(stream=L, segments=["Destination_Leisure_Planner"], days=["Wednesday"]),
    "Leisure Stay Offer - a Thursday slot, all guests (no real change)": dict(stream=L, days=["Thursday"]),
    "F&B and Spa - Tuesday + Wednesday window, Local drive-market guests": dict(stream=F, segments=["Local_Drive_Market_Guest"], days=["Tuesday", "Wednesday"]),
    "F&B and Spa - Friday window, all guests (a weak day)": dict(stream=F, days=["Friday"]),
    "Booking recovery - trigger within 1 hour, short-horizon abandoners (<= 7 days)": dict(stream=T, lags=[15, 60], horizon=(1, 7)),
    "Booking recovery - trigger 24 hours after abandonment (the window has closed)": dict(stream=T, lags=[1440]),
}


# ---------------------------------------------------------------------------------------------------------------
# artifacts (CPU only)
# ---------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _state() -> dict:
    return {"cfg": load_config(), "bundle": SV.load_bundle(), "clusters": HC.load_segmenters(), "scorer": SW.load_model()}


def _pc(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _p(x: float | None) -> str:
    return "n/a" if x is None or not np.isfinite(x) else (f"{x:.1e}" if x < 1e-3 else f"{x:.3f}")


def _x(r: float | None) -> str:
    return "n/a" if r is None or not np.isfinite(r) else (f">{r:.0f}x" if r >= 1000 else f"{r:.2f}x")


def _usd(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else (f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}")


def _mix(s: pd.Series, k: int = 3) -> str:
    vc = s.value_counts(normalize=True).head(k)
    return ", ".join(f"{str(i).replace('_', ' ')} {v:.0%}" for i, v in vc.items())


# ---------------------------------------------------------------------------------------------------------------
# statistics on a cell (numpy, CPU)
# ---------------------------------------------------------------------------------------------------------------
def _cell(df: pd.DataFrame, ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(treated emails of the scenario's window, control emails of the same stream / segment / horizon)."""
    d = df[df.campaign_stream == ctx["stream"]]
    if ctx.get("segments"):
        d = d[d.guest_segment.isin(ctx["segments"])]
    if ctx.get("horizon"):
        d = d[d.decision_horizon_days.between(*ctx["horizon"])]
    c, t = d[d[ARM] == 0], d[d[ARM] == 1]
    if ctx.get("days"):
        t = t[t.send_day_of_week.isin(ctx["days"])]
    if ctx.get("lags"):
        t = t[t.trigger_lag_minutes.isin(ctx["lags"])]
    return t, c


def _prop(k1: int, n1: int, k0: int, n0: int) -> dict:
    p1, p0 = k1 / n1, k0 / n0
    pp = (k1 + k0) / (n1 + n0)
    se0 = np.sqrt(max(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-18))
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = (p1 - p0) / se0
    return {"p1": p1, "p0": p0, "diff": p1 - p0, "ci": (p1 - p0 - 1.96 * se, p1 - p0 + 1.96 * se), "z": float(z), "p": float(2 * stats.norm.sf(abs(z))),
            "p_up": float(stats.norm.sf(z)), "ratio": (p1 / p0) if p0 > 0 else float("nan")}


def _ctor(a: pd.DataFrame) -> tuple[float, float]:
    """CTOR = sum(click) / sum(open) as a ratio estimator; delta-method (linearised) standard error with the per-email covariance."""
    o, c = a.opened.to_numpy(float), a.clicked.to_numpy(float)
    so = o.sum()
    if so == 0:
        return float("nan"), float("nan")
    r = c.sum() / so
    resid = c - r * o
    n = len(a)
    return float(r), float(np.sqrt((resid ** 2).sum() * n / max(n - 1, 1)) / so)


def _ctor_test(t: pd.DataFrame, c: pd.DataFrame) -> dict:
    r1, s1 = _ctor(t)
    r0, s0 = _ctor(c)
    se = np.sqrt(s1 ** 2 + s0 ** 2)
    z = (r1 - r0) / se if se > 0 else float("nan")
    return {"r1": r1, "r0": r0, "se1": s1, "se0": s0, "diff": r1 - r0, "z": float(z), "p": float(2 * stats.norm.sf(abs(z))), "ci": (r1 - r0 - 1.96 * se, r1 - r0 + 1.96 * se),
            "ci1": (r1 - 1.96 * s1, r1 + 1.96 * s1)}


def _welch(x1: np.ndarray, x0: np.ndarray) -> dict:
    se = np.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
    d = x1.mean() - x0.mean()
    t = d / se if se > 0 else float("nan")
    return {"m1": float(x1.mean()), "m0": float(x0.mean()), "diff": float(d), "se": float(se), "t": float(t), "p": float(2 * stats.norm.sf(abs(t))), "ci": (d - 1.96 * se, d + 1.96 * se)}


def _boot_ci(x1: np.ndarray, x0: np.ndarray, b: int = 1000, seed: int = 5) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b // 250):
        m1 = x1[rng.integers(0, len(x1), (250, len(x1)))].mean(1)
        m0 = x0[rng.integers(0, len(x0), (250, len(x0)))].mean(1)
        out.append(m1 - m0)
    d = np.concatenate(out)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def _cuped(t: pd.DataFrame, c: pd.DataFrame) -> dict:
    """CUPED within a cell: OLS of revenue on [1, arm, centred pre-campaign covariates]; compare the arm-effect SE with the raw OLS SE."""
    g = pd.concat([t.assign(_a=1.0), c.assign(_a=0.0)])
    y, a = g.revenue_usd.to_numpy(float), g._a.to_numpy()
    X = g[D.CUPED_COVARIATES].to_numpy(float)
    X = X - X.mean(0)

    def fit(M_: np.ndarray) -> tuple[float, float]:
        beta, *_ = np.linalg.lstsq(M_, y, rcond=None)
        res = y - M_ @ beta
        cov = (res @ res / (len(y) - M_.shape[1])) * np.linalg.pinv(M_.T @ M_)
        return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0)))

    e0, s0 = fit(np.c_[np.ones(len(y)), a])
    e1, s1 = fit(np.c_[np.ones(len(y)), a, X])
    corr = float(np.corrcoef(g.pre_campaign_rpe_usd, g.revenue_usd)[0, 1])
    return {"effect_raw": e0, "se_raw": s0, "effect_cuped": e1, "se_cuped": s1, "shrink_pct": float(100 * (1 - s1 / s0)) if s0 > 0 else float("nan"), "corr": corr}


def _msprt(t: pd.DataFrame, c: pd.DataFrame, S: dict, cfg: dict) -> dict:
    """mSPRT / O'Brien-Fleming / naive monitoring of the RPE difference over the 21 enrolment days (numpy; same estimator as Stage 2c)."""
    nd, alpha = cfg["experiment"]["duration_days"], cfg["experiment"]["alpha"]
    frac, minp = cfg["sequential"]["mixing_sd_frac"], S["sequential"].get("min_payers_per_arm", 10)
    stream = t.campaign_stream.iloc[0]
    bound = np.array(S["sequential"]["streams"][stream]["looks"]["obf_bound"], float)

    def cum(a: pd.DataFrame, col: str, power: int = 1) -> np.ndarray:
        v = a[col].to_numpy(float) ** power
        return np.cumsum(np.bincount(a.enroll_day.to_numpy(int) - 1, weights=v, minlength=nd)[:nd])

    n1, n0 = cum(t.assign(_o=1), "_o"), cum(c.assign(_o=1), "_o")
    s1, s0 = cum(t, "revenue_usd"), cum(c, "revenue_usd")
    q1, q0 = cum(t, "revenue_usd", 2), cum(c, "revenue_usd", 2)
    k1, k0 = cum(t, "converted"), cum(c, "converted")
    n1c, n0c = np.maximum(n1, 2), np.maximum(n0, 2)
    m1, m0 = s1 / n1c, s0 / n0c
    v1, v0 = np.maximum((q1 - n1c * m1 ** 2) / (n1c - 1), 0), np.maximum((q0 - n0c * m0 ** 2) / (n0c - 1), 0)
    V = np.maximum(v1 / n1c + v0 / n0c, 1e-18)
    theta = m1 - m0
    z = np.where((k1 >= minp) & (k0 >= minp), theta / np.sqrt(V), np.nan)
    sd = float(np.sqrt(pd.concat([t, c]).revenue_usd.var()))
    tau2 = (frac * sd) ** 2
    loglam = 0.5 * np.log(V / (V + tau2)) + theta ** 2 * tau2 / (2 * V * (V + tau2))
    p_av = np.where(np.isfinite(z), np.minimum.accumulate(np.minimum(np.exp(-np.nan_to_num(loglam, nan=0.0)), 1.0)), 1.0)
    first = lambda m: int(np.argmax(m) + 1) if m.any() else None                         # noqa: E731
    zz = np.nan_to_num(z, nan=0.0)
    return {"stop_msprt": first(p_av < alpha), "stop_obf": first(np.abs(zz) >= bound[:nd]), "stop_naive": first(np.abs(zz) >= stats.norm.ppf(1 - alpha / 2)),
            "p_av_final": float(p_av[-1]), "z_final": float(zz[-1]), "days": nd}


def _rpe_posterior(a: pd.DataFrame, rng: np.random.Generator, n: int) -> np.ndarray | None:
    """Hurdle-LogNormal posterior draws of revenue per email: P(book) ~ Beta, log booking value | book ~ Normal-Inverse-Gamma (Jeffreys-style)."""
    k, nn = int(a.converted.sum()), len(a)
    if k < 3:
        return None
    x = np.log(a.revenue_usd[a.converted == 1].to_numpy(float))
    m, ss = x.mean(), ((x - x.mean()) ** 2).sum()
    sig2 = 1.0 / rng.gamma((k - 1) / 2, 2.0 / max(ss, 1e-9), n)
    mu = rng.normal(m, np.sqrt(sig2 / k))
    return rng.beta(1 + k, 1 + nn - k, n) * np.exp(mu + sig2 / 2)


def _open_decay(a: pd.DataFrame) -> dict:
    ev = a[a.open_event == 1]
    return {"median_h": float(ev.hours_to_open.median()) if len(ev) else float("nan"), "w1": float((ev.hours_to_open <= 1).mean()) if len(ev) else float("nan"),
            "w4": float((ev.hours_to_open <= 4).mean()) if len(ev) else float("nan"), "w24": float((ev.hours_to_open <= 24).mean()) if len(ev) else float("nan"),
            "open24_per_email": float((ev.hours_to_open <= 24).sum() / max(len(a), 1))}


def _recovery(a: pd.DataFrame) -> dict[int, float]:
    """Share of ALL abandoners who have booked within h hours of the abandonment (no censoring inside 72 h: follow-up is abandon-to-send + 168 h)."""
    h = a.hours_since_abandon_to_convert.where(a.conv_event == 1)
    return {w: float((h <= w).sum() / max(len(a), 1)) for w in (1, 4, 24, 72)}


def _band_of(days: float) -> str:
    return next(b for b, lo, hi in HORIZON_BANDS if lo <= days <= hi)


def _best_slot(surf: dict, ctor_slot: np.ndarray | None) -> tuple[int, np.ndarray, np.ndarray]:
    """Rank slots by the guest's own expected open rate x the stream's slot-level CTOR (the per-guest CTOR surface is noisier than the average)."""
    op = surf["open"][0]
    ct = ctor_slot if ctor_slot is not None else surf["ctor"][0]
    return int(np.argmax(op * ct)), op, ct


# ---------------------------------------------------------------------------------------------------------------
# Flow B: analysis pipeline for one scenario
# ---------------------------------------------------------------------------------------------------------------
def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict) -> dict:
    st, cfg = _state(), _state()["cfg"]
    stream, alpha = ctx["stream"], cfg["experiment"]["alpha"]
    econ = cfg["economics"]
    t, c = _cell(df, ctx)
    both = pd.concat([t, c])
    arms_all = df[df.campaign_stream == stream]
    is_lag = stream == T
    win = ", ".join(ctx.get("days") or []) or ", ".join(f"{x} min" for x in ctx.get("lags", []))
    st_: list[dict] = []

    # ---- 1 data & randomisation -------------------------------------------------------------------------------------------
    srm = M.srm_from_df(arms_all, cfg["experiment"]["srm_alert_p"])
    tr_all = arms_all[arms_all[ARM] == 1]
    if is_lag:
        exp_share = len(ctx["lags"]) / D.N_LAGS
        obs_share = float(tr_all.trigger_lag_minutes.isin(ctx["lags"]).mean())
    else:
        exp_share = len(ctx["days"]) / D.N_DAYS
        obs_share = float(tr_all.send_day_of_week.isin(ctx["days"]).mean())
    pbin = float(stats.binomtest(int(round(obs_share * len(tr_all))), len(tr_all), exp_share).pvalue)
    smd = abs(t.historical_open_rate.mean() - c.historical_open_rate.mean()) / both.historical_open_rate.std()
    smd2 = abs(t.pre_campaign_rpe_usd.mean() - c.pre_campaign_rpe_usd.mean()) / both.pre_campaign_rpe_usd.std()
    ok = (not srm["srm_alert"]) and pbin > 0.001 and smd < 0.1
    st_.append({"stage": PIPELINE[0][0], "ok": bool(ok), "headline": f"{len(t):,} aligned vs {len(c):,} batch emails",
                "metrics": {"Window": f"{SN[stream]}: {win}" + (f", segments {', '.join(s.replace('_', ' ') for s in ctx['segments'])}" if ctx.get("segments") else "")
                            + (f", decision horizon {ctx['horizon'][0]}-{ctx['horizon'][1]} days" if ctx.get("horizon") else ""),
                            "Aligned / Thursday-batch emails": f"{len(t):,} / {len(c):,}",
                            f"Stream SRM ({len(arms_all):,} emails, planned 50/50)": f"p = {srm['p_value']:.2f}",
                            f"Share of the stream's treated emails in this window (expected {exp_share:.1%} under uniform {'lag' if is_lag else 'slot'} allocation)": f"{obs_share:.1%} (binomial p = {pbin:.2f})",
                            "Standardised mean difference, historical open rate / pre-campaign RPE": f"{smd:.3f} / {smd2:.3f} (randomisation check)"}})

    # ---- 2 horizon clusters --------------------------------------------------------------------------------------------
    hs = st["clusters"]["horizon"]
    idx, _ = hs.predict(both)
    lab = pd.Series([hs.by_id[int(i)]["name"] for i in idx], index=both.index)
    top, share = lab.value_counts().index[0], float(lab.value_counts(normalize=True).iloc[0])
    tm = st["clusters"].get("timing")
    tlab = pd.Series([tm.by_id[int(i)]["label"] for i in tm.predict(both)[0]], index=both.index) if tm else None
    htc = S["temporal_clusters"]["methods"][S["temporal_clusters"]["best_method"]]
    st_.append({"stage": PIPELINE[1][0], "ok": True if share >= 0.5 else None, "headline": f"{top.split(' (')[0]}: {share:.0%}",
                "metrics": {"Horizon-cluster mix of the cell": _mix(lab, 3),
                            "Mean decision horizon / distance": f"{both.decision_horizon_days.mean():.0f} days / {both.distance_to_resort_miles.mean():.0f} miles",
                            "Timing-cluster mix (usual open day / daypart)": _mix(tlab, 2) if tlab is not None else "n/a",
                            "Guest segments in the cell": _mix(both.guest_segment, 3),
                            "Clustering: method / silhouette / ARI vs segment (evaluation only)": f"{S['temporal_clusters']['best_method']} / {htc['silhouette']:.3f} / {htc.get('ari_vs_segment', float('nan')):.2f}"}})

    # ---- 3 send plan ---------------------------------------------------------------------------------------------------
    if not is_lag:
        surf = SW.predict_surface(st["scorer"], t, stream)
        o = surf["open"]
        n = len(t)
        at_slot = float(o[np.arange(n), t.slot_id.to_numpy(int)].mean())
        at_thu = float(o[:, D.CONTROL_SLOT].mean())
        by_day = o.reshape(n, D.N_DAYS, D.N_PARTS).mean((0, 2))
        best_day = D.DAYS[int(by_day.argmax())]
        ev = S["send_window_scorer"]["surface_eval"][stream]["open"]["treated_oof"]
        st_.append({"stage": PIPELINE[2][0], "ok": bool(at_slot > at_thu), "headline": f"model open {_pc(at_slot, 1)} vs Thursday {_pc(at_thu, 1)}",
                    "metrics": {"Model: expected open rate at the window's slots": _pc(at_slot, 2),
                                "Model: expected open rate at Thursday 10:00 (same guests)": _pc(at_thu, 2),
                                "Observed open rate in the window / Thursday-batch control": f"{_pc(t.opened.mean(), 2)} / {_pc(c.opened.mean(), 2)}",
                                "Model's best day for these guests": f"{best_day} ({_pc(by_day.max(), 1)} expected open)",
                                f"{SN[stream]} surface accuracy: top-1 / top-3 slot hit, regret vs best": f"{ev['personalised']['top1_hit']:.2f} / {ev['personalised']['top3_hit']:.2f}, {100 * ev['personalised']['regret_abs']:.2f} pts"}})
    else:
        bands = S["survival"]["abandonment_recovery"]["bands"]
        mix = both.decision_horizon_days.map(_band_of).value_counts(normalize=True)
        dom = mix.index[0]
        rec = bands[dom]["recommended_lag_model"]
        used = ctx["lags"]
        st_.append({"stage": PIPELINE[2][0], "ok": bool(rec in used), "headline": f"model's lag for {dom}-horizon guests: {rec} min",
                    "metrics": {"Decision-horizon bands in the cell": ", ".join(f"{b} {v:.0%}" for b, v in mix.items()),
                                "Hazard-model recommended lag by band": ", ".join(f"{b}: {bands[b]['recommended_lag_model']} min" for b in ("short", "medium", "long")),
                                "Simulator-truth best lag by band": ", ".join(f"{b}: {bands[b]['truth_best_lag_conv']} min" for b in ("short", "medium", "long")),
                                "Lag(s) in this window": ", ".join(f"{x} min" for x in used),
                                "Model-predicted conversion by lag (dominant band)": ", ".join(f"{k}m {_pc(v, 1)}" for k, v in bands[dom]["model_pred_conv_by_lag"].items())}})

    # ---- 4 frequentist -------------------------------------------------------------------------------------------------
    po = _prop(int(t.opened.sum()), len(t), int(c.opened.sum()), len(c))
    ct = _ctor_test(t, c)
    pv = _prop(int(t.converted.sum()), len(t), int(c.converted.sum()), len(c))
    pu = _prop(int(t.unsubscribed.sum()), len(t), int(c.unsubscribed.sum()), len(c))
    wr = _welch(t.revenue_usd.to_numpy(float), c.revenue_usd.to_numpy(float))
    bl, bh = _boot_ci(t.revenue_usd.to_numpy(float), c.revenue_usd.to_numpy(float))
    sig = wr["p"] < alpha and wr["diff"] > 0
    st_.append({"stage": PIPELINE[3][0], "ok": bool(sig), "headline": f"RPE {_usd(wr['m0'])} -> {_usd(wr['m1'])} (p {_p(wr['p'])})",
                "metrics": {"Open rate C -> T": f"{_pc(po['p0'])} -> {_pc(po['p1'])} (z-test p {_p(po['p'])})",
                            "CTOR (clicks / opens) C -> T, delta method": f"{_pc(ct['r0'])} -> {_pc(ct['r1'])}; difference {100 * ct['diff']:+.2f} pts, 95% CI {100 * ct['ci'][0]:+.2f} to {100 * ct['ci'][1]:+.2f} (p {_p(ct['p'])})",
                            "Conversion rate C -> T": f"{_pc(pv['p0'])} -> {_pc(pv['p1'])} ({_x(pv['ratio'])}, p {_p(pv['p'])})",
                            "Unsubscribe rate C -> T": f"{_pc(pu['p0'], 3)} -> {_pc(pu['p1'], 3)} (p {_p(pu['p'])})",
                            "Revenue per email C -> T (Welch)": f"{_usd(wr['m0'])} -> {_usd(wr['m1'])}; difference {_usd(wr['diff'])}, 95% CI {_usd(wr['ci'][0])} to {_usd(wr['ci'][1])} (p {_p(wr['p'])})",
                            "Revenue per email difference, bootstrap percentile CI (1,000 resamples)": f"{_usd(bl)} to {_usd(bh)}"}})

    # ---- 5 variance reduction ------------------------------------------------------------------------------------------
    cv = _cuped(t, c)
    vr = S["variance_reduction"]["streams"][stream]["peak"]
    st_.append({"stage": PIPELINE[4][0], "ok": bool(np.isfinite(cv["shrink_pct"]) and cv["shrink_pct"] > 0),
                "headline": f"CUPED CI width {'-' if cv['shrink_pct'] >= 0 else '+'}{abs(cv['shrink_pct']):.1f}%",
                "metrics": {"Cell effect on RPE, raw -> CUPED": f"{_usd(cv['effect_raw'])} -> {_usd(cv['effect_cuped'])}",
                            "Cell SE, raw -> CUPED": f"{_usd(cv['se_raw'], 3)} -> {_usd(cv['se_cuped'], 3)}",
                            "Cell CI width shrink": f"{cv['shrink_pct']:.1f}%",
                            "corr(pre-campaign RPE, RPE) in the cell": f"{cv['corr']:.3f}",
                            f"{SN[stream]} stream variance reduction: CUPED / CUPAC / both": f"{vr['cuped']['variance_reduction_pct']:.1f}% / {vr['cupac']['variance_reduction_pct']:.1f}% / {vr['cupac_cuped']['variance_reduction_pct']:.1f}%"}})

    # ---- 6 sequential --------------------------------------------------------------------------------------------------
    sq = _msprt(t, c, S, cfg)
    aa = S["sequential"]["aa_pooled"]
    show = lambda d: f"day {d}" if d else f"not reached in {sq['days']} days"            # noqa: E731
    st_.append({"stage": PIPELINE[5][0], "ok": sq["stop_msprt"] is not None, "headline": f"mSPRT {show(sq['stop_msprt'])} / OBF {show(sq['stop_obf'])}",
                "metrics": {"RPE difference: mSPRT / O'Brien-Fleming / naive-peek stop": f"{show(sq['stop_msprt'])} / {show(sq['stop_obf'])} / {show(sq['stop_naive'])}",
                            f"Day-{sq['days']} always-valid p": _p(sq["p_av_final"]), f"Day-{sq['days']} z": f"{sq['z_final']:.2f}",
                            "A/A Type-I error at the last look: naive / mSPRT / O'Brien-Fleming": f"{aa['naive_peeking_fpr']:.1%} / {aa['msprt_fpr']:.1%} / {aa['obf_fpr']:.1%} (nominal 5%)"}})

    # ---- 7 multiplicity ------------------------------------------------------------------------------------------------
    cells = pd.DataFrame(S["multiple_testing"]["cells"])
    cs = cells[cells.stream == stream]
    mine = cs[cs.day.isin(ctx["days"])] if ctx.get("days") else cs
    pr = S["multiple_testing"]["families"]["two_sided"]["procedures"]
    ns = S["multiple_testing"]["null_study"]["procedures"]
    k_bh = int(mine.reject_bh.sum())
    st_.append({"stage": PIPELINE[6][0], "ok": bool(k_bh >= 0.5 * len(mine)), "headline": f"{k_bh} of {len(mine)} cells rejected by BH",
                "metrics": {("Cells in this window" if ctx.get("days") else "Cells of the stream (send slots, lags pooled)"): f"{len(mine)} ({'day x daypart' if ctx.get('days') else 'day x daypart send slots'})",
                            "Open-rate cells rejected: raw / Bonferroni / Holm / BH": f"{int(mine.reject_none.sum())} / {int(mine.reject_bonferroni.sum())} / {int(mine.reject_holm.sum())} / {k_bh} of {len(mine)}",
                            "Smallest BH-adjusted p in the window": _p(float(mine.p_adj_bh.min())),
                            "Mean observed open-rate lift of these cells": f"{100 * float(mine.open_lift.mean()):+.1f} pts (simulator truth {100 * float(mine.true_lift.mean()):+.1f})",
                            f"All {S['multiple_testing']['n_hypotheses']} cells, discoveries: none / Bonferroni / Holm / BH": f"{pr['none']['n_discoveries']} / {pr['bonferroni']['n_discoveries']} / {pr['holm']['n_discoveries']} / {pr['bh']['n_discoveries']} (BH false-discovery proportion {pr['bh']['fdp']:.2f})",
                            "Permutation null, false rejections per 84 tests: raw / BH": f"{ns['none']['mean_false_rejections']:.1f} / {ns['bh']['mean_false_rejections']:.2f}"}})

    # ---- 8 bayesian ----------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(7)
    nd = 100_000
    q = lambda a, col: rng.beta(1 + int(a[col].sum()), 1 + len(a) - int(a[col].sum()), nd)            # noqa: E731
    p_open = float((q(t, "opened") > q(c, "opened")).mean())
    p_conv = float((q(t, "converted") > q(c, "converted")).mean())
    p_unsub_lower = float((q(t, "unsubscribed") < q(c, "unsubscribed")).mean())
    r1, r0 = _rpe_posterior(t, rng, nd), _rpe_posterior(c, rng, nd)
    if r1 is not None and r0 is not None:
        p_rpe = float((r1 > r0).mean())
        mult = r1 / np.maximum(r0, 1e-9)
        rpe_txt = f"{_x(np.median(mult))} [{_x(np.percentile(mult, 2.5))}, {_x(np.percentile(mult, 97.5))}]"
        rpe_post = f"{_usd(np.median(r0))} -> {_usd(np.median(r1))}"
    else:
        p_rpe, rpe_txt, rpe_post = float("nan"), "n/a (fewer than 3 bookings in an arm)", "n/a"
    st_.append({"stage": PIPELINE[7][0], "ok": bool(np.isfinite(p_rpe) and p_rpe > 0.95), "headline": f"P(RPE better) = {p_rpe:.1%}" if np.isfinite(p_rpe) else "too few bookings",
                "metrics": {"P(window beats batch): open / conversion / unsubscribe lower": f"{p_open:.4f} / {p_conv:.4f} / {p_unsub_lower:.4f}",
                            "P(RPE better), hurdle-LogNormal posterior": f"{p_rpe:.4f}" if np.isfinite(p_rpe) else "n/a",
                            "RPE posterior median, batch -> window": rpe_post,
                            "RPE multiple: posterior median and 95% credible interval": rpe_txt,
                            "Bookings behind the posterior (batch / window)": f"{int(c.converted.sum())} / {int(t.converted.sum())}"}})

    # ---- 9 hierarchical ------------------------------------------------------------------------------------------------
    h = S["bayesian_hierarchical"]["fits"]["open"]
    sd = pd.DataFrame(h["shrinkage"]["by_stream_day"])
    sdm = sd[(sd.stream == stream) & (sd.day.isin(ctx["days"]))] if ctx.get("days") else sd[sd.stream == stream]
    pb = h["best_day"][stream]
    pbd = float(sum(pb["p_best"][D.DAYS.index(d)] for d in ctx["days"])) if ctx.get("days") else float("nan")
    rm = h["rmse_vs_truth"]["all"]
    if ctx.get("days"):
        hrow = {"Open rate by day: raw -> hierarchical (truth, audit)": "; ".join(f"{r.day[:3]} {_pc(r.raw, 1)} -> {_pc(r.hierarchical, 1)} ({_pc(r.truth, 1)})" for r in sdm.itertuples()),
                "Shrinkage factor (share of the day's raw deviation kept)": ", ".join(f"{r.day[:3]} {r.factor:.2f}" for r in sdm.itertuples()),
                "Posterior P(best day of the week) for the window's day(s)": f"{pbd:.2f}"}
    else:
        hrow = {"Day-of-week curve": f"flat: the trigger's timing effect is the lag, not the weekday (max P(best day) {max(pb['p_best']):.2f})",
                "Posterior mean open rate by day": ", ".join(f"{d[:3]} {_pc(v, 1)}" for d, v in zip(pb["days"], pb["posterior_mean_day_rate"]))}
    st_.append({"stage": PIPELINE[8][0], "ok": (bool(pbd > 0.5) if ctx.get("days") else None),
                "headline": f"P(best day) = {pbd:.2f}" if ctx.get("days") else "no weekday curve (trigger)",
                "metrics": {**hrow, "All cells, RMSE vs realised rate (pts): no pooling / hierarchical / pool within stream": f"{100 * rm['no_pooling']:.2f} / {100 * rm['hierarchical']:.2f} / {100 * rm['complete_pooling_stream']:.2f}"}})

    # ---- 10 bandit value -----------------------------------------------------------------------------------------------
    r1m, r0m, orc = float(t.rpe1_true.mean()), float(t.rpe0_true.mean()), float(t.best_rpe_true.mean())
    cap_w, cap_t = r1m / orc, r0m / orc
    bd = S["bandits"]["policies"]
    hv = lambda k: bd[k]["holdout_value_by_stream"][stream]                                 # noqa: E731
    st_.append({"stage": PIPELINE[9][0], "ok": bool(cap_w >= 0.5 and r1m > r0m), "headline": f"expected RPE {_usd(r0m)} -> {_usd(r1m)} (oracle {_usd(orc)})",
                "metrics": {"Expected RPE of these guests: Thursday batch / this window / per-guest oracle (audit)": f"{_usd(r0m)} / {_usd(r1m)} / {_usd(orc)}",
                            "Value capture of the oracle: batch -> window": f"{cap_t:.0%} -> {cap_w:.0%}",
                            f"{SN[stream]} holdout value: Thursday / best learner / best fixed window / oracle": f"{_usd(hv('thursday_batch'))} / {_usd(hv('linucb_shared'))} / {_usd(hv('wednesday_for_all'))} / {_usd(hv('oracle'))}",
                            "Learner captures of the oracle-vs-Thursday gap (all streams, 60k emails)": f"{bd['linucb_shared']['pct_gap_oracle_vs_thursday_captured']:.0f}% (the fixed best window: {bd['wednesday_for_all']['pct_gap_oracle_vs_thursday_captured']:.0f}%)"}})

    # ---- 11 survival ---------------------------------------------------------------------------------------------------
    if not is_lag:
        dt, dc = _open_decay(t), _open_decay(c)
        cox = S["survival"]["open_decay"]["cox"]
        hr = cox["key_hazard_ratios"]["deployment_mode"]["hazard_ratio"]
        st_.append({"stage": PIPELINE[10][0], "ok": bool(dt["open24_per_email"] > dc["open24_per_email"]),
                    "headline": f"opened within 24 h: {_pc(dc['open24_per_email'], 1)} -> {_pc(dt['open24_per_email'], 1)}",
                    "metrics": {"Median hours to open (openers): batch -> window": f"{dc['median_h']:.1f} -> {dt['median_h']:.1f}",
                                "Share of opens within 1 h / 4 h / 24 h, window": f"{dt['w1']:.0%} / {dt['w4']:.0%} / {dt['w24']:.0%}",
                                "Share of opens within 1 h / 4 h / 24 h, batch": f"{dc['w1']:.0%} / {dc['w4']:.0%} / {dc['w24']:.0%}",
                                "Emails opened within 24 h of delivery: batch -> window": f"{_pc(dc['open24_per_email'], 1)} -> {_pc(dt['open24_per_email'], 1)}",
                                "Cox PH hazard ratio of opening, STO vs batch (all streams)": f"{hr:.2f} (held-out C-index {cox['c_index_test']:.3f})"}})
    else:
        rt, rc = _recovery(t), _recovery(c)
        head = S["survival"]["abandonment_recovery"]["headline"]
        st_.append({"stage": PIPELINE[10][0], "ok": bool(rt[24] > rc[24]), "headline": f"recovered within 24 h: {_pc(rc[24], 1)} -> {_pc(rt[24], 1)}",
                    "metrics": {"Abandoners recovered within 1 h / 4 h / 24 h / 72 h, batch": " / ".join(_pc(rc[w], 1) for w in (1, 4, 24, 72)),
                                "Abandoners recovered within 1 h / 4 h / 24 h / 72 h, window": " / ".join(_pc(rt[w], 1) for w in (1, 4, 24, 72)),
                                "Median abandonment-to-send gap: batch / window": f"{c.abandon_to_send_hours.median():.1f} h / {t.abandon_to_send_hours.median():.2f} h",
                                "Pooled <= 1 h trigger conversion vs batch (stream)": f"{_pc(head['pooled_le_1h_conv_rate'])} vs {_pc(head['batch_conv_rate'])} ({head['pooled_vs_batch_multiple']:.1f}x); effect half-life about {head['effect_half_life_lag_min'] / 60:.1f} h"}})

    # ---- 12 causal uplift ----------------------------------------------------------------------------------------------
    up = SV.predict_uplift_batch(st["bundle"], both)
    ut = up.loc[t.index]
    true_cell = float((t.rpe1_true - t.rpe0_true).mean())
    true_pol = float(t.cate_rpe_true.mean())
    ml = S["meta_learners"]
    best = ml["best_by_qini"][stream]
    sp = ml["learners"][best]["streams"][stream]["spearman"]
    send_share = float((ut.action == "STO_send").mean())
    st_.append({"stage": PIPELINE[11][0], "ok": bool(ut.net_value_usd.mean() > 0), "headline": f"uplift {_usd(ut.cate_rpe.mean())}/email, net {_usd(ut.net_value_usd.mean())}",
                "metrics": {"Serving model: mean uplift on RPE / unsubscribe uplift": f"{_usd(ut.cate_rpe.mean())} / {100 * ut.cate_unsub.mean():+.2f} pts",
                            "Serving model: net value per email, share told to send": f"{_usd(ut.net_value_usd.mean())}, {send_share:.0%} 'STO_send'",
                            "Effect of the RANDOMISED STO policy (model estimate vs simulator truth)": f"{_usd(ut.cate_rpe.mean())} vs {_usd(true_pol)}",
                            "Effect of THIS window: observed difference / simulator truth": f"{_usd(wr['diff'])} / {_usd(true_cell)}",
                            f"{SN[stream]} best CATE model by Qini / within-stream Spearman vs truth": f"{best} / {sp:.2f}",
                            "Note": "the CATE model estimates the average effect of the randomised policy over all slots; whether THIS window is a good one is Stages 3-10's job"}})

    # ---- 13 decision ---------------------------------------------------------------------------------------------------
    d_rpe, d_un = wr["diff"], t.unsubscribed.mean() - c.unsubscribed.mean()
    net = econ["margin_rate"] * d_rpe - econ["unsub_ltv_loss_usd"] * d_un - econ["send_cost_usd"]
    guard = pu["p_up"] >= 0.05
    ship = bool(sig and net > 0 and guard)
    peak = S["arms"][stream]["peak"]
    why = []
    if not sig:
        why.append(f"no significant lift in revenue per email (p {_p(wr['p'])})")
    if net <= 0:
        why.append("no incremental net value")
    if not guard:
        why.append("unsubscribes rose significantly")
    better = (f"; the stream's best aligned window earns {_usd(peak['rpe_usd'])} per email, so this window leaves {_usd(peak['rpe_usd'] - wr['m1'])} per email on the table"
              if ship and wr["m1"] < 0.8 * peak["rpe_usd"] else "")
    st_.append({"stage": PIPELINE[12][0], "ok": ship,
                "headline": f"{'SHIP' if ship else 'HOLD'}: {'+' if net >= 0 else '-'}${abs(1000 * net):,.0f} net value per 1,000",
                "metrics": {"Revenue per email, batch -> window": f"{_usd(wr['m0'])} -> {_usd(wr['m1'])} ({100 * wr['diff'] / wr['m0']:+.0f}%)",
                            "Incremental revenue per 1,000 emails": f"${1000 * d_rpe:,.0f}",
                            "Incremental bookings per 1,000 emails": f"{1000 * (t.converted.mean() - c.converted.mean()):+.1f}",
                            "Unsubscribes per 1,000: batch -> window": f"{1000 * c.unsubscribed.mean():.1f} -> {1000 * t.unsubscribed.mean():.1f} ({1000 * d_un:+.1f}); one-sided p(rise) = {pu['p_up']:.2f}",
                            f"Net value per 1,000 (margin {econ['margin_rate']:.0%} x dRPE - unsubscribe LTV ${econ['unsub_ltv_loss_usd']:.0f} x dUnsub - send cost)": f"${1000 * net:,.0f}",
                            "Decision": ("SHIP: send this window" + better) if ship else "HOLD: " + "; ".join(why) + " - keep these guests on the current schedule or move them to a better window"}})

    sc = {"Scenario": name.split(" - ")[0] + " - " + name.split(" - ")[1].split(",")[0], "Emails (window / batch)": f"{len(t):,} / {len(c):,}", "Open C -> T": f"{_pc(po['p0'], 1)} -> {_pc(po['p1'], 1)}",
          "CTOR C -> T": f"{_pc(ct['r0'], 1)} -> {_pc(ct['r1'], 1)}", "Conv C -> T": f"{_pc(pv['p0'])} -> {_pc(pv['p1'])}", "RPE C -> T": f"{_usd(wr['m0'])} -> {_usd(wr['m1'])}",
          "RPE p": _p(wr["p"]), "P(RPE better)": f"{p_rpe:.2f}" if np.isfinite(p_rpe) else "n/a", "mSPRT day": str(sq["stop_msprt"]) if sq["stop_msprt"] else "none",
          "BH cells": f"{k_bh}/{len(mine)}", "Pred uplift": _usd(ut.cate_rpe.mean()), "True window effect": _usd(true_cell), "Net / 1k": f"${1000 * net:,.0f}",
          "Decision": "SHIP" if ship else "HOLD"}
    return {"name": name, "ctx": ctx, "stages": st_, "scorecard": sc, "window": win}


# ---------------------------------------------------------------------------------------------------------------
# overall metrics
# ---------------------------------------------------------------------------------------------------------------
def global_metrics(S: dict) -> list[dict]:
    """Experiment-wide metrics for the three streams: Thursday batch vs aligned window vs the whole randomised arm."""
    rows = []
    for s in D.STREAMS:
        a = S["arms"][s]
        c, p, t = a["control"], a["peak"], a["treated_all"]
        n = SN[s]
        iv = S["incremental_value"][s]
        rows += [(f"{n}: emails", f"{c['n_sends']:,}", f"{p['n_sends']:,}", f"{t['n_sends']:,}", "aligned window = " + {L: "Wednesday", F: "Tue + Wed", T: "trigger 15 + 60 min"}[s]),
                 (f"{n}: open rate", _pc(c["open_rate"]), _pc(p["open_rate"]), _pc(t["open_rate"]), f"{100 * (p['open_rate'] - c['open_rate']):+.1f} pts ({p['open_rate'] / c['open_rate']:.2f}x)"),
                 (f"{n}: CTOR (clicks / opens)", _pc(c["ctor"]), _pc(p["ctor"]), _pc(t["ctor"]), f"{100 * (p['ctor'] - c['ctor']):+.1f} pts ({p['ctor'] / c['ctor']:.2f}x)"),
                 (f"{n}: conversion rate", _pc(c["conversion_rate"]), _pc(p["conversion_rate"]), _pc(t["conversion_rate"]), f"{p['conversion_rate'] / c['conversion_rate']:.2f}x"),
                 (f"{n}: revenue per email (RPE)", _usd(c["rpe_usd"]), _usd(p["rpe_usd"]), _usd(t["rpe_usd"]), f"{p['rpe_usd'] / c['rpe_usd']:.2f}x ({_usd(p['rpe_usd'] - c['rpe_usd'])} per email)"),
                 (f"{n}: unsubscribe rate", _pc(c["unsub_rate"], 3), _pc(p["unsub_rate"], 3), _pc(t["unsub_rate"], 3), f"{-100 * a['unsub_reduction_peak']:.0f}% in the window ({-100 * a['unsub_reduction_all_treated']:.0f}% whole arm)"),
                 (f"{n}: booking value", _usd(c["booking_value_usd"]), _usd(p["booking_value_usd"]), _usd(t["booking_value_usd"]), ""),
                 (f"{n}: incremental revenue", "n/a", f"${iv['total_incremental_revenue_usd']:,.0f}", "n/a", f"{iv['incremental_bookings_per_1000']:.1f} extra bookings / {iv['unsubscribes_avoided_per_1000']:.1f} unsubscribes avoided per 1,000")]
    pu = S["pooled_unsub"]
    rows.append(("All aligned cells: unsubscribe rate", "n/a", _pc(pu["peak_rate"], 3), "n/a", f"{-100 * pu['reduction']:.1f}% vs {_pc(pu['control_rate'], 3)} ({pu['n_unsub_peak']} unsubscribes)"))
    return [{"Metric": m, "Thursday 10:00 batch": c, "Aligned window": p, "Whole randomised arm": t, "Change": ch} for m, c, p, t, ch in rows]


def stage_metrics(S: dict) -> list[dict]:
    """One row per analysis stage: the headline metric each method produced for each stream, and a verdict."""
    tc, sw, fq, vr = S["temporal_clusters"], S["send_window_scorer"], S["frequentist_tests"]["streams"], S["variance_reduction"]["streams"]
    sq, mt, bz, hh = S["sequential"], S["multiple_testing"], S["bayesian"]["streams"], S["bayesian_hierarchical"]["fits"]
    bd, sv, ml, fp = S["bandits"], S["survival"], S["meta_learners"], S["fatigue_policy"]
    cells = pd.DataFrame(mt["cells"])
    prof = tc["profile"]
    n_by = {s: sum(p["n"] * p["stream_mix"].get(s, 0) for p in prof) for s in D.STREAMS}
    ar = sv["abandonment_recovery"]

    def row(stage: str, fn, verdict: str) -> dict:
        return {"Stage": stage, SN[L]: fn(L), SN[F]: fn(F), SN[T]: fn(T), "Verdict": verdict}

    def clusters(s: str) -> str:
        top = max(prof, key=lambda p: p["n"] * p["stream_mix"].get(s, 0))
        return f"{top['label']} holds {top['n'] * top['stream_mix'].get(s, 0) / n_by[s]:.0%} of the stream"

    def survival(s: str) -> str:
        if s == T:
            return f"recovery by 24 h: {_pc(ar['arms']['batch']['cum_recovery_since_abandon']['24h']['est'], 1)} batch vs {_pc(ar['arms']['lag_15']['cum_recovery_since_abandon']['24h']['est'], 1)} at a 15-min trigger"
        g = {x["daypart"]: x["median_time_to_open_h"] for x in sv["open_decay"]["groups"] if x["stream"] == s and x["deployment_mode"] == 1}
        return f"median hours to open: Morning {g['Morning']:.1f}, Evening {g['Evening']:.1f}, Night {g['Night']:.1f}"

    return [
        row("1 Data & randomisation", lambda s: f"{S['arms'][s]['control']['n_sends'] + S['arms'][s]['treated_all']['n_sends']:,} emails; SRM p = {S['arms'][s]['srm']['p_value']:.2f}",
            "balanced 50/50 per stream; slots / lags uniformly randomised"),
        row("2 Horizon clusters", clusters, f"k = {tc['k']} {tc['best_method']} clusters; ARI vs segment {tc['methods'][tc['best_method']].get('ari_vs_segment', float('nan')):.2f}"),
        row("3 Send plan", lambda s: ("trigger-lag model recommends " + ", ".join(f"{b}: {ar['bands'][b]['recommended_lag_model']}m" for b in ('short', 'medium', 'long')) if s == T else
                                       f"top-1 slot hit {sw['surface_eval'][s]['open']['treated_oof']['personalised']['top1_hit']:.0%}, regret {100 * sw['surface_eval'][s]['open']['treated_oof']['personalised']['regret_abs']:.1f} pts"),
            "ranks the 28 slots far better than chance; best day Wednesday"),
        row("4 Frequentist", lambda s: f"RPE {fq[s]['comparisons']['peak']['metrics']['rpe']['mean_control']:.2f} -> {fq[s]['comparisons']['peak']['metrics']['rpe']['mean_treated']:.2f}, p {fq[s]['comparisons']['peak']['metrics']['rpe']['p_value']:.0e}; CTOR p {fq[s]['comparisons']['peak']['metrics']['ctor']['p_value']:.0e}",
            "all aligned windows significant; F&B CTOR > 12% only as a point estimate"),
        row("5 Variance reduction", lambda s: f"CUPED {vr[s]['peak']['cuped']['variance_reduction_pct']:.1f}% / CUPAC {vr[s]['peak']['cupac']['variance_reduction_pct']:.1f}% / both {vr[s]['peak']['cupac_cuped']['variance_reduction_pct']:.1f}%",
            "modest: pre-period covariates say little about a 2-8% outcome"),
        row("6 Sequential", lambda s: f"mSPRT day {sq['streams'][s]['stop_day']['msprt']}, OBF day {sq['streams'][s]['stop_day']['obf']}, naive day {sq['streams'][s]['stop_day']['naive']}",
            f"A/A false positives: naive {sq['aa_pooled']['naive_peeking_fpr']:.0%} vs mSPRT {sq['aa_pooled']['msprt_fpr']:.1%}"),
        row("7 Multiplicity", lambda s: f"{int(cells[cells.stream == s].reject_bh.sum())} of {len(cells[cells.stream == s])} cells BH-rejected",
            f"BH false-discovery proportion {mt['families']['two_sided']['procedures']['bh']['fdp']:.2f} over {mt['n_hypotheses']} cells"),
        row("8 Bayesian", lambda s: f"P(RPE better) {bz[s]['peak']['metrics']['rpe']['p_treatment_better']:.3f}; P(open better) {bz[s]['peak']['metrics']['open_rate']['p_treatment_better']:.3f}",
            f"trigger vs Leisure Wednesday: P(RPE multiple > 3.3x) = {S['bayesian']['multiples']['trigger_peak_vs_leisure_peak']['rpe']['p_gt']['3.3']:.2f}"),
        row("9 Hierarchical", lambda s: ("no weekday curve (max P(best) " + f"{max(hh['open']['best_day'][s]['p_best']):.2f})" if s == T else
                                          f"P(best day) {', '.join(f'{D.DAYS[i][:3]} {p:.2f}' for i, p in sorted(enumerate(hh['open']['best_day'][s]['p_best']), key=lambda x: -x[1])[:2])}"),
            "finds the best day, but partial pooling is not better than raw cell rates"),
        row("10 Bandit value", lambda s: f"holdout $/email: Thursday {bd['policies']['thursday_batch']['holdout_value_by_stream'][s]:.2f}, learner {bd['policies']['linucb_shared']['holdout_value_by_stream'][s]:.2f}, oracle {bd['policies']['oracle']['holdout_value_by_stream'][s]:.2f}",
            "the learner finds the population move; per-guest headroom over a fixed window is small"),
        row("11 Survival", survival, f"Cox C-index {sv['open_decay']['cox']['c_index_test']:.3f}; the recovery window closes within hours"),
        row("12 Causal ML", lambda s: f"best {ml['best_by_qini'][s]}: Spearman {ml['learners'][ml['best_by_qini'][s]]['streams'][s]['spearman']:.2f}; DR ATE {ml['learners'][ml['best_by_qini'][s]]['streams'][s]['ate_dr']:.2f} vs true {ml['truth'][s]['ate_true']:.2f}",
            "heterogeneity ranked well; the average effect is estimated less well per stream"),
        row("12 Fatigue policy", lambda s: f"oracle gain {fp['policies']['oracle']['streams'][s]['truth']['gain_vs_send_all_per_1000']:+.0f} $/1,000 vs send-all; sleeping dogs {100 * fp['sleeping_dogs']['true_share'][s]:.1f}%",
            "no estimated policy beats sending to everyone"),
    ]


# ---------------------------------------------------------------------------------------------------------------
# Flow A: email journeys
# ---------------------------------------------------------------------------------------------------------------
def pick_journeys(df: pd.DataFrame, S: dict | None = None) -> list[tuple[str, pd.Series]]:
    """Six real emails, two per stream, each drawn at random (fixed seed) from the emails matching its path."""
    rs = 11
    lee, fnb, trg = df.campaign_stream == L, df.campaign_stream == F, df.campaign_stream == T
    trt, ctl = df[ARM] == 1, df[ARM] == 0
    picks = [
        ("Leisure Stay Offer, intent-aligned: a fly-in Destination planner gets the email on a Wednesday, opens, clicks and books",
         df[lee & trt & (df.send_day_of_week == "Wednesday") & (df.guest_segment == "Destination_Leisure_Planner") & (df.converted == 1) & (df.clicked == 1) & (df.unsubscribed == 0) & (df.contacts_last_30d < FATIGUE_CONTACTS)]),
        ("Leisure Stay Offer, Thursday batch: the same kind of guest gets the 10:00 batch, does not book - and would have booked in a Wednesday window",
         df[lee & ctl & (df.y0_conv == 0) & (df.y1_conv == 1) & (df.slot_t_true // D.N_PARTS == 2) & (df.guest_segment == "Destination_Leisure_Planner")]),
        ("F&B and Spa, intent-aligned: a local drive-market diner gets a Tuesday offer, opens, clicks and books a table",
         df[fnb & trt & (df.send_day_of_week == "Tuesday") & (df.guest_segment == "Local_Drive_Market_Guest") & (df.converted == 1) & (df.clicked == 1) & (df.contacts_last_30d < FATIGUE_CONTACTS)]),
        ("F&B and Spa, fatigue: an over-mailed local guest (8+ emails in 30 days) unsubscribes - the 'sleeping dog' the fatigue guardrail watches for",
         df[fnb & trt & (df.contacts_last_30d >= 8) & (df.unsubscribed == 1) & (df.y0_unsub == 0)]),
        ("Booking recovery, trigger: a high-intent cart abandoner gets an email 15 minutes after abandoning, opens within minutes and books",
         df[trg & trt & (df.trigger_lag_minutes == 15) & (df.converted == 1) & (df.clicked == 1) & (df.cart_value_usd > 0) & (df.contacts_last_30d < FATIGUE_CONTACTS)]),
        ("Booking recovery, Thursday batch: the abandoner's recovery email goes out days later; no booking - a trigger would have recovered it",
         df[trg & ctl & (df.converted == 0) & (df.y1_conv == 1) & (df.hours_to_next_batch >= 48)]),
    ]
    return [(lbl, pool.sample(1, random_state=rs).iloc[0]) for lbl, pool in picks]


def _cell_of(df: pd.DataFrame, r: pd.Series) -> pd.DataFrame:
    """The population cell the email belongs to: same stream, same arm, and for treated emails the same send day (or trigger lag)."""
    d = df[(df.campaign_stream == r.campaign_stream) & (df[ARM] == r[ARM])]
    if int(r[ARM]) == 1:
        d = d[d.trigger_lag_minutes == r.trigger_lag_minutes] if r.campaign_stream == T else d[d.send_day_of_week == r.send_day_of_week]
    return d


def journey_steps(df: pd.DataFrame, r: pd.Series, S: dict | None = None) -> list[dict]:
    """Stage-by-stage trace of one email with the population rate of its cell at each stage.  Green = healthy / reached, red = no outcome,
    unsubscribe or a misaligned send, grey = not applicable."""
    st = _state()
    stream, treated = r.campaign_stream, int(r[ARM]) == 1
    row = r.to_frame().T.infer_objects()
    cell = _cell_of(df, r)
    stream_ctl = df[(df.campaign_stream == stream) & (df[ARM] == 0)]
    opened, clicked, conv, unsub = bool(r.opened), bool(r.clicked), bool(r.converted), bool(r.unsubscribed)
    hc = HC.assign_guest(st["clusters"], row)
    hidx = int(st["clusters"]["horizon"].predict(row)[0][0])
    cl_share = float((st["clusters"]["horizon"].predict(cell.sample(min(len(cell), 4000), random_state=1))[0] == hidx).mean())
    up = SV.predict_uplift(st["bundle"], row)
    when = f"{r.send_day_of_week} {int(r.send_hour_local):02d}:00 ({r.send_daypart})"
    heat = S["send_window_scorer"]["heatmaps"].get(stream) if S else None
    n_cell = len(cell)

    # send plan --------------------------------------------------------------------------------------------------
    if stream != T:
        surf = SW.predict_surface(st["scorer"], row, stream)
        ctor_slot = np.array(heat["ctor"], float).reshape(-1) if heat else None
        best, op, ct = _best_slot(surf, ctor_slot)
        used = int(r.slot_id)
        plan_ok = bool(op[used] * ct[used] >= 0.9 * op[best] * ct[best])
        plan = (f"model's best slot for this guest (highest expected open x CTOR): {D.slot_name(best)} (open {_pc(op[best], 1)}, CTOR {_pc(ct[best], 1)}); this email: {D.slot_name(used)} "
                f"(open {_pc(op[used], 1)}, CTOR {_pc(ct[used], 1)}); the uniform batch would use Thu Morning (open {_pc(op[D.CONTROL_SLOT], 1)}, CTOR {_pc(ct[D.CONTROL_SLOT], 1)})")
        plan_pop = f"cell: expected open (model) {_pc(float(SW.predict_surface(st['scorer'], cell.sample(min(n_cell, 3000), random_state=2), stream)['open'][:, used].mean()), 1)}, observed {_pc(cell.opened.mean(), 1)}"
        plan_short = f"{D.slot_name(used)} (best {D.slot_name(best)})"
    else:
        band = _band_of(r.decision_horizon_days)
        rec = S["survival"]["abandonment_recovery"]["bands"][band]["recommended_lag_model"] if S else 15
        if treated:
            plan_ok = int(r.trigger_lag_minutes) == rec
            plan = f"hazard-lag model recommends a {rec}-minute trigger for a {band}-horizon guest ({int(r.decision_horizon_days)} days); sent {int(r.trigger_lag_minutes)} minutes after abandonment"
            plan_short = f"trigger at {int(r.trigger_lag_minutes)} min"
        else:
            plan_ok = False
            plan = (f"hazard-lag model recommends a {rec}-minute trigger; instead the recovery email waits for the next Thursday 10:00 batch, {r.hours_to_next_batch:.0f} hours "
                    f"({r.hours_to_next_batch / 24:.1f} days) after abandonment")
            plan_short = f"batch, +{r.hours_to_next_batch:.0f} h"
        plan_pop = f"cell: median abandonment-to-send gap {cell.abandon_to_send_hours.median() * (60 if treated else 1):.0f} {'min' if treated else 'h'}"

    # time to open -------------------------------------------------------------------------------------------------
    d_cell = _open_decay(cell)
    if opened:
        tto = f"opened {r.hours_to_open * 60:.0f} minutes after delivery" if r.hours_to_open < 2 else f"opened {r.hours_to_open:.1f} hours after delivery"
        tto_ok = True
    else:
        tto, tto_ok = "never opened within the 72-hour window", False
    night = int(r.send_hour_local) >= 21 or int(r.send_hour_local) <= 5
    deliver = f"delivered {when}" + (" - a night send waits in the inbox until morning" if night and treated else "")

    # revenue --------------------------------------------------------------------------------------------------------------
    rev = (f"booking value ${r.revenue_usd:,.2f} (this email's revenue-per-email contribution; the cell averages ${cell.revenue_usd.mean():,.2f})" if conv
           else f"no booking, $0 (the cell averages ${cell.revenue_usd.mean():,.2f} per email; the Thursday batch of this stream ${stream_ctl.revenue_usd.mean():,.2f})")
    cf_conv = f"batch {'books' if r.y0_conv == 1 else 'no booking'} / STO {'books' if r.y1_conv == 1 else 'no booking'}"
    steps = [
        ("Guest & campaign", True,
         f"{SN[stream]} email #{int(r.guest_id)} to a {r.guest_segment.replace('_', ' ')} ({r.distance_to_resort_miles:.0f} miles away, decision horizon {int(r.decision_horizon_days)} days); "
         + (("intent-aligned: " + (f"event trigger {int(r.trigger_lag_minutes)} min after abandonment" if stream == T else f"randomised slot {when}")) if treated else "control: the uniform Thursday 10:00 batch"),
         f"{n_cell:,} emails in this cell", "aligned" if treated else "Thursday batch"),
        ("CRM profile", bool(r.contacts_last_30d < FATIGUE_CONTACTS),
         f"historical open {_pc(r.historical_open_rate, 1)}, CTOR {_pc(r.historical_ctor, 1)}, pre-campaign RPE ${r.pre_campaign_rpe_usd:.2f}, {int(r.contacts_last_30d)} emails in 30 days"
         + (" (over-mailed)" if r.contacts_last_30d >= FATIGUE_CONTACTS else "") + f", usually opens {hc['guest_history_day']} {hc['guest_history_daypart'].lower()}" + (f", cart ${r.cart_value_usd:,.0f}" if r.cart_value_usd > 0 else ""),
         f"cell median: open {_pc(cell.historical_open_rate.median(), 1)}, {cell.contacts_last_30d.median():.0f} emails / 30 d", f"{int(r.contacts_last_30d)} emails / 30 d"),
        ("Horizon cluster (Stage 1)", True, f"{hc['label']} ({hc['decision_horizon_class']}); timing cluster: {hc.get('timing_label', 'n/a')}",
         f"{cl_share:.0%} of this cell sits in the same horizon cluster", hc["decision_horizon_class"]),
        ("Send plan (Stages 1, 4)", plan_ok, plan, plan_pop, plan_short),
        ("Delivery & time to open (Stage 5)", tto_ok, f"{deliver}; {tto}",
         f"cell: median {d_cell['median_h']:.1f} h to open; {d_cell['w1']:.0%} of opens within 1 h, {d_cell['w24']:.0%} within 24 h", (f"{r.hours_to_open * 60:.0f} min" if opened and r.hours_to_open < 2 else (f"{r.hours_to_open:.1f} h" if opened else "never"))),
        ("Opened", opened, "opened the email" if opened else "did not open", f"open rate {_pc(cell.opened.mean(), 1)} in this cell (Thursday batch {_pc(stream_ctl.opened.mean(), 1)})", "yes" if opened else "no"),
        ("Clicked", clicked, "clicked through" if clicked else ("did not click" if opened else "not reached (never opened)"),
         f"CTOR {_pc(cell.clicked.sum() / max(cell.opened.sum(), 1), 1)} in this cell (Thursday batch {_pc(stream_ctl.clicked.sum() / max(stream_ctl.opened.sum(), 1), 1)})", "yes" if clicked else ("no" if opened else "n/a")),
        ("Booked (conversion)", conv, (f"booked within 7 days of the open, {r.hours_to_convert:.0f} hours after delivery" if conv else "no booking within 7 days of the open"),
         f"conversion {_pc(cell.converted.mean())} in this cell (Thursday batch {_pc(stream_ctl.converted.mean())})", "yes" if conv else "no"),
        ("Unsubscribe guardrail", not unsub, "UNSUBSCRIBED" if unsub else "stayed on the list", f"{_pc(cell.unsubscribed.mean(), 3)} unsubscribe in this cell (Thursday batch {_pc(stream_ctl.unsubscribed.mean(), 3)})", "unsubscribed" if unsub else "stayed"),
        ("Causal uplift (Stage 6)", bool(up["net_value_usd"] > 0 and up["action"] == "STO_send"),
         f"serving model: STO uplift {_usd(up['cate_rpe'])} on RPE, unsubscribe uplift {100 * up['cate_unsub']:+.2f} pts, net value {_usd(up['net_value_usd'])} -> {up['action']} "
         f"(band {_usd(up['interval']['net_value_usd'][0])} to {_usd(up['interval']['net_value_usd'][1])}; the model estimates the AVERAGE randomised-policy effect, not a specific slot)",
         f"cell mean predicted uplift {_usd(float(SV.predict_uplift_batch(st['bundle'], cell.sample(min(n_cell, 3000), random_state=3)).cate_rpe.mean()))}; true cell mean {_usd(float(cell.cate_rpe_true.mean()))}",
         f"{_usd(up['cate_rpe'])}, {up['action']}"),
        ("Revenue (RPE)", conv, rev, f"RPE {_usd(cell.revenue_usd.mean())} in this cell vs {_usd(stream_ctl.revenue_usd.mean())} for the Thursday batch", _usd(r.revenue_usd)),
        ("Ground truth (simulation)", bool(r.rpe1_true > r.rpe0_true),
         f"expected RPE under the batch {_usd(r.rpe0_true)} vs under this STO slot {_usd(r.rpe1_true)} vs the best action for this guest {_usd(r.best_rpe_true)} ({D.arm_name(int(r.best_arm_true))}); "
         f"counterfactual outcomes: {cf_conv}; unsubscribe batch {'yes' if r.y0_unsub == 1 else 'no'} / STO {'yes' if r.y1_unsub == 1 else 'no'}",
         f"cell mean true effect {_usd(float((cell.rpe1_true - cell.rpe0_true).mean()))} per email", f"{_usd(r.rpe1_true - r.rpe0_true)} per email"),
    ]
    return [{"step": s, "ok": (None if ok is None else bool(ok)), "detail": d, "population": p, "short": sh} for s, ok, d, p, sh in steps]


# ---------------------------------------------------------------------------------------------------------------
# diagram builders (Streamlit Graphviz and README Mermaid)
# ---------------------------------------------------------------------------------------------------------------
_FILL = {True: "#c7f0d2", False: "#f8c9c9", None: "#e5e7eb"}
_MM = {True: "ok", False: "bad", None: "na"}


def _rows(n: int, per_row: int) -> list[list[int]]:
    return [list(range(i, min(i + per_row, n))) for i in range(0, n, per_row)]


def dot_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    """Graphviz snake: rows of `per_row` boxes, alternating direction, so the chain stays legible at page width."""
    d = ['digraph G { rankdir=TB; nodesep=0.22; ranksep=0.5; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10, width=1.65, margin="0.07,0.05"]; edge [color="#98a2b3"];']
    for i, (lbl, ok) in enumerate(nodes):
        d.append(f'n{i} [label="{lbl}", fillcolor="{_FILL[ok]}"];')
    rows = _rows(len(nodes), per_row)
    for r, idx in enumerate(rows):
        d.append("{ rank=same; " + "; ".join(f"n{i}" for i in idx) + " }")
        for a, b in zip(idx, idx[1:]):
            d.append(f"n{a} -> n{b};" if r % 2 == 0 else f"n{b} -> n{a} [dir=back];")
        if r:
            d.append(f"n{rows[r - 1][-1]} -> n{idx[0]};")
    return "\n".join(d + ["}"])


def mermaid_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    """Mermaid: rows of `per_row` boxes (left to right) stacked top to bottom; green = healthy, red = miss, grey = n/a.
    Labels use a newline for the line break; `<`, `>` and `&` are escaped so they cannot be read as HTML."""
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(chr(34), "'").replace(chr(10), "<br/>")   # noqa: E731
    lines = ["```mermaid", "flowchart TB"]
    rows = _rows(len(nodes), per_row)
    for r, idx in enumerate(rows):
        lines += [f'  subgraph row{r}[" "]', "    direction LR"]
        for i in idx:
            lines.append(f'    n{i}["{esc(nodes[i][0])}"]:::{_MM[nodes[i][1]]}')
        lines += [f"    n{a} --> n{b}" for a, b in zip(idx, idx[1:])] + ["  end"]
    lines += [f"  row{r} --> row{r + 1}" for r in range(len(rows) - 1)]
    lines += [f"  style row{r} fill:none,stroke:none" for r in range(len(rows))]
    lines += ["  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20", "  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b",
              "  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937", "```"]
    return "\n".join(lines)
