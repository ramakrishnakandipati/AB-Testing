"""Stage 2a - fixed-horizon frequentist tests per stream (Leisure, F&B, Trigger).

For every stream the treated arm is compared with the uniform Thursday-10:00 control twice: the aligned PEAK cell
(`metrics.peak_mask`: Leisure Wednesday, F&B Tue + Wed, trigger lag <= 1 h) and ALL treated rows (a randomised mix of slots / lags).
Metrics: open rate (two-proportion z, Wilson CIs), CTOR = clicks / opens as a RATIO metric (delta-method variance of
R = sum(click) / sum(open) from the per-email variances and covariance of numerator and denominator), conversion rate, unsubscribe
rate (z and a CI on the relative reduction) and RPE (Welch t plus a GPU bootstrap percentile CI).

Result dict
  alpha, n_resamples
  streams[stream]
      n                     {control, treated_all, peak}
      comparisons[peak | all_treated]
          n_control, n_treated
          metrics           open_rate | ctor | conversion_rate | unsub_rate | rpe -> rates / CIs / z / p (two-sided and one-sided)
      claims                headline-claim checks (Leisure Wed vs Thu; F&B CTOR > 12 %; trigger multiples) with CIs and p-values
      by_lag (trigger only) descriptive per-lag table
  pooled_unsub_claim        "unsubscribe falls 58 % in the aligned cells": mix-adjusted reduction, delta / bootstrap CI
  cross_stream              trigger fast arm vs the best scheduled cell
  notes                     plain-language caveats (what is weaker than the headline)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status  # noqa: E402

log = get_logger("frequentist.hypothesis_tests")
ARM = M.ARM
MULTIPLE_THRESHOLDS = (3.3, 3.2)


# ---------------------------------------------------------------------------------------------------------------
# building blocks (re-usable by the API and the other stage modules)
# ---------------------------------------------------------------------------------------------------------------
def fieller_ratio_ci(k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05) -> tuple[float, float]:
    """Fieller confidence interval for p1 / p0 (independent binomials).  (nan, nan) when the interval is unbounded."""
    p1, p0 = k1 / n1, k0 / n0
    v1, v0 = p1 * (1 - p1) / n1, p0 * (1 - p0) / n0
    z2 = stats.norm.ppf(1 - alpha / 2) ** 2
    a, b, c = p0 ** 2 - z2 * v0, -2 * p1 * p0, p1 ** 2 - z2 * v1
    disc = b * b - 4 * a * c
    if a <= 0 or disc < 0:
        return float("nan"), float("nan")
    r = np.sqrt(disc)
    return float((-b - r) / (2 * a)), float((-b + r) / (2 * a))


def prop_test(k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05) -> dict:
    """Treated (k1 / n1) vs control (k0 / n0): Wilson CIs per arm, difference with Wald CI, pooled z, one- and two-sided p,
    relative lift with delta and Fieller CIs, and the relative reduction (1 - ratio) with its CI."""
    zc = float(stats.norm.ppf(1 - alpha / 2))
    p1, p0 = k1 / n1, k0 / n0
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))
    pp = (k1 + k0) / (n1 + n0)
    se_pool = float(np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0)))
    z = (p1 - p0) / se_pool if se_pool > 0 else float("nan")
    out = {"control": {"k": int(k0), "n": int(n0), "rate": p0, "ci_wilson": list(M.wilson_ci(int(k0), int(n0), zc))},
           "treated": {"k": int(k1), "n": int(n1), "rate": p1, "ci_wilson": list(M.wilson_ci(int(k1), int(n1), zc))},
           "diff": p1 - p0, "diff_ci": [p1 - p0 - zc * se, p1 - p0 + zc * se], "z": float(z),
           "p_value": float(2 * stats.norm.sf(abs(z))), "p_one_sided_greater": float(stats.norm.sf(z)),
           "p_one_sided_less": float(stats.norm.cdf(z))}
    if k1 > 0 and k0 > 0:
        ratio = p1 / p0
        se_log = float(np.sqrt((1 - p1) / k1 + (1 - p0) / k0))
        d_lo, d_hi = ratio * np.exp(-zc * se_log), ratio * np.exp(zc * se_log)
        f_lo, f_hi = fieller_ratio_ci(k1, n1, k0, n0, alpha)
        out.update({"ratio": ratio, "ratio_ci_delta": [float(d_lo), float(d_hi)], "ratio_ci_fieller": [f_lo, f_hi],
                    "rel_lift": ratio - 1, "rel_lift_ci_delta": [float(d_lo - 1), float(d_hi - 1)],
                    "rel_lift_ci_fieller": [f_lo - 1, f_hi - 1], "se_log_ratio": se_log,
                    "reduction": 1 - ratio, "reduction_ci_delta": [float(1 - d_hi), float(1 - d_lo)],
                    "reduction_ci_fieller": [1 - f_hi, 1 - f_lo]})
    return out


def ratio_estimate(num: np.ndarray, den: np.ndarray, alpha: float = 0.05) -> dict:
    """Ratio-of-sums estimator R = sum(num) / sum(den) over n emails with the delta-method variance
    Var(R) = [s_yy - 2 R s_xy + R^2 s_xx] / (n * xbar^2)   (y = num, x = den, per-email variances and covariance)."""
    y, x = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    n = len(y)
    xbar = x.mean()
    R = y.sum() / x.sum()
    syy, sxx = y.var(ddof=1), x.var(ddof=1)
    sxy = float(np.cov(y, x, ddof=1)[0, 1])
    var = (syy - 2 * R * sxy + R * R * sxx) / (n * xbar ** 2)
    se = float(np.sqrt(max(var, 0.0)))
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"n_emails": int(n), "sum_num": float(y.sum()), "sum_den": float(x.sum()), "ratio": float(R), "var": float(var), "se": se,
            "ci": [float(R - zc * se), float(R + zc * se)], "s_yy": float(syy), "s_xx": float(sxx), "s_xy": sxy,
            "corr_num_den": float(sxy / np.sqrt(syy * sxx)) if syy > 0 and sxx > 0 else float("nan")}


def ratio_metric_test(y1: np.ndarray, x1: np.ndarray, y0: np.ndarray, x0: np.ndarray, alpha: float = 0.05) -> dict:
    """Treated vs control on a ratio metric (CTOR = clicks / opens): z-test of the difference, CI for the difference and for the
    relative lift (delta method on log R1 / R0)."""
    e1, e0 = ratio_estimate(y1, x1, alpha), ratio_estimate(y0, x0, alpha)
    zc = stats.norm.ppf(1 - alpha / 2)
    d = e1["ratio"] - e0["ratio"]
    se = float(np.sqrt(e1["var"] + e0["var"]))
    z = d / se if se > 0 else float("nan")
    out = {"control": e0, "treated": e1, "diff": d, "diff_se": se, "diff_ci": [d - zc * se, d + zc * se], "z": float(z),
           "p_value": float(2 * stats.norm.sf(abs(z))), "p_one_sided_greater": float(stats.norm.sf(z)),
           "p_one_sided_less": float(stats.norm.cdf(z))}
    if e1["ratio"] > 0 and e0["ratio"] > 0:
        se_log = float(np.sqrt(e1["var"] / e1["ratio"] ** 2 + e0["var"] / e0["ratio"] ** 2))
        ratio = e1["ratio"] / e0["ratio"]
        out.update({"ratio": ratio, "rel_lift": ratio - 1, "se_log_ratio": se_log,
                    "rel_lift_ci": [float(ratio * np.exp(-zc * se_log) - 1), float(ratio * np.exp(zc * se_log) - 1)]})
    return out


def ratio_vs_threshold(est: dict, thr: float, alpha: float = 0.05) -> dict:
    """H0: ratio <= thr (delta-method z) - used for the 'F&B CTOR above 12 %' claim."""
    z = (est["ratio"] - thr) / est["se"] if est["se"] > 0 else float("nan")
    return {"ratio": est["ratio"], "se": est["se"], "ci_two_sided": est["ci"], "threshold": thr,
            "lower_bound_one_sided_95": float(est["ratio"] - stats.norm.ppf(0.95) * est["se"]), "z": float(z),
            "p_one_sided_gt_threshold": float(stats.norm.sf(z)),
            "lower_bound_exceeds_threshold": bool(est["ratio"] - stats.norm.ppf(1 - alpha) * est["se"] > thr),
            "n_opens": int(est["sum_den"]), "n_clicks": int(est["sum_num"])}


def welch(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    """Welch t-test, treated `a` minus control `b`, with Satterthwaite-df CI and one-sided p (a > b)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d = a.mean() - b.mean()
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = d / se
    tc = stats.t.ppf(1 - alpha / 2, df)
    return {"mean_treated": float(a.mean()), "mean_control": float(b.mean()), "diff": float(d), "se": float(se), "df": float(df),
            "diff_ci": [float(d - tc * se), float(d + tc * se)], "t": float(t), "p_value": float(2 * stats.t.sf(abs(t), df)),
            "p_one_sided_greater": float(stats.t.sf(t, df)), "sd_treated": float(a.std(ddof=1)), "sd_control": float(b.std(ddof=1))}


class Bootstrap:
    """GPU nonparametric bootstrap of arm means; each (key) is resampled once and cached so that every comparison that
    involves the same arm re-uses the same resamples (arms are resampled independently of each other)."""

    def __init__(self, n_boot: int, seed: int, chunk: int = 500):
        self.dev = get_device()
        self.n_boot, self.chunk = int(n_boot), chunk
        self.gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.cache: dict = {}

    def means(self, key, x: np.ndarray) -> torch.Tensor:
        if key not in self.cache:
            xt = torch.as_tensor(np.asarray(x, dtype=np.float64), device=self.dev)
            n = len(xt)
            out = []
            for i in range(0, self.n_boot, self.chunk):
                b = min(self.chunk, self.n_boot - i)
                idx = torch.randint(0, n, (b, n), generator=self.gen, device=self.dev)
                out.append(xt[idx].mean(1))
            self.cache[key] = torch.cat(out)
        return self.cache[key]

    def pct(self, v: torch.Tensor, alpha: float = 0.05) -> list[float]:
        q = torch.quantile(v[torch.isfinite(v)], torch.tensor([alpha / 2, 0.5, 1 - alpha / 2], device=v.device, dtype=v.dtype)).cpu().numpy()
        return [float(q[0]), float(q[1]), float(q[2])]


def _mean_var_log(x: np.ndarray) -> tuple[float, float]:
    """(mean, variance of log(mean)) for the delta method on a ratio of means."""
    m = float(np.mean(x))
    return m, float(np.var(x, ddof=1) / (len(x) * m * m)) if m > 0 else float("nan")


def multiple_block(boot: Bootstrap, key_a: str, df_a: pd.DataFrame, key_b: str, df_b: pd.DataFrame, col: str, alpha: float,
                   thresholds: tuple = MULTIPLE_THRESHOLDS) -> dict:
    """Multiple A / B of the arm means of `col`: point estimate, bootstrap percentile CI, delta-method CI, the bootstrap share of
    resamples above each threshold and the one-sided delta-method p-value for H0: multiple <= threshold."""
    xa, xb = df_a[col].to_numpy(dtype=np.float64), df_b[col].to_numpy(dtype=np.float64)
    ma, va = _mean_var_log(xa)
    mb, vb = _mean_var_log(xb)
    point = ma / mb
    se_log = float(np.sqrt(va + vb))
    zc = stats.norm.ppf(1 - alpha / 2)
    ratio = boot.means((key_a, col), xa) / boot.means((key_b, col), xb)
    lo, med, hi = boot.pct(ratio, alpha)
    return {"mean_a": ma, "mean_b": mb, "multiple": point, "ci_bootstrap": [lo, hi], "bootstrap_median": med,
            "ci_delta": [float(point * np.exp(-zc * se_log)), float(point * np.exp(zc * se_log))], "se_log": se_log,
            "bootstrap_share_gt": {str(t): float((ratio > t).double().mean()) for t in thresholds},
            "p_one_sided_le": {str(t): float(stats.norm.sf((np.log(point) - np.log(t)) / se_log)) for t in thresholds},
            "ci_contains": {str(t): bool(lo <= t <= hi) for t in thresholds}}


# ---------------------------------------------------------------------------------------------------------------
# one comparison (treated cell vs control rows)
# ---------------------------------------------------------------------------------------------------------------
def comparison_block(t: pd.DataFrame, c: pd.DataFrame, boot: Bootstrap, key: str, alpha: float) -> dict:
    kc = lambda d, col: (int(d[col].sum()), len(d))                                            # noqa: E731
    k1, n1 = kc(t, "opened")
    k0, n0 = kc(c, "opened")
    m = {"open_rate": prop_test(k1, n1, k0, n0, alpha),
         "ctor": ratio_metric_test(t.clicked.to_numpy(), t.opened.to_numpy(), c.clicked.to_numpy(), c.opened.to_numpy(), alpha),
         "conversion_rate": prop_test(*kc(t, "converted"), *kc(c, "converted"), alpha),
         "unsub_rate": prop_test(*kc(t, "unsubscribed"), *kc(c, "unsubscribed"), alpha)}
    rpe = welch(t.revenue_usd.to_numpy(), c.revenue_usd.to_numpy(), alpha)
    bt, bc = boot.means((key, "revenue_usd"), t.revenue_usd.to_numpy()), boot.means(("control:" + key.split(":")[0], "revenue_usd"),
                                                                                    c.revenue_usd.to_numpy())
    lo, _, hi = boot.pct(bt - bc, alpha)
    rl, _, rh = boot.pct(bt / bc - 1, alpha)
    rpe.update({"diff_ci_bootstrap": [lo, hi], "rel_lift": rpe["mean_treated"] / rpe["mean_control"] - 1, "rel_lift_ci_bootstrap": [rl, rh],
                "n_resamples": boot.n_boot})
    m["rpe"] = rpe
    return {"n_control": int(len(c)), "n_treated": int(len(t)), "metrics": m}


# ---------------------------------------------------------------------------------------------------------------
# headline claims per stream
# ---------------------------------------------------------------------------------------------------------------
def _within_ci(val: float, ci: list[float]) -> bool:
    return bool(ci[0] <= val <= ci[1])


def _leisure_claims(cmp: dict, cfg: dict) -> dict:
    bc = cfg["benchmark_claims"]
    m = cmp["metrics"]
    op, ct = m["open_rate"], m["ctor"]
    return {
        "wednesday_open": {"rate": op["treated"]["rate"], "ci": op["treated"]["ci_wilson"], "claim": bc["leisure_wed_open"],
                           "ci_contains_claim": _within_ci(bc["leisure_wed_open"], op["treated"]["ci_wilson"]), "n": op["treated"]["n"]},
        "wednesday_ctor": {"rate": ct["treated"]["ratio"], "ci": ct["treated"]["ci"], "claim": bc["leisure_wed_ctor"],
                           "ci_contains_claim": _within_ci(bc["leisure_wed_ctor"], ct["treated"]["ci"]), "n_opens": ct["treated"]["sum_den"]},
        "thursday_open": {"rate": op["control"]["rate"], "ci": op["control"]["ci_wilson"], "claim": bc["leisure_thu_open"],
                          "ci_contains_claim": _within_ci(bc["leisure_thu_open"], op["control"]["ci_wilson"]), "n": op["control"]["n"]},
        "thursday_ctor": {"rate": ct["control"]["ratio"], "ci": ct["control"]["ci"], "claim": bc["leisure_thu_ctor"],
                          "ci_contains_claim": _within_ci(bc["leisure_thu_ctor"], ct["control"]["ci"]), "n_opens": ct["control"]["sum_den"]},
        "open_wed_gt_thu": {"diff": op["diff"], "diff_ci": op["diff_ci"], "rel_lift": op["rel_lift"], "rel_lift_ci": op["rel_lift_ci_delta"],
                            "p_one_sided": op["p_one_sided_greater"]},
        "ctor_wed_gt_thu": {"diff": ct["diff"], "diff_ci": ct["diff_ci"], "rel_lift": ct["rel_lift"], "rel_lift_ci": ct["rel_lift_ci"],
                            "p_one_sided": ct["p_one_sided_greater"]},
    }


def _fnb_claims(d: pd.DataFrame, peak: pd.DataFrame, ctrl: pd.DataFrame, cmp: dict, cfg: dict, alpha: float) -> dict:
    thr = cfg["benchmark_claims"]["fnb_ctor_min"]
    out: dict = {"ctor_threshold": thr}
    cells = {"Tuesday": peak[peak.send_day_of_week == "Tuesday"], "Wednesday": peak[peak.send_day_of_week == "Wednesday"], "Tue_Wed_pooled": peak}
    for name, cell in cells.items():
        est = ratio_estimate(cell.clicked.to_numpy(), cell.opened.to_numpy(), alpha)
        blk = ratio_vs_threshold(est, thr, alpha)
        base = ratio_estimate(ctrl.clicked.to_numpy(), ctrl.opened.to_numpy(), alpha)
        lift = ratio_metric_test(cell.clicked.to_numpy(), cell.opened.to_numpy(), ctrl.clicked.to_numpy(), ctrl.opened.to_numpy(), alpha)
        blk["vs_control_ctor"] = {"control_ctor": base["ratio"], "control_ci": base["ci"], "diff": lift["diff"], "diff_ci": lift["diff_ci"],
                                  "rel_lift": lift.get("rel_lift"), "rel_lift_ci": lift.get("rel_lift_ci"),
                                  "p_one_sided": lift["p_one_sided_greater"]}
        blk["n_sends"] = int(len(cell))
        out[name] = blk
    out["peak_ctor_lift_vs_control"] = {"control_target": cfg["targets"][D.FNB]["control"]["ctor"], **out["Tue_Wed_pooled"]["vs_control_ctor"]}
    return out


def _trigger_claims(d: pd.DataFrame, boot: Bootstrap, cfg: dict, alpha: float) -> dict:
    ctrl = d[d[ARM] == 0]
    fast = d[(d[ARM] == 1) & d.trigger_lag_minutes.isin(cfg["fast_lags_min"])]
    bc = cfg["benchmark_claims"]
    rpe_ci = boot.pct(boot.means(("trigger_fast", "revenue_usd"), fast.revenue_usd.to_numpy()), alpha)
    return {"fast_arm_n": int(len(fast)),
            "open": {**_rate_with_claim(fast.opened, bc["trigger_open"], alpha)},
            "conversion": {**_rate_with_claim(fast.converted, bc["trigger_conv"], alpha)},
            "ctor": {"rate": float(fast.clicked.sum() / fast.opened.sum()), **{k: v for k, v in ratio_estimate(
                fast.clicked.to_numpy(), fast.opened.to_numpy(), alpha).items() if k == "ci"}, "claim": cfg["targets"][D.TRIGGER]["peak"]["ctor"]},
            "rpe": {"mean": float(fast.revenue_usd.mean()), "claim": cfg["targets"][D.TRIGGER]["peak"]["rpe"],
                    "ci_bootstrap": [rpe_ci[0], rpe_ci[2]]},
            "fast_fraction_of_treated": float(len(fast) / (d[ARM] == 1).sum())}


def _rate_with_claim(s: pd.Series, claim: float, alpha: float) -> dict:
    k, n = int(s.sum()), len(s)
    ci = list(M.wilson_ci(k, n, stats.norm.ppf(1 - alpha / 2)))
    return {"rate": k / n, "ci": ci, "claim": claim, "ci_contains_claim": _within_ci(claim, ci), "n": n}


def pooled_unsub_claim(df: pd.DataFrame, cfg: dict, boot: Bootstrap, alpha: float) -> dict:
    """'Unsubscribe falls 58 % in the aligned cells': the aligned peak cells of all streams vs their Thursday-batch controls,
    each control stream re-weighted to the peak cell's stream mix (`metrics.pooled_unsub_reduction`).  CI: delta method on
    log(rate_peak / rate_control) with stratified variances, and a parametric (binomial) GPU bootstrap of the same statistic."""
    base = M.pooled_unsub_reduction(df, cfg)
    strata = []
    for s in D.STREAMS:
        p, c = df[M.peak_mask(df, s, cfg)], df[M.control_mask(df, s)]
        strata.append({"stream": s, "n_peak": len(p), "k_peak": int(p.unsubscribed.sum()), "n_control": len(c), "k_control": int(c.unsubscribed.sum())})
    npk = np.array([x["n_peak"] for x in strata], dtype=float)
    w = npk / npk.sum()
    pp = np.array([x["k_peak"] / x["n_peak"] for x in strata])
    pc = np.array([x["k_control"] / x["n_control"] for x in strata])
    rp, rc = float((w * pp).sum()), float((w * pc).sum())
    var_p = float((w ** 2 * pp * (1 - pp) / npk).sum())
    var_c = float((w ** 2 * pc * (1 - pc) / np.array([x["n_control"] for x in strata])).sum())
    se_log = float(np.sqrt(var_p / rp ** 2 + var_c / rc ** 2))
    zc = stats.norm.ppf(1 - alpha / 2)
    red = 1 - rp / rc
    ci_delta = [float(1 - (rp / rc) * np.exp(zc * se_log)), float(1 - (rp / rc) * np.exp(-zc * se_log))]
    dev = boot.dev
    g = boot.gen
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)                    # noqa: E731
    npeak_t, ncon_t = t(npk), t([x["n_control"] for x in strata])
    kp = torch.binomial(npeak_t.expand(boot.n_boot, -1).contiguous(), t(pp).expand(boot.n_boot, -1).contiguous(), generator=g)
    kc = torch.binomial(ncon_t.expand(boot.n_boot, -1).contiguous(), t(pc).expand(boot.n_boot, -1).contiguous(), generator=g)
    wt = t(w)
    red_b = 1 - ((kp / npeak_t) @ wt) / ((kc / ncon_t) @ wt)
    q = torch.quantile(red_b, torch.tensor([alpha / 2, 0.5, 1 - alpha / 2], device=dev, dtype=torch.float64)).cpu().numpy()
    claim = cfg["unsub"]["reduction"]
    return {"claim": claim, "control_rate": rc, "peak_rate": rp, "reduction": red, "reduction_check_vs_metrics": base["reduction"],
            "ci_delta": ci_delta, "ci_bootstrap": [float(q[0]), float(q[2])], "se_log_ratio": se_log,
            "ci_contains_claim": _within_ci(claim, ci_delta), "p_one_sided_reduction_gt_0": float(stats.norm.sf(np.log(rc / rp) / se_log)),
            "p_one_sided_reduction_ge_claim": float(stats.norm.cdf((np.log(rp / rc) - np.log(1 - claim)) / se_log)),
            "bootstrap_share_ge_claim": float((red_b >= claim).double().mean()), "n_unsub_peak": int(sum(x["k_peak"] for x in strata)),
            "n_peak": int(npk.sum()), "strata": strata,
            "note": "peak cells = Leisure Wednesday, F&B Tue + Wed, trigger lag <= 1h; control strata re-weighted to the peak mix"}


# ---------------------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------------------
def _rename_arms(r: dict) -> dict:
    """Relabel a treated-vs-control result as trigger-fast vs best-scheduled-cell."""
    r = dict(r)
    r["best_scheduled"], r["trigger_fast"] = r.pop("control"), r.pop("treated")
    return r


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Fixed-horizon tests for every stream, headline-claim checks and the pooled unsubscribe claim (see the module docstring)."""
    log_acceleration_status(__name__)
    alpha = cfg["experiment"]["alpha"]
    boot = Bootstrap(cfg["bootstrap"]["n_resamples"], cfg["experiment"]["seed"])
    res: dict = {"alpha": alpha, "n_resamples": boot.n_boot, "streams": {}, "notes": []}
    cells: dict = {}
    for s in D.STREAMS:
        d = df[df.campaign_stream == s]
        ctrl, treated = d[d[ARM] == 0], d[d[ARM] == 1]
        peak = df[M.peak_mask(df, s, cfg)]
        cells[s] = {"control": ctrl, "peak": peak, "treated": treated}
        comps = {"peak": comparison_block(peak, ctrl, boot, f"{s}:peak", alpha),
                 "all_treated": comparison_block(treated, ctrl, boot, f"{s}:all", alpha)}
        blk: dict = {"n": {"control": len(ctrl), "treated_all": len(treated), "peak": len(peak)}, "comparisons": comps}
        if s == D.LEISURE:
            blk["claims"] = _leisure_claims(comps["peak"], cfg)
        elif s == D.FNB:
            blk["claims"] = _fnb_claims(d, peak, ctrl, comps["peak"], cfg, alpha)
        else:
            blk["claims"] = _trigger_claims(d, boot, cfg, alpha)
            blk["by_lag"] = [{"lag_minutes": int(lag), "n": len(a), "open_rate": float(a.opened.mean()), "open_ci": list(M.wilson_ci(int(a.opened.sum()), len(a))),
                              "ctor": float(a.clicked.sum() / max(a.opened.sum(), 1)), "conversion_rate": float(a.converted.mean()),
                              "conversion_ci": list(M.wilson_ci(int(a.converted.sum()), len(a))), "rpe_usd": float(a.revenue_usd.mean()),
                              "unsub_rate": float(a.unsubscribed.mean())}
                             for lag, a in treated.groupby("trigger_lag_minutes")]
        res["streams"][s] = blk

    # trigger (lag <= 1h) multiples: vs its own Thursday batch and vs the Leisure-Wednesday cell ----------------------------
    tdf = df[df.campaign_stream == D.TRIGGER]
    fast = tdf[(tdf[ARM] == 1) & tdf.trigger_lag_minutes.isin(cfg["fast_lags_min"])]
    tctrl, lwed = cells[D.TRIGGER]["control"], cells[D.LEISURE]["peak"]
    tg = res["streams"][D.TRIGGER]["claims"]
    tg["vs_own_batch"] = {c: multiple_block(boot, "trigger_fast", fast, "trigger_control", tctrl, col, alpha)
                          for c, col in (("open", "opened"), ("conversion", "converted"), ("rpe", "revenue_usd"))}
    tg["vs_leisure_wednesday"] = {c: multiple_block(boot, "trigger_fast", fast, "leisure_peak", lwed, col, alpha)
                                  for c, col in (("conversion", "converted"), ("rpe", "revenue_usd"))}
    tg["brief_conversion_multiple"] = cfg["targets"][D.TRIGGER]["peak"]["conv"] / cfg["targets"][D.LEISURE]["peak"]["conv"]
    tg["brief_rpe_multiple"] = cfg["targets"][D.TRIGGER]["peak"]["rpe"] / cfg["targets"][D.LEISURE]["peak"]["rpe"]
    res["pooled_unsub_claim"] = pooled_unsub_claim(df, cfg, boot, alpha)

    # cross-stream: trigger fast arm vs the best scheduled cell (highest observed RPE among the scheduled peak cells) ----------
    sched = {s: cells[s]["peak"] for s in (D.LEISURE, D.FNB)}
    best = max(sched, key=lambda s: sched[s].revenue_usd.mean())
    res["cross_stream"] = {"best_scheduled_cell": best, "best_scheduled_rpe": float(sched[best].revenue_usd.mean()),
                           "trigger_fast_rpe": float(fast.revenue_usd.mean()),
                           "trigger_fast_vs_best": {c: multiple_block(boot, "trigger_fast", fast, f"{best}:peak", sched[best], col, alpha)
                                                    for c, col in (("open", "opened"), ("conversion", "converted"), ("rpe", "revenue_usd"))},
                           "trigger_fast_vs_best_ctor": _rename_arms(ratio_metric_test(fast.clicked.to_numpy(), fast.opened.to_numpy(),
                                                                                  sched[best].clicked.to_numpy(), sched[best].opened.to_numpy(), alpha))}

    # honest notes --------------------------------------------------------------------------------------------------------
    notes = res["notes"]
    cm, rm = tg["vs_leisure_wednesday"]["conversion"], tg["vs_leisure_wednesday"]["rpe"]
    notes.append(f"Trigger (lag<=1h) vs Leisure-Wednesday: conversion multiple {cm['multiple']:.2f}x (95% bootstrap CI {cm['ci_bootstrap'][0]:.2f}-{cm['ci_bootstrap'][1]:.2f}; "
                 f"bootstrap share > 3.3x = {cm['bootstrap_share_gt']['3.3']:.2f}), RPE multiple {rm['multiple']:.2f}x (CI {rm['ci_bootstrap'][0]:.2f}-{rm['ci_bootstrap'][1]:.2f}; "
                 f"share > 3.3x = {rm['bootstrap_share_gt']['3.3']:.2f}, share > 3.2x = {rm['bootstrap_share_gt']['3.2']:.2f}).")
    if rm["multiple"] <= 3.3 or cm["multiple"] <= 3.3:
        notes.append(f"The brief says the trigger is '>3.3x'; the realised RPE multiple ({rm['multiple']:.3f}x) and conversion multiple ({cm['multiple']:.3f}x) do NOT clear 3.3x, "
                     "and both CIs include 3.2x and 3.3x - '>3.3x' is not supported as a strict inequality (the multiples are statistically indistinguishable from 3.2-3.3x).")
    fn = res["streams"][D.FNB]["claims"]
    for nm in ("Tuesday", "Wednesday", "Tue_Wed_pooled"):
        b = fn[nm]
        if not b["lower_bound_exceeds_threshold"]:
            notes.append(f"F&B CTOR {nm}: {b['ratio']:.4f} (95% CI {b['ci_two_sided'][0]:.4f}-{b['ci_two_sided'][1]:.4f}), one-sided p vs 12% = {b['p_one_sided_gt_threshold']:.2f} - "
                         "the point estimate clears 12% but the lower bound does not, so '>12%' is not statistically established.")
    pu = res["pooled_unsub_claim"]
    notes.append(f"Pooled unsubscribe reduction {pu['reduction']:.3f} (95% delta CI {pu['ci_delta'][0]:.2f}-{pu['ci_delta'][1]:.2f}) rests on only {pu['n_unsub_peak']} peak-cell unsubscribes, so the CI is wide.")
    notes.append("All-treated vs control (a random mix of slots / lags) shows the smaller, un-targeted effect of the randomised policy; the peak-cell numbers are the "
                 "brief's pre-stated aligned windows. The data are SIMULATED and calibrated so those cells hit the brief's figures on the realised sample, so the intervals "
                 "describe sampling noise around the calibrated cells - they are not independent confirmation of the real-world claims.")
    return _jsonable(res)
