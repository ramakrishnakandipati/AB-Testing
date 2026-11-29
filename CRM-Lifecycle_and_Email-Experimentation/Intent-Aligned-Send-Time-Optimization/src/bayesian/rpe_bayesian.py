"""Stage 3a - Bayesian comparison of the aligned peak window (and all treated rows) with the Thursday-10:00 control, per stream.

Rates (open | emails, CTOR = clicks | opens, conversion | emails, unsubscribe | emails) get independent uniform Beta(1, 1) priors per arm;
`n_draws` posterior draws are taken on the GPU.  Revenue per email (RPE) uses a HURDLE-LOGNORMAL model:
    paying ~ Bernoulli(p), p ~ Beta(1, 1)              (a paying email = a booking attributed within 7 days of an open)
    log booking value | paying ~ N(mu, sigma^2)        conjugate Normal-Inverse-Gamma posterior,
    RPE = p * exp(mu + sigma^2 / 2)                     (mean of the hurdle-lognormal)
with a posterior-predictive check of the mean RPE (and the sd of revenue, the largest booking, the number of paying emails) against the data.
Reported per metric: posterior mean and 95% HDI of each arm, P(treated better), the difference with its HDI, the expected relative lift.
Trigger (lag <= 1h) vs the Leisure-Wednesday cell: posterior of the conversion and RPE MULTIPLES, P(multiple > 3.3), P(multiple > 3.2) and the HDI.

Result dict
  n_draws, prior{}, notes
  streams[stream][peak | all_treated]
      n_control, n_treated
      metrics   open_rate | ctor | conversion_rate | unsub_rate  -> {control{mean,hdi}, treated{mean,hdi}, diff{mean,hdi}, rel_lift{mean,median,hdi},
                               p_treatment_gt_control, p_treatment_better, curve{x, control, treatment}, [unsub: reduction{}, p_reduction_ge{}]}
                rpe -> {control{...}, treated{...} each with p_pay, mu_log, sigma_log, rpe mean / eti95 / hdi95, diff{}, rel_lift{}, multiple{},
                        p_treatment_gt_control, ppc{control, treated}, density{x, control, treated}}
  multiples[trigger_peak_vs_leisure_peak | trigger_peak_vs_trigger_control]  conversion / rpe (/ open) -> {mean, median, hdi, p_gt{"3.3","3.2"}}
  pooled_unsub   mix-adjusted unsubscribe reduction in the aligned cells: mean, HDI, P(reduction >= 0.58)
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

log = get_logger("bayesian.rpe_bayesian")
ARM = M.ARM
F64 = torch.float64
THRESHOLDS = (3.3, 3.2)
NIG_PRIOR = {"kappa0": 0.01, "alpha0": 2.0, "beta0": 0.5, "mu0": "mean log booking value of the stream (carries 0.01 observations of weight)"}
PPC_DRAWS = 4000


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
def hdi(x: torch.Tensor, mass: float = 0.95) -> list[float]:
    """Narrowest interval holding `mass` of the samples."""
    s = torch.sort(x).values
    n = len(s)
    k = int(np.floor(mass * n))
    i = int(torch.argmin(s[k:] - s[: n - k]))
    return [float(s[i]), float(s[i + k])]


def eti(x: torch.Tensor, mass: float = 0.95) -> list[float]:
    q = torch.quantile(x, torch.tensor([(1 - mass) / 2, 1 - (1 - mass) / 2], device=x.device, dtype=x.dtype))
    return [float(q[0]), float(q[1])]


def summarise(x: torch.Tensor) -> dict:
    return {"mean": float(x.mean()), "median": float(x.median()), "hdi": hdi(x)}


def beta_draws(k: int, n: int, n_draws: int, dev: torch.device) -> torch.Tensor:
    """Posterior draws of a rate with k successes in n trials under a uniform Beta(1, 1) prior."""
    return torch.distributions.Beta(torch.tensor(1.0 + k, device=dev, dtype=F64), torch.tensor(1.0 + n - k, device=dev, dtype=F64)).sample((n_draws,))


def compare_rate(k1: int, n1: int, k0: int, n0: int, n_draws: int, dev: torch.device, lower_is_better: bool = False,
                 thresholds: tuple = (), curve: bool = True) -> dict:
    """Posterior comparison of treated (k1 / n1) vs control (k0 / n0) for a rate."""
    p1, p0 = beta_draws(k1, n1, n_draws, dev), beta_draws(k0, n0, n_draws, dev)
    diff, ratio = p1 - p0, p1 / p0
    gt = float((p1 > p0).double().mean())
    out = {"control": {"k": int(k0), "n": int(n0), "mean": float(p0.mean()), "hdi": hdi(p0)},
           "treated": {"k": int(k1), "n": int(n1), "mean": float(p1.mean()), "hdi": hdi(p1)},
           "diff": {"mean": float(diff.mean()), "hdi": hdi(diff)}, "rel_lift": {"mean": float(ratio.mean() - 1), "median": float(ratio.median() - 1),
                                                                               "hdi": [h - 1 for h in hdi(ratio)]},
           "p_treatment_gt_control": gt, "p_treatment_better": (1 - gt) if lower_is_better else gt}
    if lower_is_better:
        red = 1 - ratio
        out["reduction"] = summarise(red)
        out["p_reduction_ge"] = {str(t): float((red >= t).double().mean()) for t in thresholds}
    if curve:
        lo = float(min(p0.quantile(0.0005), p1.quantile(0.0005))) if n_draws <= 16_000_000 else 0.0
        hi = float(max(p0.quantile(0.9995), p1.quantile(0.9995)))
        xs = np.linspace(lo, hi, 200)
        out["curve"] = {"x": xs.tolist(), "control": stats.beta.pdf(xs, 1 + k0, 1 + n0 - k0).tolist(), "treatment": stats.beta.pdf(xs, 1 + k1, 1 + n1 - k1).tolist()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# hurdle-lognormal RPE posterior
# ---------------------------------------------------------------------------------------------------------------
def hurdle_posterior(rev_pos: np.ndarray, n_emails: int, n_draws: int, dev: torch.device, mu0: float) -> dict:
    """Posterior draws of (p, mu, sigma^2, RPE) given the positive revenues `rev_pos` among `n_emails` sent."""
    k = len(rev_pos)
    y = np.log(rev_pos)
    ybar, ss = float(y.mean()), float(((y - y.mean()) ** 2).sum())
    pr = NIG_PRIOR
    kap_n = pr["kappa0"] + k
    mu_n = (pr["kappa0"] * mu0 + k * ybar) / kap_n
    a_n = pr["alpha0"] + k / 2
    b_n = pr["beta0"] + 0.5 * ss + pr["kappa0"] * k * (ybar - mu0) ** 2 / (2 * kap_n)
    p = beta_draws(k, n_emails, n_draws, dev)
    sigma2 = 1.0 / torch.distributions.Gamma(torch.tensor(a_n, device=dev, dtype=F64), torch.tensor(b_n, device=dev, dtype=F64)).sample((n_draws,))
    mu = mu_n + torch.sqrt(sigma2 / kap_n) * torch.randn(n_draws, device=dev, dtype=F64)
    return {"p": p, "mu": mu, "sigma2": sigma2, "rpe": p * torch.exp(mu + sigma2 / 2), "n_pay": k, "n": n_emails, "obs_mean": float(rev_pos.sum() / n_emails)}


def posterior_predictive(post: dict, rev_pos: np.ndarray, dev: torch.device, n_rep: int = PPC_DRAWS) -> dict:
    """Replicate the whole sample (n emails) from the first `n_rep` posterior draws and compare discrepancy statistics with the data."""
    n = post["n"]
    p, mu, s = post["p"][:n_rep], post["mu"][:n_rep], post["sigma2"][:n_rep].sqrt()
    K = torch.distributions.Binomial(torch.tensor(float(n), device=dev, dtype=F64), probs=p).sample().long()
    kmax = int(K.max())
    rev = torch.exp(mu[:, None] + s[:, None] * torch.randn(n_rep, kmax, device=dev, dtype=F64))
    mask = torch.arange(kmax, device=dev)[None, :] < K[:, None]
    rev = rev * mask
    rep_mean = rev.sum(1) / n
    rep_sd = torch.sqrt((rev ** 2).sum(1) / n - rep_mean ** 2)
    rep_max = rev.max(1).values
    obs = {"mean_rpe": float(rev_pos.sum() / n), "sd_revenue": float(np.sqrt((rev_pos ** 2).sum() / n - (rev_pos.sum() / n) ** 2)),
           "max_booking": float(rev_pos.max()), "n_paying": int(len(rev_pos))}

    def stat(rep: torch.Tensor, o: float) -> dict:
        ppp = float((rep >= o).double().mean())
        return {"observed": o, "replicated_mean": float(rep.mean()), "replicated_95": eti(rep), "ppp_ge_observed": ppp, "p_two_sided": 2 * min(ppp, 1 - ppp)}

    return {"n_replicates": int(n_rep), "mean_rpe": stat(rep_mean, obs["mean_rpe"]), "sd_revenue": stat(rep_sd, obs["sd_revenue"]),
            "max_booking": stat(rep_max, obs["max_booking"]), "n_paying": stat(K.double(), float(obs["n_paying"]))}


def arm_block(post: dict, ppc: dict) -> dict:
    r = post["rpe"]
    return {"n": post["n"], "n_paying": post["n_pay"], "observed_rpe": post["obs_mean"], "p_pay": {"mean": float(post["p"].mean()), "hdi": hdi(post["p"])},
            "mu_log": float(post["mu"].mean()), "sigma_log": float(post["sigma2"].sqrt().mean()), "rpe": {"mean": float(r.mean()), "median": float(r.median()),
                                                                                                    "eti95": eti(r), "hdi95": hdi(r)}, "ppc": ppc}


def multiple_block(num: torch.Tensor, den: torch.Tensor, thresholds: tuple = THRESHOLDS) -> dict:
    m = num / den
    return {**summarise(m), "p_gt": {str(t): float((m > t).double().mean()) for t in thresholds}, "eti95": eti(m)}


def _density(a: torch.Tensor, b: torch.Tensor, bins: int = 160) -> dict:
    lo = float(min(a.quantile(0.001), b.quantile(0.001)))
    hi = float(max(a.quantile(0.999), b.quantile(0.999)))
    edges = torch.linspace(lo, hi, bins + 1, device=a.device, dtype=F64)
    w = float(edges[1] - edges[0])
    ha, hb = torch.histc(a, bins, lo, hi), torch.histc(b, bins, lo, hi)
    return {"x": ((edges[:-1] + edges[1:]) / 2).cpu().tolist(), "control": (ha / ha.sum() / w).cpu().tolist(), "treated": (hb / hb.sum() / w).cpu().tolist()}


# ---------------------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------------------
def run(df: pd.DataFrame, cfg: dict) -> dict:
    """Beta-Binomial + hurdle-lognormal Bayesian comparison per stream, trigger multiples and the pooled unsubscribe reduction."""
    log_acceleration_status(__name__)
    dev = get_device()
    torch.manual_seed(cfg["experiment"]["seed"])
    n_draws = int(cfg["bayesian"]["n_draws"])
    claim = cfg["unsub"]["reduction"]
    res: dict = {"n_draws": n_draws, "prior": {"rates": "Beta(1, 1)", "booking_value": "Normal-Inverse-Gamma", "nig": NIG_PRIOR}, "streams": {}, "notes": []}
    cells: dict = {}                                               # (stream, 'control' | 'peak' | 'treated') -> hurdle posterior (p, rpe) kept for the multiples
    for s in D.STREAMS:
        d = df[df.campaign_stream == s]
        pos = d[d.revenue_usd > 0].revenue_usd.to_numpy(dtype=np.float64)
        mu0 = float(np.log(pos).mean())
        arms = {"control": d[d[ARM] == 0], "peak": df[M.peak_mask(df, s, cfg)], "treated": d[d[ARM] == 1]}
        post, rev = {}, {}
        for name, a in arms.items():
            rev[name] = a[a.revenue_usd > 0].revenue_usd.to_numpy(dtype=np.float64)
            post[name] = hurdle_posterior(rev[name], len(a), n_draws, dev, mu0)
            cells[(s, name)] = {"p": post[name]["p"], "rpe": post[name]["rpe"]}
        ppc = {name: posterior_predictive(post[name], rev[name], dev) for name in arms}
        res["streams"][s] = {}
        for cmp_name, tname in (("peak", "peak"), ("all_treated", "treated")):
            t, c = arms[tname], arms["control"]
            kc = lambda x, col: (int(x[col].sum()), len(x))                                  # noqa: E731
            met = {"open_rate": compare_rate(*kc(t, "opened"), *kc(c, "opened"), n_draws, dev, curve=cmp_name == "peak"),
                   "ctor": compare_rate(int(t.clicked.sum()), int(t.opened.sum()), int(c.clicked.sum()), int(c.opened.sum()), n_draws, dev, curve=cmp_name == "peak"),
                   "conversion_rate": compare_rate(*kc(t, "converted"), *kc(c, "converted"), n_draws, dev, curve=cmp_name == "peak"),
                   "unsub_rate": compare_rate(*kc(t, "unsubscribed"), *kc(c, "unsubscribed"), n_draws, dev, lower_is_better=True, thresholds=(0.5, claim), curve=cmp_name == "peak")}
            pt, pc = post[tname], post["control"]
            rpe_gt = float((pt["rpe"] > pc["rpe"]).double().mean())
            diff = pt["rpe"] - pc["rpe"]
            met["rpe"] = {"model": "hurdle-lognormal", "control": arm_block(pc, ppc["control"]), "treated": arm_block(pt, ppc[tname]),
                          "diff": {"mean": float(diff.mean()), "hdi": hdi(diff)}, "rel_lift": {"mean": float((pt["rpe"] / pc["rpe"]).mean() - 1),
                                                                                              "hdi": [h - 1 for h in hdi(pt["rpe"] / pc["rpe"])]},
                          "multiple": summarise(pt["rpe"] / pc["rpe"]), "p_treatment_gt_control": rpe_gt, "p_treatment_better": rpe_gt}
            if cmp_name == "peak":
                met["rpe"]["density"] = _density(pc["rpe"], pt["rpe"])
            res["streams"][s][cmp_name] = {"n_control": len(c), "n_treated": len(t), "metrics": met}
        del post

    # trigger (lag <= 1h) multiples ----------------------------------------------------------------------------------------
    tp, tc, lp = cells[(D.TRIGGER, "peak")], cells[(D.TRIGGER, "control")], cells[(D.LEISURE, "peak")]
    res["multiples"] = {
        "trigger_peak_vs_leisure_peak": {"description": "trigger lag<=1h (15+60 min) / Leisure Wednesday cell", "thresholds": list(THRESHOLDS),
                                         "conversion": multiple_block(tp["p"], lp["p"]), "rpe": multiple_block(tp["rpe"], lp["rpe"])},
        "trigger_peak_vs_trigger_control": {"description": "trigger lag<=1h / its own Thursday-batch control", "thresholds": list(THRESHOLDS),
                                            "conversion": multiple_block(tp["p"], tc["p"]), "rpe": multiple_block(tp["rpe"], tc["rpe"])}}
    tdf = df[df.campaign_stream == D.TRIGGER]
    fast, ctl = tdf[M.peak_mask(df, D.TRIGGER, cfg)[tdf.index]], tdf[tdf[ARM] == 0]
    ldf = df[M.peak_mask(df, D.LEISURE, cfg)]
    res["multiples"]["trigger_peak_vs_trigger_control"]["open"] = multiple_block(beta_draws(int(fast.opened.sum()), len(fast), n_draws, dev),
                                                                                  beta_draws(int(ctl.opened.sum()), len(ctl), n_draws, dev))
    res["multiples"]["trigger_peak_vs_leisure_peak"]["open"] = multiple_block(beta_draws(int(fast.opened.sum()), len(fast), n_draws, dev),
                                                                               beta_draws(int(ldf.opened.sum()), len(ldf), n_draws, dev))
    del cells

    # pooled unsubscribe reduction in the aligned cells (control strata re-weighted to the peak mix) --------------------------------
    n_pk = np.array([int(M.peak_mask(df, s, cfg).sum()) for s in D.STREAMS], dtype=np.float64)
    w = torch.as_tensor(n_pk / n_pk.sum(), device=dev, dtype=F64)
    rp = torch.zeros(n_draws, device=dev, dtype=F64)
    rc = torch.zeros(n_draws, device=dev, dtype=F64)
    for wi, s in zip(w, D.STREAMS):
        pm, cm = df[M.peak_mask(df, s, cfg)], df[M.control_mask(df, s)]
        rp += wi * beta_draws(int(pm.unsubscribed.sum()), len(pm), n_draws, dev)
        rc += wi * beta_draws(int(cm.unsubscribed.sum()), len(cm), n_draws, dev)
    red = 1 - rp / rc
    res["pooled_unsub"] = {"claim": claim, **summarise(red), "p_reduction_ge_claim": float((red >= claim).double().mean()),
                           "p_reduction_ge_0.5": float((red >= 0.5).double().mean()), "p_reduction_gt_0": float((red > 0).double().mean()),
                           "control_rate": summarise(rc), "peak_rate": summarise(rp)}

    # notes ---------------------------------------------------------------------------------------------------------------------
    mv = res["multiples"]["trigger_peak_vs_leisure_peak"]
    res["notes"].append(f"Trigger (lag<=1h) vs Leisure Wednesday - RPE multiple: posterior mean {mv['rpe']['mean']:.2f}x, 95% HDI {mv['rpe']['hdi'][0]:.2f}-{mv['rpe']['hdi'][1]:.2f}, "
                        f"P(>3.3x) = {mv['rpe']['p_gt']['3.3']:.2f}, P(>3.2x) = {mv['rpe']['p_gt']['3.2']:.2f}; conversion multiple {mv['conversion']['mean']:.2f}x "
                        f"(HDI {mv['conversion']['hdi'][0]:.2f}-{mv['conversion']['hdi'][1]:.2f}), P(>3.3x) = {mv['conversion']['p_gt']['3.3']:.2f}. "
                        + ("The '>3.3x' headline is not established (about a coin flip on the calibrated data); 'about 3.3x' is what the data support."
                           if 0.1 < mv['rpe']['p_gt']['3.3'] < 0.9 else
                           ("The posterior supports '>3.3x'." if mv['rpe']['p_gt']['3.3'] >= 0.9 else "The posterior rejects '>3.3x'.")))
    pu = res["pooled_unsub"]
    res["notes"].append(f"Pooled unsubscribe reduction in the aligned cells: posterior mean {100 * pu['mean']:.1f}% (95% HDI {100 * pu['hdi'][0]:.0f}%-{100 * pu['hdi'][1]:.0f}%), "
                        f"P(>= 58%) = {pu['p_reduction_ge_claim']:.2f}.")
    bad = [(s, c, a) for s, blk in res["streams"].items() for c in ("peak",) for a in ("control", "treated")
           if res["streams"][s][c]["metrics"]["rpe"][a]["ppc"]["mean_rpe"]["p_two_sided"] < 0.05]
    if bad:
        res["notes"].append("Hurdle-lognormal posterior-predictive check of mean RPE fails (two-sided p < 0.05) for: " + ", ".join(f"{D.STREAM_SHORT[s]} {a}" for s, c, a in bad)
                            + " - the lognormal booking-value assumption is imperfect there (segment / stream mixtures of booking value); the RPE posterior should be read with that caveat.")
    else:
        res["notes"].append("Posterior-predictive check: the hurdle-lognormal reproduces the observed mean RPE in every stream's peak and control cell (two-sided PPC p >= 0.05).")
    res["notes"].append("Priors are weak (uniform Beta; NIG with 0.01 pseudo-observations), so posterior probabilities largely mirror the frequentist intervals; they add a graded "
                        "answer to 'is the multiple > 3.3' rather than new information. Data are SIMULATED and calibrated to the brief's cell means.")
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
