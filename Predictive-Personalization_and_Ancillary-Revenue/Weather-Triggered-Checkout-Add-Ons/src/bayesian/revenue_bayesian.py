"""GPU Monte Carlo two-part (hurdle) Bayesian AOV model.

AOV = E[base cart] + P(attach) * E[ancillary spend | attached]
  * P(attach)        ~ Beta(1 + a, 1 + n - a)                       (hurdle part)
  * log spend | att  ~ Normal-Inverse-Gamma conjugate posterior      (LogNormal part, mean = exp(mu + s^2/2))
  * base cart mean   ~ Normal(mean, se)                              (CLT, n ~ 40k per arm)
Also posteriors for the guardrails: checkout completion and refund rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status
from src.utils.metrics import PRIMARY, completed_orders

log = get_logger("bayesian.revenue")


def hdi(x: torch.Tensor, mass: float = 0.95) -> tuple[float, float]:
    """Shortest interval containing `mass` of the draws."""
    s = torch.sort(x).values
    k = int(mass * len(s))
    widths = s[k:] - s[: len(s) - k]
    i = int(torch.argmin(widths))
    return float(s[i]), float(s[i + k])


def _arm_posterior(d: pd.DataFrame, n_draws: int, dev, g: torch.Generator) -> dict[str, torch.Tensor]:
    n = len(d)
    att = d[d.ancillary_attached == 1]
    k = len(att)
    base = (d[PRIMARY] - d.ancillary_revenue_usd).to_numpy()
    p = torch.distributions.Beta(torch.tensor(1.0 + k, device=dev), torch.tensor(1.0 + n - k, device=dev)).sample((n_draws,))
    ls = torch.tensor(np.log(att.ancillary_revenue_usd.clip(lower=0.01).to_numpy()), device=dev, dtype=torch.float64)
    m, s2 = ls.mean(), ls.var()
    # NIG posterior with weak prior: sigma^2 ~ InvGamma((n-1)/2, (n-1) s2 / 2); mu | sigma^2 ~ N(m, sigma^2/n)
    sigma2 = ((len(ls) - 1) * s2 / 2) / torch.distributions.Gamma(torch.tensor((len(ls) - 1) / 2, device=dev, dtype=torch.float64),
                                                                    torch.tensor(1.0, device=dev, dtype=torch.float64)).sample((n_draws,))
    mu = m + torch.sqrt(sigma2 / len(ls)) * torch.randn(n_draws, device=dev, dtype=torch.float64, generator=g)
    # bias-correct the LogNormal mean so the posterior is centred on the empirical spend mean
    corr = float(att.ancillary_revenue_usd.mean()) / float(torch.exp(m + s2 / 2))
    spend_mean = (torch.exp(mu + sigma2 / 2) * corr).float()
    base_mean = float(base.mean()) + float(base.std(ddof=1) / np.sqrt(n)) * torch.randn(n_draws, device=dev, generator=g)
    return {"p_attach": p, "spend_mean": spend_mean, "base_mean": base_mean,
            "aov": base_mean + p * spend_mean, "anc_rev": p * spend_mean}


def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("bayesian.revenue")
    dev = get_device()
    g = torch.Generator(device=dev).manual_seed(7)
    nd = int(cfg["bayesian"]["n_draws"])
    d = completed_orders(df)
    post = {v: _arm_posterior(d[d.variant == v], nd, dev, g) for v in (0, 1)}
    diff = post[1]["aov"] - post[0]["aov"]
    rel = diff / post[0]["aov"]
    out = {"n_draws": nd, "device": str(dev),
           "p_treatment_better": float((diff > 0).float().mean()),
           "expected_aov_gain_usd": float(diff.mean()), "hdi95_gain_usd": hdi(diff),
           "expected_rel_lift": float(rel.mean()), "hdi95_rel_lift": hdi(rel),
           "expected_loss_ship_treatment_usd": float(torch.clamp(-diff, min=0).mean()),
           "expected_loss_keep_control_usd": float(torch.clamp(diff, min=0).mean()),
           "aov_posterior": {"control": {"mean": float(post[0]["aov"].mean()), "hdi95": hdi(post[0]["aov"])},
                             "treatment": {"mean": float(post[1]["aov"].mean()), "hdi95": hdi(post[1]["aov"])}},
           "attach_posterior": {"control": float(post[0]["p_attach"].mean()), "treatment": float(post[1]["p_attach"].mean()),
                                "p_treatment_higher": float((post[1]["p_attach"] > post[0]["p_attach"]).float().mean())}}
    # guardrails: completion and refund (Beta-Binomial)
    def beta_post(k: int, n: int) -> torch.Tensor:
        return torch.distributions.Beta(torch.tensor(1.0 + k, device=dev), torch.tensor(1.0 + n - k, device=dev)).sample((nd,))
    c0, c1 = (df[df.variant == v] for v in (0, 1))
    cvr = beta_post(int(c1.checkout_completed.sum()), len(c1)) - beta_post(int(c0.checkout_completed.sum()), len(c0))
    a0, a1 = (x[(x.ancillary_attached == 1) & (x.checkout_completed == 1)] for x in (c0, c1))
    ref = beta_post(int(a1.ancillary_refunded_onsite.sum()), len(a1)) - beta_post(int(a0.ancillary_refunded_onsite.sum()), len(a0))
    out["guardrails"] = {"checkout_completion_delta": {"mean": float(cvr.mean()), "hdi95": hdi(cvr),
                                                       "p_drop_gt_half_pp": float((cvr < -0.005).float().mean())},
                         "refund_rate_delta": {"mean": float(ref.mean()), "hdi95": hdi(ref),
                                               "p_refund_lower": float((ref < 0).float().mean())}}
    # downsampled posterior draws for plotting
    idx = torch.randperm(nd, device=dev, generator=g)[:4000]
    out["plot"] = {"aov_control": post[0]["aov"][idx].cpu().tolist(), "aov_treatment": post[1]["aov"][idx].cpu().tolist(),
                   "diff": diff[idx].cpu().tolist()}
    log.info("P(T>C)=%.4f | E[gain]=$%.2f HDI %s | E[loss ship]=$%.5f", out["p_treatment_better"],
             out["expected_aov_gain_usd"], np.round(out["hdi95_gain_usd"], 2), out["expected_loss_ship_treatment_usd"])
    return out
