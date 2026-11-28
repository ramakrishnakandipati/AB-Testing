"""Bayesian A/B: conjugate Beta-Binomial and a GPU hierarchical logistic regression fit with SVI."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.data.generator import DEVICES, SEGMENTS
from src.utils.gpu_utils import get_device, log_mem

log = logging.getLogger("bayes")


# ----------------------------------------------------------------------------------------
# 1. Beta-Binomial
# ----------------------------------------------------------------------------------------
def beta_binomial_ab(y, t, prior_alpha: float = 1.0, prior_beta: float = 1.0, n_samples: int = 200_000,
                     seed: int = 0, ci: float = 0.95) -> dict:
    y, t = np.asarray(y), np.asarray(t)
    s0, n0 = int(y[t == 0].sum()), int((t == 0).sum())
    s1, n1 = int(y[t == 1].sum()), int((t == 1).sum())
    a0, b0 = prior_alpha + s0, prior_beta + n0 - s0
    a1, b1 = prior_alpha + s1, prior_beta + n1 - s1
    rng = np.random.default_rng(seed)
    p0, p1 = rng.beta(a0, b0, n_samples), rng.beta(a1, b1, n_samples)
    diff, rel = p1 - p0, p1 / p0 - 1
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    return dict(
        posterior_control=dict(alpha=a0, beta=b0, mean=a0 / (a0 + b0)),
        posterior_treatment=dict(alpha=a1, beta=b1, mean=a1 / (a1 + b1)),
        prob_treatment_better=float((p1 > p0).mean()),
        expected_loss_choose_treatment=float(np.maximum(p0 - p1, 0).mean()),
        expected_loss_choose_control=float(np.maximum(p1 - p0, 0).mean()),
        diff_mean=float(diff.mean()), diff_ci=[float(np.quantile(diff, lo)), float(np.quantile(diff, hi))],
        rel_lift_mean=float(rel.mean()), rel_lift_median=float(np.median(rel)),
        rel_lift_ci=[float(np.quantile(rel, lo)), float(np.quantile(rel, hi))],
        prob_lift_gt_20pct=float((rel > 0.2).mean()),
    )


def beta_pdf_curves(res: dict, n: int = 600) -> dict:
    c, t = res["posterior_control"], res["posterior_treatment"]
    lo = min(stats.beta.ppf(0.0005, c["alpha"], c["beta"]), stats.beta.ppf(0.0005, t["alpha"], t["beta"]))
    hi = max(stats.beta.ppf(0.9995, c["alpha"], c["beta"]), stats.beta.ppf(0.9995, t["alpha"], t["beta"]))
    x = np.linspace(lo, hi, n)
    return dict(x=x, control=stats.beta.pdf(x, c["alpha"], c["beta"]), treatment=stats.beta.pdf(x, t["alpha"], t["beta"]))


# ----------------------------------------------------------------------------------------
# 2. Hierarchical logistic regression (Device x Traveler) -- mean-field SVI on GPU
# ----------------------------------------------------------------------------------------
class HierarchicalBayesLogit:
    """logit p = a + dev_d + seg_s + cell_ds + T*(g0 + gdev_d + gseg_s + gcell_ds), with
    group effects ~ N(0, sigma^2), sigma ~ HalfNormal(scale). Mean-field Gaussian posterior (reparameterised).
    """

    def __init__(self, steps: int = 1500, lr: float = 0.03, seed: int = 0):
        self.steps, self.lr, self.seed = steps, lr, seed
        self.dev = get_device()
        nd, ns = len(DEVICES), len(SEGMENTS)
        self.nd, self.ns = nd, ns
        # parameter layout: a, g0, [dev nd], [seg ns], [cell nd*ns], [gdev], [gseg], [gcell], log_sb, log_sg
        self.sizes = dict(a=1, g0=1, dev=nd, seg=ns, cell=nd * ns, gdev=nd, gseg=ns, gcell=nd * ns, lsb=1, lsg=1)
        self.dim = sum(self.sizes.values())
        self.mu = self.rho = None
        self.losses: list[float] = []

    # -- helpers
    def _split(self, z):
        out, i = {}, 0
        for k, sz in self.sizes.items():
            out[k] = z[..., i:i + sz]
            i += sz
        return out

    def _idx(self, df):
        d = np.array(pd.Categorical(df["device_type"], categories=DEVICES).codes)
        s = np.array(pd.Categorical(df["traveler_segment"], categories=SEGMENTS).codes)
        return (torch.as_tensor(d, dtype=torch.long, device=self.dev), torch.as_tensor(s, dtype=torch.long, device=self.dev))

    def _logit_cells(self, p, T):
        """p: dict of parameter slices for ONE draw (shape [k]); returns (nd, ns) logits for T."""
        sb, sg = torch.exp(p["lsb"]), torch.exp(p["lsg"])
        dev, seg, cell = p["dev"] * sb, p["seg"] * sb, p["cell"].view(self.nd, self.ns) * sb
        gdev, gseg, gcell = p["gdev"] * sg, p["gseg"] * sg, p["gcell"].view(self.nd, self.ns) * sg
        base = p["a"] + dev[:, None] + seg[None, :] + cell
        eff = p["g0"] + gdev[:, None] + gseg[None, :] + gcell
        return base + T * eff

    def _log_joint(self, z, d, s, T, y):
        p = self._split(z)
        sb, sg = torch.exp(p["lsb"]), torch.exp(p["lsg"])
        lp = torch.distributions.Normal(-6.0, 3.0).log_prob(p["a"]).sum() \
            + torch.distributions.Normal(0.0, 1.0).log_prob(p["g0"]).sum()
        for k in ("dev", "seg", "cell", "gdev", "gseg", "gcell"):      # non-centred N(0,1) raw effects
            lp = lp + torch.distributions.Normal(0.0, 1.0).log_prob(p[k]).sum()
        for k, sig in (("lsb", sb), ("lsg", sg)):                       # HalfNormal(0.5) on sigma (+ Jacobian)
            lp = lp + torch.distributions.HalfNormal(0.5).log_prob(sig).sum() + p[k].sum()
        dev = p["dev"] * sb
        seg = p["seg"] * sb
        cell = (p["cell"] * sb)
        gdev, gseg, gcell = p["gdev"] * sg, p["gseg"] * sg, p["gcell"] * sg
        cid = d * self.ns + s
        logit = (p["a"] + dev[d] + seg[s] + cell[cid]
                 + T * (p["g0"] + gdev[d] + gseg[s] + gcell[cid]))
        ll = -torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        return lp + ll

    def fit(self, df: pd.DataFrame):
        torch.manual_seed(self.seed)
        d, s = self._idx(df)
        T = torch.as_tensor(df["layout_variant"].values, dtype=torch.float32, device=self.dev)
        y = torch.as_tensor(df["converted"].values, dtype=torch.float32, device=self.dev)
        mu = torch.zeros(self.dim, device=self.dev)
        mu[0] = -6.0
        mu[-2:] = -1.0
        mu.requires_grad_(True)
        rho = torch.full((self.dim,), -3.0, device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([mu, rho], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        for i in range(self.steps):
            opt.zero_grad()
            eps = torch.randn(self.dim, device=self.dev)
            sd = torch.nn.functional.softplus(rho)
            z = mu + sd * eps
            elbo = self._log_joint(z, d, s, T, y) + torch.log(sd).sum() + 0.5 * self.dim * (1 + np.log(2 * np.pi))
            (-elbo).backward()
            opt.step()
            sched.step()
            if i % 100 == 0 or i == self.steps - 1:
                self.losses.append(float((-elbo).detach()))
        self.mu, self.rho = mu.detach(), rho.detach()
        log_mem("bayes-svi")
        log.info("SVI done: final -ELBO=%.1f", self.losses[-1])
        return self

    @torch.no_grad()
    def posterior_cells(self, n_draws: int = 4000, seed: int = 1) -> pd.DataFrame:
        g = torch.Generator(device=self.dev).manual_seed(seed)
        sd = torch.nn.functional.softplus(self.rho)
        Z = self.mu + sd * torch.randn(n_draws, self.dim, device=self.dev, generator=g)
        P0, P1 = [], []
        for z in Z:
            p = self._split(z)
            P0.append(torch.sigmoid(self._logit_cells(p, 0.0)))
            P1.append(torch.sigmoid(self._logit_cells(p, 1.0)))
        P0, P1 = torch.stack(P0).cpu().numpy(), torch.stack(P1).cpu().numpy()
        rows = []
        for i, dv in enumerate(DEVICES):
            for j, sg in enumerate(SEGMENTS):
                a, b = P0[:, i, j], P1[:, i, j]
                diff, rel = b - a, b / a - 1
                rows.append(dict(device_type=dv, traveler_segment=sg, cvr_control=a.mean(), cvr_treatment=b.mean(),
                                 diff_mean=diff.mean(), diff_lo=np.quantile(diff, 0.025), diff_hi=np.quantile(diff, 0.975),
                                 rel_lift_median=np.median(rel), prob_vertical_better=(b > a).mean()))
        return pd.DataFrame(rows)

    @torch.no_grad()
    def hyper_posterior(self, n_draws: int = 4000) -> dict:
        sd = torch.nn.functional.softplus(self.rho)
        Z = self.mu + sd * torch.randn(n_draws, self.dim, device=self.dev)
        p = self._split(Z)
        g0 = p["g0"].squeeze(-1).cpu().numpy()
        sg = torch.exp(p["lsg"]).squeeze(-1).cpu().numpy()
        return dict(global_logodds_effect_mean=float(g0.mean()),
                    global_logodds_effect_ci=[float(np.quantile(g0, .025)), float(np.quantile(g0, .975))],
                    sigma_effect_mean=float(sg.mean()), prob_global_effect_positive=float((g0 > 0).mean()))


def run_bayesian(df: pd.DataFrame, cfg: dict) -> dict:
    b = cfg["bayes"]
    bb = beta_binomial_ab(df["converted"].values, df["layout_variant"].values, b["prior_alpha"], b["prior_beta"],
                          b["n_samples"], seed=cfg["seed"])
    model = HierarchicalBayesLogit(b["svi_steps"], b["svi_lr"], cfg["seed"]).fit(df)
    cells = model.posterior_cells()
    return dict(beta_binomial=bb, hierarchical=model.hyper_posterior(), segments=cells.to_dict("records"),
                svi_losses=model.losses), model, cells
