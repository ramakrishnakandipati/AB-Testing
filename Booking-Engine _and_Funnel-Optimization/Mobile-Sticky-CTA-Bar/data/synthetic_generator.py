"""GPU-accelerated synthetic generator for the Partner Hub Mobile Sticky CTA experiment.

Design
------
* Torch tensors on CUDA (CPU fallback automatically).
* Three potential arms are modelled per session (0=static CTA, 1=immediate sticky bar,
  2=smart scroll-triggered sticky bar) with common random numbers, so every session has
  counterfactual outcomes for bandit replay and ground-truth CATE for evaluation.
  The *observed* data follows the 50/50 randomised A/B (variant 0 vs 1).
* Treatment-effect scalars and stage intercepts are solved by bisection so that the
  marginal control/treatment rates match the calibrated targets in the config.
* Scroll depth is treatment-invariant (sticky bar does not change reading behaviour); it
  therefore is a valid covariate for HTE slices (deep scrollers vs quick deciders).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("data.generator")

SEGMENTS = ["Individual Vacation Rental Host", "Multi-Property Manager", "Boutique Hotelier",
            "B&B / Guesthouse Owner", "First-Time Host"]
SOURCES = ["Paid Search Partner Ads", "Organic SEO", "Retargeting", "Email Referral"]
OSES = ["iOS", "Android"]
VIEWPORTS = [667, 844, 932]
SEG_CLICK_MULT = torch.tensor([1.0, 0.85, 1.10, 0.95, 1.30])        # sticky-bar effect multiplier by segment
SEG_BASE = torch.tensor([0.0, 0.25, 0.20, -0.05, -0.30])           # baseline propensity by segment
SRC_BASE = torch.tensor([-0.10, 0.00, 0.35, 0.50])
SEG_GMV = torch.tensor([9000., 31000., 22000., 12000., 7000.])     # mean annual GMV per partner (USD)
VIEW_MULT = torch.tensor([0.30, 1.00, 1.15])                        # compact phones benefit least
N_BINS = 20                                                         # 5% scroll bins


def _depth_weight(depth: torch.Tensor) -> torch.Tensor:
    """How much the sticky bar matters at a given max scroll depth (% of page)."""
    w = torch.zeros_like(depth)
    w = torch.where(depth >= 15, torch.full_like(depth, 0.45), w)
    w = torch.where(depth >= 50, torch.full_like(depth, 1.00), w)
    w = torch.where(depth > 85, torch.full_like(depth, 0.45), w)
    return w


def _solve(fn: Callable[[float], torch.Tensor], target: float, lo: float = -14.0, hi: float = 14.0) -> float:
    """Bisection for a monotone increasing scalar -> mean-probability map."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(fn(mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(n: int | None = None, seed: int | None = None, cfg: dict | None = None,
             device: torch.device | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    n = n or cfg["experiment"]["n_sessions"]
    seed = cfg["experiment"]["seed"] if seed is None else seed
    dev = device or get_device()
    log_acceleration_status("data.generator")
    log.info("Generating %d sessions on %s", n, dev)
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)

    def U(*shape):
        return torch.rand(*shape, generator=g, device=dev)

    def N(*shape):
        return torch.randn(*shape, generator=g, device=dev)

    def cat(p: list[float]):
        return torch.multinomial(torch.tensor(p, device=dev), n, replacement=True, generator=g)

    sc = {k: v.to(dev) for k, v in dict(seg_mult=SEG_CLICK_MULT, seg_base=SEG_BASE, src_base=SRC_BASE,
                                         view_mult=VIEW_MULT, seg_gmv=SEG_GMV).items()}
    # ---- visitor context -------------------------------------------------------------
    seg = cat([0.30, 0.15, 0.12, 0.18, 0.25])
    os_ = (U(n) > 0.55).long()                                   # 0=iOS, 1=Android
    vp_idx = cat([0.22, 0.48, 0.30])
    viewport = torch.tensor(VIEWPORTS, device=dev)[vp_idx]
    page_len = 7500 + 3000 * U(n)
    src = cat([0.32, 0.34, 0.14, 0.20])
    z = N(n)                                                      # latent partner quality
    a_ = 2.0 + 1.5 * (src == 2).float() + 1.0 * (src == 3).float() + 0.4 * (seg == 2).float()
    b_ = 4.5 - 0.8 * (src == 2).float()
    intent = torch.distributions.Beta(a_, b_).sample() if dev.type == "cpu" else \
        torch.distributions.Beta(a_.cpu(), b_.cpu()).sample().to(dev)
    intent = intent.clamp(0, 1)
    intent = (0.75 * intent + 0.25 * torch.sigmoid(z)).clamp(0, 1)
    pre_eng = 50 + 11 * z + 5 * N(n)
    hist_leads = torch.poisson(torch.exp(0.7 + 0.55 * z + 0.2 * (seg == 1).float()).clamp(max=40.0), generator=g)

    # ---- scroll depth: heavy drop-off after 50% on long pages ----------------------------
    k = torch.arange(N_BINS, device=dev).float()
    base_h = 0.035 + 0.05 * (k >= 10).float() + 0.04 * (k >= 14).float()          # per-5% stop hazard
    length_factor = ((page_len - 7500) / 3000).unsqueeze(1)                        # longer page -> more exits
    h = base_h.unsqueeze(0) * (1.0 + 0.35 * length_factor) * (1.5 - 1.0 * intent.unsqueeze(1))
    h = h.clamp(0.005, 0.9)
    stop = U(n, N_BINS) < h
    first = torch.where(stop.any(1), stop.float().argmax(1), torch.full((n,), N_BINS - 1, device=dev))
    depth = ((first + 1) * 5.0 - 5.0 * U(n)).clamp(0, 100)                          # percent scrolled
    depth = torch.where(stop.any(1), depth, torch.full_like(depth, 100.0))
    w_depth = _depth_weight(depth)

    variant = (U(n) < 0.5).long()
    u1, u2, u3, u4 = U(n), U(n), U(n), U(n)
    m0, m1 = variant == 0, variant == 1
    compact = (viewport <= cfg["guardrails"]["compact_viewport_px"]).float()
    seg_m, view_m = sc["seg_mult"][seg], sc["view_mult"][vp_idx]
    android = os_.float()

    # ---- stage 1: CTA click (potential arms) ---------------------------------------------
    base_click = (3.2 * (intent - 0.35) + 0.9 * z + sc["seg_base"][seg] + sc["src_base"][src]
                  + 0.25 * depth / 100.0 - 0.10 * android)
    # arm effect multipliers (relative to the calibrated scalar T)
    mod1 = w_depth * seg_m * view_m * (1 + 0.12 * android)
    mod2 = w_depth * seg_m * torch.where(compact > 0, torch.full_like(view_m, 0.80), view_m * 0.93) * (1 + 0.12 * android)
    mod2 = torch.where(depth < 25, mod2 * 0.0, mod2)           # smart bar only triggers after 25% scroll

    # Calibrate on REALISED draws (fixed uniforms) so observed arm rates hit the targets.
    ac = _solve(lambda s: (u1 < torch.sigmoid(base_click + s))[m0].float(), cfg["targets"]["cta_clicked"]["control"])
    p_c0 = torch.sigmoid(base_click + ac)
    T = _solve(lambda t: (u1 < torch.sigmoid(base_click + ac + t * mod1))[m1].float(),
               cfg["targets"]["cta_clicked"]["treatment"], 0, 14)
    p_c1 = torch.sigmoid(base_click + ac + T * mod1)
    p_c2 = torch.sigmoid(base_click + ac + T * mod2)

    # ---- stage 2: registration | click ----------------------------------------------------
    base_reg = 0.7 * z + 0.9 * (intent - 0.4) + 0.25 * (seg == 1).float() + 0.15 * (seg == 2).float()
    pen1 = -0.55 * compact                                       # mis-tap-driven clicks rarely register
    ar0 = _solve(lambda s: p_c0 * torch.sigmoid(base_reg + s), cfg["targets"]["registration_started"]["control"] ) \
        if False else None
    # marginal target is P(click)*P(reg|click)
    t_reg = cfg["targets"]["registration_started"]

    def solve_cond(p_click, pen, target, mask):
        return _solve(lambda m: ((u1 < p_click) & (u2 < torch.sigmoid(base_reg + pen + m)))[mask].float(), target)

    zero = torch.zeros_like(compact)
    sr0 = solve_cond(p_c0, zero, t_reg["control"], m0)
    sr1 = solve_cond(p_c1, pen1, t_reg["treatment"], m1)
    p_r0 = torch.sigmoid(base_reg + sr0)
    p_r1 = torch.sigmoid(base_reg + pen1 + sr1)
    p_r2 = torch.sigmoid(base_reg + sr1 + 0.05)                  # smart trigger: no mis-tap penalty

    # ---- stage 3: property details | reg, completion | details -------------------------------
    p_d = torch.sigmoid(1.2 + 0.3 * z + 0.4 * (intent - 0.4))     # details-step reach (not treatment-dependent)
    base_comp = 0.5 * z + 0.6 * (intent - 0.4) + 0.3 * (seg == 2).float() - 0.2 * (seg == 4).float()
    t_comp = cfg["targets"]["lower_funnel_completed"]

    def solve_comp(p_c, p_r, target, mask):
        return _solve(lambda m: ((u1 < p_c) & (u2 < p_r) & (u3 < p_d)
                                 & (u4 < torch.sigmoid(base_comp + m)))[mask].float(), target)

    sc0 = solve_comp(p_c0, p_r0, t_comp["control"], m0)
    sc1 = solve_comp(p_c1, p_r1, t_comp["treatment"], m1)
    p_k0 = torch.sigmoid(base_comp + sc0)
    p_k1 = torch.sigmoid(base_comp + sc1)
    p_k2 = torch.sigmoid(base_comp + sc1 + 0.02)

    # ---- potential outcomes with common random numbers -------------------------------------
    P = {"c": [p_c0, p_c1, p_c2], "r": [p_r0, p_r1, p_r2], "k": [p_k0, p_k1, p_k2]}
    out: dict[str, np.ndarray] = {}
    pot = {}
    for a in range(3):
        click = u1 < P["c"][a]
        reg = click & (u2 < P["r"][a])
        det = reg & (u3 < p_d)
        comp = det & (u4 < P["k"][a])
        pot[a] = (click, reg, det, comp)
        out[f"p_reg_arm{a}"] = (P["c"][a] * P["r"][a]).cpu().numpy()
        out[f"p_comp_arm{a}"] = (P["c"][a] * P["r"][a] * p_d * P["k"][a]).cpu().numpy()
        out[f"reg_arm{a}"] = reg.cpu().numpy().astype(np.int8)
        out[f"comp_arm{a}"] = comp.cpu().numpy().astype(np.int8)
        out[f"click_arm{a}"] = click.cpu().numpy().astype(np.int8)

    sel = lambda idx: torch.where(variant == 1, pot[1][idx], pot[0][idx])  # noqa: E731
    click, reg, det, comp = (sel(i) for i in range(4))

    # ---- click depth / timing / guardrails -------------------------------------------------
    inc = (p_c1 - p_c0).clamp(min=0) / p_c1.clamp(min=1e-6)       # share of treated clicks that are incremental
    is_inc = (variant == 1) & click & (U(n) < inc)
    early = depth * U(n) ** 2.5
    late = 15 + (depth - 15).clamp(min=0) * torch.distributions.Beta(
        torch.tensor(3.0), torch.tensor(2.0)).sample((n,)).to(dev)
    click_depth = torch.where(is_inc, late, early)
    click_depth = torch.where(click, click_depth, torch.full_like(click_depth, float("nan")))

    med = 48.0 * torch.exp(-1.0 * (intent - 0.7))
    mult = torch.where((variant == 1) & (depth >= 40), torch.full_like(med, 29.0 / 48.0),
                       torch.where(variant == 1, torch.full_like(med, 0.90), torch.ones_like(med)))
    t_click = med * mult * torch.exp(0.55 * N(n))
    session_len = 70.0 * torch.exp(0.7 * N(n)) * (0.5 + depth / 100.0)
    t_click = torch.minimum(t_click, session_len * 2.5)
    cta_event = click
    time_cta = torch.where(click, t_click, session_len)           # censored at session length
    time_reg = torch.where(reg, t_click + 25.0 * torch.exp(0.5 * N(n)), session_len)

    mis_p = torch.where(variant == 1, 0.014 + 0.036 * compact, torch.full_like(compact, 0.014))
    misclick = U(n) < mis_p
    mis_pot = [0.014 + 0 * compact, 0.014 + 0.036 * compact, 0.014 + 0 * compact]
    bounce_p = torch.where(variant == 1, 0.318, 0.322) - 0.15 * intent + 0.0 * compact
    bounce = U(n) < (bounce_p.clamp(0.02, 0.9) + 0.0)
    cls = (0.040 + 0.012 * (variant == 1).float() + 0.004 * compact * (variant == 1).float()
           + 0.008 * N(n).abs()).clamp(min=0)
    latency = 1450 + 40 * (variant == 1).float() * 0.4 + 220 * N(n).abs() + 60 * android

    gmv = torch.exp(torch.log(sc["seg_gmv"][seg]) - 0.3 + 0.6 * N(n)) * (1 + 0.1 * z)
    gmv = torch.where(comp, gmv, torch.zeros_like(gmv))
    day = (1 + torch.floor(14 * U(n) ** 1.0)).clamp(max=14)

    def np_(t):
        return t.detach().cpu().numpy()

    df = pd.DataFrame({
        "session_id": np.arange(n),
        "day": np_(day).astype(int),
        "variant": np_(variant).astype(np.int8),
        "partner_segment": np.array(SEGMENTS)[np_(seg)],
        "mobile_os": np.array(OSES)[np_(os_)],
        "viewport_height_px": np_(viewport).astype(int),
        "page_length_px": np_(page_len).round().astype(int),
        "traffic_source": np.array(SOURCES)[np_(src)],
        "intent_score": np_(intent),
        "pre_exp_engagement_score": np_(pre_eng),
        "historical_partner_leads": np_(hist_leads).astype(int),
        "max_scroll_depth_pct": np_(depth),
        "cta_clicked": np_(click).astype(np.int8),
        "cta_click_depth_pct": np_(click_depth),
        "registration_started": np_(reg).astype(np.int8),
        "property_details_step": np_(det).astype(np.int8),
        "lower_funnel_completed": np_(comp).astype(np.int8),
        "time_to_cta_click_sec": np_(time_cta),
        "cta_event_observed": np_(cta_event).astype(np.int8),
        "time_to_registration_sec": np_(time_reg),
        "accidental_misclick": np_(misclick).astype(np.int8),
        "bounce": np_(bounce).astype(np.int8),
        "cls": np_(cls),
        "page_latency_ms": np_(latency),
        "projected_annual_partner_gmv_usd": np_(gmv),
        "is_compact_viewport": np_(compact).astype(np.int8),
    })
    for k_, v_ in out.items():
        df[k_] = v_
    df["true_cate_reg"] = df["p_reg_arm1"] - df["p_reg_arm0"]
    df["true_cate_comp"] = df["p_comp_arm1"] - df["p_comp_arm0"]
    df["misclick_p_arm0"] = np_(mis_pot[0]); df["misclick_p_arm1"] = np_(mis_pot[1]); df["misclick_p_arm2"] = np_(mis_pot[2])
    return df


def summarize(df: pd.DataFrame) -> None:
    for col in ["cta_clicked", "registration_started", "lower_funnel_completed"]:
        c, t = df.loc[df.variant == 0, col].mean(), df.loc[df.variant == 1, col].mean()
        log.info("%-24s control %.4f  treatment %.4f  rel lift %+.1f%%", col, c, t, 100 * (t - c) / c)


def main(n: int | None = None) -> Path:
    df = generate(n)
    summarize(df)
    path = ROOT / "data" / "sessions.parquet"
    df.to_parquet(path, index=False)
    log.info("Wrote %s (%d rows, %d cols)", path, len(df), df.shape[1])
    return path


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
