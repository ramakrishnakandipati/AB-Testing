"""GPU-accelerated generator of hotel website/app sessions for the Audience-Segmented Experience Popups test.

Both arms advertise the *same* offer (15% off + free breakfast, 2+ nights).  Control fires a blanket modal 3s after
landing; Treatment gates a segment-specific popup by behavioural triggers.  Every session carries potential outcomes
under both arms (monotone coupling through one uniform draw) so true individual effects are known.  Logistic
intercepts are found by bisection on the realised sample so the arm means hit the benchmark targets:

    CVR 1.60% -> 5.01% (+213.1%) | shown 96.0% -> 54.5% | dismissed|shown 78.4% -> 24.1% | bounce 34.2% -> 14.8%

    python data/synthetic_generator.py [--n 110000] [--out data/sessions.parquet]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("data.generator")
OUT_DEFAULT = ROOT / "data" / "sessions.parquet"


def solve_shift(base_logit: torch.Tensor, u: torch.Tensor, mask: torch.Tensor, target: float,
                lo: float = -25.0, hi: float = 25.0, iters: int = 50) -> float:
    """Intercept a such that mean_{mask}[u < sigmoid(a + base_logit)] = target (increasing in a)."""
    b, uu = base_logit[mask], u[mask]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (uu < torch.sigmoid(mid + b)).double().mean().item() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(n: int | None = None, seed: int | None = None, p_treat: float = 0.5, cfg: dict | None = None,
             truth: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    n = n or cfg["experiment"]["n_sessions"]
    seed = cfg["experiment"]["seed"] if seed is None else seed
    dev = get_device()
    log_acceleration_status("data.generator")
    log.info("generating %d sessions on %s", n, dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    U = lambda *s: torch.rand(*s, generator=g, device=dev)           # noqa: E731
    N = lambda *s: torch.randn(*s, generator=g, device=dev)          # noqa: E731
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)  # noqa: E731
    sig = torch.sigmoid
    zeros = torch.zeros(n, device=dev)
    T, tg = cfg["targets"], cfg["trigger_rules"]

    # ---------------- audience, device, tier, stage -------------------------------------------------------
    seg = torch.multinomial(t(cfg["segment_mix"]).expand(n, -1), 1, generator=g).squeeze(1)
    dmix = t([cfg["device_mix"][s] for s in D.SEGMENTS])
    dev_i = torch.multinomial(dmix[seg], 1, generator=g).squeeze(1)
    tier_raw = torch.multinomial(t(cfg["loyalty_tier_mix"]).expand(n, -1), 1, generator=g).squeeze(1) + 1
    tier = torch.where(seg == 1, tier_raw, torch.zeros_like(tier_raw))
    r = U(n)                       # stages: browsers Browse/Search, members Search/Rate, abandoners Rate/Checkout
    stage = torch.where(seg == 0, (r >= 0.62).long(),
            torch.where(seg == 1, 1 + (r >= 0.55).long(), 2 + (r < 0.80).long()))

    # ---------------- latent intent and telemetry ---------------------------------------------------------
    z = N(n)
    seg_t = lambda a: t(a)[seg]                                       # noqa: E731
    tos = torch.exp(torch.log(seg_t([48.0, 70.0, 85.0])) + 0.45 * z + 0.55 * N(n)).clamp(1, 600).round()
    pages = (1 + torch.poisson(seg_t([3.0, 4.0, 5.0]) * torch.exp(0.25 * z), generator=g)).clamp(1, 15)
    scroll = (seg_t([48.0, 52.0, 58.0]) + 14 * z + 24 * N(n)).clamp(0, 100).round()
    exit_p = sig(seg_t([-1.6, -1.8, -0.15]) + 0.3 * z - 0.2 * (dev_i == 2).float() + 0.2 * (dev_i == 0).float())
    exit_intent = (U(n) < exit_p).long()
    cart = torch.where(seg == 2, torch.exp(6.45 + 0.45 * N(n) + 0.12 * z).clamp(220, 1800).round(), zeros)
    member_event = ((seg == 1) & (U(n) < sig(1.9 + 0.3 * z))).long()
    sessions90 = torch.where(seg == 0, torch.poisson(torch.full((n,), 0.35, device=dev), generator=g),
                             torch.poisson(seg_t([0.35, 5.5, 2.5]) * torch.exp(0.35 * z), generator=g)).clamp(0, 60)
    p_hist = sig(seg_t([-4.7, -3.3, -3.6]) + 1.1 * z)
    # smoothed historical CVR (rate observed over a long pre-period), informative about latent intent
    hist = torch.where(sessions90 > 0, p_hist * torch.exp(0.25 * N(n)), zeros)
    hist_z = (hist - hist.mean()) / hist.std().clamp_min(1e-6)

    # stratified randomisation: within each audience segment a random p_treat share goes to treatment
    variant = torch.zeros(n, dtype=torch.long, device=dev)
    for s_i in range(len(D.SEGMENTS)):
        idx = torch.nonzero(seg == s_i).squeeze(1)
        perm = idx[torch.randperm(len(idx), generator=g, device=dev)]
        variant[perm[: int(round(p_treat * len(idx)))]] = 1
    obs1, obs0 = variant == 1, variant == 0

    # ---------------- exposure: control blanket vs treatment gated popup ----------------------------------
    desktop, mweb = (dev_i == 2).float(), (dev_i == 0).float()
    u_sh0 = U(n)
    a_s0 = solve_shift(zeros, u_sh0, obs0, T["modal_shown"]["control"])
    shown0 = u_sh0 < sig(torch.tensor(a_s0, device=dev))
    elig = torch.where(seg == 0, (tos >= tg["browser_engagement_sec"]) | (scroll >= tg["browser_scroll_pct"]),
           torch.where(seg == 1, member_event.bool(), (exit_intent == 1) & (stage == 3)))
    u_dl = U(n)
    tgt_cond = T["modal_shown"]["treatment"] * float(obs1.sum()) / float((elig & obs1).sum())
    if tgt_cond > 1:
        raise RuntimeError(f"eligible share too low to reach {T['modal_shown']['treatment']:.1%} shown")
    a_dl = solve_shift(zeros, u_dl, elig & obs1, tgt_cond)
    shown1 = elig & (u_dl < sig(torch.tensor(a_dl, device=dev)))

    # ---------------- booking potential outcomes ----------------------------------------------------------
    lin = (1.45 * z + 0.45 * hist_z + 0.25 * desktop + 0.55 * exit_intent.float() * (seg == 2).float()
           + 0.20 * (tier == 3).float() + 0.0008 * (cart - 700) * (seg == 2).float())
    shrink = 0.08 + 1.32 * sig(-2.2 * (z - 0.55))                      # persuasion fades for naturally high intent
    base_tau = seg_t([1.55, 1.55, 1.85])
    het = 0.35 * mweb * (seg != 1).float() + 0.25 * (seg == 2).float() * (cart < 600).float()
    tau = base_tau * shrink + het
    dnd = ((seg == 1) & (dev_i == 2) & (z > 0.65)) | ((seg == 0) & (z > 1.25)) | ((seg == 2) & (z > 1.4))
    tau = torch.where(dnd, -0.9 - 0.3 * N(n).abs(), tau)             # popup distracts / burns margin
    relief = 0.45                                                      # treatment skips the blanket modal
    eff1 = torch.where(shown1, tau, torch.full_like(tau, relief))
    u_b = U(n)
    a0, a1 = zeros.clone(), zeros.clone()
    for s, name in enumerate(D.SEGMENTS):
        m = seg == s
        c_c, c_t = T["cvr"][name]
        a0[m] = solve_shift(lin, u_b, m & obs0, c_c)
        a1[m] = solve_shift(lin + eff1, u_b, m & obs1, c_t)
    p0, p1 = sig(a0 + lin), sig(a1 + lin + eff1)
    y0, y1 = (u_b < p0), (u_b < p1)
    booked = torch.where(obs1, y1, y0)
    shown = torch.where(obs1, shown1, shown0)

    # ---------------- dismissal and bounce guardrails -----------------------------------------------------
    u_d = U(n)
    dl = -0.35 * z + 0.35 * mweb - 0.25 * desktop - 0.6 * exit_intent.float() * (seg == 2).float()
    dis = torch.zeros(n, dtype=torch.bool, device=dev)
    for arm, mask in ((0, obs0), (1, obs1)):
        a = solve_shift(dl, u_d, mask & shown, T["dismissed_given_shown"]["control" if arm == 0 else "treatment"])
        dis = torch.where(mask, (u_d < sig(a + dl)) & shown, dis)
    u_bn = U(n)
    bl = -0.55 * z + 0.9 * dis.float() - 0.012 * (pages - 3) + 0.2 * mweb
    bounce = torch.zeros(n, dtype=torch.bool, device=dev)
    for arm, mask in ((0, obs0), (1, obs1)):
        goal = T["immediate_bounce"]["control" if arm == 0 else "treatment"]
        lo, hi = -25.0, 25.0                  # bounce excludes bookers -> solve on the realised mean
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            rate = ((u_bn < sig(mid + bl)) & ~booked)[mask].double().mean().item()
            lo, hi = (mid, hi) if rate < goal else (lo, mid)
        bounce = torch.where(mask, (u_bn < sig(0.5 * (lo + hi) + bl)) & ~booked, bounce)

    # ---------------- revenue & margin ---------------------------------------------------------------------
    E = cfg["economics"]
    nights = (cfg["offer"]["min_nights"] + torch.poisson(torch.full((n,), E["nights_mean"] - 2.0, device=dev),
                                                         generator=g)).clamp(2, 8)
    adr = E["adr_usd"] * torch.exp(0.28 * N(n)) * (1 + 0.08 * (tier == 3).float() + 0.04 * (tier == 2).float())
    list_rev = torch.where(seg == 2, cart, (adr * nights).clamp(250, 3000)).round(decimals=2)
    redeemed = booked & shown & (U(n) < 0.92)
    rev = torch.where(booked, list_rev * (1 - cfg["offer"]["discount_pct"] * redeemed.float()), zeros)
    margin = torch.where(booked, rev * E["margin_rate"] - cfg["offer"]["breakfast_cost_usd"] * redeemed.float(), zeros)

    # ---------------- ground truth quadrants -----------------------------------------------------------------
    cate = p1 - p0
    thr, sure = cfg["causal_ml"]["quadrant_tau_threshold"], cfg["causal_ml"]["sure_thing_p0"]
    sure_thing = (p0 >= sure) & (p0 >= 0.4 * p1)             # >=40% of treated bookings are organic anyway
    quad = torch.where(cate < -thr, 3, torch.where(sure_thing, 1, torch.where(cate > thr, 0, 2)))

    cpu = lambda x: x.detach().cpu().numpy()                          # noqa: E731
    seg_np, obs1_np = cpu(seg), cpu(obs1)
    popup = np.where(cpu(shown), np.where(obs1_np, np.array([D.POPUP_BY_SEGMENT[s] for s in D.SEGMENTS])[seg_np],
                                          D.CONTROL_POPUP), "None")
    df = pd.DataFrame({
        "session_id": np.arange(n),
        "day": cpu(torch.randint(1, cfg["experiment"]["duration_days"] + 1, (n,), generator=g, device=dev)),
        "variant": cpu(variant),
        "audience_segment": np.array(D.SEGMENTS)[seg_np], "device_type": np.array(D.DEVICES)[cpu(dev_i)],
        "loyalty_tier": np.array(D.TIERS)[cpu(tier)], "funnel_stage": np.array(D.STAGES)[cpu(stage)],
        "time_on_site_sec": cpu(tos).astype(int), "pages_viewed": cpu(pages).astype(int),
        "scroll_depth_pct": cpu(scroll).astype(int), "exit_intent_detected": cpu(exit_intent),
        "cart_value_usd": cpu(cart), "historical_cvr": cpu(hist), "past_90d_sessions": cpu(sessions90).astype(int),
        "member_login_or_search": cpu(member_event), "popup_type": popup,
        "modal_shown": cpu(shown).astype(int), "modal_dismissed_immediately": cpu(dis).astype(int),
        "immediate_bounce": cpu(bounce).astype(int), "booked": cpu(booked).astype(int),
        "redeemed": cpu(redeemed).astype(int), "list_revenue_usd": cpu(list_rev),
        "revenue_usd": cpu(rev), "net_margin_usd": cpu(margin),
    })
    if truth:
        df = df.assign(z_intent=cpu(z), p0=cpu(p0), p1=cpu(p1), true_cate=cpu(cate), y0=cpu(y0).astype(int),
                       y1=cpu(y1).astype(int), shown1_potential=cpu(shown1).astype(int),
                       shown0_potential=cpu(shown0).astype(int), quadrant_true=np.array(D.QUADRANTS)[cpu(quad)])
    return df


def calibration_report(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    T = cfg["targets"]
    c, t_ = df[df.variant == 0], df[df.variant == 1]
    rows = [("CVR (pooled)", c.booked.mean(), t_.booked.mean(), T["pooled_cvr"]["control"], T["pooled_cvr"]["treatment"])]
    for s in D.SEGMENTS:
        rows.append((f"CVR {s}", c[c.audience_segment == s].booked.mean(), t_[t_.audience_segment == s].booked.mean(),
                     *T["cvr"][s]))
    rows += [("modal_shown", c.modal_shown.mean(), t_.modal_shown.mean(), T["modal_shown"]["control"],
              T["modal_shown"]["treatment"]),
             ("dismissed | shown", c[c.modal_shown == 1].modal_dismissed_immediately.mean(),
              t_[t_.modal_shown == 1].modal_dismissed_immediately.mean(), T["dismissed_given_shown"]["control"],
              T["dismissed_given_shown"]["treatment"]),
             ("immediate_bounce", c.immediate_bounce.mean(), t_.immediate_bounce.mean(),
              T["immediate_bounce"]["control"], T["immediate_bounce"]["treatment"]),
             ("net_margin / visitor ($)", c.net_margin_usd.mean(), t_.net_margin_usd.mean(), np.nan, np.nan)]
    out = pd.DataFrame(rows, columns=["metric", "control", "treatment", "target_control", "target_treatment"])
    out["rel_lift_realised"] = out.treatment / out.control - 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    data = generate(a.n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(a.out, index=False)
    pd.set_option("display.width", 200)
    print(calibration_report(data).round(4).to_string(index=False))
    print(data.quadrant_true.value_counts(normalize=True).round(3).to_dict())
    log.info("wrote %s (%d rows)", a.out, len(data))
