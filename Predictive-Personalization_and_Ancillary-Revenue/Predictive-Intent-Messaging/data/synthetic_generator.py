"""GPU-accelerated generator of hotel direct-website sessions for the THN Predictive Intent Messaging test.

120,000 sessions: 50,000 Abigail's Hotel + 70,000 SENTIDO Resorts.  Control = standard booking engine.  Treatment =
predictive intent layer: a noisy deployed trigger score gates a message (Price-Match / Direct-Perk / Flex-Cancel) and
low-risk sessions see nothing.  Every session carries potential outcomes under both arms (one coupled uniform draw per
funnel stage) so individual effects are known.  Calibration is exact on the realised sample:

  * session-start (non-bounce) and conditional-booking intercepts are solved on the control arm per brand,
  * one effect-scale kappa per brand is solved on the treatment arm so the arm CVR hits the target,
  * a closed-form room-category upsell on shown bookers makes treatment ADR hit the target.

    Abigail's  CVR 1.85% -> 3.29% (+77.8%)  ADR $245.10 -> $246.40
    SENTIDO    CVR 1.40% -> 3.40% (+142.9%) ADR $210.20 -> $211.80

    python data/synthetic_generator.py [--n 120000] [--out data/sessions.parquet]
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

CH_Z = [-0.55, 0.0, 0.30, 0.55, -0.20]          # channel offsets on latent booking intent
CH_PC = [1.25, 0.10, -0.65, -0.75, 0.20]        # channel offsets on latent price-comparison tendency
LOY_Z = [0.0, 0.30, 0.85]
BASE_EFF = {"Abigails_Hotel": [1.00, 0.85, 0.50], "SENTIDO_Resorts": [1.05, 1.15, 0.60]}   # PM, perk, flex


def bisect(fn, target: float, lo: float, hi: float, iters: int = 50) -> float:
    """Solve fn(x) = target for an increasing fn."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) < target:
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
    prof = cfg["brand_profile"]

    # ---------------- brand, channel, loyalty, device --------------------------------------------------------
    tot = sum(cfg["brand_n"].values())
    n0 = int(round(n * cfg["brand_n"][D.BRANDS[0]] / tot))
    brand = torch.cat([torch.zeros(n0, dtype=torch.long, device=dev), torch.ones(n - n0, dtype=torch.long, device=dev)])
    brand = brand[torch.randperm(n, generator=g, device=dev)]

    def draw(key: str) -> torch.Tensor:
        mix = t([cfg[key][b] for b in D.BRANDS])
        return torch.multinomial(mix[brand], 1, generator=g).squeeze(1)

    ch, loy, dev_i = draw("channel_mix"), draw("loyalty_mix"), draw("device_mix")
    ch_z, ch_pc, loy_z = t(CH_Z)[ch], t(CH_PC)[ch], t(LOY_Z)[loy]
    mobile, desktop = (dev_i == 0).float(), (dev_i == 1).float()
    is_b1 = (brand == 1).float()
    is_ota = (ch == 0).float()

    # ---------------- latent traits and telemetry ------------------------------------------------------------
    z = N(n) + ch_z + loy_z                                         # booking intent
    pc = ch_pc + 0.6 * N(n) - 0.30 * loy.float()                    # price-comparison tendency
    hes = 0.6 * N(n) - 0.35 * z + 0.25 * mobile + 0.25 * is_b1      # hesitation
    dl = 0.6 * N(n) + 0.3 * pc                                      # date flexibility / shopping
    hover = torch.poisson(torch.exp(-0.35 + 0.95 * pc), generator=g).clamp(0, 12)
    datechg = torch.poisson(torch.exp(0.20 + 0.55 * dl), generator=g).clamp(0, 12)
    upscroll = torch.poisson(torch.exp(-0.70 + 0.60 * pc + 0.40 * hes - 0.15 * z), generator=g).clamp(0, 10)
    tob = torch.exp(np.log(95.0) + 0.38 * z - 0.15 * hes + 0.45 * N(n)).clamp(5, 480).round()
    idle = (torch.exp(2.1 + 0.85 * hes + 0.30 * N(n)) - 1).clamp(0, 240).round()
    visits = torch.poisson(torch.exp(-0.2 + 0.9 * loy.float() + 0.35 * z), generator=g).clamp(0, 60)
    p_hist = sig(-4.1 + 1.0 * z + 0.3 * loy.float())
    hist = torch.where(visits > 0, p_hist * torch.exp(0.25 * N(n)), zeros)
    hist_z = (hist - hist.mean()) / hist.std().clamp_min(1e-6)

    # stratified randomisation within brand x channel
    variant = torch.zeros(n, dtype=torch.long, device=dev)
    for b in range(2):
        for c in range(len(D.CHANNELS)):
            idx = torch.nonzero((brand == b) & (ch == c)).squeeze(1)
            perm = idx[torch.randperm(len(idx), generator=g, device=dev)]
            variant[perm[: int(round(p_treat * len(idx)))]] = 1
    obs1, obs0 = variant == 1, variant == 0

    # ---------------- deployed trigger score (observables + noise) -> who would see a message ----------------
    gate_s = (0.9 * hover + 0.7 * upscroll + idle / 25.0 + 0.3 * datechg - tob / 120.0 - 0.8 * (loy == 2).float()
              + cfg["gate"]["noise_sd"] * N(n))
    gate = torch.zeros(n, dtype=torch.bool, device=dev)
    for b in range(2):
        m = brand == b
        thr = torch.quantile(gate_s[m][:2_000_000], 1 - cfg["gate"]["shown_share_treatment"])
        gate |= m & (gate_s >= thr)
    s_pm = hover + 0.7 * upscroll + 1.0 * is_ota
    s_pk = idle / 12.0
    s_fx = 0.8 * datechg
    msg = 1 + torch.stack([s_pm, s_pk, s_fx], 1).argmax(1)           # 1 PM, 2 Perk, 3 Flex
    shown1 = gate

    # ---------------- effect structure (per message, at kappa=1, logit scale) --------------------------------
    aff = torch.stack([sig(1.6 * pc - 0.3), sig(1.6 * hes - 0.2), sig(1.6 * dl - 0.2)], 1)      # (n,3)
    shrink = 0.08 + 1.0 * sig(-2.0 * (z - 0.4))
    base = t(BASE_EFF["Abigails_Hotel"]).expand(n, 3).clone()
    base[brand == 1] = t(BASE_EFF["SENTIDO_Resorts"])
    dnd_pen = torch.where(z > 1.3, -0.45 - 0.35 * N(n).abs(), zeros)       # message annoys committed bookers
    eff_act = base * aff * shrink[:, None] + dnd_pen[:, None]               # (n,3) raw effect of each message
    eff_own = eff_act.gather(1, (msg - 1)[:, None]).squeeze(1)

    # ---------------- control response: start (non-bounce) and booking given start ---------------------------
    u_s, u_b = U(n), U(n)
    ls = 1.55 * z - 0.55 * pc - 0.45 * hes + 0.20 * desktop
    lb = 0.70 * z + 0.30 * hist_z - 0.25 * pc + 0.20 * desktop
    T = cfg["targets"]
    a_s, a_b, kappa = zeros.clone(), zeros.clone(), {}
    for b, name in enumerate(D.BRANDS):
        m, m0, m1 = brand == b, (brand == b) & obs0, (brand == b) & obs1
        tg = T[name]
        s_int = bisect(lambda a: (u_s < sig(a + ls))[m0].double().mean().item(), 1 - tg["bounce"][0], -25, 25)
        b_int = bisect(lambda a: ((u_s < sig(s_int + ls)) & (u_b < sig(a + lb)))[m0].double().mean().item(),
                       tg["cvr"][0], -25, 25)
        a_s[m], a_b[m] = s_int, b_int
        sh = shown1.float()
        kappa[name] = bisect(
            lambda k: ((u_s < sig(s_int + ls + 0.4 * k * eff_own * sh)) &
                       (u_b < sig(b_int + lb + k * eff_own * sh)))[m1].double().mean().item(),
            tg["cvr"][1], 0.0, 40.0)
    kap = torch.where(brand == 0, kappa[D.BRANDS[0]], kappa[D.BRANDS[1]]).float() if False else \
        t([kappa[D.BRANDS[0]], kappa[D.BRANDS[1]]])[brand]
    log.info("effect scale kappa: %s", {k: round(v, 3) for k, v in kappa.items()})

    ps0, pb0 = sig(a_s + ls), sig(a_b + lb)
    sh = shown1.float()
    ps1, pb1 = sig(a_s + ls + 0.4 * kap * eff_own * sh), sig(a_b + lb + kap * eff_own * sh)
    s0, s1 = u_s < ps0, u_s < ps1
    y0, y1 = s0 & (u_b < pb0), s1 & (u_b < pb1)
    p0, p1 = ps0 * pb0, ps1 * pb1
    started = torch.where(obs1, s1, s0)
    booked = torch.where(obs1, y1, y0)
    shown = shown1 & obs1
    # per-action booking probability for the bandit simulator (action 0 = holdout)
    p_act = [p0]
    for k in range(3):
        e = eff_act[:, k]
        p_act.append(sig(a_s + ls + 0.4 * kap * e) * sig(a_b + lb + kap * e))
    p_act = torch.stack(p_act, 1)

    # ---------------- ADR: lognormal draw, brand mean fixed on control bookers, upsell on shown bookers -------
    adr_mult = torch.exp(0.10 * N(n))                          # room-class mix noise (CV ~10%), independent of traffic
    # room-category upsell appetite h_i (higher for high-intent / desktop / club guests); level k solved in closed form
    h_up = 0.5 + sig(0.8 * z + 0.5 * desktop + 0.4 * (loy == 2).float() - 0.4)
    adr0, upsell = zeros.clone(), zeros.clone()
    for b, name in enumerate(D.BRANDS):
        m0, m1 = (brand == b) & obs0 & booked, (brand == b) & obs1 & booked
        # room-class draws are normalised per arm so both arms' bookers start from the same base ADR; the upsell
        # below is then the only systematic difference (no sampling noise can flip its sign)
        for mb, mo in ((m0, (brand == b) & obs0), (m1, (brand == b) & obs1)):
            adr0[mo] = adr_mult[mo] * (T[name]["adr"][0] / adr_mult[mb].mean().item())
        tot_t = adr0[m1].sum().item()
        k_up = (m1.sum().item() * T[name]["adr"][1] - tot_t) / (adr0[m1 & shown1] * h_up[m1 & shown1]).sum().item()
        upsell[brand == b] = k_up * h_up[brand == b]
    adr1 = adr0 * (1 + upsell * shown1.float())
    adr_obs = torch.where(obs1, adr1, adr0)
    nmean = t([prof[b]["nights_mean"] for b in D.BRANDS])[brand]
    nights = (1 + torch.poisson(nmean - 1, generator=g)).clamp(1, 14)
    room_rev = adr_obs * nights

    # ---------------- OTA leakage, perk costs, margin --------------------------------------------------------
    would_ota = U(n) < sig(-1.2 + 1.8 * pc - 0.4 * z)               # would book via an OTA if not booking direct
    comm = t([prof[b]["ota_commission"][0] for b in D.BRANDS])[brand] + U(n) * t(
        [prof[b]["ota_commission"][1] - prof[b]["ota_commission"][0] for b in D.BRANDS])[brand]
    ota_booked = ~booked & would_ota
    recaptured = obs1 & y1 & ~y0 & would_ota
    commission = torch.where(ota_booked, comm * room_rev, zeros)
    commission_saved = torch.where(recaptured, comm * room_rev, zeros)
    cost_by_msg = torch.stack([zeros, zeros, t([prof[b]["perk_cost_usd"] for b in D.BRANDS])[brand],
                               t([prof[b]["flex_cost_usd"] for b in D.BRANDS])[brand]], 1)
    msg_cost = cost_by_msg.gather(1, msg[:, None]).squeeze(1)
    redeemed = booked & shown & (U(n) < 0.90)
    mr = t([prof[b]["margin_rate"] for b in D.BRANDS])[brand]
    perk_cost = torch.where(redeemed, msg_cost, zeros)
    margin = torch.where(booked, room_rev * mr - perk_cost, zeros)
    net_rev = torch.where(booked, room_rev - perk_cost, zeros) + torch.where(ota_booked, room_rev - commission, zeros)

    cate = p1 - p0
    thr, sure = cfg["causal_ml"]["tau_threshold"], cfg["causal_ml"]["sure_thing_p0"]
    sure_thing = (p0 >= sure) & (p0 >= 0.4 * p1)
    quad = torch.where(cate < -thr, 3, torch.where(sure_thing, 1, torch.where(cate > thr, 0, 2)))

    cpu = lambda x: x.detach().cpu().numpy()                          # noqa: E731
    msg_np = cpu(torch.where(shown, msg, torch.zeros_like(msg)))
    df = pd.DataFrame({
        "session_id": np.arange(n),
        "day": cpu(torch.randint(1, cfg["experiment"]["duration_days"] + 1, (n,), generator=g, device=dev)),
        "variant": cpu(variant),
        "brand": np.array(D.BRANDS)[cpu(brand)], "referrer_channel": np.array(D.CHANNELS)[cpu(ch)],
        "user_loyalty_status": np.array(D.LOYALTY)[cpu(loy)], "device_type": np.array(D.DEVICES)[cpu(dev_i)],
        "rate_comparison_hover_count": cpu(hover).astype(int), "date_picker_changes": cpu(datechg).astype(int),
        "time_on_booking_engine_sec": cpu(tob).astype(int), "scroll_velocity_up_spikes": cpu(upscroll).astype(int),
        "idle_hesitation_sec": cpu(idle).astype(int), "historical_direct_cvr": cpu(hist),
        "past_site_visits": cpu(visits).astype(int), "gate_score": cpu(gate_s),
        "message_shown": np.array(D.MESSAGES)[msg_np], "shown": cpu(shown).astype(int),
        "checkout_started": cpu(started).astype(int), "bounced": (1 - cpu(started)).astype(int),
        "booked": cpu(booked).astype(int), "adr_usd": np.where(cpu(booked), cpu(adr_obs), 0.0).round(2),
        "nights": cpu(nights).astype(int), "room_revenue_usd": np.where(cpu(booked), cpu(room_rev), 0.0).round(2),
        "redeemed": cpu(redeemed).astype(int), "perk_cost_usd": cpu(perk_cost).round(2), "ota_booked": cpu(ota_booked).astype(int),
        "ota_commission_usd": cpu(commission).round(2), "commission_saved_usd": cpu(commission_saved).round(2),
        "net_margin_usd": cpu(margin).round(2), "net_revenue_usd": cpu(net_rev).round(2),
    })
    if truth:
        df = df.assign(z_intent=cpu(z), p0=cpu(p0), p1=cpu(p1), true_cate=cpu(cate), y0=cpu(y0).astype(int),
                       y1=cpu(y1).astype(int), bounce0=(1 - cpu(s0)).astype(int), bounce1=(1 - cpu(s1)).astype(int),
                       p_bounce_true=cpu(1 - ps0), shown1_potential=cpu(shown1).astype(int),
                       msg_potential=cpu(msg).astype(int), adr0=cpu(adr0), upsell_u=cpu(upsell),
                       true_adr_cate=cpu(adr0 * upsell * shown1.float()),
                       p_act0=cpu(p_act[:, 0]), p_act1=cpu(p_act[:, 1]), p_act2=cpu(p_act[:, 2]),
                       p_act3=cpu(p_act[:, 3]), kappa=cpu(kap), quadrant_true=np.array(D.QUADRANTS)[cpu(quad)])
    return df


def calibration_report(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    rows = []
    for b in D.BRANDS:
        T = cfg["targets"][b]
        c, t_ = df[(df.brand == b) & (df.variant == 0)], df[(df.brand == b) & (df.variant == 1)]
        rows += [(f"{b} CVR", c.booked.mean(), t_.booked.mean(), *T["cvr"]),
                 (f"{b} ADR ($)", c.loc[c.booked == 1, "adr_usd"].mean(), t_.loc[t_.booked == 1, "adr_usd"].mean(),
                  *T["adr"]),
                 (f"{b} bounce", c.bounced.mean(), t_.bounced.mean(), *T["bounce"]),
                 (f"{b} shown share", c.shown.mean(), t_.shown.mean(), 0.0, cfg["gate"]["shown_share_treatment"])]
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
