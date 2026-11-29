"""GPU generator of CRM guest / email-send records for the micro-segmentation vs batch-and-blast experiment.

120,000 rows = 20,000 Hotel Wailea guests + 100,000 Revinate-benchmark email sends.  Every row is a recipient with a
pre-campaign CRM profile (RFM, stay history, ancillary spend, booking lead time, engagement) and a randomised arm:

    campaign_type 0 = Batch-and-Blast (generic "10% Off Your Next Stay", audience 50,000+)
    campaign_type 1 = Behavioural micro-segment (personalised offer + timing, audience < 5,000)

Every row also carries potential outcomes under both arms (one coupled uniform per funnel stage), so individual
effects are known.  Calibration is exact on the REALISED sample, to the integer count:

  * control intercepts are solved per funnel stage (open -> click -> convert, unsubscribe, repeat stay),
  * one effect-scale `kappa` per stage per tier is solved on the treatment arm,
  * a closed-form suite/experience upsell makes treatment ADR hit its target.

    Revinate  open 18.2% -> 43.3%   CTR 0.85% -> 4.20%   conversion 0.22% -> 2.21% (10.05x)   unsub 0.68% -> 0.19%
    Wailea    repeat guests 6.40% -> 12.82% (+100.3%)

All of this is SIMULATED data calibrated to the stated benchmark figures - not real Revinate or Hotel Wailea data.

    python data/synthetic_generator.py [--n 120000] [--out data/crm_sends.parquet]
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
OUT_DEFAULT = ROOT / "data" / "crm_sends.parquet"
F64 = torch.float64

# per-archetype behaviour: stays, recency mean/sd (days), ancillary/room ratio, spa/dining/cabana shares, lead-time mean,
# season probabilities (Q1..Q4), engagement mean, contacts last 30d, per-stay spend multiplier, pre-repeat bias, slot bias
ARCH = {
    "Anniversary_Fine_Dining_Repeaters": dict(stays=3.2, rec=350, rec_sd=40, anc=0.28, sh=(.12, .62, .26), lead=70, seas=(.20, .25, .20, .35), eng=.62, contacts=3.0, spend=1.10, prebias=.6, slot=(0.0, 0.5, 0.0)),
    "Winter_Spa_Wellness_Escapists": dict(stays=2.6, rec=200, rec_sd=80, anc=0.30, sh=(.68, .20, .12), lead=55, seas=(.80, .10, .05, .05), eng=.55, contacts=3.5, spend=1.00, prebias=.2, slot=(0.5, 0.0, 0.2)),
    "Lead90_Oceanview_Suite_Loyalists": dict(stays=5.0, rec=160, rec_sd=60, anc=0.15, sh=(.25, .35, .40), lead=95, seas=(.25, .25, .25, .25), eng=.66, contacts=2.5, spend=1.60, prebias=.9, slot=(0.3, 0.0, 0.0)),
    "High_Ancillary_Weekend_Couples": dict(stays=2.2, rec=120, rec_sd=50, anc=0.55, sh=(.35, .35, .30), lead=25, seas=(.20, .30, .35, .15), eng=.50, contacts=4.0, spend=0.95, prebias=.0, slot=(0.0, 0.0, 0.8)),
    "Honeymoon_Cabana_Seekers": dict(stays=1.3, rec=240, rec_sd=90, anc=0.35, sh=(.22, .18, .60), lead=150, seas=(.15, .35, .35, .15), eng=.58, contacts=3.0, spend=1.25, prebias=-.3, slot=(0.0, 0.6, 0.2)),
    "Q4_Festive_Planners": dict(stays=2.8, rec=300, rec_sd=70, anc=0.22, sh=(.20, .50, .30), lead=120, seas=(.03, .07, .05, .85), eng=.52, contacts=4.5, spend=1.15, prebias=.1, slot=(0.2, 0.2, 0.0)),
    "Lapsed_Value_Seekers": dict(stays=1.6, rec=560, rec_sd=90, anc=0.06, sh=(.30, .30, .40), lead=40, seas=(.25, .25, .25, .25), eng=.22, contacts=6.5, spend=0.55, prebias=-.6, slot=(0.0, 0.3, 0.0)),
    "One_Time_Deal_Hunters": dict(stays=1.1, rec=450, rec_sd=110, anc=0.05, sh=(.30, .30, .40), lead=14, seas=(.25, .25, .25, .25), eng=.30, contacts=8.5, spend=0.50, prebias=-.8, slot=(0.0, 0.0, 0.5)),
}
TIER_BASE_STAY_SPEND = {D.WAILEA: 3200.0, D.REVINATE: 560.0}
HOTEL_TIER_MULT = {"Luxury_Resort": 1.6, "Upper_Upscale": 1.0, "Urban_Select": 0.8, "Midscale_Value": 0.6}


# ---------------------------------------------------------------------------------------------------------------
# calibration helpers
# ---------------------------------------------------------------------------------------------------------------
def bisect_count(fn, target: int, lo: float, hi: float, increasing: bool = True, iters: int = 90) -> float:
    """Solve fn(x) == target for an integer-valued monotone fn.  Returns the boundary point, where fn jumps to target."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = fn(mid)
        below = (c < target) if increasing else (c > target)
        if below:
            lo = mid
        else:
            hi = mid
    return hi


def _cohort_sizes(rng: np.random.Generator, k: int, total: int, lo: int, hi: int) -> np.ndarray:
    """Seeded micro-campaign sizes in [lo, hi] summing exactly to `total`."""
    w = rng.lognormal(0.0, 0.55, k)
    s = w / w.sum() * total
    for _ in range(200):
        s = np.clip(s, lo, hi)
        free = (s > lo + 1e-9) & (s < hi - 1e-9)
        diff = total - s.sum()
        if abs(diff) < 1e-6 or not free.any():
            break
        s[free] += diff * s[free] / s[free].sum()
    out = np.floor(s).astype(int)
    rem = int(total - out.sum())
    order = np.argsort(-(s - out))
    i = 0
    while rem > 0:
        j = order[i % k]
        if out[j] < hi:
            out[j] += 1
            rem -= 1
        i += 1
    return out


def plan_cohorts(cfg: dict, tier: str, scale: float, seed: int) -> list[dict]:
    """Cohort plan for one tier: archetype, hotel tier, treatment audience size."""
    spec = cfg["cohorts"][tier]
    if tier == D.WAILEA:
        return [{"archetype": c["archetype"], "hotel_tier": "Luxury_Resort", "treat_n": max(10, int(round(c["treat_n"] * scale)))}
                for c in spec]
    rng = np.random.default_rng(seed + 11)
    combos = [(a, h) for a in D.ARCHETYPES for h in spec["hotel_tiers"]]
    first = [combos[i] for i in (rng.permutation(len(combos)))]
    chosen, seen = [], set()
    for a, h in first:                                           # every archetype appears at least once
        if a not in seen:
            chosen.append((a, h))
            seen.add(a)
    for ch in first:
        if len(chosen) >= spec["n_cohorts"]:
            break
        if ch not in chosen:
            chosen.append(ch)
    chosen = chosen[: spec["n_cohorts"]]
    lo, hi = max(int(spec["size_min"] * scale), 10), max(int(spec["size_max"] * scale), 20)
    sizes = _cohort_sizes(rng, len(chosen), int(round(spec["treat_total"] * scale)), lo, hi)
    return [{"archetype": a, "hotel_tier": h, "treat_n": int(s)} for (a, h), s in zip(chosen, sizes)]


# ---------------------------------------------------------------------------------------------------------------
# one tier
# ---------------------------------------------------------------------------------------------------------------
def _gen_tier(tier: str, cfg: dict, scale: float, g: torch.Generator, dev: torch.device, truth: bool,
              id_offset: int) -> pd.DataFrame:
    seed = cfg["experiment"]["seed"]
    gen, econ = cfg["generator"], cfg["economics"][tier]
    T = cfg["targets"][tier]
    wailea = tier == D.WAILEA
    plan = plan_cohorts(cfg, tier, scale, seed)
    K = len(plan)
    treat_n = np.array([c["treat_n"] for c in plan])
    n = int(2 * treat_n.sum())
    log.info("%s: %d rows, %d cohorts (treatment audience %d..%d)", tier, n, K, treat_n.min(), treat_n.max())

    U = lambda *s: torch.rand(*s, generator=g, device=dev, dtype=F64)           # noqa: E731
    N = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=F64)          # noqa: E731
    t = lambda a: torch.as_tensor(a, device=dev, dtype=F64)                     # noqa: E731
    sig = torch.sigmoid
    zeros = torch.zeros(n, device=dev, dtype=F64)

    # ---- cohort membership (shuffled rows) --------------------------------------------------------------------
    cidx = torch.repeat_interleave(torch.arange(K, device=dev), torch.as_tensor(2 * treat_n, device=dev))
    cidx = cidx[torch.randperm(n, generator=g, device=dev)]
    arch_of = torch.as_tensor([D.ARCHETYPES.index(c["archetype"]) for c in plan], device=dev)
    hot_of = torch.as_tensor([D.HOTEL_TIERS.index(c["hotel_tier"]) for c in plan], device=dev)
    a, hot = arch_of[cidx], hot_of[cidx]
    P = lambda key: t([ARCH[nm][key] for nm in D.ARCHETYPES])[a]                # noqa: E731
    P3 = lambda key: t([ARCH[nm][key] for nm in D.ARCHETYPES])[a]               # (n,3|4) tuples -> tensor   # noqa: E731

    # ---- pre-campaign CRM profile -----------------------------------------------------------------------------
    zr = N(n)                                                                    # latent receptivity
    stays = (1 + torch.poisson(((P("stays") - 1).clamp_min(0.05) * torch.exp(0.25 * zr)), generator=g)).clamp(1, 12)
    dsl = (P("rec") + P("rec_sd") * N(n)).clamp(15, 730).round()
    lead = (P("lead") * torch.exp(0.28 * N(n))).clamp(3, 240).round()
    season = torch.multinomial(P3("seas"), 1, generator=g).squeeze(1)
    hmult = t([HOTEL_TIER_MULT[h] for h in D.HOTEL_TIERS])[hot] if not wailea else torch.ones(n, device=dev, dtype=F64)
    per_stay = TIER_BASE_STAY_SPEND[tier] * hmult * P("spend") * torch.exp(0.35 * N(n))
    room_spend = (stays * per_stay * torch.exp(0.20 * N(n))).clamp(300, 18000)
    anc_total = room_spend * P("anc") * torch.exp(0.40 * N(n))
    shares = torch.softmax(torch.log(P3("sh")) + 0.35 * N(n, 3), dim=1)
    spa, dining, cabana = (anc_total[:, None] * shares).unbind(1)
    eng = (P("eng") + 0.17 * zr + 0.07 * N(n)).clamp(0.02, 0.99)
    prerep = sig(-1.9 + 0.30 * (stays - 3) + 0.55 * zr + 0.35 * N(n) + P("prebias"))
    contacts = torch.poisson(P("contacts") * torch.exp(0.18 * N(n)), generator=g).clamp(0, 30)
    ps_log = torch.log(room_spend / stays) + 0.2 * N(n)
    q = torch.quantile(ps_log[: min(n, 2_000_000)], t([0.35, 0.70, 0.90]))
    suite = (ps_log[:, None] > q[None, :]).sum(1)

    def quint(x: torch.Tensor) -> torch.Tensor:
        r = (x + 1e-6 * N(n)).argsort().argsort().to(F64) / max(n - 1, 1)
        return torch.floor(r * 5).clamp(0, 4) + 1

    rfm = (6 - quint(dsl)) + quint(stays) + quint(room_spend)

    # derived quantities used by the response model
    anc_sum = spa + dining + cabana
    spa_s, din_s, cab_s = spa / (anc_sum + 1), dining / (anc_sum + 1), cabana / (anc_sum + 1)
    anniv_gap = (365 - (dsl % 365)) % 365
    anniv_close = torch.exp(-(anniv_gap / 60.0) ** 2)
    eng_z, rec_z = (eng - 0.5) / 0.22, -(dsl - 300) / 170.0
    stays_z = (stays - 2.8) / 2.0
    anc_z = (torch.log(anc_sum / room_spend + 0.02) - np.log(0.25)) / 0.9
    fat_z = ((contacts - 4.5) / 3.0).clamp(-2, 3)
    pre_z = ((prerep - 0.2) / 0.15).clamp(-2, 3.5)
    dnd = sig(1.6 * (contacts - gen["sleeping_dog_contacts"][tier]))                 # contact-fatigue "sleeping dog" propensity

    # ---- randomisation: exactly half of each cohort -> micro-segment --------------------------------------------
    arm = torch.zeros(n, dtype=torch.long, device=dev)
    for k in range(K):
        idx = torch.nonzero(cidx == k).squeeze(1)
        perm = idx[torch.randperm(len(idx), generator=g, device=dev)]
        arm[perm[: int(treat_n[k])]] = 1
    obs1, obs0 = arm == 1, arm == 0
    n1 = int(obs1.sum())
    n0 = n - n1

    # ---- control response logits (intercepts solved below) and treatment effect shapes -----------------------------
    l_o = 1.10 * eng_z + 0.20 * rec_z + 0.15 * stays_z - 0.12 * fat_z
    l_c = 0.90 * eng_z + 0.35 * anc_z + 0.10 * stays_z
    l_v = 0.70 * eng_z + 0.40 * stays_z + 0.20 * anc_z + 0.30 * zr
    l_u = 0.55 * fat_z - 0.50 * eng_z - 0.20 * stays_z
    l_r = 0.55 * stays_z + 0.30 * eng_z + 0.45 * pre_z + 0.20 * zr + 0.15 * anniv_close
    l_prim = l_r if wailea else l_v
    lz = (l_prim - l_prim.mean()) / l_prim.std().clamp_min(1e-9)
    shrink = 0.30 + 0.90 * sig(-1.0 * lz)                                       # sure things gain less

    # personalisation match: affinity of each guest to each experiential offer
    aff = torch.stack([torch.full((n,), 0.20, device=dev, dtype=F64),
                       sig(4 * (spa_s - 0.30) + 1.0 * (season == 0).to(F64)),
                       sig(4 * (din_s - 0.30) + 0.8 * anniv_close),
                       sig(4 * (cab_s - 0.30) + 0.6 * (lead > 120).to(F64)),
                       sig(1.2 * stays_z + 2.2 * anniv_close - 1.2),
                       sig(0.035 * (lead - 70))], 1)                            # (n, 6); col 0 = generic blast offer
    rel, kbest = aff[:, 1:].max(1)
    kbest = kbest + 1

    def effects(rl: torch.Tensor) -> dict[str, torch.Tensor]:
        """Personalisation effect shapes (scaled by kappa and the cohort multiplier) for strength `rl`.
        Monotone in kappa for every guest, which is what keeps the integer-count bisection well posed."""
        return {"o": 0.30 + 0.70 * rl,
                "c": rl * (0.40 + 0.60 * sig(anc_z)),
                "v": rl * shrink,
                "u": -(0.45 + 0.55 * rl),
                "r": (0.50 + 0.70 * rl) * shrink}

    # contact-fatigue harm: a FIXED logit shift for guests already over-mailed (the "sleeping dogs"); not calibrated away
    H = {"o": -0.35 * dnd, "c": -0.70 * dnd, "v": -0.90 * dnd, "u": 1.20 * dnd, "r": -0.60 * dnd}

    # campaign-level random effect and the smaller-audience precision bonus
    treat_sz = t(treat_n)
    size_term = 1.0 + gen["size_precision_gamma"] * (-torch.log(treat_sz / 2000.0)).clamp(-1.0, 1.2)
    cm_k = torch.exp(gen["cohort_effect_sd"] * N(K)) * size_term
    cm = cm_k[cidx]
    E = effects(rel)

    # ---- coupled uniforms and exact calibration -------------------------------------------------------------------
    u_o, u_c, u_v, u_u, u_r = U(n), U(n), U(n), U(n), U(n)
    cnt = lambda m, x: int((m & x).sum().item())                                # noqa: E731
    tc = lambda rate, m: int(round(rate * int(m.sum())))                        # noqa: E731
    nrm = {"n0": n0, "n1": n1}

    a_o = bisect_count(lambda x: cnt(obs0, u_o < sig(x + l_o)), tc(T["open"][0], obs0), -40, 40)
    open0 = u_o < sig(a_o + l_o)
    a_c = bisect_count(lambda x: cnt(obs0, open0 & (u_c < sig(x + l_c))), tc(T["ctr"][0], obs0), -40, 40)
    click0 = open0 & (u_c < sig(a_c + l_c))
    a_u = bisect_count(lambda x: cnt(obs0, open0 & (u_u < sig(x + l_u))), tc(T["unsub"][0], obs0), -40, 40)
    k_o = bisect_count(lambda k: cnt(obs1, u_o < sig(a_o + l_o + k * cm * E["o"] + H["o"])), tc(T["open"][1], obs1), 0, 80)
    open1 = u_o < sig(a_o + l_o + k_o * cm * E["o"] + H["o"])
    k_c = bisect_count(lambda k: cnt(obs1, open1 & (u_c < sig(a_c + l_c + k * cm * E["c"] + H["c"]))), tc(T["ctr"][1], obs1), 0, 80)
    click1 = open1 & (u_c < sig(a_c + l_c + k_c * cm * E["c"] + H["c"]))
    k_u = bisect_count(lambda k: cnt(obs1, open1 & (u_u < sig(a_u + l_u + k * cm * E["u"] + H["u"]))), tc(T["unsub"][1], obs1),
                       0, 80, increasing=False)
    unsub0 = open0 & (u_u < sig(a_u + l_u))
    unsub1 = open1 & (u_u < sig(a_u + l_u + k_u * cm * E["u"] + H["u"]))
    kap = {"open": k_o, "ctr": k_c, "unsub": k_u}
    if wailea:
        a_r = bisect_count(lambda x: cnt(obs0, u_r < sig(x + l_r)), tc(T["repeat"][0], obs0), -40, 40)
        k_r = bisect_count(lambda k: cnt(obs1, u_r < sig(a_r + l_r + k * cm * E["r"] + H["r"])), tc(T["repeat"][1], obs1), 0, 80)
        y0, y1 = u_r < sig(a_r + l_r), u_r < sig(a_r + l_r + k_r * cm * E["r"] + H["r"])
        kap["repeat"] = k_r
        conv0 = conv1 = None
    else:
        a_v = bisect_count(lambda x: cnt(obs0, click0 & (u_v < sig(x + l_v))), tc(T["cvr"][0], obs0), -40, 40)
        k_v = bisect_count(lambda k: cnt(obs1, click1 & (u_v < sig(a_v + l_v + k * cm * E["v"] + H["v"]))), tc(T["cvr"][1], obs1), 0, 80)
        conv0 = click0 & (u_v < sig(a_v + l_v))
        conv1 = click1 & (u_v < sig(a_v + l_v + k_v * cm * E["v"] + H["v"]))
        y0, y1 = conv0, conv1
        kap["cvr"] = k_v
    log.info("%s kappa: %s | cohort multiplier range %.2f..%.2f", tier, {k: round(v, 3) for k, v in kap.items()},
             cm_k.min().item(), cm_k.max().item())

    open_o, click_o = torch.where(obs1, open1, open0), torch.where(obs1, click1, click0)
    unsub_o = torch.where(obs1, unsub1, unsub0)
    prim = torch.where(obs1, y1, y0)

    # ---- true individual probabilities (probability space) -----------------------------------------------------
    po0, po1 = sig(a_o + l_o), sig(a_o + l_o + k_o * cm * E["o"] + H["o"])
    pc0, pc1 = sig(a_c + l_c), sig(a_c + l_c + k_c * cm * E["c"] + H["c"])
    pu0, pu1 = po0 * sig(a_u + l_u), po1 * sig(a_u + l_u + k_u * cm * E["u"] + H["u"])
    if wailea:
        p0, p1 = sig(a_r + l_r), sig(a_r + l_r + k_r * cm * E["r"] + H["r"])
    else:
        p0 = po0 * pc0 * sig(a_v + l_v)
        p1 = po1 * pc1 * sig(a_v + l_v + k_v * cm * E["v"] + H["v"])
    cate, ucate = p1 - p0, pu1 - pu0
    qd = cfg["quadrant"][tier]
    sleeping = (cate < -qd["tau"]) | (ucate > qd["unsub_harm"])
    sure = (p0 >= qd["sure_p0"]) & (p0 >= qd["sure_ratio"] * p1) & ~sleeping
    pers = (cate > qd["tau"]) & ~sure & ~sleeping
    quad = torch.where(sleeping, 3, torch.where(sure, 1, torch.where(pers, 0, 2)))

    # per-offer primary-outcome probability for the bandit simulator (offer 0 = generic blast = control probability)
    p_act = [p0]
    for kk in range(1, 6):
        Ek = effects(aff[:, kk])
        if wailea:
            p_act.append(sig(a_r + l_r + k_r * cm * Ek["r"] + H["r"]))
        else:
            p_act.append(sig(a_o + l_o + k_o * cm * Ek["o"] + H["o"]) * sig(a_c + l_c + k_c * cm * Ek["c"] + H["c"]) *
                         sig(a_v + l_v + k_v * cm * Ek["v"] + H["v"]))
    p_act = torch.stack(p_act, 1)
    slot_pref = torch.softmax(t([ARCH[nm]["slot"] for nm in D.ARCHETYPES])[a] + 0.7 * N(n, 3), 1)
    subj_pref = torch.softmax(torch.stack([0.8 * eng_z * -1 + 0.4 * N(n), 0.8 * eng_z * 0 + 0.3 * stays_z + 0.4 * N(n)], 1), 1)

    # ---- time to repeat booking (Wailea) ------------------------------------------------------------------------
    season_day = 45.0 + 90.0 * season.to(F64)
    window = (0.55 * anniv_gap + 0.45 * season_day - 0.5 * lead + 18.0 * N(n)).clamp(10, 340)
    sig_arm = torch.where(obs1, gen["repeat_sigma_days"]["treatment"], gen["repeat_sigma_days"]["control"])
    horizon = cfg["experiment"]["horizon_days"]
    t_event = (window + sig_arm * N(n)).clamp(3, horizon - 1).round()
    days_to_repeat = torch.where(prim, t_event, torch.full_like(t_event, float(horizon))) if wailea else None

    # ---- ADR, nights, revenue, OTA leakage, offer cost ------------------------------------------------------------
    adr_mult = torch.exp(0.10 * N(n))
    h_up = 0.5 + sig(0.8 * stays_z + 0.5 * anc_z + 0.3 * eng_z - 0.4)
    m0b, m1b = obs0 & prim, obs1 & prim
    adr0 = zeros.clone()
    for mb, mo, tgt in ((m0b, obs0, T["adr"][0]), (m1b, obs1, T["adr"][1])):
        adr0[mo] = adr_mult[mo] * (T["adr"][0] / adr_mult[mb].mean().item())    # same base ADR in both arms
    k_up = (m1b.sum().item() * T["adr"][1] - adr0[m1b].sum().item()) / (adr0[m1b] * h_up[m1b]).sum().item()
    adr_obs = torch.where(obs1, adr0 * (1 + k_up * h_up), adr0)
    nights = (1 + torch.poisson(torch.full((n,), econ["nights_mean"] - 1, device=dev, dtype=F64), generator=g)).clamp(1, 14)
    room_rev = torch.where(prim, adr_obs * nights, zeros)
    would_ota = U(n) < sig(np.log(econ["would_ota_rate"] / (1 - econ["would_ota_rate"])) + 0.4 * N(n) - 0.3 * eng_z)
    comm_rate = econ["ota_commission"][0] + U(n) * (econ["ota_commission"][1] - econ["ota_commission"][0])
    induced = y1 & ~y0
    if wailea:
        ota_booked = prim & would_ota & ~(obs1 & induced)                       # induced repeats book direct
    else:
        ota_booked = torch.zeros(n, dtype=torch.bool, device=dev)               # email conversions are direct by construction
    ota_comm = torch.where(ota_booked, comm_rate * room_rev, zeros)
    redeemed = prim & obs1 & (U(n) < 0.90)
    offer_cost = torch.where(redeemed, torch.full((n,), econ["offer_cost_usd"], device=dev, dtype=F64), zeros)
    net_rev = torch.where(prim, room_rev - ota_comm - offer_cost, zeros)

    # ---- campaign identity ---------------------------------------------------------------------------------------
    blasts = cfg["blasts"][tier]
    blast_pick = torch.randint(0, len(blasts), (n,), generator=g, device=dev)
    blast_size = t(blasts)[blast_pick]
    audience = torch.where(obs1, treat_sz[cidx], blast_size)
    send_day = torch.randint(1, cfg["experiment"]["duration_days"] + 1, (n,), generator=g, device=dev)

    cpu = lambda x: x.detach().cpu().numpy()                                    # noqa: E731
    prefix = "WAI" if wailea else "REV"
    cohort_ids = np.array([f"{prefix}-C{i + 1:02d}" for i in range(K)])
    lab = cfg["archetype_label"]
    cohort_names = np.array([lab[c["archetype"]] + ("" if wailea else f" | {c['hotel_tier'].replace('_', ' ')}") for c in plan])
    blast_ids = np.array([f"{prefix}-BLAST-{chr(65 + i)}" for i in range(len(blasts))])
    ci, bi = cpu(cidx), cpu(blast_pick)
    arm_np = cpu(arm)
    nan = np.full(n, np.nan)
    df = pd.DataFrame({
        "guest_id": np.arange(n) + id_offset, "property_cohort": tier, "hotel_tier": np.array(D.HOTEL_TIERS)[cpu(hot)],
        "cohort_id": cohort_ids[ci], "cohort_name": cohort_names[ci], "campaign_type": arm_np,
        "campaign_id": np.where(arm_np == 1, cohort_ids[ci], blast_ids[bi]),
        "campaign_audience_size": cpu(audience).astype(int), "send_day": cpu(send_day),
        "past_stays_count": cpu(stays).astype(int), "days_since_last_stay": cpu(dsl).astype(int),
        "historical_room_spend_usd": cpu(room_spend).round(2), "spa_wellness_spend_usd": cpu(spa).round(2),
        "fine_dining_wine_spend_usd": cpu(dining).round(2), "excursion_cabana_spend_usd": cpu(cabana).round(2),
        "historical_booking_lead_time_days": cpu(lead).astype(int),
        "preferred_season_quarter": np.array(D.SEASONS)[cpu(season)],
        "last_suite_category": np.array(D.SUITES)[cpu(suite)],
        "email_engagement_score": cpu(eng).round(4), "pre_campaign_repeat_rate": cpu(prerep).round(4),
        "contacts_last_30d": cpu(contacts).astype(int), "rfm_score": cpu(rfm).astype(int),
        "offer_sent": np.where(arm_np == 1, np.array(D.OFFERS)[cpu(kbest)], D.OFFERS[0]),
        "opened": cpu(open_o).astype(int), "clicked": cpu(click_o).astype(int),
        "converted": nan if wailea else cpu(prim).astype(float),
        "unsubscribed": cpu(unsub_o).astype(int),
        "repeat_booking": cpu(prim).astype(float) if wailea else nan,
        "days_to_repeat": cpu(days_to_repeat) if wailea else nan,
        "y_primary": cpu(prim).astype(int),
        "adr_usd": np.where(cpu(prim), cpu(adr_obs), 0.0).round(2), "nights": np.where(cpu(prim), cpu(nights), 0).astype(int),
        "room_revenue_usd": cpu(room_rev).round(2), "offer_cost_usd": cpu(offer_cost).round(2),
        "ota_booked": cpu(ota_booked).astype(int), "ota_commission_usd": cpu(ota_comm).round(2),
        "net_revenue_usd": cpu(net_rev).round(2),
    })
    if truth:
        df = df.assign(
            archetype_true=np.array(D.ARCHETYPES)[cpu(a)], rel_true=cpu(rel), best_offer_true=cpu(kbest).astype(int),
            cohort_effect_true=cpu(cm), p0=cpu(p0), p1=cpu(p1), true_cate=cpu(cate), y0=cpu(y0).astype(int),
            y1=cpu(y1).astype(int), p_unsub0=cpu(pu0), p_unsub1=cpu(pu1), true_unsub_cate=cpu(ucate),
            p_open0=cpu(po0), p_open1=cpu(po1), quadrant_true=np.array(D.QUADRANTS)[cpu(quad)],
            window_day_true=cpu(window), optimal_send_day_true=cpu((window - gen["nurture_lead_days"]).clamp_min(1)),
            **{f"p_act{k}": cpu(p_act[:, k]) for k in range(6)},
            **{f"slot_pref{k}": cpu(slot_pref[:, k]) for k in range(3)},
            **{f"subj_pref{k}": cpu(subj_pref[:, k]) for k in range(2)})
    return df


def generate(n: int | None = None, seed: int | None = None, cfg: dict | None = None, truth: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    if seed is not None:
        cfg = {**cfg, "experiment": {**cfg["experiment"], "seed": seed}}
    total = sum(cfg["tier_n"].values())
    scale = 1.0 if n is None else n / total
    dev = get_device()
    log_acceleration_status("data.generator")
    g = torch.Generator(device=dev).manual_seed(cfg["experiment"]["seed"])
    parts, off = [], 0
    for tier in D.TIERS:
        d = _gen_tier(tier, cfg, scale, g, dev, truth, off)
        off += len(d)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    log.info("generated %d rows on %s", len(df), dev)
    return df


# ---------------------------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------------------------
def calibration_report(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    rows = []
    for tier in D.TIERS:
        d = df[df.property_cohort == tier]
        c, t = d[d.campaign_type == 0], d[d.campaign_type == 1]
        T = cfg["targets"][tier]
        pairs = [("open", "opened"), ("ctr", "clicked"), ("unsub", "unsubscribed")]
        pairs += [("repeat", "repeat_booking")] if tier == D.WAILEA else [("cvr", "converted")]
        for key, col in pairs:
            rows.append((tier, key, c[col].mean(), t[col].mean(), *T[key], int(c[col].sum()), int(t[col].sum())))
        cb, tb = c[c.y_primary == 1], t[t.y_primary == 1]
        rows.append((tier, "adr", cb.adr_usd.mean(), tb.adr_usd.mean(), *T["adr"], len(cb), len(tb)))
    out = pd.DataFrame(rows, columns=["tier", "metric", "control", "treatment", "target_control", "target_treatment",
                                      "n_control_events", "n_treatment_events"])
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
    pd.set_option("display.width", 220)
    print(calibration_report(data).round(5).to_string(index=False))
    from src.utils import metrics as M
    cfg0 = load_config()
    print(M.cap_report(data, cfg0))
    for tr, s in M.tier_summaries(data).items():
        print(tr, "multiplier=%.3f" % s["multiplier"], "unsub_reduction=%.3f" % s["unsub_reduction"], s["srm"])
    for tr in D.TIERS:
        print(tr, data[data.property_cohort == tr].quadrant_true.value_counts(normalize=True).round(3).to_dict())
    log.info("wrote %s (%d rows)", a.out, len(data))
