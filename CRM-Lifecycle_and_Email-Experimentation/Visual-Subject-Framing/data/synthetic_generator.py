"""GPU generator of The Papandayan / Hotel Woodstock email sends for the Visual Subject Framing & Descriptive Copy experiment.

100,000 rows = 55,000 The Papandayan + 45,000 Hotel Woodstock, Pre-Arrival Upgrade and Promotional Stay emails.  One 2x2 factorial
(visual: Lifestyle | Room_Hero  x  copy: Vague | Descriptive) with balanced 25% allocation:  cell = 2 * visual_room + copy_descriptive.

One response model, logit-additive in guest propensities and in ground-truth heterogeneity, generates the funnel for ALL FOUR cells
from coupled uniforms (so individual treatment effects are known), and the observed row is the potential outcome of its assigned cell:

    open  -> click | open -> booking | click -> revenue | booking value ;  unsubscribe ;  hours to click

Calibration is exact on the REALISED sample, to the integer count: per cell, intercepts of the open / click|open / booking|click /
unsubscribe stages are solved by bisection on the assigned rows, and the booking value is scaled so Revenue Per Email (RPE) hits
its target to the cent.  Cells 0 and 1 are the user's quoted figures; Cells 2 and 3 are DERIVED ASSUMPTIONS (see config).
All of this is SIMULATED data - not real Papandayan / Woodstock data.

    python data/synthetic_generator.py [--n 100000] [--out data/email_sends.parquet]
"""
from __future__ import annotations

import argparse
import json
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
OUT_DEFAULT = ROOT / "data" / "email_sends.parquet"
CALIB_DEFAULT = ROOT / "outputs" / "calibration_report.json"
F64 = torch.float64
sig = torch.sigmoid


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def bisect_count(fn, target: int, lo: float = -14.0, hi: float = 14.0, iters: int = 90) -> float:
    """Solve fn(a) == target for a non-decreasing integer-valued fn.  Returns the flip point stepped 1e-10 into the plateau so a
    different floating-point summation order downstream cannot flip the marginal row back."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi + 1e-10


def _balanced(n: int, k: int, g: torch.Generator, dev: torch.device) -> torch.Tensor:
    return (torch.arange(n, device=dev) % k)[torch.randperm(n, generator=g, device=dev)]


def _pick(levels: list[str], probs: np.ndarray, n: int, g: torch.Generator, dev: torch.device) -> torch.Tensor:
    p = torch.as_tensor(probs / probs.sum(), device=dev, dtype=F64)
    return torch.multinomial(p, n, replacement=True, generator=g)


def generate(n_total: int | None = None, seed: int | None = None, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or load_config()
    dev = get_device()
    log_acceleration_status("data.generator")
    ex, hc, T = cfg["experiment"], cfg["heterogeneity"], cfg["targets"]
    seed = cfg["seed"] if seed is None else seed
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    scale = 1.0 if n_total is None else n_total / ex["n_total"]
    U = lambda *s: torch.rand(*s, generator=g, device=dev, dtype=F64).clamp(1e-12, 1 - 1e-12)   # noqa: E731
    N = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=F64)                            # noqa: E731
    t = lambda a: torch.as_tensor(a, device=dev, dtype=F64)                                       # noqa: E731

    # ---- property, balanced cell within property, campaign, segment, device, tier -----------------------------------------
    pn = D.PROPERTIES
    counts = {p: max(int(round(ex["property_n"][p] * scale)), 8) for p in pn}
    prop, cell = [], []
    for pi, p in enumerate(pn):
        prop.append(torch.full((counts[p],), pi, device=dev, dtype=torch.long))
        cell.append(_balanced(counts[p], 4, g, dev))
    prop, cell = torch.cat(prop), torch.cat(cell)
    n = len(prop)
    perm = torch.randperm(n, generator=g, device=dev)
    prop, cell = prop[perm], cell[perm]
    camp = (U(n) >= ex["campaign_share_pre_arrival"]).long()                    # 0 = Pre_Arrival, 1 = Promotional
    seg = torch.zeros(n, device=dev, dtype=torch.long)
    for pi, p in enumerate(pn):
        m = prop == pi
        seg[m] = _pick(D.SEGMENTS, np.array([cfg["segment_mix"][p][s] for s in D.SEGMENTS]), int(m.sum()), g, dev)
    dev_i = _pick(D.DEVICES, np.array([cfg["devices"][d] for d in D.DEVICES]), n, g, dev)
    tier = _pick(D.TIERS, np.array([cfg["room_tiers"][k] for k in D.TIERS]), n, g, dev)
    tier = torch.where((prop == 0) & (U(n) < 0.12), torch.clamp(tier + 1, max=3), tier)        # Papandayan skews to higher tiers

    # ---- latent traits and pre-campaign covariates ---------------------------------------------------------------------------
    seg_e = t([0.15, 0.05, -0.10, 0.10, 0.45])[seg]                              # engagement by segment
    seg_v = t([0.35, 0.10, -0.05, 0.05, 0.50])[seg]                              # value by segment
    e, v = N(n) + seg_e, N(n) + seg_v
    stays = (1 + torch.poisson(torch.exp(0.25 * e + 0.2 + 0.4 * (seg == 4).to(F64)), generator=g)).clamp(1, 12)
    contacts = torch.poisson(3.5 * torch.exp(0.25 * N(n)), generator=g).clamp(0, 30)
    days_pre = torch.randint(1, 8, (n,), generator=g, device=dev).to(F64)
    days_promo = (torch.exp(2.6 + 0.8 * N(n))).round().clamp(1, 60)
    days = torch.where(camp == 0, days_pre, days_promo)
    hist_open = sig(-1.55 + 0.85 * e + 0.25 * N(n)).clamp(0.02, 0.90)
    hist_ctr = (hist_open * sig(-2.2 + 0.55 * e + 0.30 * N(n))).clamp(0.002, 0.40)
    tier_mult = t([0.70, 1.0, 1.35, 2.10])[tier]
    pre_rpe = (4.0 * tier_mult * sig(-0.8 + 0.7 * e + 1.0 * v + 0.3 * N(n)) * torch.exp(0.35 * v)).clamp(0.05, 400)
    vf = torch.exp(0.55 * v - 0.5 * 0.55 ** 2)                                   # booking-value multiplier (known to pre-RPE via v)
    eps = torch.exp(0.45 * N(n) - 0.5 * 0.45 ** 2)

    # ---- ground-truth heterogeneity (centred over the population so intercepts stay interpretable) -------------------------
    mdev = t([hc["room_effect_by_device"][d] for d in D.DEVICES])[dev_i]
    mseg = t([hc["room_effect_by_segment"][s] for s in D.SEGMENTS])[seg]
    mrm = mdev * mseg
    mrm = mrm / mrm.mean()                                                        # mean 1
    mcp = t([hc["copy_effect_by_segment"][s] for s in D.SEGMENTS])[seg]
    mcp = mcp / mcp.mean()
    poff = t([cfg["properties"][p]["room_effect_offset"] for p in pn])[prop]
    mobile = (dev_i == 0).to(F64)
    pre_arr = (camp == 0).to(F64)
    fam = (seg == 2).to(F64)

    room = torch.tensor([0.0, 0.0, 1.0, 1.0], device=dev, dtype=F64)             # visual_room by cell
    copy = torch.tensor([0.0, 1.0, 0.0, 1.0], device=dev, dtype=F64)

    # stage logits by cell k (without intercept): (n, 4)
    z_open = 0.70 * e[:, None] + 0.30 * pre_arr[:, None] + 0.12 * mobile[:, None] + hc["beta_copy_open"] * (mcp[:, None] - 1) * copy[None]
    z_click = (0.55 * e[:, None] + 0.20 * pre_arr[:, None] - 0.10 * (days[:, None] / 30.0).clamp(0, 2)
               + room[None] * (hc["beta_room_ctor"] * (mrm[:, None] - 1) + poff[:, None] + 0.10 * mobile[:, None])
               + 0.15 * (mcp[:, None] - 1) * copy[None])
    z_book = (0.45 * e[:, None] + 0.35 * v[:, None] + 0.25 * (tier[:, None].to(F64) - 1.5) / 1.5 - 0.5 * fam[:, None] * room[None] * 0.0
              + room[None] * hc["beta_room_book"] * (mrm[:, None] - 1) + 0.10 * pre_arr[:, None])
    z_unsub = -0.25 * e[:, None] + 0.10 * (contacts[:, None] - 3.5) / 3.0 + 0.0 * room[None]

    u_open, u_click, u_book, u_unsub = U(n), U(n), U(n), U(n)
    cnt = {k: int((cell == k).sum()) for k in range(4)}
    report: dict = {"n": n, "per_cell_n": cnt, "intercepts": {}, "cells": {}}
    y_open = torch.zeros(n, 4, device=dev, dtype=torch.bool)
    y_click, y_book, y_uns = y_open.clone(), y_open.clone(), y_open.clone()
    for k in range(4):
        m, nk = cell == k, cnt[k]
        to = round(T["open_rate"][k] * nk)
        tc = round(T["ctr"][k] * nk)
        tb = round(T["booking_cvr"][k] * nk)
        tu = round(T["unsub_rate"][k] * nk)
        a_o = bisect_count(lambda a: int(((u_open < sig(z_open[:, k] + a)) & m).sum()), to)
        y_open[:, k] = u_open < sig(z_open[:, k] + a_o)
        a_c = bisect_count(lambda a: int(((u_click < sig(z_click[:, k] + a)) & y_open[:, k] & m).sum()), tc)
        y_click[:, k] = y_open[:, k] & (u_click < sig(z_click[:, k] + a_c))
        a_b = bisect_count(lambda a: int(((u_book < sig(z_book[:, k] + a)) & y_click[:, k] & m).sum()), tb)
        y_book[:, k] = y_click[:, k] & (u_book < sig(z_book[:, k] + a_b))
        a_u = bisect_count(lambda a: int(((u_unsub < sig(z_unsub[:, k] + a)) & m).sum()), tu)
        y_uns[:, k] = u_unsub < sig(z_unsub[:, k] + a_u)
        report["intercepts"][k] = {"open": a_o, "click_given_open": a_c, "book_given_click": a_b, "unsub": a_u}

    # ---- booking value (hurdle-lognormal), scaled per cell so RPE hits the target to the cent ---------------------------------
    base_val = 520.0 * tier_mult * vf * eps
    rev_pot = torch.zeros(n, 4, device=dev, dtype=F64)
    for k in range(4):
        m = cell == k
        target_cents = int(round(T["rpe_usd"][k] * cnt[k] * 100))
        raw = (y_book[:, k].to(F64) * base_val)
        s = target_cents / 100.0 / float(raw[m].sum())
        cents = torch.round(raw * s * 100)
        resid = target_cents - int(cents[m].sum())
        if resid != 0:                                                              # spread residual cents over the largest bookings
            idx = torch.nonzero(m & y_book[:, k]).squeeze(1)
            top = idx[torch.argsort(raw[idx], descending=True)]
            step = 1 if resid > 0 else -1
            for j in range(abs(resid)):
                cents[top[j % len(top)]] += step
        rev_pot[:, k] = cents / 100.0

    # ---- hours to click (lognormal, truncated); median set per cell so P(<=2h | click) hits the target ---------------------------
    sg = cfg["click_time"]["sigma"]
    z_t = N(n)
    base_t = -0.12 * e - 0.10 * mobile + sg * z_t
    hmax = cfg["click_time"]["horizon_hours"]
    hrs_pot = torch.zeros(n, 4, device=dev, dtype=F64)
    for k in range(4):                                                   # solve each cell's median so P(<=2h | click) is exact
        m = (cell == k) & y_click[:, k]
        n2 = round(T["share_click_2h"][k] * int(m.sum()))
        mu_k = -bisect_count(lambda a: int(((torch.exp(base_t - a) <= 2.0) & m).sum()), n2, lo=-8.0, hi=8.0)   # a = -mu: count rises with a
        hrs_pot[:, k] = torch.exp(mu_k + base_t).clamp(0.01, hmax)
        report["intercepts"][k]["log_median_click_hours"] = mu_k

    # ---- assemble the observed frame --------------------------------------------------------------------------------------------
    ar = torch.arange(n, device=dev)
    obs = lambda M: M[ar, cell]                                                    # noqa: E731
    o_click = obs(y_click)
    hrs = torch.where(o_click, obs(hrs_pot), torch.full((n,), float("nan"), device=dev, dtype=F64))
    vis_room, cp_desc = room[cell].long(), copy[cell].long()
    mm = cfg["multimodal"]
    area = torch.where(vis_room == 1, mm["room_hero"]["visual_room_area_ratio"], mm["lifestyle"]["visual_room_area_ratio"]).to(F64)
    area = (area + 0.04 * N(n)).clamp(0.02, 0.99)
    faces = torch.where(vis_room == 1, torch.zeros(n, device=dev, dtype=torch.long), torch.randint(2, 5, (n,), generator=g, device=dev))
    spec = torch.where(cp_desc == 1, mm["room_hero"]["subject_line_specificity_score"], mm["lifestyle"]["subject_line_specificity_score"]).to(F64)
    spec = (spec + 0.03 * N(n)).clamp(0.01, 0.99)
    clar = torch.where(cp_desc == 1, mm["room_hero"]["value_proposition_clarity"], mm["lifestyle"]["value_proposition_clarity"]).to(F64)
    clar = (clar + 0.03 * N(n)).clamp(0.01, 0.99)

    cpu = lambda x: x.detach().cpu().numpy()                                       # noqa: E731
    df = pd.DataFrame({
        "send_id": np.arange(n),
        "property_name": pd.Categorical(np.array(D.PROPERTIES)[cpu(prop)], categories=D.PROPERTIES),
        "campaign_type": pd.Categorical(np.array(D.CAMPAIGNS)[cpu(camp)], categories=D.CAMPAIGNS),
        "guest_segment": pd.Categorical(np.array(D.SEGMENTS)[cpu(seg)], categories=D.SEGMENTS),
        "device_type": pd.Categorical(np.array(D.DEVICES)[cpu(dev_i)], categories=D.DEVICES),
        "booked_room_tier": pd.Categorical(np.array(D.TIERS)[cpu(tier)], categories=D.TIERS),
        "days_to_checkin": cpu(days).astype(int),
        "historical_open_rate": cpu(hist_open), "historical_ctr": cpu(hist_ctr), "pre_campaign_rpe_usd": cpu(pre_rpe),
        "past_stays_count": cpu(stays).astype(int), "contacts_last_30d": cpu(contacts).astype(int),
        "cell": cpu(cell).astype(int), "visual_room": cpu(vis_room).astype(int), "copy_descriptive": cpu(cp_desc).astype(int),
        "visual_room_area_ratio": cpu(area), "human_face_count": cpu(faces).astype(int),
        "subject_line_specificity_score": cpu(spec), "value_proposition_clarity": cpu(clar),
        D.Y_OPEN: cpu(obs(y_open)).astype(int), D.Y_CLICK: cpu(o_click).astype(int), D.Y_BOOK: cpu(obs(y_book)).astype(int),
        D.Y_REV: cpu(obs(rev_pot)), D.Y_UNSUB: cpu(obs(y_uns)).astype(int), D.T_CLICK: cpu(hrs),
    })
    for k in range(4):                                                               # potential outcomes (ground truth)
        df[f"y_open_c{k}"] = cpu(y_open[:, k]).astype(int)
        df[f"y_click_c{k}"] = cpu(y_click[:, k]).astype(int)
        df[f"y_book_c{k}"] = cpu(y_book[:, k]).astype(int)
        df[f"y_rev_c{k}"] = cpu(rev_pot[:, k])

    # ---- calibration report: achieved vs target per cell ------------------------------------------------------------------------------
    for k in range(4):
        d = df[df.cell == k]
        no, nc = int(d.opened.sum()), int(d.clicked.sum())
        ach = {"n": len(d), "open_rate": no / len(d), "ctr": nc / len(d), "ctor": nc / no, "booking_cvr": d.booked.mean(),
               "rpe_usd": round(float(d.revenue_usd.sum()) / len(d), 4), "unsub_rate": d.unsubscribed.mean(),
               "share_click_2h": float((d.hours_to_click.dropna() <= 2).mean())}
        tgt = {"open_rate": T["open_rate"][k], "ctr": T["ctr"][k], "ctor": T["ctor"][k], "booking_cvr": T["booking_cvr"][k],
               "rpe_usd": T["rpe_usd"][k], "unsub_rate": T["unsub_rate"][k], "share_click_2h": T["share_click_2h"][k]}
        report["cells"][k] = {"achieved": ach, "target": tgt, "derived_assumption": k in cfg["derived_cells"]}
    return df, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    df, rep = generate(a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    CALIB_DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    CALIB_DEFAULT.write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    print(f"wrote {len(df):,} rows -> {a.out}")
    print(f"{'cell':<26}{'open':>8}{'CTR':>8}{'CTOR':>8}{'CVR':>8}{'RPE':>8}{'unsub':>8}{'<=2h':>8}")
    for k, c in rep["cells"].items():
        x = c["achieved"]
        print(f"{D.CELL_NAMES[int(k)] + (' *' if c['derived_assumption'] else ''):<26}{x['open_rate']:>8.2%}{x['ctr']:>8.2%}{x['ctor']:>8.2%}"
              f"{x['booking_cvr']:>8.2%}{x['rpe_usd']:>8.2f}{x['unsub_rate']:>8.2%}{x['share_click_2h']:>8.1%}")
    print("* derived assumption (not in the user's spec)")


if __name__ == "__main__":
    main()
