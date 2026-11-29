"""GPU generator of HMA Resort CRM email deployments for the Intent-Aligned Send Time Optimization (STO) experiment.

120,000 rows = 50,000 Leisure Stay Offers + 40,000 F&B / Spa local campaigns + 30,000 booking-recovery emails.  Every row is one
email to one guest, with a pre-campaign CRM profile and a randomised arm:

    deployment_mode 0 = Control   - the uniform weekly Thursday 10:00 AM batch
    deployment_mode 1 = Treatment - Leisure / F&B: a send slot drawn uniformly from 7 days x 4 dayparts (logged propensity 1/28)
                                    Recovery:       an event-driven trigger 15 / 60 / 240 / 1440 minutes after abandonment

One response model - logit-additive in guest propensities, a day-of-week x daypart (or trigger-lag) surface and a guest-specific
tilt of the best slot - generates every funnel stage (open -> click | open -> booking | open -> unsubscribe) for both arms from
coupled uniforms, so individual effects are known.  Calibration is exact on the REALISED sample, to the integer count:

  * control-cell intercepts are solved per stage from the Thursday-10:00 control rows,
  * one effect scale per stage solves the intent-aligned PEAK cell (Leisure Wed / F&B Tue+Wed / trigger <= 1h),
  * the booking value is scaled so Revenue Per Email (RPE) hits its target to the cent.

    Leisure Thu-10:00  open 14.10%  CTOR 9.80%  conv 0.92%  RPE $5.45  |  Wednesday  22.83%  16.75%  2.45%  $14.80
    F&B Thu-10:00      CTOR 7.40%  RPE $3.15                           |  Tue/Wed     24.60%  12.6/12.9%  3.10%  $6.90
    Trigger <= 1h      open 37.8%  CTOR 28.4%  conv 8.1%  RPE $48.60   |  unsubscribe -58% in the aligned cells

All of this is SIMULATED data calibrated to the stated benchmark figures - not real HMA Resort data.

    python data/synthetic_generator.py [--n 120000] [--out data/email_sends.parquet]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("data.generator")
OUT_DEFAULT = ROOT / "data" / "email_sends.parquet"
TRUTH_DEFAULT = ROOT / "data" / "truth_surface.npz"
F64 = torch.float64
sig = torch.sigmoid
PART_W = {"open": 1.0, "ctor": 0.5, "conv": 0.8}               # how much of the daypart shape each stage feels
TILT_W = {"open": 1.0, "ctor": 0.5, "conv": 0.8, "unsub": -0.5}  # how much of the guest tilt each stage feels
STREAM_TILT_MULT = {D.LEISURE: (1.0, 1.0), D.FNB: (1.0, 1.0), D.TRIGGER: (0.0, 0.5)}   # (day, daypart)
PART_HOURS = torch.tensor([[6, 7, 8, 9, 10, 6, 7, 8, 9], [11, 12, 13, 14, 15, 11, 12, 13, 14], [16, 17, 18, 19, 20, 16, 17, 18, 19],
                           [21, 22, 23, 0, 1, 2, 3, 4, 5]])
PART_LEN = torch.tensor([5, 5, 5, 9])


# ---------------------------------------------------------------------------------------------------------------
# calibration helpers
# ---------------------------------------------------------------------------------------------------------------
def bisect_count(fn, target: int, lo: float, hi: float, increasing: bool = True, iters: int = 90) -> float:
    """Solve fn(x) == target for an integer-valued fn that changes by one at a time.  Returns the boundary point, where fn reaches target."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = fn(mid)
        below = (c < target) if increasing else (c > target)
        if below:
            lo = mid
        else:
            hi = mid
    # `hi` is the exact flip point of one marginal row; step 1e-10 into the plateau (the next flip is ~1e-6 away) so that a different
    # floating-point summation order downstream cannot flip that row back
    return hi + 1e-10


def largest_remainder(targets: dict[str, float]) -> dict[str, int]:
    """Round float targets to integers whose sum equals round(sum), by largest remainder."""
    fl = {k: int(np.floor(v)) for k, v in targets.items()}
    rem = int(round(sum(targets.values()))) - sum(fl.values())
    for k in sorted(targets, key=lambda k: targets[k] - fl[k], reverse=True)[: max(rem, 0)]:
        fl[k] += 1
    return fl


def stream_plan(cfg: dict, scale: float) -> dict[str, tuple[int, int]]:
    out = {}
    for s in D.STREAMS:
        n = max(int(round(cfg["stream_n"][s] * scale)), 80)
        out[s] = (n // 2, n - n // 2)                                    # (control, treated)
    return out


def _balanced(n: int, k: int, g: torch.Generator, dev: torch.device) -> torch.Tensor:
    return (torch.arange(n, device=dev) % k)[torch.randperm(n, generator=g, device=dev)]


def _part_of_hour(h: torch.Tensor) -> torch.Tensor:
    return torch.where((h >= 6) & (h <= 10), 0, torch.where((h >= 11) & (h <= 15), 1, torch.where((h >= 16) & (h <= 20), 2, 3)))


# ---------------------------------------------------------------------------------------------------------------
# guests: CRM profile, latent traits, randomised assignment
# ---------------------------------------------------------------------------------------------------------------
def make_guests(cfg: dict, scale: float, g: torch.Generator, dev: torch.device) -> SimpleNamespace:
    gen, tl = cfg["generator"], cfg["tilt"]
    U = lambda *s: torch.rand(*s, generator=g, device=dev, dtype=F64)            # noqa: E731
    N = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=F64)           # noqa: E731
    t = lambda a: torch.as_tensor(a, device=dev, dtype=F64)                      # noqa: E731
    L = lambda a: torch.as_tensor(a, device=dev, dtype=torch.long)               # noqa: E731
    plan = stream_plan(cfg, scale)
    sid, arm, seg = [], [], []
    for si, s in enumerate(D.STREAMS):
        n_c, n_t = plan[s]
        n = n_c + n_t
        names = list(cfg["segments"][s])
        w = np.array([cfg["segments"][s][k] for k in names])
        cnt = np.floor(w * n).astype(int)
        cnt[0] += n - cnt.sum()
        sg = torch.cat([torch.full((int(c),), D.SEGMENTS.index(nm), device=dev, dtype=torch.long) for nm, c in zip(names, cnt)])
        seg.append(sg[torch.randperm(n, generator=g, device=dev)])
        sid.append(torch.full((n,), si, device=dev, dtype=torch.long))
        arm.append(torch.cat([torch.zeros(n_c, device=dev, dtype=torch.long), torch.ones(n_t, device=dev, dtype=torch.long)]))
    stream, arm, segi = torch.cat(sid), torch.cat(arm), torch.cat(seg)
    n = len(stream)
    P = lambda key, j: t([cfg["profile"][nm][key][j] if isinstance(cfg["profile"][nm][key], list) else cfg["profile"][nm][key]    # noqa: E731
                          for nm in D.SEGMENTS])[segi]

    # ---- CRM profile --------------------------------------------------------------------------------------------
    dist = (P("dist", 0) * torch.exp(P("dist", 1) * N(n))).clamp(5, 1500)
    dist = torch.minimum(torch.maximum(dist, P("dist", 2)), P("dist", 3)).round()
    hor = (P("horizon", 0) * torch.exp(P("horizon", 1) * N(n)))
    hor = torch.minimum(torch.maximum(hor, P("horizon", 2)), P("horizon", 3)).round().clamp(1, 120)
    seg_e = t([0.0, 0.0, 0.1, 0.3, 0.4])[segi]                                    # engagement shift by SEGMENTS order
    seg_v = t([0.1, -0.3, 0.0, 0.0, 0.6])[segi]
    seg_c = t([0.0, -0.1, -0.5, 0.0, 0.3])[segi]                                   # chronotype: + morning lean
    e, v, cl, cr = N(n) + seg_e, N(n) + seg_v, N(n), N(n) + seg_c
    stays = (1 + torch.poisson((P("stays", 0) - 1).clamp_min(0.05) * torch.exp(0.25 * e), generator=g)).clamp(1, 12)
    contacts = torch.poisson(P("contacts", 0) * torch.exp(0.25 * N(n)), generator=g).clamp(0, 30)
    dsl = (P("stays", 0) * 0 + 220 * torch.exp(0.8 * N(n)) / torch.sqrt(stays)).clamp(10, 1500).round()
    zh = (torch.log(hor) - torch.log(hor).mean()) / torch.log(hor).std()
    loc = (dist < 150).to(F64)
    stays_z, fat_z = (stays - 2.5) / 2.0, ((contacts - 4.0) / 3.0).clamp(-2, 3)
    vsd = gen["value_latent_sd"]
    vf = torch.exp(vsd * v - 0.5 * vsd ** 2)
    eps = torch.exp(gen["value_sigma"] * N(n) - 0.5 * gen["value_sigma"] ** 2)
    dnd = sig(1.6 * (contacts - gen["fatigue_contacts"]))

    # ---- guest-specific tilt of the best day / daypart (standardised within the native stream -> mean zero) ------------
    fa = torch.tensor([3, 2, 1, 0, -1, -2, -3], device=dev, dtype=F64)
    fb = torch.tensor([-1, -1, -0.5, -0.5, 0.5, 1, 1], device=dev, dtype=F64)
    fb = fb - fb.mean()
    psi = torch.tensor([1.0, 0.35, -0.35, -1.0], device=dev, dtype=F64)
    fa, fb, psi = (x / x.pow(2).mean().sqrt() for x in (fa, fb, psi))
    al, be, ch = 0.8 * zh + 0.5 * N(n), 0.7 * (loc - loc.mean()) + 0.5 * N(n), cr
    for si in range(len(D.STREAMS)):
        m = stream == si
        for x in (al, be, ch):
            x[m] = (x[m] - x[m].mean()) / x[m].std().clamp_min(1e-9)
    day_raw = al[:, None] * fa[None] + be[:, None] * fb[None]                      # (n, 7) unit-scale tilt
    part_raw = ch[:, None] * psi[None]                                             # (n, 4)
    ell = torch.tensor([1.0, 0.33, -0.33, -1.0], device=dev, dtype=F64)
    lag_raw = -al[:, None] * (ell / ell.pow(2).mean().sqrt())[None]                # (n, 4): long-horizon guests prefer a later trigger

    # ---- pre-campaign history (reveals the tilt and the latents) ----------------------------------------------------
    kap = tl["hist_kappa"]
    hist_dow = torch.softmax(kap * day_raw / np.sqrt(2.0) + 0.30 * N(n, 7), 1)
    hist_part = torch.softmax(kap * part_raw + 0.30 * N(n, 4), 1)
    hist_open = sig(-1.65 + 0.85 * e + 0.25 * N(n)).clamp(0.02, 0.90)
    hist_ctor = sig(-2.00 + 0.55 * e + 0.45 * cl + 0.30 * N(n)).clamp(0.01, 0.80)
    aov = t([gen["aov_usd"][D.NATIVE_STREAM[nm]] for nm in D.SEGMENTS])[segi]
    pre_rpe = (aov * sig(-3.9 + 0.65 * e + 1.00 * v + 0.30 * N(n)) * vf).clamp(0.05, 400)
    cart = torch.where(segi == D.SEGMENTS.index("High_Intent_Cart_Abandoner"), (600 * torch.exp(0.4 * N(n)) * vf).clamp(80, 6000),
                       torch.zeros(n, device=dev, dtype=F64))

    # ---- randomised assignment of the would-be treatment slot / lag ------------------------------------------------------
    slot_t = torch.zeros(n, device=dev, dtype=torch.long)
    lag_t = torch.zeros(n, device=dev, dtype=torch.long)
    ab_min = torch.randint(0, 10080, (n,), generator=g, device=dev)                  # abandonment minute-of-week (trigger stream)
    hw = t(gen["abandon_hour_weights"])
    ab_hour = torch.multinomial(hw / hw.sum(), n, replacement=True, generator=g)
    ab_min = (ab_min // 1440) * 1440 + ab_hour * 60 + (ab_min % 60)
    lag_min = torch.tensor(D.LAGS, device=dev)
    for si, s in enumerate(D.STREAMS):
        idx = torch.nonzero(stream == si).squeeze(1)
        trt = arm[idx] == 1
        nt = int(trt.sum())
        if s != D.TRIGGER:
            st = torch.randint(0, D.N_SLOTS, (len(idx),), generator=g, device=dev)
            st[trt] = _balanced(nt, D.N_SLOTS, g, dev)
            slot_t[idx] = st
        else:
            lg = torch.randint(0, D.N_LAGS, (len(idx),), generator=g, device=dev)
            lg[trt] = _balanced(nt, D.N_LAGS, g, dev)
            lag_t[idx] = lg
    trig_rows = stream == D.STREAM_ID[D.TRIGGER]
    send_min = (ab_min + lag_min[lag_t]) % 10080
    slot_trig = (send_min // 1440) * D.N_PARTS + _part_of_hour((send_min // 60) % 24)
    slot_t = torch.where(trig_rows, slot_trig, slot_t)
    trt_mask = arm == 1
    obs_slot = torch.where(trt_mask, slot_t, torch.full_like(slot_t, D.CONTROL_SLOT))
    part_obs = obs_slot % D.N_PARTS
    hr = PART_HOURS.to(dev)[part_obs, (U(n) * PART_LEN.to(dev)[part_obs]).long().clamp_max(8) % PART_LEN.to(dev)[part_obs]]
    hr = torch.where(trig_rows & trt_mask, (send_min // 60) % 24, hr)
    hr = torch.where(~trt_mask, torch.full_like(hr, D.CONTROL_HOUR), hr)
    to_batch = ((D.CONTROL_DAY * 1440 + D.CONTROL_HOUR * 60 - ab_min) % 10080)
    to_batch = torch.where(to_batch == 0, torch.full_like(to_batch, 10080), to_batch).to(F64) / 60.0
    ab_to_send_h = torch.where(trt_mask, lag_min[lag_t].to(F64) / 60.0, to_batch)
    prop = torch.where(~trt_mask, torch.ones(n, device=dev, dtype=F64),
                       torch.where(trig_rows, torch.full((n,), 1.0 / D.N_LAGS, device=dev, dtype=F64),
                                   torch.full((n,), 1.0 / D.N_SLOTS, device=dev, dtype=F64)))
    return SimpleNamespace(
        n=n, plan=plan, stream=stream, arm=arm, seg=segi, dist=dist, hor=hor, e=e, v=v, cl=cl, stays=stays, contacts=contacts, dsl=dsl,
        zh=zh, stays_z=stays_z, fat_z=fat_z, vf=vf, eps=eps, bv=vf * eps, dnd=dnd, day_raw=day_raw, part_raw=part_raw, lag_raw=lag_raw, hist_dow=hist_dow,
        hist_part=hist_part, hist_open=hist_open, hist_ctor=hist_ctor, pre_rpe=pre_rpe, cart=cart, slot_t=slot_t, lag_t=lag_t,
        ab_min=ab_min, obs_slot=obs_slot, obs_hour=hr, to_batch=to_batch, ab_to_send_h=ab_to_send_h, prop=prop, trig_rows=trig_rows,
        u={k: U(n) for k in ("o", "c", "v", "u")}, u_t=U(n), u_t2=U(n), u_t3=U(n))


# ---------------------------------------------------------------------------------------------------------------
# the response model (shared by calibration, outcome realisation and the 60-arm truth surface)
# ---------------------------------------------------------------------------------------------------------------
class Response:
    def __init__(self, G: SimpleNamespace, cfg: dict, dev: torch.device) -> None:
        self.G, self.cfg, self.dev = G, cfg, dev
        t = lambda a: torch.as_tensor(a, device=dev, dtype=F64)                  # noqa: E731
        self.sh = {s: {k: t(v) if not isinstance(v, dict) else t([v[l] for l in D.LAGS]) for k, v in cfg["shape"][s].items()} for s in D.STREAMS}
        self.beta = float(cfg["shape"]["click_conv_boost"])
        self.tl = cfg["tilt"]
        h = cfg["generator"]["fatigue_harm"]
        self.H = {"open": h["open"] * G.dnd, "conv": h["conv"] * G.dnd, "unsub": h["unsub"] * G.dnd, "ctor": torch.zeros_like(G.dnd)}
        aff = cfg["segment_affinity"]
        self.aff = {m: {s: t([aff[m][s][nm] for nm in D.SEGMENTS])[G.seg] for s in D.STREAMS} for m in ("open", "conv")}
        self.b = {"open": 0.75 * G.e + 0.12 * G.stays_z - 0.20 * G.fat_z,
                  "ctor": 0.65 * G.e + 0.20 * G.cl,
                  "conv": 0.55 * G.e + 0.95 * G.v + 0.20 * G.cl - 0.25 * G.zh,
                  "unsub": 0.55 * G.fat_z - 0.40 * G.e - 0.15 * G.stays_z}

    def base(self, m: str, s: str) -> torch.Tensor:
        return self.b[m] + (self.aff[m][s] if m in self.aff else 0.0)

    def tilt(self, s: str, slot: torch.Tensor, m: str, lag: torch.Tensor | None = None) -> torch.Tensor:
        """Guest-specific logit tilt of a send slot (and, for a trigger, of its lag); `lag` is None for the control cell."""
        dm, pm = STREAM_TILT_MULT[s]
        day, part = slot // D.N_PARTS, slot % D.N_PARTS
        raw = dm * self.tl["day_sd"] * self.G.day_raw.gather(1, day[:, None]).squeeze(1) + \
            pm * self.tl["part_sd"] * self.G.part_raw.gather(1, part[:, None]).squeeze(1)
        if s == D.TRIGGER and lag is not None:
            raw = raw + self.tl["lag_sd"] * self.G.lag_raw.gather(1, lag[:, None]).squeeze(1)
        return TILT_W[m] * raw

    def shape(self, s: str, m: str, slot: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        """Relative logit effect of sending at (slot, lag) rather than in the control cell; multiplied by the solved per-stage scale."""
        sh = self.sh[s]
        mm = "open" if m == "unsub" else m
        base = sh["lag"][lag] if s == D.TRIGGER else sh[f"day_{mm}"][slot // D.N_PARTS]
        return base + PART_W[mm] * sh["part"][slot % D.N_PARTS]

    def logit(self, m: str, s: str, par: dict, slot: torch.Tensor, lag: torch.Tensor, treated: bool, click: torch.Tensor | float = 0.0,
              ) -> torch.Tensor:
        z = par[f"a_{m}"] + self.base(m, s) + self.tilt(s, slot, m, lag if treated else None)
        if m == "conv":
            z = z + self.beta * click
        if treated:
            sgn = -1.0 if m == "unsub" else 1.0
            z = z + sgn * par[f"k_{m}"] * self.shape(s, m, slot, lag) + self.H[m]
            if m == "ctor":
                z = z + par["doff_ctor"][slot // D.N_PARTS]
        return z

    def probs(self, s: str, par: dict, slot: torch.Tensor, lag: torch.Tensor, treated: bool) -> dict[str, torch.Tensor]:
        po = sig(self.logit("open", s, par, slot, lag, treated))
        pc = sig(self.logit("ctor", s, par, slot, lag, treated))
        pv1 = sig(self.logit("conv", s, par, slot, lag, treated, 1.0))
        pv0 = sig(self.logit("conv", s, par, slot, lag, treated, 0.0))
        pu = po * sig(self.logit("unsub", s, par, slot, lag, treated))
        conv = po * (pc * pv1 + (1 - pc) * pv0)
        scale = par["scale_t"] if treated else par["scale_c"]
        return {"open": po, "ctor": pc, "conv": conv, "unsub": pu, "rpe": conv * self.G.vf * scale}


def _cnt(m: torch.Tensor, x: torch.Tensor) -> int:
    return int((m & x).sum().item())


def calibrate_stream(s: str, G: SimpleNamespace, R: Response, cfg: dict, unsub_target: int) -> tuple[dict, dict]:
    """Solve the control intercepts, the peak-cell effect scales and the booking-value scales of one stream, exactly."""
    si = D.STREAM_ID[s]
    T, dev = cfg["targets"][s], R.dev
    nat = G.stream == si
    ctrl, trt = nat & (G.arm == 0), nat & (G.arm == 1)
    pk = T["peak"]
    day_t = G.slot_t // D.N_PARTS
    if "lags" in pk:
        M = trt & torch.isin(G.lag_t, torch.tensor([D.LAGS.index(l) for l in pk["lags"]], device=dev))
    else:
        M = trt & torch.isin(day_t, torch.tensor([D.DAYS.index(d) for d in pk["days"]], device=dev))
    nM, nC = int(M.sum()), int(ctrl.sum())
    cs = torch.full_like(G.slot_t, D.CONTROL_SLOT)
    tc = lambda rate, den: int(round(rate * den))                                # noqa: E731
    u = G.u
    par: dict = {"doff_ctor": torch.zeros(D.N_DAYS, device=dev, dtype=F64)}
    zero_lag = torch.zeros_like(G.lag_t)
    Tc = T["control"]
    # ---- control cell: Thursday 10:00 -------------------------------------------------------------------------------
    bo0, bc0, bv0, bu0 = (R.base(m, s) + R.tilt(s, cs, m) for m in ("open", "ctor", "conv", "unsub"))
    par["a_open"] = bisect_count(lambda x: _cnt(ctrl, u["o"] < sig(x + bo0)), tc(Tc["open"], nC), -30, 30)
    open0 = u["o"] < sig(par["a_open"] + bo0)
    n_open0 = _cnt(ctrl, open0)
    par["a_ctor"] = bisect_count(lambda x: _cnt(ctrl, open0 & (u["c"] < sig(x + bc0))), tc(Tc["ctor"], n_open0), -30, 30)
    click0 = open0 & (u["c"] < sig(par["a_ctor"] + bc0))
    par["a_conv"] = bisect_count(lambda x: _cnt(ctrl, open0 & (u["v"] < sig(x + bv0 + R.beta * click0))), tc(Tc["conv"], nC), -30, 30)
    conv0 = open0 & (u["v"] < sig(par["a_conv"] + bv0 + R.beta * click0))
    c_unsub = tc(cfg["unsub"]["control_rate"][s], nC)
    par["a_unsub"] = bisect_count(lambda x: _cnt(ctrl, open0 & (u["u"] < sig(x + bu0))), c_unsub, -30, 30)
    # ---- peak cell ----------------------------------------------------------------------------------------------------
    S = {m: R.shape(s, m, G.slot_t, G.lag_t) for m in ("open", "ctor", "conv")}
    bo1 = R.base("open", s) + R.tilt(s, G.slot_t, "open", G.lag_t) + R.H["open"]
    par["k_open"] = bisect_count(lambda k: _cnt(M, u["o"] < sig(par["a_open"] + bo1 + k * S["open"])), tc(pk["open"], nM), 0, 30)
    open1 = u["o"] < sig(par["a_open"] + bo1 + par["k_open"] * S["open"])
    bc1 = R.base("ctor", s) + R.tilt(s, G.slot_t, "ctor", G.lag_t)
    ct = pk["ctor"]
    if isinstance(ct, dict):
        masks = {d: M & (day_t == D.DAYS.index(d)) for d in ct}
        ref = max(ct, key=ct.get)
        n_ref = _cnt(masks[ref], open1)
        par["k_ctor"] = bisect_count(lambda k: _cnt(masks[ref], open1 & (u["c"] < sig(par["a_ctor"] + bc1 + k * S["ctor"]))),
                                     tc(ct[ref], n_ref), 0, 30)
        for d, tgt in ct.items():
            if d == ref:
                continue
            nd = _cnt(masks[d], open1)
            par["doff_ctor"][D.DAYS.index(d)] = bisect_count(
                lambda x: _cnt(masks[d], open1 & (u["c"] < sig(par["a_ctor"] + bc1 + par["k_ctor"] * S["ctor"] + x))), tc(tgt, nd), -6, 6)
    else:
        par["k_ctor"] = bisect_count(lambda k: _cnt(M, open1 & (u["c"] < sig(par["a_ctor"] + bc1 + k * S["ctor"]))),
                                     tc(ct, _cnt(M, open1)), 0, 30)
    click1 = open1 & (u["c"] < sig(par["a_ctor"] + bc1 + par["k_ctor"] * S["ctor"] + par["doff_ctor"][day_t]))
    bv1 = R.base("conv", s) + R.tilt(s, G.slot_t, "conv", G.lag_t) + R.H["conv"]
    par["k_conv"] = bisect_count(lambda k: _cnt(M, open1 & (u["v"] < sig(par["a_conv"] + bv1 + R.beta * click1 + k * S["conv"]))),
                                 tc(pk["conv"], nM), -4, 30)
    conv1 = open1 & (u["v"] < sig(par["a_conv"] + bv1 + R.beta * click1 + par["k_conv"] * S["conv"]))
    bu1 = R.base("unsub", s) + R.tilt(s, G.slot_t, "unsub", G.lag_t) + R.H["unsub"]
    par["k_unsub"] = bisect_count(lambda k: _cnt(M, open1 & (u["u"] < sig(par["a_unsub"] + bu1 - k * S["open"]))), unsub_target, 0, 30,
                                  increasing=False)
    # ---- booking value so that RPE hits its target to the cent --------------------------------------------------------------
    par["scale_c"] = float(Tc["rpe"] * nC / G.bv[ctrl & conv0].sum().clamp_min(1e-9))
    par["scale_t"] = float(pk["rpe"] * nM / G.bv[M & conv1].sum().clamp_min(1e-9))
    counts = {"n_control": nC, "n_peak": nM, "control_open": n_open0, "control_conv": _cnt(ctrl, conv0), "control_unsub_target": c_unsub,
              "peak_open": _cnt(M, open1), "peak_click": _cnt(M, click1), "peak_conv": _cnt(M, conv1), "unsub_target": unsub_target}
    log.info("%s | a=%s | k=%s | doff_Tue=%.3f | value scale control $%.0f / peak $%.0f", s,
             {m: round(par[f"a_{m}"], 3) for m in ("open", "ctor", "conv", "unsub")},
             {m: round(par[f"k_{m}"], 3) for m in ("open", "ctor", "conv", "unsub")}, float(par["doff_ctor"][1]), par["scale_c"], par["scale_t"])
    return par, counts


# ---------------------------------------------------------------------------------------------------------------
# time-to-event columns
# ---------------------------------------------------------------------------------------------------------------
def _trunc_lognormal(med: torch.Tensor, sigma: float, cut: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Lognormal(log med, sigma) truncated to (0, cut]: inverse-CDF sampling."""
    cut = cut.clamp_min(0.02)
    mu = torch.log(med)
    fc = torch.special.ndtr((torch.log(cut) - mu) / sigma)
    z = torch.special.ndtri((u * fc).clamp(1e-9, 1 - 1e-9))
    return torch.minimum(torch.exp(mu + sigma * z), cut)


def time_to_event(G: SimpleNamespace, cfg: dict, opened: torch.Tensor, conv: torch.Tensor) -> dict[str, torch.Tensor]:
    gen, ex = cfg["generator"], cfg["experiment"]
    dev = G.e.device
    t = lambda d: torch.as_tensor([d[s] for s in D.STREAMS], device=dev, dtype=F64)[G.stream]    # noqa: E731
    night = (G.obs_hour >= 21) | (G.obs_hour <= 5)
    delay = torch.where(night, ((7 - G.obs_hour) % 24).to(F64), torch.zeros(G.n, device=dev, dtype=F64))
    med_o = t(gen["open_median_h"]) * torch.exp(-0.25 * G.e)
    sg_o = torch.as_tensor([gen["open_sigma"][s] for s in D.STREAMS], device=dev, dtype=F64)[G.stream]
    mu = torch.log(med_o)
    cut = (ex["open_window_h"] - delay)
    fc = torch.special.ndtr((torch.log(cut.clamp_min(0.02)) - mu) / sg_o)
    z = torch.special.ndtri((G.u_t * fc).clamp(1e-9, 1 - 1e-9))
    t_open = delay + torch.minimum(torch.exp(mu + sg_o * z), cut.clamp_min(0.02))
    h_open = torch.where(opened, t_open, torch.full_like(t_open, float(ex["open_window_h"])))
    med_c = t(gen["conv_delay_median_h"]) * torch.exp(-0.20 * G.v)
    d_conv = _trunc_lognormal(med_c, gen["conv_delay_sigma"], ex["conv_window_h"] - t_open, G.u_t2)
    h_conv = torch.where(conv, t_open + d_conv, torch.full_like(t_open, float(ex["conv_window_h"])))
    return {"hours_to_open": h_open, "hours_to_convert": h_conv}


# ---------------------------------------------------------------------------------------------------------------
# the dataset
# ---------------------------------------------------------------------------------------------------------------
def generate(n: int | None = None, seed: int | None = None, cfg: dict | None = None, truth: bool = True,
             return_surface: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    cfg = cfg or load_config()
    if seed is not None:
        cfg = {**cfg, "experiment": {**cfg["experiment"], "seed": seed}}
    scale = 1.0 if n is None else n / sum(cfg["stream_n"].values())
    dev = get_device()
    log_acceleration_status("data.generator")
    g = torch.Generator(device=dev).manual_seed(cfg["experiment"]["seed"])
    G = make_guests(cfg, scale, g, dev)
    R = Response(G, cfg, dev)
    log.info("guests: %d rows on %s | %s", G.n, dev, {s: G.plan[s] for s in D.STREAMS})

    # ---- aligned-peak sizes -> integer unsubscribe targets whose pooled reduction is -58% --------------------------------
    unsub_t = {}
    for s in D.STREAMS:
        pk = cfg["targets"][s]["peak"]
        nat_trt = (G.stream == D.STREAM_ID[s]) & (G.arm == 1)
        if "lags" in pk:
            mm = nat_trt & torch.isin(G.lag_t, torch.tensor([D.LAGS.index(l) for l in pk["lags"]], device=dev))
        else:
            mm = nat_trt & torch.isin(G.slot_t // D.N_PARTS, torch.tensor([D.DAYS.index(d) for d in pk["days"]], device=dev))
        n_c = G.plan[s][0]
        c_rate = round(cfg["unsub"]["control_rate"][s] * n_c) / n_c
        unsub_t[s] = (1 - cfg["unsub"]["reduction"]) * c_rate * int(mm.sum())
    unsub_i = largest_remainder(unsub_t)
    PAR, COUNTS = {}, {}
    for s in D.STREAMS:
        PAR[s], COUNTS[s] = calibrate_stream(s, G, R, cfg, unsub_i[s])

    # ---- realise potential outcomes (both arms) for each guest in its native stream --------------------------------------
    n_ = G.n
    zf = lambda: torch.zeros(n_, device=dev, dtype=F64)                          # noqa: E731
    zb = lambda: torch.zeros(n_, device=dev, dtype=torch.bool)                   # noqa: E731
    Y = {k: zb() for k in ("open0", "click0", "conv0", "unsub0", "open1", "click1", "conv1", "unsub1")}
    PR = {k: zf() for k in ("open0", "ctor0", "conv0", "unsub0", "rpe0", "open1", "ctor1", "conv1", "unsub1", "rpe1")}
    cs = torch.full_like(G.slot_t, D.CONTROL_SLOT)
    u = G.u
    for s in D.STREAMS:
        nat = G.stream == D.STREAM_ID[s]
        par = PAR[s]
        for arm_i, (slot, lag, treated) in enumerate(((cs, torch.zeros_like(G.lag_t), False), (G.slot_t, G.lag_t, True))):
            pr = R.probs(s, par, slot, lag, treated)
            o = u["o"] < sig(R.logit("open", s, par, slot, lag, treated))
            c = o & (u["c"] < sig(R.logit("ctor", s, par, slot, lag, treated)))
            v = o & (u["v"] < sig(R.logit("conv", s, par, slot, lag, treated, c.to(F64))))
            x = o & (u["u"] < sig(R.logit("unsub", s, par, slot, lag, treated)))
            for k, val in (("open", o), ("click", c), ("conv", v), ("unsub", x)):
                Y[f"{k}{arm_i}"] = torch.where(nat, val, Y[f"{k}{arm_i}"])
            for k in ("open", "ctor", "conv", "unsub", "rpe"):
                PR[f"{k}{arm_i}"] = torch.where(nat, pr[k], PR[f"{k}{arm_i}"])
    arm_b = G.arm == 1
    sel = lambda k: torch.where(arm_b, Y[f"{k}1"], Y[f"{k}0"])                   # noqa: E731
    opened, clicked, converted, unsub = sel("open"), sel("click"), sel("conv"), sel("unsub")
    sc_c = torch.as_tensor([PAR[s]["scale_c"] for s in D.STREAMS], device=dev, dtype=F64)[G.stream]
    sc_t = torch.as_tensor([PAR[s]["scale_t"] for s in D.STREAMS], device=dev, dtype=F64)[G.stream]
    rev0, rev1 = torch.where(Y["conv0"], G.bv * sc_c, zf()), torch.where(Y["conv1"], G.bv * sc_t, zf())
    revenue = torch.where(arm_b, rev1, rev0)
    tte = time_to_event(G, cfg, opened, converted)

    # ---- the 60-arm truth surface (expected RPE / open / CTOR of every action, for every guest) ---------------------------
    rpe_s, open_s, ctor_s, conv_s, unsub_s = (torch.zeros(n_, D.N_ARMS, device=dev, dtype=torch.float32) for _ in range(5))
    elig = torch.zeros(n_, D.N_ARMS, device=dev, dtype=torch.bool)
    lag_min = torch.tensor(D.LAGS, device=dev)
    abandoner = G.seg == D.SEGMENTS.index("High_Intent_Cart_Abandoner")
    for a in range(D.N_ARMS):
        s = D.arm_stream(a)
        if s == D.TRIGGER:
            li = a - D.ARM_TRIG0
            sm = (G.ab_min + int(lag_min[li])) % 10080
            slot = (sm // 1440) * D.N_PARTS + _part_of_hour((sm // 60) % 24)
            lag = torch.full_like(G.lag_t, li)
        else:
            slot = torch.full_like(G.slot_t, a % D.N_SLOTS)
            lag = torch.zeros_like(G.lag_t)
        pr = R.probs(s, PAR[s], slot, lag, True)
        rpe_s[:, a], open_s[:, a], ctor_s[:, a] = pr["rpe"].float(), pr["open"].float(), pr["ctor"].float()
        conv_s[:, a], unsub_s[:, a] = pr["conv"].float(), pr["unsub"].float()
        ok = torch.zeros(n_, device=dev, dtype=torch.bool)
        for sgi, nm in enumerate(D.SEGMENTS):
            if s in cfg["eligibility"][nm]:
                ok |= (G.seg == sgi)
        elig[:, a] = ok & (abandoner if s == D.TRIGGER else torch.ones_like(ok))
    rpe_m = torch.where(elig, rpe_s, torch.full_like(rpe_s, -1.0))
    best_rpe, best_arm = rpe_m.max(1)
    # effect of the randomised STO policy averaged over its assignment distribution (uniform over 28 slots / 4 lags) - what a CATE model can recover
    own_arms = {D.LEISURE: slice(0, D.N_SLOTS), D.FNB: slice(D.N_SLOTS, 2 * D.N_SLOTS), D.TRIGGER: slice(2 * D.N_SLOTS, D.N_ARMS)}
    marg = {k: zf() for k in ("rpe", "conv", "unsub")}
    for si, st in enumerate(D.STREAMS):
        for k, sf_ in (("rpe", rpe_s), ("conv", conv_s), ("unsub", unsub_s)):
            marg[k] = torch.where(G.stream == si, sf_[:, own_arms[st]].double().mean(1), marg[k])

    # ---- assemble ---------------------------------------------------------------------------------------------------
    cpu = lambda x: x.detach().cpu().numpy()                                     # noqa: E731
    day_o, part_o = cpu(G.obs_slot // D.N_PARTS), cpu(G.obs_slot % D.N_PARTS)
    stream_np, arm_np, seg_np = cpu(G.stream), cpu(G.arm), cpu(G.seg)
    trig = cpu(G.trig_rows)
    lag_obs = np.where(trig & (arm_np == 1), np.array(D.LAGS)[cpu(G.lag_t)], np.nan)
    nan = np.full(G.n, np.nan)
    to_conv_abandon = np.where(trig, cpu(G.ab_to_send_h + tte["hours_to_convert"]), nan)
    df = pd.DataFrame({
        "campaign_stream": np.array(D.STREAMS)[stream_np], "guest_segment": np.array(D.SEGMENTS)[seg_np], "deployment_mode": arm_np,
        "distance_to_resort_miles": cpu(G.dist).astype(int), "decision_horizon_days": cpu(G.hor).astype(int),
        "send_day_of_week": np.array(D.DAYS)[day_o], "send_hour_local": cpu(G.obs_hour).astype(int), "send_daypart": np.array(D.DAYPARTS)[part_o],
        "slot_id": cpu(G.obs_slot).astype(int), "enroll_day": (cpu(G.u_t3) * cfg["experiment"]["duration_days"]).astype(int) + 1,
        "trigger_lag_minutes": lag_obs,
        "hours_to_next_batch": np.where(trig & (arm_np == 0), cpu(G.to_batch), nan).round(3),
        "abandon_to_send_hours": np.where(trig, cpu(G.ab_to_send_h), nan).round(4), "assign_propensity": cpu(G.prop),
        "historical_open_rate": cpu(G.hist_open).round(4), "historical_ctor": cpu(G.hist_ctor).round(4),
        "pre_campaign_rpe_usd": cpu(G.pre_rpe).round(2), "contacts_last_30d": cpu(G.contacts).astype(int),
        "past_stays_count": cpu(G.stays).astype(int), "days_since_last_stay": cpu(G.dsl).astype(int), "cart_value_usd": cpu(G.cart).round(2),
        **{c: cpu(G.hist_dow[:, j]).round(4) for j, c in enumerate(D.HIST_DOW)},
        **{c: cpu(G.hist_part[:, j]).round(4) for j, c in enumerate(D.HIST_PART)},
        "opened": cpu(opened).astype(int), "clicked": cpu(clicked).astype(int), "converted": cpu(converted).astype(int),
        "unsubscribed": cpu(unsub).astype(int), "revenue_usd": cpu(revenue).round(2),
        "hours_to_open": cpu(tte["hours_to_open"]).round(3), "open_event": cpu(opened).astype(int),
        "hours_to_convert": cpu(tte["hours_to_convert"]).round(3), "conv_event": cpu(converted).astype(int),
        "hours_since_abandon_to_convert": np.round(to_conv_abandon, 3),
    })
    if truth:
        df = df.assign(
            slot_t_true=cpu(G.slot_t).astype(int), lag_t_true=np.where(trig, np.array(D.LAGS)[cpu(G.lag_t)], np.nan),
            p_open0=cpu(PR["open0"]), p_open1=cpu(PR["open1"]), p_conv0=cpu(PR["conv0"]), p_conv1=cpu(PR["conv1"]),
            rpe0_true=cpu(PR["rpe0"]), rpe1_true=cpu(PR["rpe1"]), cate_rpe_true=cpu(marg["rpe"] - PR["rpe0"]),
            cate_conv_true=cpu(marg["conv"] - PR["conv0"]), cate_unsub_true=cpu(marg["unsub"] - PR["unsub0"]),
            cate_rpe_slot_true=cpu(PR["rpe1"] - PR["rpe0"]),
            y0_conv=cpu(Y["conv0"]).astype(int), y1_conv=cpu(Y["conv1"]).astype(int), y0_rev=cpu(rev0).round(2), y1_rev=cpu(rev1).round(2),
            y0_unsub=cpu(Y["unsub0"]).astype(int), y1_unsub=cpu(Y["unsub1"]).astype(int),
            best_arm_true=cpu(best_arm).astype(int), best_rpe_true=cpu(best_rpe), tilt_day_true=cpu(G.day_raw.argmax(1)).astype(int),
            tilt_part_true=cpu(G.part_raw.argmax(1)).astype(int))
    # shuffle rows with a fixed permutation (the surface sidecar follows)
    perm = np.random.default_rng(cfg["experiment"]["seed"]).permutation(G.n)
    df = df.iloc[perm].reset_index(drop=True)
    df.insert(0, "guest_id", np.arange(G.n))
    surface = {"rpe": cpu(rpe_s)[perm], "open": cpu(open_s)[perm], "ctor": cpu(ctor_s)[perm], "conv": cpu(conv_s)[perm],
               "unsub": cpu(unsub_s)[perm], "elig": cpu(elig)[perm]}
    df.attrs["params"] = {s: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in PAR[s].items()} for s in D.STREAMS}
    df.attrs["counts"] = COUNTS
    log.info("generated %d rows on %s", len(df), dev)
    return (df, surface) if return_surface else df


# ---------------------------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------------------------
def calibration_report(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Every calibrated cell: observed vs target, the integer-count tolerance, and pass / fail."""
    from src.utils import metrics as M
    cfg = cfg or load_config()
    rows = []

    def add(stream, cell, metric, obs, tgt, den, assumed=False):
        tol = (0.5 / den + 1e-9) if metric != "rpe" else 0.0051
        rows.append({"stream": stream, "cell": cell, "metric": metric, "observed": obs, "target": tgt, "abs_err": abs(obs - tgt),
                     "tolerance": tol, "assumed": assumed, "n_den": den, "passed": bool(abs(obs - tgt) <= tol)})

    for s in D.STREAMS:
        T = cfg["targets"][s]
        c, p = df[M.control_mask(df, s)], df[M.peak_mask(df, s, cfg)]
        cs, ps = M.cell_stats(c), M.cell_stats(p)
        asm = s != D.LEISURE
        for key, col, den in (("open", "open_rate", cs["n_sends"]), ("ctor", "ctor", cs["n_open"]), ("conv", "conv_rate", cs["n_sends"]),
                              ("rpe", "rpe_usd", cs["n_sends"])):
            add(s, "control Thu 10:00", key, cs[{"conv_rate": "conversion_rate"}.get(col, col)], T["control"][key], den,
                assumed=asm and not (s == D.FNB and key in ("ctor", "rpe")))
        for key, col, den in (("open", "open_rate", ps["n_sends"]), ("conv", "conversion_rate", ps["n_sends"]), ("rpe", "rpe_usd", ps["n_sends"])):
            add(s, "aligned peak", key, ps[col], T["peak"][key], den)
        ct = T["peak"]["ctor"]
        if isinstance(ct, dict):
            for d, tgt in ct.items():
                a = M.cell_stats(p[p.send_day_of_week == d])
                add(s, f"aligned peak {d}", "ctor", a["ctor"], tgt, a["n_open"])
        else:
            add(s, "aligned peak", "ctor", ps["ctor"], ct, ps["n_open"])
        add(s, "control Thu 10:00", "unsub", cs["unsub_rate"], round(cfg["unsub"]["control_rate"][s] * cs["n_sends"]) / cs["n_sends"], cs["n_sends"], True)
    pu = M.pooled_unsub_reduction(df, cfg)
    rows.append({"stream": "all aligned cells", "cell": "pooled", "metric": "unsub_reduction", "observed": pu["reduction"],
                 "target": cfg["unsub"]["reduction"], "abs_err": abs(pu["reduction"] - cfg["unsub"]["reduction"]), "tolerance": 0.01,
                 "assumed": False, "n_den": pu["n_peak"], "passed": bool(abs(pu["reduction"] - cfg["unsub"]["reduction"]) <= 0.01)})
    return pd.DataFrame(rows)


def surface_checks(df: pd.DataFrame, cfg: dict) -> dict:
    """The day-of-week shape the brief claims: Wed is the best Leisure day, Tue / Wed the best F&B days, Thursday the weak one."""
    from src.utils import metrics as M
    out = {}
    for s in (D.LEISURE, D.FNB):
        dt = M.day_table(df, s).set_index("day")
        out[s] = {"open_by_day": dt.open_rate.round(4).to_dict(), "ctor_by_day": dt.ctor.round(4).to_dict(), "rpe_by_day": dt.rpe_usd.round(3).to_dict(),
                  "best_day_open": dt.open_rate.idxmax(), "best_day_rpe": dt.rpe_usd.idxmax(), "worst_day_open": dt.open_rate.idxmin()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    data, surf = generate(a.n, return_surface=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(a.out, index=False)
    np.savez_compressed(TRUTH_DEFAULT, **surf)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    cfg0 = load_config()
    rep = calibration_report(data, cfg0)
    print(rep.round(5).to_string(index=False))
    print("calibration cells passing:", int(rep.passed.sum()), "/", len(rep))
    for s, v in surface_checks(data, cfg0).items():
        print(s, "best day (open):", v["best_day_open"], "| best day (RPE):", v["best_day_rpe"], "| worst day (open):", v["worst_day_open"])
        print("   open by day:", v["open_by_day"])
    log.info("wrote %s (%d rows) and %s", a.out, len(data), TRUTH_DEFAULT)
