"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.  All data is SIMULATED.

Two flows, each with TWO examples for every property x campaign combination (The Papandayan / Hotel Woodstock x Pre-Arrival Upgrade /
Promotional Stay Offer = 4 combinations -> 8 examples per flow):

  A. Email journeys - 8 real simulated sends traced through the programme: guest profile -> experiment assignment -> creative encoder ->
     router recommendation -> open -> click (and click velocity) -> booking -> revenue -> unsubscribe guardrail -> causal uplift ->
     ground-truth counterfactual -> outcome, every step shown next to the population rate of the same cell.
  B. Analysis pipeline - 8 scenarios (a cell contrast inside a property x campaign slice) pushed through 12 analysis stages, each reporting
     the metrics its own method produces, ending in a SHIP / HOLD decision.

`global_metrics` and `stage_metrics` give the experiment-wide metrics.  Everything runs on the CPU (serving models, numpy statistics), so the
Streamlit process never initialises CUDA.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.bandits import contextual_bandits as CB  # noqa: E402
from src.causal_ml import creative_policy as CP  # noqa: E402
from src.presets import SUBJECTS  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

DATA = ROOT / "data" / "email_sends.parquet"
CAMP_SHORT = {"Pre_Arrival_Upgrade": "Pre-arrival upgrade", "Promotional_Stay_Offer": "Promotional offer"}
SAMPLE = 150                                            # guests scored by the CPU serving models per scenario

PIPELINE = [
    ("1 Data & randomisation", "Cell sizes, 4-cell SRM, covariate balance"),
    ("2 Creative encoder", "Stage 1: architectural clarity, clutter and visual-copy alignment of the two creatives"),
    ("3 Frequentist", "Stage 2: z-tests, delta-method CTOR, Welch RPE"),
    ("4 Variance reduction", "Stage 2: CUPED on CTR and RPE"),
    ("5 Sequential", "Stage 2: mSPRT always-valid p over 20 looks"),
    ("6 Multiplicity", "Stage 2: BH-FDR and Holm across the five metric tests"),
    ("7 Bayesian", "Stage 3: Beta-Binomial CTR posterior, bootstrap RPE posterior"),
    ("8 Hierarchical hotels", "Stage 3: partial pooling of the property's room / copy effects"),
    ("9 Creative router", "Stage 4: router and bandit view of the slice"),
    ("10 Click velocity", "Stage 5: clicks within 2 h, median hours to click"),
    ("11 Causal uplift", "Stage 6: serving-model CATE vs ground truth vs observed uplift"),
    ("12 Decision", "Incremental bookings / revenue, guardrails, ship / hold"),
]

P, W = D.PAPANDAYAN, D.WOODSTOCK
PRE, PRO = D.CAMPAIGNS
SCENARIOS = [
    dict(name="Papandayan pre-arrival - full treatment, Business Executives", prop=P, camp=PRE, seg=["Business_Executive"], t=3, c=0),
    dict(name="Papandayan pre-arrival - room hero only, Family Vacationers on desktop", prop=P, camp=PRE, seg=["Family_Vacationer"], dev=["Desktop_Webmail"], t=2, c=0),
    dict(name="Papandayan promotional - full treatment, all guests", prop=P, camp=PRO, t=3, c=0),
    dict(name="Papandayan promotional - room vs lifestyle under descriptive copy, desktop", prop=P, camp=PRO, dev=["Desktop_Webmail"], t=3, c=1),
    dict(name="Woodstock pre-arrival - full treatment, Solo Design Travellers on mobile", prop=W, camp=PRE, seg=["Solo_Design_Traveler"], dev=["Mobile_Mail_App"], t=3, c=0),
    dict(name="Woodstock pre-arrival - descriptive copy only, all guests", prop=W, camp=PRE, t=1, c=0),
    dict(name="Woodstock promotional - full treatment, Couple Weekend Getaways", prop=W, camp=PRO, seg=["Couple_Weekend_Getaway"], t=3, c=0),
    dict(name="Woodstock promotional - room hero only, Family Vacationers", prop=W, camp=PRO, seg=["Family_Vacationer"], t=2, c=0),
]


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _df() -> pd.DataFrame:
    return pd.read_parquet(DATA)


def _pc(x, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _pp(x, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f} pp"


def _p(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else (f"{x:.1e}" if x < 1e-3 else f"{x:.3f}")


def _usd(x, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else (f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}")


def _x(r) -> str:
    return "n/a" if r is None or not np.isfinite(r) else f"{r:.2f}x"


def _lab(c: int) -> str:
    return D.CELL_NAMES[c]


def _slice(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    d = df[(df.property_name == ctx["prop"]) & (df.campaign_type == ctx["camp"])]
    if ctx.get("seg"):
        d = d[d.guest_segment.isin(ctx["seg"])]
    if ctx.get("dev"):
        d = d[d.device_type.isin(ctx["dev"])]
    return d


def _prop(k1: int, n1: int, k0: int, n0: int) -> dict:
    p1, p0 = k1 / n1, k0 / n0
    pp = (k1 + k0) / (n1 + n0)
    se0 = np.sqrt(max(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-18))
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = (p1 - p0) / se0
    return {"p1": p1, "p0": p0, "diff": p1 - p0, "ci": (p1 - p0 - 1.96 * se, p1 + -p0 + 1.96 * se), "z": float(z), "p": float(2 * stats.norm.sf(abs(z))),
            "ratio": p1 / p0 if p0 > 0 else float("nan")}


def _ctor(a: pd.DataFrame) -> tuple[float, float]:
    o, c = a.opened.to_numpy(float), a.clicked.to_numpy(float)
    so = o.sum()
    if so == 0:
        return float("nan"), float("nan")
    r = c.sum() / so
    resid = c - r * o
    n = len(a)
    return float(r), float(np.sqrt((resid ** 2).sum() * n / max(n - 1, 1)) / so)


def _welch(x1: np.ndarray, x0: np.ndarray) -> dict:
    d = x1.mean() - x0.mean()
    se = np.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
    z = d / se if se > 0 else float("nan")
    return {"diff": float(d), "se": float(se), "ci": (float(d - 1.96 * se), float(d + 1.96 * se)), "p": float(2 * stats.norm.sf(abs(z)))}


def _boot_ci(x1: np.ndarray, x0: np.ndarray, b: int = 1000, seed: int = 5) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = [rng.choice(x1, len(x1)).mean() - rng.choice(x0, len(x0)).mean() for _ in range(b)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _cuped(t: pd.DataFrame, c: pd.DataFrame, y: str) -> dict:
    both = pd.concat([t, c])
    X = np.column_stack([both.historical_open_rate, both.historical_ctr, np.log1p(both.pre_campaign_rpe_usd)])
    X = X - X.mean(0)
    yy = both[y].to_numpy(float)
    b = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), yy, rcond=None)[0][1:]
    adj = yy - X @ b
    a1, a0 = adj[: len(t)], adj[len(t):]
    raw = _welch(t[y].to_numpy(float), c[y].to_numpy(float))
    new = _welch(a1, a0)
    return {"raw": raw, "adj": new, "var_reduction": 1 - (new["se"] / raw["se"]) ** 2 if raw["se"] > 0 else float("nan")}


def _msprt(t: pd.DataFrame, c: pd.DataFrame, looks: int = 20, tau: float = 0.01) -> dict:
    rng = np.random.default_rng(7)
    a1, a0 = rng.permutation(t.clicked.to_numpy(float)), rng.permutation(c.clicked.to_numpy(float))
    pav, stop, run = 1.0, None, []
    for k in range(1, looks + 1):
        n1, n0 = max(int(len(a1) * k / looks), 2), max(int(len(a0) * k / looks), 2)
        m1, m0 = a1[:n1].mean(), a0[:n0].mean()
        v = max(m1 * (1 - m1) / n1 + m0 * (1 - m0) / n0, 1e-12)
        th = m1 - m0
        lam = np.sqrt(v / (v + tau ** 2)) * np.exp(tau ** 2 * th ** 2 / (2 * v * (v + tau ** 2)))
        pav = min(pav, 1 / lam)
        run.append(pav)
        if stop is None and pav < 0.05:
            stop = k
    return {"p_av": float(pav), "stop_look": stop, "looks": looks, "stop_share": None if stop is None else stop / looks}


def _bh(ps: list[float]) -> list[float]:
    return [float(x) for x in stats.false_discovery_control(np.array(ps), method="bh")]


def _holm(ps: list[float]) -> list[float]:
    m, order = len(ps), np.argsort(ps)
    out, run = np.zeros(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return [float(x) for x in out]


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from src.multimodal.creative_encoder import CreativeEncoder
    return torch, CreativeEncoder().eval()


def _encode_cpu(a: pd.DataFrame) -> dict:
    """Creative-encoder scores computed on the CPU (same formulas as creative_encoder.encode)."""
    torch, enc = _encoder()
    vis = torch.as_tensor(np.stack([a.visual_room_area_ratio.to_numpy(float), a.human_face_count.to_numpy(float) / 4.0], 1), dtype=torch.float32)
    txt = torch.as_tensor(a[["subject_line_specificity_score", "value_proposition_clarity"]].to_numpy(float), dtype=torch.float32)
    with torch.no_grad():
        ev, et = enc(vis, txt)
        cos = torch.nn.functional.cosine_similarity(ev, et, dim=1)
    area = vis[:, 0]
    clutter = (0.5 * vis[:, 1] + 0.5 * (1 - area)).clamp(0, 1)
    return {"arch": float((area * (1 - clutter)).mean()), "clutter": float(clutter.mean()), "align": float(((cos + 1) / 2).mean())}


def _sample(a: pd.DataFrame, n: int = SAMPLE) -> pd.DataFrame:
    return a.sample(min(n, len(a)), random_state=11)


# ---------------------------------------------------------------------------------------------------------------
# Flow B: scenario pipeline
# ---------------------------------------------------------------------------------------------------------------
def trace_scenario(ctx: dict, df: pd.DataFrame, S: dict) -> dict:
    cfg = load_config()
    d = _slice(df, ctx)
    wide = df[(df.property_name == ctx["prop"]) & (df.campaign_type == ctx["camp"])]
    t, c = d[d.cell == ctx["t"]], d[d.cell == ctx["c"]]
    both = pd.concat([t, c])
    nt, nc = len(t), len(c)
    st_: list[dict] = []
    add = lambda i, ok, head, met: st_.append({"stage": PIPELINE[i][0], "ok": ok, "headline": head, "metrics": met})   # noqa: E731

    # 1 data
    srm = M.srm_from_df(wide, cfg["experiment"]["srm_alpha"])
    sd = lambda col: abs(t[col].mean() - c[col].mean()) / both[col].std()   # noqa: E731
    smd = max(sd("historical_open_rate"), sd("pre_campaign_rpe_usd"), sd("historical_ctr"))
    add(0, bool(not srm["srm_alert"] and smd < 0.15), f"{nt:,} treated vs {nc:,} control sends",
        {"Contrast": f"{_lab(ctx['t'])}  vs  {_lab(ctx['c'])}", "Slice": f"{D.PROPERTY_SHORT[ctx['prop']]}, {CAMP_SHORT[ctx['camp']]}"
                                                                          + (f", {', '.join(ctx['seg'])}" if ctx.get("seg") else "") + (f", {', '.join(ctx['dev'])}" if ctx.get("dev") else ""),
         f"4-cell SRM ({len(wide):,} sends)": f"p = {srm['p_value']:.2f}", "Max standardised mean difference (3 covariates)": f"{smd:.3f}"})

    # 2 encoder
    et, ec = _encode_cpu(t), _encode_cpu(c)
    add(1, None, f"architectural clarity {et['arch']:.2f} vs {ec['arch']:.2f}",
        {"Architectural clarity (t / c)": f"{et['arch']:.2f} / {ec['arch']:.2f}", "Clutter (t / c)": f"{et['clutter']:.2f} / {ec['clutter']:.2f}",
         "Visual-copy alignment (t / c)": f"{et['align']:.2f} / {ec['align']:.2f}"})

    # 3 frequentist
    k = lambda a, col: int(a[col].sum())   # noqa: E731
    o, ck, bk = (_prop(k(t, col), nt, k(c, col), nc) for col in ("opened", "clicked", "booked"))
    r1, s1 = _ctor(t)
    r0, s0 = _ctor(c)
    se = np.sqrt(s1 ** 2 + s0 ** 2)
    zc = (r1 - r0) / se if se > 0 else float("nan")
    pc_ = float(2 * stats.norm.sf(abs(zc)))
    rv = _welch(t.revenue_usd.to_numpy(float), c.revenue_usd.to_numpy(float))
    ps = [o["p"], ck["p"], pc_, bk["p"], rv["p"]]
    names = ["Open rate", "CTR", "CTOR (delta method)", "Booking CVR", "RPE (Welch)"]
    add(2, bool(ck["p"] < 0.05), f"CTR {_pc(ck['p0'])} -> {_pc(ck['p1'])} ({_x(ck['ratio'])}), p = {_p(ck['p'])}",
        {"Open rate": f"{_pc(o['p0'])} -> {_pc(o['p1'])}  p = {_p(o['p'])}", "CTR": f"{_pc(ck['p0'])} -> {_pc(ck['p1'])}  diff {_pp(ck['diff'])}, 95% CI [{_pp(ck['ci'][0])}, {_pp(ck['ci'][1])}]",
         "CTOR": f"{_pc(r0)} -> {_pc(r1)}  diff {_pp(r1 - r0)}  p = {_p(pc_)}", "Booking CVR": f"{_pc(bk['p0'])} -> {_pc(bk['p1'])}  p = {_p(bk['p'])}",
         "RPE": f"{_usd(c.revenue_usd.mean())} -> {_usd(t.revenue_usd.mean())}  diff {_usd(rv['diff'])}, 95% CI [{_usd(rv['ci'][0])}, {_usd(rv['ci'][1])}]"})

    # 4 CUPED
    cu, cr = _cuped(t, c, "clicked"), _cuped(t, c, "revenue_usd")
    add(3, None, f"variance of the CTR effect reduced {_pc(cu['var_reduction'], 1)}",
        {"CTR effect raw / CUPED": f"{_pp(cu['raw']['diff'])} / {_pp(cu['adj']['diff'])}", "CTR variance reduction": _pc(cu["var_reduction"], 1),
         "RPE effect raw / CUPED": f"{_usd(cr['raw']['diff'])} / {_usd(cr['adj']['diff'])}", "RPE variance reduction": _pc(cr["var_reduction"], 1)})

    # 5 sequential
    sq = _msprt(t, c)
    add(4, sq["p_av"] < 0.05, ("stops at look %d of %d (%.0f%% of traffic)" % (sq["stop_look"], sq["looks"], 100 * sq["stop_share"])) if sq["stop_look"] else "never crosses the boundary",
        {"mSPRT always-valid p (CTR)": _p(sq["p_av"]), "First look below 0.05": str(sq["stop_look"] or "none"), "Naive peeking would risk": "~29% false positives (A/A, 40 looks)"})

    # 6 multiplicity
    bh, hm = _bh(ps), _holm(ps)
    add(5, bool(bh[1] < 0.05), f"CTR survives BH q = {_p(bh[1])}, Holm p = {_p(hm[1])}",
        {n: f"raw {_p(p)} · BH {_p(b)} · Holm {_p(h)}" for n, p, b, h in zip(names, ps, bh, hm)})

    # 7 Bayesian
    rng = np.random.default_rng(3)
    a1, b1 = 1 + t.clicked.sum(), 1 + nt - t.clicked.sum()
    a0, b0 = 1 + c.clicked.sum(), 1 + nc - c.clicked.sum()
    d1, d0 = rng.beta(a1, b1, 20000), rng.beta(a0, b0, 20000)
    p_win = float((d1 > d0).mean())
    r1b = rng.dirichlet(np.ones(nt), 4000) @ t.revenue_usd.to_numpy(float)
    r0b = rng.dirichlet(np.ones(nc), 4000) @ c.revenue_usd.to_numpy(float)
    add(6, p_win > 0.95, f"P(treated CTR > control) = {p_win:.3f}",
        {"P(CTR treated > control)": f"{p_win:.4f}", "Expected loss if shipped (CTR)": _pp(float(np.maximum(d0 - d1, 0).mean()), 3),
         "CTR lift 95% CrI": f"[{_pp(float(np.percentile(d1 - d0, 2.5)))}, {_pp(float(np.percentile(d1 - d0, 97.5)))}]", "P(RPE treated > control)": f"{float((r1b > r0b).mean()):.3f}"})

    # 8 hierarchical
    h = S["stage3_hierarchical"]["estimates"]
    key = lambda mode: h[mode][ctx["prop"]]   # noqa: E731
    add(7, None, f"room effect on CTOR logit: pooled {key('hierarchical')['beta_room_ctor_logit']:.2f}, raw {key('no_pooling')['beta_room_ctor_logit']:.2f}",
        {"Room effect, hierarchical (logit)": f"{key('hierarchical')['beta_room_ctor_logit']:.3f}", "Room effect, no pooling (logit)": f"{key('no_pooling')['beta_room_ctor_logit']:.3f}",
         "Room effect, ground truth (logit)": f"{key('hierarchical')['truth_beta']:.3f}", "Copy effect on open, hierarchical (logit)": f"{key('hierarchical')['gamma_copy_open_logit']:.3f}",
         "Pooling beat raw estimates?": "no - slightly worse (shrinkage factor %.3f)" % S["stage3_hierarchical"]["shrinkage_factor_beta"][ctx["prop"]]})

    # 9 router and bandit
    samp = _sample(d)
    cols = ["property_name", "campaign_type", "guest_segment", "device_type", "booked_room_tier", "days_to_checkin", "historical_open_rate", "historical_ctr",
            "pre_campaign_rpe_usd", "past_stays_count", "contacts_last_30d"]
    outs = [CB.select_creative(r) for r in samp[cols].to_dict("records")]
    share = pd.Series([o["cell"] for o in outs]).value_counts(normalize=True)
    pred = {k_: float(np.mean([o["scores"][str(k_)] for o in outs])) for k_ in range(4)}
    seg_note = ""
    if ctx.get("seg") and len(ctx["seg"]) == 1:
        sh = S["stage4_bandits"]["policies"]["linucb"]["share_by_segment"][ctx["seg"][0]]
        seg_note = f"{_pc(sh['room_hero_share'], 1)} Room Hero / {_pc(sh['descriptive_share'], 1)} descriptive"
    add(8, bool(pred[ctx["t"]] >= pred[ctx["c"]]), f"router predicts CTR {_pc(pred[ctx['c']])} -> {_pc(pred[ctx['t']])} for the contrast",
        {**{f"Router CTR, {D.CELL_SHORT[k_]}": _pc(v) for k_, v in pred.items()}, "Cell the router picks most": f"{_lab(int(share.index[0]))} ({_pc(float(share.iloc[0]), 0)} of {len(samp)} guests)",
         "LinUCB pulls for this segment (2nd half)": seg_note or "n/a (multi-segment slice)",
         "Bandit vs always-Cell-3": "does not beat it (all three bandits lose)"})

    # 10 click velocity
    h1, h0 = t.hours_to_click.dropna(), c.hours_to_click.dropna()
    w1, w0 = float((h1 <= 2).mean()) if len(h1) else float("nan"), float((h0 <= 2).mean()) if len(h0) else float("nan")
    mw = float(stats.mannwhitneyu(h1, h0).pvalue) if len(h1) > 2 and len(h0) > 2 else float("nan")
    add(9, bool(w1 >= w0) if np.isfinite(w1) and np.isfinite(w0) else None, f"clickers within 2 h: {_pc(w0, 1)} -> {_pc(w1, 1)}",
        {"Clickers (t / c)": f"{len(h1)} / {len(h0)}", "Clicks within 2 h": f"{_pc(w0, 1)} -> {_pc(w1, 1)}",
         "Median hours to click": f"{h0.median():.2f} -> {h1.median():.2f}" if len(h1) and len(h0) else "n/a", "Mann-Whitney p": _p(mw),
         "Per-send clicks within 2 h": f"{_pc(float((c.hours_to_click <= 2).mean()))} -> {_pc(float((t.hours_to_click <= 2).mean()))}"})

    # 11 causal uplift
    ups = [CP.predict_uplift(r) for r in samp[cols].to_dict("records")]
    cate = float(np.mean([u["cate_ctr"] for u in ups]))
    truth = float((d[f"y_click_c{ctx['t']}"] - d[f"y_click_c{ctx['c']}"]).mean())
    room_only = D.factors_of(ctx["t"])[0] != D.factors_of(ctx["c"])[0] and D.factors_of(ctx["t"])[1] == D.factors_of(ctx["c"])[1] or ctx["t"] == 3 and ctx["c"] == 0
    add(10, None, f"serving CATE {_pp(cate)} · truth {_pp(truth)} · observed {_pp(ck['diff'])}",
        {"Serving-model CATE of room framing (mean of %d guests)" % len(samp): _pp(cate), "Ground-truth effect of THIS contrast (all slice rows)": _pp(truth),
         "Observed uplift (randomised cells)": _pp(ck["diff"]), "Guests the model sends to Room Hero": _pc(float(np.mean([u["recommended_visual"] == "Room_Hero" for u in ups])), 0),
         "Note": "the serving model estimates the room-framing effect" + ("" if room_only else "; this contrast is copy-only, so CATE is shown for reference")})

    # 12 decision
    ctr_unsub = (t.unsubscribed.mean() / c.unsubscribed.mean() - 1) if c.unsubscribed.mean() > 0 else float("nan")
    fisher_p = float(stats.fisher_exact([[int(t.unsubscribed.sum()), nt - int(t.unsubscribed.sum())], [int(c.unsubscribed.sum()), nc - int(c.unsubscribed.sum())]],
                                        alternative="greater")[1])
    guard = bool(not np.isfinite(ctr_unsub) or ctr_unsub <= cfg["guardrails"]["unsub_max_increase_rel"] or fisher_p >= 0.05)   # breach = >10% worse AND significant
    ship = bool(bh[1] < 0.05 and rv["diff"] > 0 and guard)
    reasons = [] if ship else [m for m, bad in (("CTR not significant after BH", not bh[1] < 0.05), ("RPE gain not positive", not rv["diff"] > 0), ("unsubscribe guardrail breached", not guard)) if bad]
    lo, hi = _boot_ci(t.revenue_usd.to_numpy(float), c.revenue_usd.to_numpy(float))
    add(11, ship, ("SHIP" if ship else "HOLD") + (": " + ", ".join(reasons) if reasons else ""),
        {"Incremental bookings per 1,000 sends": f"{1000 * bk['diff']:+.1f}", "Incremental revenue per 1,000 sends": _usd(1000 * rv["diff"], 0),
         "RPE diff bootstrap 95% CI": f"[{_usd(lo)}, {_usd(hi)}]", "Revenue gain if the treated cell had all %s sends" % f"{len(d) // 2:,}": _usd(rv["diff"] * (len(d) // 2), 0),
         "Unsubscribe rate (t / c)": f"{_pc(t.unsubscribed.mean(), 3)} / {_pc(c.unsubscribed.mean(), 3)}  (rule: breach = >10% worse and Fisher p < 0.05; p = {_p(fisher_p)})", "Decision": "SHIP" if ship else "HOLD"})
    return {"name": ctx["name"], "ctx": ctx, "stages": st_, "ship": ship, "n_t": nt, "n_c": nc}


@lru_cache(maxsize=1)
def all_scenarios(results_key: int = 0) -> list[dict]:
    import json
    S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
    df = _df()
    return [trace_scenario(ctx, df, S) for ctx in SCENARIOS]


# ---------------------------------------------------------------------------------------------------------------
# experiment-wide metrics
# ---------------------------------------------------------------------------------------------------------------
def global_metrics(S: dict) -> list[dict]:
    ov, me = S["overview"], S["overview"]["main_effects"]
    ct = {r["cell"]: r for r in ov["cell_table"]}
    mt = S["stage2_multiple_testing"]["headline"]
    rows = [
        ("Volume", "Sends", f"{ov['n_sends']:,}", "55,000 Papandayan + 45,000 Woodstock, 25,000 per cell"),
        ("Volume", "4-cell SRM", f"p = {ov['srm']['p_value']:.2f}", "balanced"),
        ("Open", "Descriptive vs vague open lift", f"{me['copy_descriptive']['open_rate']['rel']:+.1%}", "target +40.8% (18.4% -> 25.9%)"),
        ("Click", "Room vs lifestyle CTR lift", f"{me['visual_room']['ctr']['rel']:+.1%}", f"CTOR {me['visual_room']['ctor']['rel']:+.1%}"),
        ("Click", "Cell 3 vs control CTR", f"{_pc(ct[0]['ctr'])} -> {_pc(ct[3]['ctr'])}", f"{ct[3]['ctr'] / ct[0]['ctr']:.2f}x; additive interaction {ov['interaction']['ctr']['additive_interaction'] * 100:+.2f} pp"),
        ("Click", "Cell 3 vs control CTOR", f"{_pc(ct[0]['ctor'])} -> {_pc(ct[3]['ctor'])}", "Cell 3 is a derived assumption"),
        ("Booking", "Cell 3 vs control booking CVR", f"{_pc(ct[0]['booking_cvr'])} -> {_pc(ct[3]['booking_cvr'])}", f"{ct[3]['booking_cvr'] / ct[0]['booking_cvr']:.2f}x"),
        ("Revenue", "Cell 3 vs control RPE", f"{_usd(ct[0]['rpe_usd'])} -> {_usd(ct[3]['rpe_usd'])}", f"{ct[3]['rpe_usd'] / ct[0]['rpe_usd']:.2f}x"),
        ("Guardrail", "Unsubscribe rate, control -> Cell 3", f"{_pc(ct[0]['unsub_rate'], 3)} -> {_pc(ct[3]['unsub_rate'], 3)}", "assumed, not increased"),
        ("Inference", "Hypotheses rejected raw / BH / Holm", f"{mt['raw']} / {mt['bh']} / {mt['holm']} of {mt['of']}", "property x campaign x cell x metric"),
        ("Speed", "Cell 3 clicks within 2 h", _pc(S["stage5_survival"]["by_cell"]["3"]["click_within_2h_share_observed"], 1),
         f"control {_pc(S['stage5_survival']['by_cell']['0']['click_within_2h_share_observed'], 1)}"),
        ("Honesty", "Hierarchical pooling beats raw", "no" if not S["stage3_hierarchical"]["beats_baseline"] else "yes", "shortfall"),
        ("Honesty", "A bandit beats always-Cell-3", "no" if not S["stage4_bandits"]["any_beats_baseline"] else "yes", "shortfall: no contextual headroom"),
        ("Honesty", "Creative policy beats Room-Hero-to-all", "no" if not S["stage6_policy"]["beats_baseline"] else "yes", "shortfall"),
    ]
    return [{"group": g, "metric": m, "value": v, "note": n} for g, m, v, n in rows]


def stage_metrics(S: dict) -> list[dict]:
    fx, vr, sq = S["stage2_factorial"], S["stage2_variance_reduction"], S["stage2_sequential"]
    by = S["stage5_survival"]
    bd = S["stage4_bandits"]["benchmarks"]
    pol = S["stage6_policy"]
    rows = [
        ("1 Multimodal encoder", "Architectural clarity Room Hero / Lifestyle", f"{S['stage1_multimodal']['separation']['arch']['room_hero']:.2f} / {S['stage1_multimodal']['separation']['arch']['lifestyle']:.2f}"),
        ("1 Multimodal encoder", "Probe AUC click / open", f"{S['stage1_multimodal']['probe_auc_click']:.3f} / {S['stage1_multimodal']['probe_auc_open']:.3f}"),
        ("2 Factorial tests", "CTR interaction (additive) p", _p(fx["interaction"]["ctr"]["additive_p"])),
        ("2 Variance reduction", "Best-method variance cut: CTR / CVR / RPE", " / ".join(
            f"{vr['headline_full_vs_control'][m][vr['headline_full_vs_control'][m]['best_method']]['variance_reduction_pct']:.1f}%" for m in ("ctr", "cvr", "rpe"))),
        ("2 Sequential", "A/A false positive: mSPRT / naive peeking", f"{_pc(sq['aa_type1']['msprt_false_positive_rate'], 1)} / {_pc(sq['aa_type1']['naive_peeking_false_positive_rate'], 1)}"),
        ("2 Multiple testing", "Rejections raw / BH / Holm", f"{S['stage2_multiple_testing']['raw_rejections']} / {S['stage2_multiple_testing']['bh_rejections']} / {S['stage2_multiple_testing']['holm_rejections']}"),
        ("3 Bayesian", "P(best) Cell 3 on CTR / RPE", f"{S['stage3_bayesian']['metrics']['ctr']['3']['p_best']:.3f} / {S['stage3_bayesian']['metrics']['rpe_usd']['3']['p_best']:.3f}"),
        ("3 Hierarchical", "RMSE vs truth: hierarchical / no pooling", f"{S['stage3_hierarchical']['rmse_vs_truth']['hierarchical']:.3f} / {S['stage3_hierarchical']['rmse_vs_truth']['no_pooling']:.3f}"),
        ("4 Bandits", "Clicks per 60k: random / best fixed (Cell 3) / oracle", f"{bd['random_clicks']:,.0f} / {bd['best_fixed_clicks']:,.0f} / {bd['oracle_per_guest_clicks']:,.0f}"),
        ("4 Bandits", "Thompson / LinUCB / neural clicks", " / ".join(f"{S['stage4_bandits']['policies'][p]['clicks']:,.0f}" for p in ("thompson_beta", "linucb", "neural_ts"))),
        ("5 Survival", "Cox HR Cell 1 / 2 / 3 vs control", " / ".join(f"{by['hazard_ratio_vs_control_cox'][k]['hr']:.2f}" for k in ("1", "2", "3"))),
        ("5 Survival", "Median hours to click, cells 0-3", " / ".join(f"{by['by_cell'][str(k)]['median_hours_to_click_observed']:.2f}" for k in range(4))),
        ("6 Causal ML", "Best learner, click: group Spearman / row Spearman", f"{S['stage6_meta_learners']['best']['click']['by_spearman']}: {S['stage6_meta_learners']['best']['click']['group_spearman']:.2f} / {S['stage6_meta_learners']['best']['click']['spearman']:.2f}"),
        ("6 Causal ML", "True vs best-estimated click ATE", f"{_pp(S['stage6_meta_learners']['best']['click']['ate_true'])} vs {_pp(S['stage6_meta_learners']['best']['click']['ate_est_best'])}"),
        ("6 Policy", "Room Hero share / fatigue suppressed", f"{_pc(pol['share_room_hero'], 1)} / {_pc(pol['share_suppressed'], 1)}"),
    ]
    return [{"stage": s, "metric": m, "value": v} for s, m, v in rows]


# ---------------------------------------------------------------------------------------------------------------
# Flow A: email journeys
# ---------------------------------------------------------------------------------------------------------------
def pick_journeys(df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    out = []
    for prop in D.PROPERTIES:
        for camp in D.CAMPAIGNS:
            d = df[(df.property_name == prop) & (df.campaign_type == camp)].sort_values("send_id")
            label = f"{D.PROPERTY_SHORT[prop]} - {CAMP_SHORT[camp]}"
            win = d[(d.cell == 3) & (d.booked == 1)]
            miss = d[(d.cell == 0) & (d.opened == 1) & (d.clicked == 0) & (d.y_click_c3 == 1)]
            if not miss.shape[0]:
                miss = d[(d.cell == 0) & (d.opened == 1) & (d.clicked == 0)]
            out.append((f"{label}: full treatment books", win.sample(1, random_state=21).iloc[0]))
            out.append((f"{label}: control email misses", miss.sample(1, random_state=22).iloc[0]))
    return out


def journey_steps(df: pd.DataFrame, r: pd.Series, S: dict) -> list[dict]:
    cell = int(r.cell)
    ct = {x["cell"]: x for x in S["overview"]["cell_table"]}[cell]
    cols = ["property_name", "campaign_type", "guest_segment", "device_type", "booked_room_tier", "days_to_checkin", "historical_open_rate", "historical_ctr",
            "pre_campaign_rpe_usd", "past_stays_count", "contacts_last_30d"]
    g = {k: (r[k] if not hasattr(r[k], "item") else r[k].item()) for k in cols}
    room, desc = D.factors_of(cell)
    st_: list[dict] = []
    add = lambda name, ok, head, met: st_.append({"stage": name, "ok": ok, "headline": head, "metrics": met})   # noqa: E731

    add("1 Guest & CRM profile", None, f"{str(r.guest_segment).replace('_', ' ')} on {str(r.device_type).replace('_', ' ')}",
        {"Property / campaign": f"{D.PROPERTY_SHORT[r.property_name]} / {CAMP_SHORT[r.campaign_type]}", "Segment / device / room tier": f"{r.guest_segment} / {r.device_type} / {r.booked_room_tier}",
         "Days to check-in": str(int(r.days_to_checkin)), "Historical open / CTR": f"{_pc(r.historical_open_rate)} / {_pc(r.historical_ctr)}",
         "Pre-campaign RPE": _usd(r.pre_campaign_rpe_usd), "Past stays / contacts in 30 days": f"{int(r.past_stays_count)} / {int(r.contacts_last_30d)}"})
    add("2 Experiment assignment", None, f"randomised to {_lab(cell)}",
        {"Cell": f"{cell} - {_lab(cell)} (25% allocation)", "Hero": "Room-focused architectural hero" if room else "Lifestyle photography (people)",
         "Subject line": SUBJECTS["Descriptive" if desc else "Vague"], "Room-area ratio / faces": f"{r.visual_room_area_ratio:.2f} / {int(r.human_face_count)}",
         "Specificity / value clarity": f"{r.subject_line_specificity_score:.2f} / {r.value_proposition_clarity:.2f}"})
    enc = _encode_cpu(pd.DataFrame([r]))
    add("3 Creative encoder", None, f"architectural clarity {enc['arch']:.2f}, alignment {enc['align']:.2f}",
        {"Architectural clarity": f"{enc['arch']:.2f}", "Clutter": f"{enc['clutter']:.2f}", "Visual-copy alignment": f"{enc['align']:.2f}"})
    rt = CB.select_creative(g)
    add("4 Creative router", rt["cell"] == cell, f"router recommends {rt['cell_name']}" + (" (matches the assignment)" if rt["cell"] == cell else " (differs from the assignment)"),
        {f"Predicted CTR, {D.CELL_SHORT[k]}": _pc(rt["scores"][str(k)]) for k in range(4)} | {"Fatigue guardrail": "suppress" if r.contacts_last_30d >= load_config()["guardrails"]["fatigue_contacts_30d"] else "send"})
    op = bool(r.opened)
    add("5 Open", op, "opened" if op else "not opened", {"This email": "opened" if op else "not opened", f"Cell open rate": _pc(ct["open_rate"]),
                                                          "Driven by": "subject-line specificity (copy factor)"})
    ck = bool(r.clicked)
    hrs = r.hours_to_click
    med = S["stage5_survival"]["by_cell"][str(cell)]["median_hours_to_click_observed"]
    add("6 Click", ck if op else False, (f"clicked after {hrs:.2f} h" if ck else "opened, did not click") if op else "no open, so no click possible",
        {"This email": "clicked" if ck else ("opened, did not click" if op else "not reached"), "Cell CTR / CTOR": f"{_pc(ct['ctr'])} / {_pc(ct['ctor'])}",
         "Hours to click": f"{hrs:.2f} h (cell median {med:.2f} h; within 2 h: {'yes' if hrs <= 2 else 'no'})" if ck else f"n/a (cell median {med:.2f} h)"})
    bk = bool(r.booked)
    add("7 Booking", bk if ck else False, "booked" if bk else ("clicked, did not book" if ck else "no click, so no booking"),
        {"This email": "booked" if bk else "no booking", "Cell booking CVR (per send)": _pc(ct["booking_cvr"]), "Cell click-to-book": _pc(ct["click_to_book"])})
    add("8 Revenue", bk, _usd(r.revenue_usd), {"Revenue from this email": _usd(r.revenue_usd), "Cell RPE": _usd(ct["rpe_usd"]), "Cell booking value": _usd(ct["booking_value_usd"])})
    us = bool(r.unsubscribed)
    add("9 Unsubscribe guardrail", not us, "unsubscribed" if us else "stayed subscribed", {"This email": "unsubscribed" if us else "stayed subscribed", "Cell unsubscribe rate": _pc(ct["unsub_rate"], 3)})
    up = CP.predict_uplift(g)
    truth = ((r.y_click_c2 - r.y_click_c0) + (r.y_click_c3 - r.y_click_c1)) / 2
    add("10 Causal uplift", None, f"serving CATE {_pp(up['cate_ctr'])} -> {up['recommended_visual']}",
        {"Serving-model CATE (Room Hero vs Lifestyle, CTR)": _pp(up["cate_ctr"]), "Recommended visual": up["recommended_visual"],
         "This guest's ground-truth click effect": f"{truth:+.1f} (a single binary draw, noisy)", "Notes": "; ".join(up.get("segment_notes", [])[:2]) or "none"})
    cf = {k: f"open {int(r[f'y_open_c{k}'])} · click {int(r[f'y_click_c{k}'])} · book {int(r[f'y_book_c{k}'])} · {_usd(r[f'y_rev_c{k}'])}" for k in range(4)}
    add("11 Counterfactual (ground truth)", None, "what each cell would have produced for this guest", {D.CELL_SHORT[k] + (" (sent)" if k == cell else ""): v for k, v in cf.items()})
    best = max(range(4), key=lambda k: (r[f"y_rev_c{k}"], r[f"y_click_c{k}"], r[f"y_open_c{k}"], -(k != cell)))
    left = r[f"y_rev_c{best}"] - r.revenue_usd
    missed_click = bool(r[f"y_click_c{best}"] and not r.clicked)
    better = left > 0 or missed_click
    why = (f"; {_lab(best)} would have " + ("booked" if r[f"y_book_c{best}"] else "clicked") + (f" ({_usd(left)} more)" if left > 0 else "")) if better else "; no better cell existed"
    add("12 Outcome", not better and not us, f"revenue {_usd(r.revenue_usd)}{why}",
        {"Revenue": _usd(r.revenue_usd), "Best cell for this guest": _lab(best), "Revenue left on the table": _usd(max(left, 0)),
         "Click missed that another cell would have won": "yes" if missed_click else "no"})
    return st_


# ---------------------------------------------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------------------------------------------
def _color(ok: bool | None) -> str:
    return "#9aa5b1" if ok is None else ("#1b9e77" if ok else "#d95f02")


def dot_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor=white];']
    for i, (lab, ok) in enumerate(nodes):
        lines.append(f'n{i} [label="{lab}", fillcolor="{_color(ok)}"];')
    lines += [f"n{i} -> n{i + 1};" for i in range(len(nodes) - 1)]
    return "\n".join(lines) + "\n}"


def mermaid_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    out = ["flowchart LR"]
    for i, (lab, ok) in enumerate(nodes):
        out.append(f'  n{i}["{lab}"]')
    out += [f"  n{i} --> n{i + 1}" for i in range(len(nodes) - 1)]
    for i, (_, ok) in enumerate(nodes):
        out.append(f"  style n{i} fill:{_color(ok)},color:#fff,stroke:none")
    return "\n".join(out)
