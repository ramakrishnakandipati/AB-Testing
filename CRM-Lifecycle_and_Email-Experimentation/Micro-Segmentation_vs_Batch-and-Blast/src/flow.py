"""End-to-end worked examples shared by the Streamlit 'End-to-End Flow' tab and the README.

Two flows, each with several examples (all on SIMULATED data calibrated to the stated benchmark figures):

  A. Contact journeys - real simulated contacts traced through the micro-segmentation funnel (context -> CRM profile ->
     micro-segment -> offer -> send timing -> open -> click -> outcome -> unsubscribe guardrail -> causal uplift -> revenue ->
     ground truth), each step shown next to the population rate for the same cohort and arm.
  B. Analysis pipeline - one micro-segment cohort pushed through 11 analysis stages (the six pipeline stages and their sub-methods),
     each reporting the metrics its own method produces, ending in a ship / hold decision.

Everything here runs on the CPU (the serving bundle, the segmenters and a numpy mSPRT), so the Streamlit process never initialises CUDA.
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
from src.causal_ml import serving as SV  # noqa: E402
from src.frequentist import hypothesis_tests as H  # noqa: E402
from src.segmentation import micro_segmenter as SEG  # noqa: E402
from src.survival import repeat_booking_hazard as RH  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

BL = D.TIER_SHORT
ARM = M.ARM                                      # campaign_type: 0 = batch-and-blast control, 1 = micro-segment treatment
W, R = D.WAILEA, D.REVINATE
PRIMARY_LABEL = {W: "Repeat stay within 365 days", R: "Email-attributed conversion"}
PRIMARY_SHORT = {W: "repeat stays", R: "email conversions"}
ADR_MARGIN = {W: 25.0, R: 5.0}                  # ADR non-inferiority margins (config adr.tost_margin_usd_*)
FATIGUE_CONTACTS = 8                             # emails / 30 d at or above which a contact counts as over-mailed (see fatigue policy)

PIPELINE = [
    ("1 Data, SRM & cap", "Cohort sizes, sample-ratio check, <5,000 micro audience vs 50,000+ blast"),
    ("2 Segmentation", "Stage 1: nearest-centroid micro-segments of the selected GPU method, all < 5,000"),
    ("3 Frequentist", "Stage 2: z-test, Fisher, Fieller CI on the ratio"),
    ("4 Variance reduction", "Stage 2: CUPED on the cohort (engagement + prior repeat rate)"),
    ("5 Sequential", "Stage 2: mSPRT always-valid p and O'Brien-Fleming over 21 send days"),
    ("6 Multiplicity", "Stage 2: BH / Holm / Bonferroni / e-BH across the tier's cohorts"),
    ("7 Bayesian", "Stage 3: Beta-Binomial P(micro > blast) and hierarchical shrinkage"),
    ("8 Offer bandit", "Stage 4: offer value capture vs the best offer per guest, LinUCB / Thompson"),
    ("9 Survival timing", "Stage 5: predicted booking day and send day (Hotel Wailea)"),
    ("10 Causal uplift", "Stage 6: uplift, persuasion quadrants, net value, unsubscribe uplift"),
    ("11 Decision", "Incremental net revenue, guardrails, ship / hold"),
]
SCENARIOS = {
    "Hotel Wailea - Anniversary Fine-Dining Repeaters (1,420 guests)": dict(tier=W, cohort_id="WAI-C01"),
    "Hotel Wailea - 90-Day Oceanview Suite Loyalists (1,850 guests, high base rate)": dict(tier=W, cohort_id="WAI-C03"),
    "Hotel Wailea - Q4 Festive Planners (760 guests, smallest cohort)": dict(tier=W, cohort_id="WAI-C06"),
    "Revinate - Winter Spa & Wellness Escapists | Urban Select (4,900 contacts, largest micro-send)": dict(tier=R, cohort_id="REV-C09"),
    "Revinate - Honeymoon Cabana Seekers | Upper Upscale (450 contacts, smallest micro-send)": dict(tier=R, cohort_id="REV-C11"),
    "Revinate - One-Time Deal Hunters | Luxury Resort (1,628 contacts, no conversion signal)": dict(tier=R, cohort_id="REV-C07"),
}
OFFER_COPY = {
    "Generic_10pct_Off": "10% Off Your Next Stay (the same email to everyone)",
    "Spa_Wellness_Credit": "A spa credit is waiting for your return",
    "Dining_Wine_Pairing": "Your anniversary table: a private wine pairing awaits",
    "Cabana_Excursion_Upgrade": "Your cabana and a sunset excursion, on us",
    "Anniversary_Suite_Upgrade": "Celebrate in the suite you loved",
    "Early_Bird_Lead_Time": "Reserve early: your Oceanview suite, held for you",
}


# ---------------------------------------------------------------------------------------------------------------
# artifacts (CPU only)
# ---------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _state() -> dict:
    return {"cfg": load_config(), "bundle": SV.load_bundle(), "seg": SEG.load_segmenters()}


def score(g: pd.DataFrame, tier: str) -> pd.DataFrame:
    """Add the serving models' view of every row: micro-segment, uplift decision and (Hotel Wailea) booking / send day."""
    st = _state()
    sg = st["seg"][tier]
    idx, dist = sg.predict(g)
    ids = np.array(sg.seg_ids)[idx]
    prof = sg.profile.set_index("segment_id")
    u = SV.predict_uplift_batch(st["bundle"], tier, g)
    out = g.assign(segment_id=ids, segment_name=prof.loc[ids, "name"].to_numpy(), segment_size=prof.loc[ids, "size"].to_numpy(),
                   seg_dist=dist, p0_hat=u.p_outcome_blast.to_numpy(), p1_hat=u.p_outcome_micro.to_numpy(), tau_hat=u.uplift.to_numpy(),
                   tau_u_hat=u.unsubscribe_uplift.to_numpy(), net_hat=u.net_value_usd.to_numpy(), quad_hat=u.quadrant.to_numpy())
    if tier == W:
        book, send = RH.predict_send_days(st["bundle"]["survival"], g)
        out = out.assign(book_day_hat=book, send_day_hat=send)
    return out


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------
def _pc(x: float, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _p(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else (f"{x:.1e}" if x < 1e-3 else f"{x:.3f}")


def _x(r: float) -> str:
    return "n/a" if r is None or not np.isfinite(r) else (f">{r:.0f}x" if r >= 1000 else f"{r:.2f}x")


def _counts(g: pd.DataFrame, col: str) -> tuple[int, int, int, int]:
    t, c = g[g[ARM] == 1], g[g[ARM] == 0]
    return int(t[col].sum()), len(t), int(c[col].sum()), len(c)


def _cuped_shrink(g: pd.DataFrame, col: str) -> dict:
    """CUPED within a cohort: OLS of the outcome on [1, arm, centred covariates]; compare the arm-effect SE with the raw OLS SE."""
    y, a = g[col].to_numpy(float), g[ARM].to_numpy(float)
    X = g[D.CUPED_COVARIATES].to_numpy(float)
    X = X - X.mean(0)

    def fit(M_: np.ndarray) -> tuple[float, float]:
        beta, *_ = np.linalg.lstsq(M_, y, rcond=None)
        res = y - M_ @ beta
        cov = (res @ res / (len(y) - M_.shape[1])) * np.linalg.pinv(M_.T @ M_)
        return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0)))

    e0, s0 = fit(np.c_[np.ones(len(y)), a])
    e1, s1 = fit(np.c_[np.ones(len(y)), a, X])
    return {"effect_raw": e0, "se_raw": s0, "effect_cuped": e1, "se_cuped": s1,
            "ci_shrink_pct": float(100 * (1 - s1 / s0)) if s0 > 0 else float("nan")}


def _msprt_cpu(g: pd.DataFrame, col: str, cfg: dict, obf_c: float) -> dict:
    """The same mSPRT / O'Brien-Fleming monitor as Stage 2c, in numpy on one cohort (the OBF constant is the tier's)."""
    n_days, alpha, frac = cfg["sequential"]["n_looks"], cfg["experiment"]["alpha"], cfg["sequential"]["mixing_sd_frac"]
    day = g.send_day.to_numpy(int) - 1
    y, a = g[col].to_numpy(float), g[ARM].to_numpy() == 1

    def cum(m: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.cumsum(np.bincount(day[m], weights=w[m], minlength=n_days))

    one = np.ones_like(y)
    k1, n1, k0, n0 = cum(a, y), cum(a, one), cum(~a, y), cum(~a, one)
    n1c, n0c = np.maximum(n1, 1), np.maximum(n0, 1)
    pbar = (k1 + k0) / np.maximum(n1 + n0, 1)
    V = np.maximum(pbar * (1 - pbar) * (1 / n1c + 1 / n0c), 1e-18)
    theta = k1 / n1c - k0 / n0c
    z = theta / np.sqrt(V)
    tau2 = (frac * np.sqrt(pbar[-1] * (1 - pbar[-1]))) ** 2
    loglam = 0.5 * np.log(V / (V + tau2)) + theta ** 2 * tau2 / (2 * V * (V + tau2))
    p_av = np.minimum.accumulate(np.minimum(np.exp(-loglam), 1.0))
    hw = np.sqrt(V * (V + tau2) / tau2 * (2 * np.log(1 / alpha) + np.log((V + tau2) / V))) if tau2 > 0 else np.full(n_days, np.nan)
    t_frac = (n1 + n0) / max(n1[-1] + n0[-1], 1)
    bound = obf_c / np.sqrt(np.maximum(t_frac, 1e-9))
    first = lambda m: int(np.argmax(m) + 1) if m.any() else None                       # noqa: E731
    return {"stop_msprt": first(p_av < alpha), "stop_obf": first(np.abs(z) >= bound), "stop_naive": first(np.abs(z) >= stats.norm.ppf(1 - alpha / 2)),
            "p_av_final": float(p_av[-1]), "cs_final": (float(theta[-1] - hw[-1]), float(theta[-1] + hw[-1])), "z_final": float(z[-1])}


_TAU_CACHE: dict[str, float] = {}


def _cohort_mean_tau(cid: str, coh: pd.DataFrame, tier: str) -> float:
    if cid not in _TAU_CACHE:
        _TAU_CACHE[cid] = float(score(coh, tier).tau_hat.mean())
    return _TAU_CACHE[cid]


def _mix(s: pd.Series, k: int = 3) -> str:
    vc = s.value_counts(normalize=True).head(k)
    return ", ".join(f"{i.replace('_', ' ')} {v:.0%}" for i, v in vc.items())


# ---------------------------------------------------------------------------------------------------------------
# Flow B: analysis pipeline for one cohort
# ---------------------------------------------------------------------------------------------------------------
def trace_scenario(name: str, ctx: dict, df: pd.DataFrame, S: dict) -> dict:
    cfg, st = _state()["cfg"], _state()
    tier, cid = ctx["tier"], ctx["cohort_id"]
    cap, bmin, alpha = cfg["experiment"]["micro_cap"], cfg["experiment"]["batch_min"], cfg["experiment"]["alpha"]
    ycol = "y_primary"
    g = score(df[df.cohort_id == cid], tier)
    c, t = g[g[ARM] == 0], g[g[ARM] == 1]
    n_tier = int((df.property_cohort == tier).sum())
    cname = g.cohort_name.iloc[0]
    prim = PRIMARY_LABEL[tier]
    tshort = BL[tier]
    st_: list[dict] = []

    # ---- 1 data / SRM / cap --------------------------------------------------------------------------------------
    aud = int(t.campaign_audience_size.max())
    blasts = c.groupby("campaign_id").campaign_audience_size.first()
    srm = M.srm_chi_square(len(c), len(t), 0.5, cfg["experiment"]["srm_alert_p"])
    ok = aud < cap and blasts.min() >= bmin and not srm["srm_alert"]
    st_.append({"stage": PIPELINE[0][0], "ok": ok, "headline": f"{aud:,} micro vs {int(blasts.min()):,}+ blast",
                "metrics": {"Cohort contacts": f"{len(g):,} ({len(g) / n_tier:.1%} of the {tshort} sends)",
                            "Micro-segment send audience": f"{aud:,} ({'below' if aud < cap else 'ABOVE'} the {cap:,} cap)",
                            "Blast control sources": f"{len(blasts)} blast{'s' if len(blasts) != 1 else ''}, audiences {int(blasts.min()):,}-{int(blasts.max()):,} (>= {bmin:,})",
                            "Control / micro-segment contacts": f"{len(c):,} / {len(t):,}",
                            "Cohort SRM p / tier SRM p": f"{srm['p_value']:.2f} / {S['arms'][tier]['srm']['p_value']:.2f}"}})

    # ---- 2 segmentation ------------------------------------------------------------------------------------------
    sg = st["seg"][tier]
    prof = sg.profile.set_index("segment_id")
    share = t.segment_id.value_counts(normalize=True)
    touched = share[share >= 0.05].index
    big = int(prof.loc[touched, "size"].max())
    sres = S["segmentation"]["tiers"][tier]
    mth = sres["methods"][sres["best_method"]]
    top = share.index[0]
    arche = prof.loc[top, "archetype_guess"]
    purity = float((t.archetype_true == arche).mean())
    st_.append({"stage": PIPELINE[1][0], "ok": big < cap,
                "headline": f"{prof.loc[top, 'name'].split(' [')[0]}: {share.iloc[0]:.0%} in {top}",
                "metrics": {"Dominant micro-segment": f"{prof.loc[top, 'name']} ({top}, {int(prof.loc[top, 'size']):,} contacts) holds {share.iloc[0]:.0%} of this cohort",
                            "Segments holding >= 5% of the cohort": f"{len(touched)}; largest {big:,} (< {cap:,}: {'yes' if big < cap else 'NO'})",
                            "Segment rule": str(prof.loc[top, "rule"]),
                            "Selected method / silhouette / Davies-Bouldin": f"{sres['best_method']} / {mth['silhouette']:.3f} / {mth['davies_bouldin']:.2f}",
                            "Cohort share matching the segment's guessed archetype (audit)": _pc(purity, 0),
                            f"{tshort} tier: segments / largest / all < {cap:,}": f"{sres['n_segments']} / {sres['max_segment_size']:,} / {sres['all_below_cap']}"}})

    # ---- 3 frequentist -------------------------------------------------------------------------------------------
    k1, n1, k0, n0 = _counts(g, ycol)
    pt = H.prop_test(k1, n1, k0, n0, alpha)
    po = H.prop_test(*_counts(g, "opened"), alpha)
    pc = H.prop_test(*_counts(g, "clicked"), alpha)
    pu = H.prop_test(*_counts(g, "unsubscribed"), alpha)
    sig = pt["p_value"] < alpha and pt["rate_treatment"] > pt["rate_control"]
    fie = pt.get("ratio_ci_fieller", [float("nan"), float("nan")])
    tier_key = "repeat_rate" if tier == W else "conversion_rate"
    tm = S["frequentist_tests"]["tiers"][tier]["metrics"][tier_key]
    ratio_txt = (f"{_x(pt['ratio'])} (Fieller 95% CI {_x(fie[0])} - {_x(fie[1])})" if "ratio" in pt
                 else f"undefined ({k0} control events); absolute lift {100 * pt['diff']:+.2f} pts")
    st_.append({"stage": PIPELINE[2][0], "ok": sig,
                "headline": (f"{_pc(pt['rate_control'])} -> {_pc(pt['rate_treatment'])}" + (f" ({_x(pt['ratio'])})" if "ratio" in pt else "")),
                "metrics": {"Open C -> T": f"{_pc(po['rate_control'])} -> {_pc(po['rate_treatment'])} (p {_p(po['p_value'])})",
                            "CTR C -> T": f"{_pc(pc['rate_control'])} -> {_pc(pc['rate_treatment'])} (p {_p(pc['p_value'])})",
                            f"{prim} C -> T": f"{_pc(pt['rate_control'])} -> {_pc(pt['rate_treatment'])} ({k0} -> {k1} events)",
                            "Ratio and Fieller CI": ratio_txt,
                            "z-test p / Fisher p": f"{_p(pt['p_value'])} / {_p(pt['fisher_p'])}",
                            "Unsubscribe C -> T": f"{_pc(pu['rate_control'])} -> {_pc(pu['rate_treatment'])} (p {_p(pu['p_value'])})",
                            f"{tshort} tier ratio (reference)": _x(tm["ratio"])}})

    # ---- 4 variance reduction ------------------------------------------------------------------------------------
    cv = _cuped_shrink(g, ycol)
    vr = S["variance_reduction"]["tiers"][tier]["primary"]
    st_.append({"stage": PIPELINE[3][0], "ok": np.isfinite(cv["ci_shrink_pct"]) and cv["ci_shrink_pct"] > 0,
                "headline": f"CUPED CI width {'-' if cv['ci_shrink_pct'] >= 0 else '+'}{abs(cv['ci_shrink_pct']):.1f}%" if np.isfinite(cv["ci_shrink_pct"]) else "no variance to reduce",
                "metrics": {"Cohort effect raw -> CUPED": f"{100 * cv['effect_raw']:+.2f} -> {100 * cv['effect_cuped']:+.2f} pts",
                            "Cohort SE raw -> CUPED": f"{100 * cv['se_raw']:.3f} -> {100 * cv['se_cuped']:.3f} pts",
                            "Cohort CI width shrink": f"{cv['ci_shrink_pct']:.1f}%" if np.isfinite(cv["ci_shrink_pct"]) else "n/a",
                            f"{tshort} tier variance reduction CUPED / CUPAC / both": f"{vr['cuped']['variance_reduction_pct']:.1f}% / {vr['cupac']['variance_reduction_pct']:.1f}% / {vr['cupac_plus_cuped']['variance_reduction_pct']:.1f}%",
                            f"{tshort} tier corr(CUPAC, y) in control": f"{vr['corr_cupac_with_y_control']:.3f}"}})

    # ---- 5 sequential --------------------------------------------------------------------------------------------
    smon = S["sequential"]["tiers"][tier]["monitor"]
    sq = _msprt_cpu(g, ycol, cfg, smon["primary"]["obf_c"])
    sqo = _msprt_cpu(g, "opened", cfg, smon["open"]["obf_c"])
    aa = S["sequential"]["tiers"][tier]["aa"]["open"]
    nl = cfg["sequential"]["n_looks"]
    show = lambda d: f"day {d}" if d else f"not reached in {nl} days"                 # noqa: E731
    st_.append({"stage": PIPELINE[4][0], "ok": sq["stop_msprt"] is not None,
                "headline": f"mSPRT {show(sq['stop_msprt'])} / OBF {show(sq['stop_obf'])}",
                "metrics": {f"{PRIMARY_SHORT[tier].capitalize()}: mSPRT / O'Brien-Fleming / naive-peek stop": f"{show(sq['stop_msprt'])} / {show(sq['stop_obf'])} / {show(sq['stop_naive'])}",
                            f"Day-{nl} always-valid p ({PRIMARY_SHORT[tier]})": _p(sq["p_av_final"]),
                            f"Day-{nl} confidence sequence": f"[{100 * sq['cs_final'][0]:+.2f}, {100 * sq['cs_final'][1]:+.2f}] pts" if np.isfinite(sq["cs_final"][0]) else "n/a",
                            "Open rate: mSPRT / O'Brien-Fleming stop": f"{show(sqo['stop_msprt'])} / {show(sqo['stop_obf'])}",
                            "A/A false positives, open (naive / O'Brien-Fleming / mSPRT)": f"{aa['naive_peeking_fpr']:.0%} / {aa['obf_fpr']:.1%} / {aa['msprt_fpr']:.1%}"}})

    # ---- 6 multiplicity ------------------------------------------------------------------------------------------
    mtp = next(r for r in S["multiple_testing"]["tiers"][tier]["cohorts"]["primary"] if r["cohort_id"] == cid)
    mtu = next(r for r in S["multiple_testing"]["tiers"][tier]["cohorts"]["unsub"] if r["cohort_id"] == cid)
    sm = S["multiple_testing"]["tiers"][tier]["summary"]["primary"]
    nt = S["multiple_testing"]["tiers"][tier]["null_study"]["primary"]
    flags = lambda r: ", ".join(lab for k, lab in (("reject_raw", "raw"), ("reject_bonferroni", "Bonferroni"), ("reject_holm", "Holm"), ("reject_bh", "BH"), ("reject_e_bh", "e-BH")) if r[k]) or "none"   # noqa: E731
    st_.append({"stage": PIPELINE[5][0], "ok": bool(mtp["reject_bh"]),
                "headline": f"BH q = {_p(mtp['q_value_bh'])}" + (" (rejected)" if mtp["reject_bh"] else " (not rejected)"),
                "metrics": {f"{prim}: raw p / BH q / e-value": f"{_p(mtp['p_value'])} / {_p(mtp['q_value_bh'])} / {mtp['e_value']:.1e}",
                            f"{prim}: rejected by": flags(mtp),
                            "Unsubscribe: raw p / BH q / rejected by": f"{_p(mtu['p_value'])} / {_p(mtu['q_value_bh'])} / {flags(mtu)}",
                            f"{tshort} tier, {sm['n_tests']} cohort tests: raw / Bonferroni / Holm / BH / e-BH": f"{sm['raw']} / {sm['bonferroni']} / {sm['holm']} / {sm['bh']} / {sm['e_bh']}",
                            "Null study P(any false rejection): raw / Holm / BH": f"{nt['raw']['p_any_false_rejection']:.0%} / {nt['holm']['p_any_false_rejection']:.1%} / {nt['bh']['p_any_false_rejection']:.1%}"}})

    # ---- 7 bayesian ----------------------------------------------------------------------------------------------
    rng = np.random.default_rng(7)
    q1, q0 = rng.beta(1 + k1, 1 + n1 - k1, 200_000), rng.beta(1 + k0, 1 + n0 - k0, 200_000)
    pgt = float((q1 > q0).mean())
    rr = q1 / np.maximum(q0, 1e-9)
    hrow = next((r for r in S["bayesian_hierarchical"]["tiers"][tier]["primary_rate"]["cohorts"] if r["cohort_id"] == cid), None)
    hsm = S["bayesian_hierarchical"]["tiers"][tier]["primary_rate"]["rmse_vs_truth"]["small_cohorts"]
    st_.append({"stage": PIPELINE[6][0], "ok": pgt > 0.95, "headline": f"P(micro > blast) = {pgt:.1%}",
                "metrics": {"P(micro > blast), Beta(1,1) priors": f"{pgt:.4f}",
                            "Ratio posterior median and 95% CrI": f"{_x(np.median(rr))} [{_x(np.percentile(rr, 2.5))}, {_x(np.percentile(rr, 97.5))}]",
                            "Expected loss if shipped": f"{np.maximum(q0 - q1, 0).mean():.2e}",
                            "Hierarchical ratio: no pooling -> shrunk (95% CrI)": (f"{_x(hrow['ratio_no_pooling'])} -> {_x(hrow['ratio_hierarchical'])} ({_x(hrow['ratio_hier_ci'][0])} - {_x(hrow['ratio_hier_ci'][1])})" if hrow else "n/a"),
                            "Generator-truth ratio (audit only)": _x(hrow["ratio_truth"]) if hrow else "n/a",
                            f"{tshort} small cohorts (<= {hsm['max_audience']:,}) RMSE no pool / complete / hierarchical": f"{hsm['no_pooling']:.2f} / {hsm['complete_pooling']:.2f} / {hsm['hierarchical']:.2f}",
                            **({"Caution": "fewer than 5 events in the cohort: the shrunk ratio is the tier-level prior, not evidence from this cohort"} if k1 + k0 < 5 else {})}})

    # ---- 8 offer bandit ------------------------------------------------------------------------------------------
    pa = t[[f"p_act{i}" for i in range(6)]].to_numpy()
    sent = t.offer_sent.map({o: i for i, o in enumerate(D.OFFERS)}).to_numpy()
    cap_m = float(pa[np.arange(len(t)), sent].mean() / pa.max(1).mean())
    pac = c[[f"p_act{i}" for i in range(6)]].to_numpy()
    cap_b = float(pac[:, 0].mean() / pac.max(1).mean())
    bd = S["bandits"]["tiers"][tier]
    ts, ub = bd["policies"]["linear_ts"], bd["policies"]["linucb"]
    st_.append({"stage": PIPELINE[7][0], "ok": cap_m > cap_b,
                "headline": f"offer value capture {cap_b:.0%} -> {cap_m:.0%}",
                "metrics": {"Offer sent, blast arm": "Generic 10% off to 100%",
                            "Offer sent, micro-segment arm": _mix(t.offer_sent),
                            "Best offer per guest (generator truth)": _mix(pd.Series(np.array(D.OFFERS)[pa.argmax(1)])),
                            "Offer value capture vs best-per-guest: blast -> micro": f"{cap_b:.0%} -> {cap_m:.0%}",
                            f"{tshort} tier holdout value capture LinUCB / Thompson": f"{ub['holdout_value_capture']:.0%} / {ts['holdout_value_capture']:.0%} of oracle",
                            f"{tshort} tier holdout value x blast (LinUCB / Thompson)": f"{ub['holdout_value_vs_blast']:.2f}x / {ts['holdout_value_vs_blast']:.2f}x"}})

    # ---- 9 survival ----------------------------------------------------------------------------------------------
    if tier == W:
        ev = g[g.repeat_booking == 1]
        win = cfg["survival"]["response_window_days"]
        hit_m = float(((ev.days_to_repeat >= ev.send_day_hat) & (ev.days_to_repeat <= ev.send_day_hat + win)).mean()) if len(ev) else float("nan")
        hit_f = float(((ev.days_to_repeat >= 30) & (ev.days_to_repeat <= 30 + win)).mean()) if len(ev) else float("nan")
        mae = float((g.book_day_hat - g.window_day_true).abs().mean())
        sv = S["survival"]
        tev = ev[ev[ARM] == 1].days_to_repeat.median() if (ev[ARM] == 1).any() else float("nan")
        cev = ev[ev[ARM] == 0].days_to_repeat.median() if (ev[ARM] == 0).any() else float("nan")
        st_.append({"stage": PIPELINE[8][0], "ok": hit_m > hit_f,
                    "headline": f"model-timed hits {hit_m:.0%} vs day-30 {hit_f:.0%}",
                    "metrics": {"Predicted booking day (mean) vs true window (mean)": f"day {g.book_day_hat.mean():.0f} vs day {g.window_day_true.mean():.0f}",
                                "MAE of predicted day vs true window": f"{mae:.1f} days (fixed day-30 schedule would be off by {float((30 + cfg['generator']['nurture_lead_days'] - g.window_day_true).abs().mean()):.0f})",
                                f"Repeat bookers in cohort (in-sample)": f"{len(ev)}; median booking day micro {tev:.0f} / blast {cev:.0f}" if len(ev) else "0",
                                f"Booking inside the {win}-day response window: model-timed / fixed day 30": f"{hit_m:.0%} / {hit_f:.0%}",
                                "Held-out tier hit rate: model / fixed day 30 / oracle": f"{sv['timing']['hit_rate']['all']['model_timed']:.0%} / {sv['timing']['hit_rate']['all']['fixed_day_30']:.0%} / {sv['timing']['hit_rate']['all']['oracle']:.0%}",
                                "Tier Cox C-index / treatment hazard ratio": f"{sv['cox_gpu']['c_index_test']:.3f} / {sv['cox_gpu']['arm_hazard_ratio_all']:.2f} (lifelines {sv['lifelines_check']['arm_hr']:.2f})"}})
    else:
        st_.append({"stage": PIPELINE[8][0], "ok": None, "headline": "n/a (Revinate has no time-to-event outcome)",
                    "metrics": {"Applicability": "The discrete-time hazard model is fitted on Hotel Wailea repeat stays; the Revinate tier measures an email-attributed conversion only",
                                "Revinate send day (mean) C / T": f"{c.send_day.mean():.1f} / {t.send_day.mean():.1f} of {nl} campaign days"}})

    # ---- 10 causal uplift ----------------------------------------------------------------------------------------
    obs = pt["rate_treatment"] - pt["rate_control"]
    truth = float(g.true_cate.mean())
    corr = float(np.corrcoef(g.tau_hat, g.true_cate)[0, 1]) if g.tau_hat.std() > 0 and g.true_cate.std() > 0 else float("nan")
    qh, qt = g.quad_hat.value_counts(normalize=True), g.quadrant_true.value_counts(normalize=True)
    ml, fp = S["meta_learners"]["tiers"][tier], S["fatigue_policy"]["tiers"][tier]
    over = float((g.contacts_last_30d >= FATIGUE_CONTACTS).mean())
    st_.append({"stage": PIPELINE[9][0], "ok": bool(g.tau_hat.mean() > 0 and g.net_hat.mean() > 0 and (g.quad_hat == "Persuadable").mean() >= 0.5),
                "headline": f"uplift {100 * g.tau_hat.mean():+.2f} pts (truth {100 * truth:+.2f})",
                "metrics": {"Predicted mean uplift / observed lift / generator truth": f"{100 * g.tau_hat.mean():+.2f} / {100 * obs:+.2f} / {100 * truth:+.2f} pts",
                            "Corr(predicted, true CATE) within the cohort": f"{corr:.2f}" if np.isfinite(corr) else "n/a",
                            "Predicted quadrant mix": ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in qh.items()),
                            "True quadrant mix": ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in qt.items()),
                            "Net value of micro-sending per 1,000 contacts": f"${1000 * g.net_hat.mean():,.0f} ({(g.net_hat > 0).mean():.1%} of contacts have net value > 0)",
                            f"Over-mailed (>= {FATIGUE_CONTACTS} emails / 30 d) / mean unsubscribe uplift": f"{over:.1%} / {100 * g.tau_u_hat.mean():+.2f} pts (observed {100 * (pu['rate_treatment'] - pu['rate_control']):+.2f})",
                            f"{tshort} tier best learner by Qini / quadrant accuracy": f"{ml['best_by_qini']} / {fp['quadrant_confusion']['accuracy']:.0%}"}})

    # ---- 11 decision ---------------------------------------------------------------------------------------------
    nr_c, nr_t = float(c.net_revenue_usd.mean()), float(t.net_revenue_usd.mean())
    d_net = nr_t - nr_c
    ub_c, ub_t = pu["rate_control"], pu["rate_treatment"]
    bk_c, bk_t = c[c[ycol] == 1], t[t[ycol] == 1]
    adr_ok = None
    if len(bk_c) >= 20 and len(bk_t) >= 20:
        adr_ok = float(bk_t.adr_usd.mean() - bk_c.adr_usd.mean())
    ship = bool(sig and d_net > 0 and ub_t <= ub_c and aud < cap and (adr_ok is None or adr_ok > -ADR_MARGIN[tier]))
    why = []
    if not sig:
        why.append(f"no significant lift in {prim.lower()} ({k0} -> {k1} events)")
    if d_net <= 0:
        why.append("no incremental net revenue")
    if ub_t > ub_c:
        why.append("unsubscribes rose")
    ota_line = (f"${1000 * c.ota_commission_usd.mean():,.0f} -> ${1000 * t.ota_commission_usd.mean():,.0f}" if tier == W else "n/a (Revinate tier has no OTA channel)")
    st_.append({"stage": PIPELINE[10][0], "ok": ship, "headline": f"{'SHIP' if ship else 'HOLD'}: {'' if abs(1000 * d_net) < 0.5 else ('+' if d_net >= 0 else '-')}${abs(1000 * d_net):,.0f} net revenue per 1,000 contacts",
                "metrics": {"Net revenue per contact C -> T": f"${nr_c:,.2f} -> ${nr_t:,.2f}",
                            "Incremental net revenue per 1,000 contacts": f"${1000 * d_net:,.0f}",
                            f"Incremental {PRIMARY_SHORT[tier]} per 1,000": f"{1000 * obs:+.1f}",
                            "Unsubscribes per 1,000 C -> T": f"{1000 * ub_c:.1f} -> {1000 * ub_t:.1f} ({1000 * (ub_t - ub_c):+.1f})",
                            "Offer cost per 1,000 contacts (micro)": f"${1000 * t.offer_cost_usd.mean():,.0f}",
                            "OTA commission paid per 1,000 contacts C -> T": ota_line,
                            "ADR of bookers C -> T": (f"${bk_c.adr_usd.mean():,.2f} -> ${bk_t.adr_usd.mean():,.2f} (dADR {adr_ok:+.2f}: {'OK' if adr_ok > -ADR_MARGIN[tier] else 'BREACH'})"
                                                      if adr_ok is not None else f"underpowered ({len(bk_c)} / {len(bk_t)} bookers); tier-level TOST governs"),
                            "Decision": "SHIP: send the micro-segment campaign to this cohort" if ship else "HOLD: " + "; ".join(why) + " - keep the cohort inside the pooled campaign and re-test with more sends"}})

    sc = {"Scenario": name.split(" (")[0], "Contacts (both arms)": len(g), "Primary C": _pc(pt["rate_control"]), "Primary T": _pc(pt["rate_treatment"]),
          "Ratio": _x(pt["ratio"]) if "ratio" in pt else "n/a", "z p": _p(pt["p_value"]), "P(T>C)": f"{pgt:.2f}",
          "CUPED CI shrink": f"{cv['ci_shrink_pct']:.1f}%" if np.isfinite(cv["ci_shrink_pct"]) else "n/a",
          "mSPRT day": str(sq["stop_msprt"]) if sq["stop_msprt"] else "none", "BH q": _p(mtp["q_value_bh"]),
          "Hier. ratio": _x(hrow["ratio_hierarchical"]) if hrow else "n/a", "Pred uplift pts": f"{100 * g.tau_hat.mean():+.2f}",
          "True pts": f"{100 * truth:+.2f}", "Net rev / 1k": f"${1000 * d_net:,.0f}", "Decision": "SHIP" if ship else "HOLD"}
    return {"name": name, "ctx": ctx, "cohort_name": cname, "stages": st_, "scorecard": sc}


# ---------------------------------------------------------------------------------------------------------------
# overall metrics
# ---------------------------------------------------------------------------------------------------------------
def global_metrics(S: dict) -> list[dict]:
    """Experiment-wide metrics, control vs treatment, both tiers."""
    rows: list[tuple[str, str, str, str]] = []
    for tier, prim_key, prim_lab in ((R, "conversion_rate", "email conversion (primary)"), (W, "repeat_rate", "repeat-guest rate (primary)")):
        a = S["arms"][tier]
        c, t, L = a["control"], a["treatment"], a["lift"]
        n = BL[tier]
        pk = "primary_rate"
        rows += [(f"{n}: campaign audience a contact received (mean)", f"{c['mean_audience_size']:,.0f}", f"{t['mean_audience_size']:,.0f}", "micro-segments < 5,000"),
                 (f"{n}: open rate", _pc(c["open_rate"]), _pc(t["open_rate"]), f"{100 * (t['open_rate'] - c['open_rate']):+.1f} pts ({t['open_rate'] / c['open_rate']:.2f}x)"),
                 (f"{n}: click-through rate", _pc(c["ctr"]), _pc(t["ctr"]), f"{100 * (t['ctr'] - c['ctr']):+.2f} pts ({t['ctr'] / c['ctr']:.2f}x)"),
                 (f"{n}: {prim_lab}", _pc(c[pk]), _pc(t[pk]), f"{a['multiplier']:.2f}x ({t[pk] / c[pk] - 1:+.1%})"),
                 (f"{n}: unsubscribe rate", _pc(c["unsub_rate"]), _pc(t["unsub_rate"]), f"{-100 * a['unsub_reduction']:.0f}%"),
                 (f"{n}: ADR of bookers", f"${c['adr_usd']:,.2f}", f"${t['adr_usd']:,.2f}", f"{t['adr_usd'] - c['adr_usd']:+.2f} USD"),
                 (f"{n}: net revenue per contact", f"${c['net_revenue_per_contact']:,.2f}", f"${t['net_revenue_per_contact']:,.2f}", f"{S['incremental_value'][tier]['incremental_net_revenue_per_1000_usd']:+,.0f} USD per 1,000"),
                 (f"{n}: incremental net revenue (total)", "-", f"${S['incremental_value'][tier]['total_incremental_net_revenue_usd']:,.0f}",
                  f"{S['incremental_value'][tier]['incremental_bookings_per_1000']:.1f} extra bookings per 1,000")]
    cap = S["cap"]
    rows += [("Audience caps: micro-campaigns / largest / all < 5,000", "-", f"{cap['n_micro_campaigns']} / {cap['max_micro_audience']:,} / {cap['all_micro_below_cap']}", ""),
             ("Audience caps: smallest blast / all >= 50,000", f"{cap['min_blast_audience']:,} / {cap['all_blasts_at_least_batch_min']}", "-", "")]
    return [{"Metric": m, "Blast (control)": c, "Micro-segment": t, "Change": ch} for m, c, t, ch in rows]


def stage_metrics(S: dict) -> list[dict]:
    """One row per analysis stage: the headline metric each method produced for each tier, and a verdict."""
    F, V, SQ, MT = S["frequentist_tests"]["tiers"], S["variance_reduction"]["tiers"], S["sequential"]["tiers"], S["multiple_testing"]["tiers"]
    B, H_, BD, SG = S["bayesian"]["tiers"], S["bayesian_hierarchical"]["tiers"], S["bandits"]["tiers"], S["segmentation"]["tiers"]
    ML, DM, DU, FP = S["meta_learners"]["tiers"], S["dml_forests"]["tiers"], S["deep_uplift"]["tiers"], S["fatigue_policy"]["tiers"]
    sv, cap = S["survival"], S["cap"]
    pk = {W: "repeat_rate", R: "conversion_rate"}
    n_sends = {R: S["arms"][R]["control"]["n_sends"] + S["arms"][R]["treatment"]["n_sends"], W: S["arms"][W]["control"]["n_sends"] + S["arms"][W]["treatment"]["n_sends"]}

    best = {}
    for t in D.TIERS:
        cm = dict(ML[t]["learners"])
        cm.update({k: v for k, v in DM[t].items() if isinstance(v, dict) and "spearman" in v})
        cm.update(DU[t])
        best[t] = max(cm, key=lambda k: cm[k]["spearman"]), cm

    def row(stage: str, fn, verdict: str) -> dict:
        return {"Stage": stage, "Revinate benchmark": fn(R), "Hotel Wailea": fn(W), "Verdict": verdict}

    pm = lambda t: B[t]["metrics"]["primary_rate"]                                               # noqa: E731
    fm = lambda t: F[t]["metrics"][pk[t]]                                                        # noqa: E731
    return [
        row("Data, SRM & cap", lambda t: f"{n_sends[t]:,} sends; SRM p = {S['arms'][t]['srm']['p_value']:.2f}",
            f"{cap['n_micro_campaigns']} micro-campaigns, largest {cap['max_micro_audience']:,} (< {cap['micro_cap']:,}); smallest blast {cap['min_blast_audience']:,}"),
        row("1 Segmentation", lambda t: f"{SG[t]['best_method']}: {SG[t]['n_segments']} segments, max {SG[t]['max_segment_size']:,}, silhouette {SG[t]['methods'][SG[t]['best_method']]['silhouette']:.2f}",
            "cap enforced for all four methods"),
        row("2 Frequentist", lambda t: f"{fm(t)['ratio']:.2f}x, Fieller {fm(t)['ratio_ci_fieller'][0]:.2f}-{fm(t)['ratio_ci_fieller'][1]:.2f}, p {fm(t)['p_value']:.0e}",
            "significant; the 10x is a point estimate with a wide CI"),
        row("2 Variance reduction", lambda t: f"CUPED {V[t]['primary']['cuped']['variance_reduction_pct']:.1f}% / CUPAC {V[t]['primary']['cupac']['variance_reduction_pct']:.1f}% variance",
            f"gain depends on outcome frequency: {V[W]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.0f}% on the repeat rate, {V[R]['primary']['cupac_plus_cuped']['variance_reduction_pct']:.0f}% on the rare conversion"),
        row("2 Sequential", lambda t: f"mSPRT day {SQ[t]['monitor']['primary']['stop_day_msprt']}, OBF day {SQ[t]['monitor']['primary']['stop_day_obf']}; A/A false positives naive {SQ[t]['aa']['open']['naive_peeking_fpr']:.0%} vs mSPRT {SQ[t]['aa']['open']['msprt_fpr']:.1%}",
            "always-valid inference is safe to peek"),
        row("2 Multiplicity", lambda t: f"{MT[t]['summary']['primary']['bh']} BH / {MT[t]['summary']['primary']['holm']} Holm of {MT[t]['summary']['primary']['n_tests']} cohorts",
            "the lift holds in most cohorts, not all"),
        row("3 Bayesian", lambda t: f"P(micro > blast) {pm(t)['p_treatment_gt_control']:.3f}; ratio {pm(t)['ratio_mean']:.2f}x, 95% HDI {pm(t)['ratio_hdi'][0]:.2f}-{pm(t)['ratio_hdi'][1]:.2f}",
            f"ship; yet P(ratio >= 10x) is only {pm(R)['p_ratio_ge']['10.0']:.0%} for Revinate"),
        row("3 Hierarchical", lambda t: f"small-cohort RMSE: no pooling {H_[t]['primary_rate']['rmse_vs_truth']['small_cohorts']['no_pooling']:.2f}, hierarchical {H_[t]['primary_rate']['rmse_vs_truth']['small_cohorts']['hierarchical']:.2f}",
            "pooling helps small rare-event cohorts (Revinate); with plentiful counts (Wailea) it does not"),
        row("4 Bandits", lambda t: f"LinTS {BD[t]['policies']['linear_ts']['holdout_value_capture']:.0%} / LinUCB {BD[t]['policies']['linucb']['holdout_value_capture']:.0%} of oracle; {BD[t]['policies']['linear_ts']['holdout_value_vs_blast']:.2f}x blast",
            "learns offer x slot x subject (36 arms)"),
        row("5 Survival", lambda t: ("n/a (no time-to-event outcome)" if t == R else
                                     f"Cox C-index {sv['cox_gpu']['c_index_test']:.3f}, HR {sv['cox_gpu']['arm_hazard_ratio_all']:.2f}; timing hit {sv['timing']['hit_rate']['all']['model_timed']:.0%} vs day-30 {sv['timing']['hit_rate']['all']['fixed_day_30']:.0%}; {sv['rmst_365']['diff_days_earlier']:.0f} days earlier"),
            "timing is alignment, not a causal effect"),
        row("6 Causal ML", lambda t: f"best Spearman {best[t][0]} ({best[t][1][best[t][0]]['spearman']:.2f}); best Qini {ML[t]['best_by_qini']}",
            "heterogeneity recovered; the Qini winner and the rank-correlation winner differ"),
        row("6 Fatigue policy", lambda t: f"fatigue-aware {FP[t]['policies']['fatigue_aware_net_value']['value_capture_vs_oracle']:.1%} of oracle vs send-all {FP[t]['policies']['micro_segment_for_all']['value_capture_vs_oracle']:.1%}; quadrant accuracy {FP[t]['quadrant_confusion']['accuracy']:.0%}",
            "send-all is near-optimal; the guardrail monitors rather than suppresses"),
    ]


# ---------------------------------------------------------------------------------------------------------------
# Flow A: contact journeys
# ---------------------------------------------------------------------------------------------------------------
def pick_journeys(df: pd.DataFrame, S: dict | None = None) -> list[tuple[str, pd.Series]]:
    """Six real contacts, two per path.  Each is drawn at random from the contacts matching its path; two further filters keep the
    illustration typical: Hotel Wailea contacts have a send-day error no larger than the model's mean absolute error, and the
    'Sure Thing' example is one the serving model also classifies as a Sure Thing."""
    rs = 11
    w, r = df.property_cohort == W, df.property_cohort == R
    mi, bl = df[ARM] == 1, df[ARM] == 0
    mae = S["survival"]["timing"]["mae_days_vs_true_window"]["model"] if S else 23.0          # Stage 5 mean |predicted - true booking window| (days)

    def typical(pool: pd.DataFrame, agree_quadrant: bool = False) -> pd.DataFrame:
        sc = score(pool, W)
        keep = (sc.book_day_hat - sc.window_day_true).abs() <= mae
        if agree_quadrant:
            keep &= sc.quad_hat == sc.quadrant_true
        return pool[keep.to_numpy()]

    picks = [
        ("Hotel Wailea, micro-segment: an Anniversary Fine-Dining Repeater gets the wine-pairing offer, opens, clicks and books a repeat stay",
         typical(df[w & mi & (df.cohort_id == "WAI-C01") & (df.repeat_booking == 1) & (df.quadrant_true == "Persuadable") & (df.offer_sent == "Dining_Wine_Pairing") & (df.clicked == 1)])),
        ("Hotel Wailea, micro-segment: an Oceanview Suite Loyalist with a high base rate (a Sure Thing) - the offer is partly spent on a guest who often rebooks anyway",
         typical(df[w & mi & (df.cohort_id == "WAI-C03") & (df.repeat_booking == 1) & (df.quadrant_true == "Sure_Thing")], agree_quadrant=True)),
        ("Hotel Wailea, batch-and-blast: a Winter Spa guest receives the generic 10% email, never rebooks, and would have rebooked with the spa-credit offer",
         typical(df[w & bl & (df.cohort_id == "WAI-C02") & (df.y1 == 1) & (df.y0 == 0) & (df.repeat_booking == 0)])),
        ("Revinate benchmark, micro-segment: a Winter Spa | Urban Select contact opens, clicks and converts on a matched offer",
         df[r & mi & (df.cohort_id == "REV-C09") & (df.converted == 1) & (df.clicked == 1)]),
        ("Revinate benchmark, batch-and-blast: the same generic email to 52,000+ recipients; an opener unsubscribes",
         df[r & bl & (df.unsubscribed == 1) & (df.opened == 1)]),
        ("Revinate benchmark, micro-segment: an over-mailed contact (8+ emails in 30 days) is a Sleeping Dog and unsubscribes - the failure the fatigue guardrail watches for",
         df[r & mi & (df.contacts_last_30d >= FATIGUE_CONTACTS) & (df.unsubscribed == 1) & (df.quadrant_true == "Sleeping_Dog")]),
    ]
    return [(lbl, pool.sample(1, random_state=rs).iloc[0]) for lbl, pool in picks]


def journey_steps(df: pd.DataFrame, r: pd.Series, S: dict | None = None) -> list[dict]:
    """Stage-by-stage trace of one contact with the cohort-arm population rate at each stage.
    Green = healthy / reached, red = no outcome, unsubscribe, a misfit offer or a wasted send, grey = not applicable."""
    st = _state()
    cfg = st["cfg"]
    cap, bmin = cfg["experiment"]["micro_cap"], cfg["experiment"]["batch_min"]
    tier = r.property_cohort
    micro = int(r[ARM]) == 1
    who = "micro-segment" if micro else "blast"
    row = score(r.to_frame().T.infer_objects(), tier).iloc[0]
    arm = df[(df.cohort_id == r.cohort_id) & (df[ARM] == r[ARM])]
    tier_arm = df[(df.property_cohort == tier) & (df[ARM] == r[ARM])]
    coh = df[df.cohort_id == r.cohort_id]
    is_w = tier == W
    offers = D.OFFERS
    p_act = np.array([r[f"p_act{i}"] for i in range(6)])
    si = offers.index(r.offer_sent)
    best = offers[int(r.best_offer_true)]
    prim = "repeat_booking" if is_w else "converted"
    got = bool(r[prim] == 1)
    opened, clicked, unsub = bool(r.opened), bool(r.clicked), bool(r.unsubscribed)
    aud = int(r.campaign_audience_size)

    pa = arm[[f"p_act{i}" for i in range(6)]].to_numpy()
    sidx = arm.offer_sent.map({o: i for i, o in enumerate(offers)}).to_numpy()
    cap_arm = float(pa[np.arange(len(arm)), sidx].mean() / pa.max(1).mean())
    mean_tau = _cohort_mean_tau(r.cohort_id, coh, tier)
    mean_true = float(coh.true_cate.mean())

    seg_lift = next((x for x in S["segmentation"]["tiers"][tier]["segment_lift"] if x["segment_hat"] == row.segment_id), None) if S else None
    seg_pop = (f"segment lift: open {_pc(seg_lift['open_control'], 1)} -> {_pc(seg_lift['open_treatment'], 1)}, primary {_pc(seg_lift['primary_control'])} -> {_pc(seg_lift['primary_treatment'])}"
               if seg_lift else "")

    if got:
        if is_w:
            rev = (f"{int(r.nights)} nights at ${r.adr_usd:,.2f} ADR = ${r.room_revenue_usd:,.0f} room revenue; offer cost ${r.offer_cost_usd:,.0f}; "
                   f"booked {'via an OTA (commission $' + format(r.ota_commission_usd, ',.0f') + ' paid)' if r.ota_booked else 'direct (no OTA commission)'}; net ${r.net_revenue_usd:,.0f}")
        else:
            rev = f"{int(r.nights)} nights at ${r.adr_usd:,.2f} ADR = ${r.room_revenue_usd:,.0f} room revenue; offer cost ${r.offer_cost_usd:,.0f}; net ${r.net_revenue_usd:,.0f}"
    else:
        rev = "no booking, no revenue" + (f" (offer cost ${r.offer_cost_usd:,.0f})" if r.offer_cost_usd > 0 else "")

    if is_w:
        sv = S["survival"]["timing"]["hit_rate"]["all"] if S else {"model_timed": float("nan"), "fixed_day_30": float("nan")}
        near = abs(row.book_day_hat - r.window_day_true) <= cfg["survival"]["response_window_days"] / 2
        timing = (f"model: booking peak ~day {row.book_day_hat:.0f} -> send day {row.send_day_hat:.0f}; true window day {r.window_day_true:.0f} (optimal send {r.optimal_send_day_true:.0f}); "
                  f"this campaign went out on day {int(r.send_day)} of {cfg['sequential']['n_looks']}")
        tim_pop = f"model-timed hit {sv['model_timed']:.0%} vs fixed day-30 {sv['fixed_day_30']:.0%} (held-out); cohort window mean day {coh.window_day_true.mean():.0f}"
        tim_short = f"send day {row.send_day_hat:.0f} (true {r.optimal_send_day_true:.0f})"
        tim_ok = bool(near)
    else:
        timing = f"campaign sent on day {int(r.send_day)} of {cfg['sequential']['n_looks']}; the time-to-event model is fitted on Hotel Wailea repeat stays only"
        tim_pop = f"{arm.send_day.mean():.1f} = mean send day in this cohort-arm"
        tim_short, tim_ok = f"day {int(r.send_day)}", None

    quad_ok = bool(row.net_hat > 0 and row.quad_hat == "Persuadable")      # green only for a clear persuadable; Sure Thing / Lost Cause / Sleeping Dog are red
    send_txt = "send micro-segment campaign" if row.net_hat > 0 else "hold / default blast"
    steps = [
        ("Contact & campaign", True,
         f"{BL[tier]} contact #{int(r.guest_id)}, cohort {r.cohort_id} ({r.cohort_name}); {who} campaign {r.campaign_id}, audience {aud:,} "
         f"({'below the ' + format(cap, ',') + ' cap' if micro else 'a ' + format(bmin, ',') + '+ batch'})",
         f"{len(arm):,} contacts in this cohort-arm; {len(tier_arm):,} in the tier arm", f"{who} {aud:,}"),
        ("CRM profile", r.contacts_last_30d < FATIGUE_CONTACTS,
         f"{int(r.past_stays_count)} stays, last {int(r.days_since_last_stay)} d ago, room spend ${r.historical_room_spend_usd:,.0f}, ancillary spa/dining/cabana "
         f"${r.spa_wellness_spend_usd:,.0f}/${r.fine_dining_wine_spend_usd:,.0f}/${r.excursion_cabana_spend_usd:,.0f}, lead time {int(r.historical_booking_lead_time_days)} d, "
         f"engagement {r.email_engagement_score:.2f}, {int(r.contacts_last_30d)} emails in 30 d" + (" (over-mailed)" if r.contacts_last_30d >= FATIGUE_CONTACTS else ""),
         f"cohort median: {coh.past_stays_count.median():.0f} stays, engagement {coh.email_engagement_score.median():.2f}, {coh.contacts_last_30d.median():.0f} emails / 30 d",
         f"{int(r.contacts_last_30d)} emails / 30 d"),
        ("Micro-segment (Stage 1)", bool(row.segment_size < cap),
         f"{row.segment_name} ({row.segment_id}, {int(row.segment_size):,} contacts, {'below' if row.segment_size < cap else 'ABOVE'} the cap), distance to centroid {row.seg_dist:.2f}",
         seg_pop, f"{row.segment_id} ({int(row.segment_size):,})"),
        ("Offer (Stage 4)", bool(p_act[si] >= 0.85 * p_act.max()),
         f"sent {r.offer_sent.replace('_', ' ')} (\"{OFFER_COPY[r.offer_sent]}\"); this contact's best offer is {best.replace('_', ' ')}: "
         f"expected act probability {100 * p_act[si]:.1f}% sent vs {100 * p_act.max():.1f}% best vs {100 * p_act[0]:.1f}% generic",
         f"offer value capture vs best-per-guest in this cohort-arm: {cap_arm:.0%}", f"{r.offer_sent.split('_')[0]} ({p_act[si] / p_act.max():.0%} of best)"),
        ("Send timing (Stage 5)", tim_ok, timing, tim_pop, tim_short),
        ("Opened", opened, "opened the email" if opened else "did not open", f"open rate {_pc(arm.opened.mean(), 1)} in this cohort-arm", "yes" if opened else "no"),
        ("Clicked", clicked, "clicked through" if clicked else ("did not click" if opened else "not reached (never opened)"),
         f"CTR {_pc(arm.clicked.mean())} in this cohort-arm", "yes" if clicked else ("no" if opened else "n/a")),
        (PRIMARY_LABEL[tier], got,
         (f"booked a repeat stay on day {r.days_to_repeat:.0f}" if is_w else "converted: an email-attributed booking") if got else ("no repeat stay within 365 days" if is_w else "no conversion"),
         f"{_pc(arm[prim].mean())} in this cohort-arm", "yes" if got else "no"),
        ("Unsubscribe guardrail", not unsub, "UNSUBSCRIBED" if unsub else "stayed on the list",
         f"{_pc(arm.unsubscribed.mean())} unsubscribe in this cohort-arm", "unsubscribed" if unsub else "stayed"),
        ("Causal uplift (Stage 6)", bool(quad_ok),
         f"P(outcome) blast {_pc(row.p0_hat)} -> micro {_pc(row.p1_hat)}, uplift {100 * row.tau_hat:+.2f} pts, unsubscribe uplift {100 * row.tau_u_hat:+.2f} pts, "
         f"net value ${row.net_hat:,.2f} -> {row.quad_hat.replace('_', ' ')}: {send_txt}",
         f"cohort mean predicted uplift {100 * mean_tau:+.2f} pts (truth {100 * mean_true:+.2f})", f"{100 * row.tau_hat:+.1f} pts, {row.quad_hat.replace('_', ' ')}"),
        ("Revenue & margin", got, rev,
         f"net revenue per contact ${arm.net_revenue_usd.mean():,.2f} in this cohort-arm (tier arm ${tier_arm.net_revenue_usd.mean():,.2f})",
         f"${r.net_revenue_usd:,.0f}" if got else "$0"),
        ("Ground truth (simulation)", bool(r.true_cate > 0 and r.quadrant_true == "Persuadable"),
         f"P(act) generic {_pc(r.p0)} vs matched offer {_pc(r.p1)} -> true uplift {100 * r.true_cate:+.2f} pts, {r.quadrant_true.replace('_', ' ')}; "
         f"counterfactual outcomes: blast {'yes' if r.y0 == 1 else 'no'}, micro {'yes' if r.y1 == 1 else 'no'}; unsubscribe uplift {100 * r.true_unsub_cate:+.2f} pts",
         f"cohort mean true uplift {100 * mean_true:+.2f} pts", f"{100 * r.true_cate:+.1f} pts, {r.quadrant_true.replace('_', ' ')}"),
    ]
    return [{"step": s, "ok": (None if ok is None else bool(ok)), "detail": d, "population": p, "short": sh} for s, ok, d, p, sh in steps]


# ---------------------------------------------------------------------------------------------------------------
# diagram builders (Streamlit Graphviz and README Mermaid)
# ---------------------------------------------------------------------------------------------------------------
_FILL = {True: "#c7f0d2", False: "#f8c9c9", None: "#e5e7eb"}
_MM = {True: "ok", False: "bad", None: "na"}


def _rows(n: int, per_row: int) -> list[list[int]]:
    return [list(range(i, min(i + per_row, n))) for i in range(0, n, per_row)]


def dot_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    """Graphviz snake: rows of `per_row` boxes, alternating direction, so the chain stays legible at page width."""
    d = ['digraph G { rankdir=TB; nodesep=0.22; ranksep=0.5; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10, width=1.65, margin="0.07,0.05"]; edge [color="#98a2b3"];']
    for i, (lbl, ok) in enumerate(nodes):
        d.append(f'n{i} [label="{lbl}", fillcolor="{_FILL[ok]}"];')
    rows = _rows(len(nodes), per_row)
    for r, idx in enumerate(rows):
        d.append("{ rank=same; " + "; ".join(f"n{i}" for i in idx) + " }")
        for a, b in zip(idx, idx[1:]):
            d.append(f"n{a} -> n{b};" if r % 2 == 0 else f"n{b} -> n{a} [dir=back];")
        if r:
            d.append(f"n{rows[r - 1][-1]} -> n{idx[0]};")
    return "\n".join(d + ["}"])


def mermaid_chain(nodes: list[tuple[str, bool | None]], per_row: int = 6) -> str:
    """Mermaid: rows of `per_row` boxes (left to right) stacked top to bottom; green = healthy, red = miss, grey = n/a.
    Labels use a newline for the line break; `<`, `>` and `&` are escaped so they cannot be read as HTML."""
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(chr(34), "'").replace(chr(10), "<br/>")   # noqa: E731
    lines = ["```mermaid", "flowchart TB"]
    rows = _rows(len(nodes), per_row)
    for r, idx in enumerate(rows):
        lines += [f'  subgraph row{r}[" "]', "    direction LR"]
        for i in idx:
            lines.append(f'    n{i}["{esc(nodes[i][0])}"]:::{_MM[nodes[i][1]]}')
        lines += [f"    n{a} --> n{b}" for a, b in zip(idx, idx[1:])] + ["  end"]
    lines += [f"  row{r} --> row{r + 1}" for r in range(len(rows) - 1)]
    lines += [f"  style row{r} fill:none,stroke:none" for r in range(len(rows))]
    lines += ["  classDef ok fill:#c7f0d2,stroke:#2a9d5c,color:#0b3d20", "  classDef bad fill:#f8c9c9,stroke:#d1495b,color:#5a0f1b",
              "  classDef na fill:#e5e7eb,stroke:#6b7280,color:#1f2937", "```"]
    return "\n".join(lines)
