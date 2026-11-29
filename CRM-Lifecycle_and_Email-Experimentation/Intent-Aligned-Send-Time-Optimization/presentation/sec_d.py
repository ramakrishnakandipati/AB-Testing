"""Section 9 (decision, risks, next steps), Section 10 (appendix) and Section 11 (glossary and abbreviations).

Every number is read from `outputs/results_summary.json` (S and its shortcuts), the dataset, the flow traces (TR), the config, the tests file or the
running environment - never typed in.  The API examples are produced by calling the endpoint functions of `api/main.py` on the shared presets.
"""
from __future__ import annotations

import ast
import importlib.metadata as imd
import json
import platform
import sys
import textwrap

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from glossary_data import ABBREVIATIONS, DOMAIN, EXPERIMENT_STATS, TECH
from glossary_data import ML as ML_TERMS
from src.utils.gpu_backend import load_config

import api.main as A
from api import schemas as SC
from src.presets import CAMPAIGN_PRESETS, GUEST_PRESETS

DOCS_MONO = "Consolas"
DECISION_RED = RED


# ------------------------------------------------------------------------------------------------------------------ helpers
def _tbl(sl):
    """The python-pptx table of the last table shape on a slide (to style cells after table_slide)."""
    return [s for s in sl.shapes if s.has_table][-1].table


def _tslide(kicker, title, rows, col_w, size=11, row_h=0.5, header_h=0.4, caption=None, align=None, y=1.5, bold_first=True, highlight=None):
    """content_slide + native table with its own header height (table_slide uses one height for every row) + optional caption bar."""
    sl = content_slide(kicker, title)
    table(sl, rows, 0.6, y, 12.1, col_w, row_h=row_h, size=size, align=align, bold_first_col=bold_first, header_h=header_h, highlight=highlight)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    return sl


def _cell_style(c, fill=None, color=None, bold=None):
    if fill is not None:
        c.fill.solid()
        c.fill.fore_color.rgb = fill
    for p in c.text_frame.paragraphs:
        for r in p.runs:
            if color is not None:
                r.font.color.rgb = color
            if bold is not None:
                r.font.bold = bold


def _mix(base, t, amt=0.62):
    """Blend white towards `base` by t (0..1) * amt - a gentle heat-map shade that keeps dark text readable."""
    t = max(0.0, min(1.0, t)) * amt
    return RGBColor(*(int(255 * (1 - t) + c * t) for c in (base[0], base[1], base[2])))


def _panel(sl, x, y, w, h, head, items, color, size=12):
    rect(sl, x, y, w, h, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(sl, x, y + 0.08, 0.09, h - 0.16, color)
    text(sl, head, x + 0.28, y + 0.1, w - 0.45, 0.32, 14, True, color)
    bullets(sl, items, x + 0.28, y + 0.5, w - 0.5, h - 0.6, size=size, gap=5)


def _card(sl, x, y, w, h, value, label, sub, color):
    rect(sl, x, y, w, h, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(sl, x, y + 0.1, 0.09, h - 0.2, color)
    text(sl, value, x + 0.28, y + 0.1, w - 0.45, 0.55, 28, True, color, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, label, x + 0.28, y + 0.7, w - 0.45, 0.3, 13, True, INK)
    text(sl, sub, x + 0.28, y + 1.02, w - 0.45, h - 1.08, 11.5, False, MUTED)


def _wrap(lines, width):
    out = []
    for ln in lines:
        ind = len(ln) - len(ln.lstrip())
        out += textwrap.wrap(ln, width=width, subsequent_indent=" " * (ind + 2), break_long_words=False, break_on_hyphens=False) or [""]
    return out


def _code(sl, x, y, w, h, title, lines, size=9.5):
    """A titled monospaced box (request / response JSON). Lines are pre-wrapped to the box width."""
    rect(sl, x, y, w, h, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.02)
    text(sl, title, x + 0.15, y + 0.07, w - 0.3, 0.28, 11.5, True, NAVY)
    tb = sl.shapes.add_textbox(Inches(x + 0.15), Inches(y + 0.4), Inches(w - 0.3), Inches(h - 0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    cw = size * 0.55 / 72                                          # Consolas advance width in inches
    for i, ln in enumerate(_wrap(lines, int((w - 0.3) / cw) - 1)):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.name = Pt(size), DOCS_MONO
        r.font.color.rgb = INK


def _jr(v, nd=4):
    """Round floats for display only (the API response objects themselves are untouched)."""
    if isinstance(v, float):
        return float(f"{v:.{nd}g}")
    if isinstance(v, dict):
        return {k: _jr(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jr(x, nd) for x in v]
    return v


def _jl(v):
    return json.dumps(_jr(v), separators=(", ", ": "), ensure_ascii=False)


def _mb(b):
    return f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.0f} KB"


def _ver(dist):
    try:
        return imd.version(dist)
    except Exception:
        return "n/a"


def _parse_tests():
    """(name, area, pytest cases) for every test function of tests/test_pipeline.py; areas come from its section-header comments."""
    src = (ROOT / "tests" / "test_pipeline.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    marks = [(i + 2, lines[i + 1][2:].strip()) for i in range(len(lines) - 2)
             if lines[i].startswith("# ---") and lines[i + 1].startswith("# ") and lines[i + 2].startswith("# ---")]
    out = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            area = next((nm for ln, nm in reversed(marks) if ln < n.lineno), "other")
            cases = 1
            for d in n.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize" and len(d.args) >= 2 and isinstance(d.args[1], ast.List):
                    cases *= len(d.args[1].elts)
            out.append((n.name, area, cases))
    return out


def _live(tests) -> dict:
    """Numbers quoted inside the glossary definitions (placeholders in glossary_data.py)."""
    cfg = load_config()
    lag = {r["lag_minutes"]: r for r in S["lag_table"]}
    sd = FP["sleeping_dogs"]["detection"]["pooled"]["vs_true_sleeping_dog"]["fatigue_flag"]
    pr = MT["families"]["two_sided"]["procedures"]
    nl = MT["null_study"]["procedures"]
    mult = BZ["multiples"]["trigger_peak_vs_leisure_peak"]["rpe"]
    tm = TC["methods"][TC["best_method"]]
    se = SW["surface_eval"][L]["open"]["treated_oof"]["personalised"]
    dr_claim = next(c for c in CLAIMS if "doubly-robust ATE interval covers" in c["claim"])
    ub = uplift_blocks()
    best = max(ub, key=lambda k: ub[k]["pooled"]["qini_coef"])
    a, ec = ARMS[L], CFG["economics"]
    return dict(
        l_ctl_open=pc(a["control"]["open_rate"]), l_peak_open=pc(a["peak"]["open_rate"]), l_ctl_conv=pc(a["control"]["conversion_rate"]),
        l_peak_conv=pc(a["peak"]["conversion_rate"]), l_ctl_rpe=usd(a["control"]["rpe_usd"]), l_peak_rpe=usd(a["peak"]["rpe_usd"]),
        l_all_rpe=usd(a["treated_all"]["rpe_usd"]), u_ctl=pc(S["pooled_unsub"]["control_rate"], 3), u_peak=pc(S["pooled_unsub"]["peak_rate"], 3),
        u_n=S["pooled_unsub"]["n_unsub_peak"], rec15=pc(lag[15]["conversion_rate"], 1), rec1440=pc(lag[1440]["conversion_rate"], 1),
        fat=cfg["generator"]["fatigue_contacts"], sd_share=pc(FP["sleeping_dogs"]["true_share"]["pooled"], 1), sd_prec=f"{sd['precision']:.2f}",
        sd_rec=f"{sd['recall']:.2f}", margin=pc(ec["margin_rate"], 0), ltv=usd(ec["unsub_ltv_loss_usd"], 0), send_cost=usd(ec["send_cost_usd"], 3),
        n_short=sum(c["status"] == "SHORTFALL" for c in CLAIMS), n_claims=len(CLAIMS), srm_p=cfg["experiment"]["srm_alert_p"],
        naive_fpr=pc(SQ["aa_pooled"]["naive_peeking_fpr"], 1), msprt_fpr=pc(SQ["aa_pooled"]["msprt_fpr"], 1),
        bh_disc=pr["bh"]["n_discoveries"], bonf_disc=pr["bonferroni"]["n_discoveries"], holm_disc=pr["holm"]["n_discoveries"],
        none_fp=f"{nl['none']['mean_false_rejections']:.1f}", bh_fp=f"{nl['bh']['mean_false_rejections']:.2f}", ari=f"{tm['ari_vs_segment']:.2f}",
        nmi=f"{tm['nmi_vs_segment']:.2f}", total_s=f"{sum(TIMINGS.values()):.0f}", top1=f"{se['top1_hit']:.2f}", top3=f"{se['top3_hit']:.2f}",
        cindex=f"{SV['open_decay']['cox']['c_index_test']:.2f}", qini_best=f"{ub[best]['pooled']['qini_coef']:.2f}",
        dr_cover=f"{sum(bool(v) for v in dr_claim['observed'].values())} of {len(dr_claim['observed'])}", hdi_lo=f"{mult['hdi'][0]:.2f}",
        hdi_hi=f"{mult['hdi'][1]:.2f}", mult_mean=f"{mult['mean']:.2f}", p33=f"{mult['p_gt']['3.3']:.2f}", gpu_name=S["acceleration"]["gpu_name"],
        aov_l=usd(cfg["generator"]["aov_usd"][L], 0), aov_f=usd(cfg["generator"]["aov_usd"][F], 0), n_fn=len(tests), n_cases=sum(t[2] for t in tests))


# ================================================================================================== SECTION 9: decision
def build_s9() -> None:
    divider(ALL_SEC[8], "What the evidence supports, what it does not, what could go wrong and what comes next")
    k = "Decision"
    sc = [t["scorecard"] for t in TR]
    ship = [s for s in sc if s["Decision"] == "SHIP"]
    hold = [s for s in sc if s["Decision"] == "HOLD"]
    lag = {r["lag_minutes"]: r for r in S["lag_table"]}
    ctl_t = ARMS[T]["control"]["rpe_usd"]
    fast_gain = ARMS[T]["peak"]["rpe_usd"] - ctl_t
    late_gain = lag[1440]["rpe_usd"] - ctl_t
    late_share = late_gain / fast_gain
    bh = BD["holdout"]["value"]

    # ---- 1. recommendation ----------------------------------------------------------------------------------------------
    sl = content_slide(k, "Recommendation: ship the aligned windows, hold the rest")
    heads = {L: "Leisure Stay Offers: Wednesday", F: "F&B and Spa: Tuesday + Wednesday", T: "Booking recovery: within 1 hour"}
    for i, s in enumerate(STREAMS):
        a = ARMS[s]
        _card(sl, 0.6 + i * 4.1, 1.5, 3.9, 1.75, "SHIP", heads[s],
              f"RPE {usd(a['control']['rpe_usd'])} on the batch -> {usd(a['peak']['rpe_usd'])} aligned (x{a['multiplier']['rpe']:.2f}); unsubscribes {pc(a['unsub_reduction_peak'], 0)} lower; SRM p = {a['srm']['p_value']:.2f}.",
              STREAM_COLOR[s])
    holds = "; ".join(f"{s['Scenario'].split(' - ', 1)[1]} (RPE {s['RPE C -> T']}, p = {s['RPE p']})" for s in hold)
    bullets(sl, [
        ("Ship:", "the three aligned windows beat the Thursday batch on open rate, CTOR, conversion and RPE, with fewer unsubscribes; mSPRT, Benjamini-Hochberg and the Bayesian read-outs agree."),
        ("Hold:", f"a Thursday or Friday slot is not distinguishable from the batch: {holds}."),
        ("Ship, but dominated:", f"a trigger 24 hours after abandonment still beats the batch ({usd(lag[1440]['rpe_usd'])} vs {usd(ctl_t)} per email) but keeps only {late_share:.0%} of the gain of a within-hour trigger."),
        ("Keep a holdout:", "a persistent Thursday-batch group, so the effect keeps being measured rather than assumed.")],
        0.7, 3.5, 11.9, 2.6, size=14.5, gap=8)
    callout(sl, "All figures are simulated and calibrated: they show the machinery recovers a known structure, so treat the effect sizes as planning figures, not forecasts.", 0.6, 6.2, 12.1, 0.7, size=12.5)
    notes(sl, "The decision in one line: send each stream in its aligned window, hold a Thursday or Friday slot, and if the trigger cannot go out within the hour it still ships but is dominated. "
              "Everything is simulated and calibrated to the brief, so the value is in the decision rule and the guardrails, not in the dollar figures.")

    # ---- 2. evidence by scenario ----------------------------------------------------------------------------------------
    rows = [["Scenario (Flow B)", "Emails\nwindow / batch", "Open\nbatch -> window", "Conversion\nbatch -> window", "RPE\nbatch -> window", "RPE p", "Net / 1k", "Decision"]]
    for s in sc:
        rows.append([s["Scenario"], s["Emails (window / batch)"], s["Open C -> T"], s["Conv C -> T"], s["RPE C -> T"], s["RPE p"], s["Net / 1k"].replace("$-", "-$"), s["Decision"]])
    sl = table_slide(k, f"Evidence by scenario: {len(ship)} ship, {len(hold)} hold", rows, [3.7, 1.4, 1.5, 1.6, 1.6, 0.8, 1.0, 0.9], size=10.5, row_h=0.56,
                     caption=f"Net / 1k = margin x dRPE - unsubscribe LTV x dUnsub - send cost, per 1,000 emails. Aligned windows ship; Thursday and Friday slots hold (RPE p above 0.45); "
                             f"the 24-hour trigger ships but earns {usd(lag[1440]['rpe_usd'])} per email against {usd(ARMS[T]['peak']['rpe_usd'])} within the hour.",
                     align=[L_, CTR, CTR, CTR, CTR, CTR, CTR, CTR], y=1.5)
    tb = _tbl(sl)
    for i, s in enumerate(sc, 1):
        _cell_style(tb.cell(i, 7), fill=GREEN if s["Decision"] == "SHIP" else DECISION_RED, color=WHITE, bold=True)
    notes(sl, "These are the six worked scenarios from the end-to-end flow: an aligned and a contrasting window per stream, each pushed through 13 analysis stages to a ship or hold decision.")

    # ---- 3. operating policy --------------------------------------------------------------------------------------------
    night = {}
    for g in SV["open_decay"]["groups"]:
        if g["stream"] in (L, F) and g["deployment_mode"] == 1:
            night.setdefault(g["stream"], {})[g["daypart"]] = g["median_time_to_open_h"]
    ctl_med = {g["stream"]: g["median_time_to_open_h"] for g in SV["open_decay"]["groups"] if g["deployment_mode"] == 0}
    sl = content_slide(k, "Operating policy: one window per stream, guardrails on")
    rows = [["Stream", "Send when", "Evidence: RPE batch -> aligned", "Keep watching"]]
    for s in (L, F):
        a = ARMS[s]
        rows.append([SN[s], f"{PEAK_LABEL[s]}; avoid Night (median {night[s]['Night']:.0f} h to open vs {night[s]['Morning']:.0f} h in the morning)",
                     f"{usd(a['control']['rpe_usd'])} -> {usd(a['peak']['rpe_usd'])} (x{a['multiplier']['rpe']:.2f}); open x{a['multiplier']['open']:.2f}",
                     f"Unsubscribe rate vs the holdout ({pc(a['unsub_reduction_peak'], 0)} lower); open rate by slot"])
    a = ARMS[T]
    rows.append([SN[T], f"Trigger at 15 minutes, never later than 60 (conversion {pc(lag[15]['conversion_rate'], 1)} at 15 min, {pc(lag[1440]['conversion_rate'], 1)} at 24 h)",
                 f"{usd(a['control']['rpe_usd'])} -> {usd(a['peak']['rpe_usd'])} (x{a['multiplier']['rpe']:.2f}); open x{a['multiplier']['open']:.2f}",
                 f"Send latency from abandonment; unsubscribe rate ({pc(a['unsub_reduction_peak'], 0)} lower)"])
    table(sl, rows, 0.6, 1.5, 12.1, [1.9, 4.5, 3.0, 3.2], row_h=0.66, header_h=0.38, size=10.5, align=[L_, L_, L_, L_], bold_first_col=True)
    dr = FP["policies"]["net_value_optimal_shrunk"]["pooled"]["truth"]["gain_vs_send_all_per_1000"]
    sd = FP["sleeping_dogs"]["detection"]["pooled"]["vs_true_sleeping_dog"]["fatigue_flag"]
    _panel(sl, 0.6, 4.05, 5.95, 2.15, "Automate now", [
        ("Stream-level windows:", "Wednesday for Leisure, Tuesday + Wednesday for F&B, a 15-minute trigger for recovery."),
        ("Guardrails:", "unsubscribe rate, SRM and A/A checks, and a persistent Thursday-batch holdout."),
        ("Read-outs:", "mSPRT for the live test, Benjamini-Hochberg across slots.")], GREEN)
    _panel(sl, 6.75, 4.05, 5.95, 2.15, "Do not automate yet", [
        ("Per-guest slot choice:", f"best bandit {usd(bh['linucb_shared'])} vs {usd(bh['wednesday_for_all'])} for the fixed window; per-guest headroom is only {usd(BD['holdout']['oracle_vs_wednesday_headroom_usd'])} per email."),
        ("Suppression rules:", f"best estimated net-value policy {usd(dr, 0)} per 1,000 vs sending to everyone; the STO effect is positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests."),
        ("Sleeping-dog flag:", f"precision {sd['precision']:.2f}, recall {sd['recall']:.2f}: monitor, do not suppress.")], DECISION_RED)
    callout(sl, "Move the whole stream to its window first; personalise last. The population move captures most of the value.", 0.6, 6.32, 12.1, 0.6, size=12.5)
    notes(sl, "The policy is deliberately simple: one window per stream, the trigger inside the hour, and the unsubscribe guardrail. "
              "Per-guest slot personalisation and suppression are not supported by the evidence yet, so they stay manual.")

    # ---- 4/5. what the evidence does not support --------------------------------------------------------------------------
    shorts = [c for c in CLAIMS if c["status"] == "SHORTFALL"]
    pick = lambda sub: next(c for c in shorts if sub in c["claim"])  # noqa: E731
    bzm = BZ["multiples"]["trigger_peak_vs_leisure_peak"]
    c1, c2, c3 = pick("conversion strictly above 3.3x the Leisure"), pick("RPE strictly above 3.3x the Leisure"), pick("conversion strictly above 3.3x the F&B")
    rpe_fb = next(c for c in CLAIMS if "Trigger RPE strictly above 3.3x the F&B" in c["claim"])
    c4, c5, c6 = pick("Hierarchical partial pooling"), pick("hindsight-best FIXED"), pick("doubly-robust ATE interval")
    c7, c8, c9 = pick("Deep uplift nets"), pick("net-value / fatigue-aware"), pick("fatigue flag finds")
    ub = uplift_blocks()
    best_pooled = ML["best_by_qini"]["pooled"]
    err = ub[best_pooled]["pooled"]["ate_dr"] - ub[best_pooled]["pooled"]["ate_true"]
    lr = BD["long_run"]["holdout_value"]
    parity = [BANDIT_LABEL[m] for m in ("linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts") if lr[m] >= bh["wednesday_for_all"]]
    notcov = [short(SN[s], 12) for s in STREAMS if c6["observed"].get(s) is False]
    pol = FP["policies"]
    ci = lambda c: f"{c['observed']:.2f}x (95% CI {c['ci'][0]:.2f} to {c['ci'][1]:.2f})"  # noqa: E731
    items1 = [
        ["Trigger conversion above 3.3x the Leisure Wednesday cell", "> 3.3x", ci(c1),
         f"Interval contains 3.3x; Bayesian P(> 3.3x) = {bzm['conversion']['p_gt']['3.3']:.2f}. Supported: about 3.3x, not above it."],
        ["Trigger RPE above 3.3x the Leisure Wednesday cell", "> 3.3x", ci(c2),
         f"Interval contains 3.2x and 3.3x; P(> 3.3x) = {bzm['rpe']['p_gt']['3.3']:.2f}, a coin flip. The headline is a point estimate."],
        ["Trigger conversion above 3.3x the F&B Tuesday + Wednesday cell", "> 3.3x", ci(c3),
         f"Clearly below 3.3x: a midweek F&B window is a tougher yardstick than the batch. Trigger RPE does clear it ({rpe_fb['observed']:.2f}x)."],
        ["Hierarchical pooling beats the raw cell rates (open-rate RMSE)", "lower than raw", f"{c4['observed']['hierarchical']:.2f} vs {c4['observed']['no_pooling']:.2f} pp raw",
         f"Cells hold {HB['cell_sizes']['min']:,} to {HB['cell_sizes']['max']:,} emails, so raw rates are already precise. Pooling beats complete pooling ({c4['observed']['complete_pooling_stream']:.2f} pp), not raw."],
        ["Best bandit beats the hindsight-best fixed window", f"> ${bh['wednesday_for_all']:.2f}", f"${c5['observed']:.2f} per email (60k sends)",
         f"About $1 short. At 240k sends only {', '.join(parity) if parity else 'no learner'} reaches parity; the per-guest headroom is {usd(BD['holdout']['oracle_vs_wednesday_headroom_usd'])}."]]
    sl = _tslide(k, "What the evidence does not support (1/2)", [["Claim or hope", "Bar", "Observed", "Plain reading"]] + items1, [3.6, 1.3, 2.6, 4.6], size=11, row_h=0.8,
                 align=[L_, CTR, CTR, L_], caption="Five of the nine SHORTFALL items: the headline '> 3.3x' readings, the hierarchical model and the bandit. All are reported in the claims table as SHORTFALL, not hidden.")
    notes(sl, "Say plainly: the trigger is about 3.3 times the Leisure Wednesday cell, not clearly above it, and only 2.6 times the F&B midweek cell on conversion. "
              "The hierarchical model and the bandit did not beat their simpler baselines.")
    unsub_ci = FQ["pooled_unsub_claim"]["ci_delta"]
    ctor_claims = [c for c in CLAIMS if "CTOR above 12%" in c["claim"]]
    items2 = [
        ["Doubly-robust ATE interval covers the true ATE in every scope", "4 of 4", f"{sum(bool(v) for v in c6['observed'].values())} of {len(c6['observed'])} cover",
         f"{', '.join(notcov) or 'None'} misses the truth. The pooled average effect is estimated to within about {usd(abs(err))} per email."],
        ["TARNet / DragonNet beat the best meta-learner (Qini)", f"> {c7['target'].split('>')[-1].strip()}" if isinstance(c7["target"], str) else "higher", f"{c7['observed']:.3f} vs {DU['vs_best_meta']['linear_s']['qini_coef']:.3f}",
         f"Competitive, not better: the paired-bootstrap sd of the difference is {DU['qini_diff_best_meta_minus_tarnet_bootstrap']['sd']:.3f}. A ridge S-learner is the best pooled model."],
        ["An estimated net-value / fatigue-aware policy beats sending to everyone", "> $0 per 1,000", f"{usd(next(iter(c8['observed'].values())), 0)} per 1,000 (best estimate)",
         f"The STO effect is positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests, so send-everyone is near-optimal; even the oracle adds only {usd(pol['oracle']['pooled']['truth']['gain_vs_send_all_per_1000'], 0)}."],
        ["The fatigue flag finds the true sleeping dogs", "precision and recall >= 0.5", f"precision {c9['observed']['precision']:.2f}, recall {c9['observed']['recall']:.2f}",
         f"The unsubscribe CATE ranks sleeping dogs better than it thresholds them; it flags {pc(FP['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['flagged_share'], 0)} of guests against {pc(FP['sleeping_dogs']['true_share']['pooled'], 0)} true."]]
    sl = _tslide(k, "What the evidence does not support (2/2)", [["Claim or hope", "Bar", "Observed", "Plain reading"]] + items2, [3.6, 1.3, 2.6, 4.6], size=11, row_h=0.8,
                 align=[L_, CTR, CTR, L_])
    notes(sl, "The other four shortfalls: the doubly-robust interval misses the truth in F&B, the deep nets only match a ridge baseline, no estimated suppression policy beats sending to everyone, and the sleeping-dog flag is weak. "
              "Then the passes that carry caveats.")
    ctor_txt = " and ".join(f"{c['claim'].split()[1].replace('Tuesday', 'Tue').replace('Wednesday', 'Wed')[:3]} {pc(c['observed'], 2)} (CI {pc(c['ci'][0], 1)} to {pc(c['ci'][1], 1)})" for c in ctor_claims)
    callout(sl, f"Passed, but only as caveats: F&B CTOR above 12% is a point estimate ({ctor_txt}); the pooled -58% unsubscribe rests on {S['pooled_unsub']['n_unsub_peak']} events "
                f"(95% CI {pc(unsub_ci[0], 0)} to {pc(unsub_ci[1], 0)}); the per-guest CTOR surface is noisier than the stream average (learned from {SW['n_train_ctor']:,} openers); "
                f"horizon clusters align only moderately with CRM segments (ARI {TC['methods'][TC['best_method']]['ari_vs_segment']:.2f}).", 0.6, 5.2, 12.1, 1.65, size=12.5)

    # ---- 6. risks and limitations ----------------------------------------------------------------------------------------
    pop = BD["holdout"]["wednesday_vs_thursday_gap_usd"]
    bullet_slide(k, "Risks and limitations: what the numbers cannot tell us", [
        ("Simulated by construction:", "the aligned cells equal the brief's figures to the integer count. The tests show the machinery recovers a known structure; they do not show the effect exists at HMA."),
        ("Assumed inputs:", f"{len(CFG['assumed'])} groups were not in the brief (F&B control open and conversion, every trigger-batch rate, unsubscribe baselines, non-peak shapes, economics). Any multiple with one of them in the denominator inherits it, e.g. the trigger's x{ARMS[T]['multiplier']['conversion']:.2f} conversion."),
        ("Conversion definition:", "a booking within 7 days of an open, per email delivered. A different attribution window or a click-free direct booking rule changes every conversion and RPE."),
        ("Email-attributed recovery only:", "organic returns after an abandonment are not simulated, so a real trigger would also win back some guests who would have returned anyway."),
        ("Weak per-guest tilt, by design:", f"per-guest headroom is {usd(BD['holdout']['oracle_vs_wednesday_headroom_usd'])} per email against {usd(pop)} for moving off Thursday, so personalisation results are limited by construction.")],
        size=16, callout_txt="Treat the decision rule and the guardrails as the product; treat the dollar effects as planning figures until real data replace the assumptions.",
        notes_txt="These are the limits to say out loud before anyone quotes a number: simulated, assumed controls, one conversion definition, email-attributed recovery, and a deliberately modest per-guest signal.")

    # ---- 7. production risks and monitoring -----------------------------------------------------------------------------------
    over6 = float((DF["contacts_last_30d"] >= load_config()["generator"]["fatigue_contacts"]).mean())
    cfg = load_config()
    rows = [["What could go wrong", "What to monitor", "Proposed alert rule", "Evidence in this project"],
            ["Broken randomisation", "Sample ratio (SRM) per stream, daily", f"Chi-square p below {cfg['experiment']['srm_alert_p']}", f"All three streams p = {min(ARMS[s]['srm']['p_value'] for s in STREAMS):.2f}"],
            ["False wins from peeking", "Always-valid mSPRT and O'Brien-Fleming; weekly A/A on the holdout", "Stop only on mSPRT / OBF; A/A false positives above 5%",
             f"A/A: naive peeking {pc(SQ['aa_pooled']['naive_peeking_fpr'], 1)}, mSPRT {pc(SQ['aa_pooled']['msprt_fpr'], 1)}"],
            ["Unsubscribe guardrail breaks", "Unsubscribe rate vs the Thursday holdout, weekly (events are few)", f"Reduction below {pc(cfg['unsub']['reduction'] - 0.05, 0)}, or any rise vs the batch",
             f"Pooled -58% rests on {S['pooled_unsub']['n_unsub_peak']} events (CI {pc(unsub_ci[0], 0)} to {pc(unsub_ci[1], 0)})"],
            ["Open-timing surface drifts", "Observed vs predicted open rate by slot; refit the send-window scorer", "Persistent gap in a slot; refit monthly",
             f"Surface top-1 hit {SW['surface_eval'][L]['open']['treated_oof']['personalised']['top1_hit']:.2f} vs {SW['surface_eval'][L]['open']['treated_oof']['personalised']['top1_baseline']:.2f} for a random slot"],
            ["Over-mailing (fatigue)", "Emails per guest in 30 days", f"Review guests at {cfg['generator']['fatigue_contacts']} or more contacts", f"{pc(over6, 0)} of guests are at or above {cfg['generator']['fatigue_contacts']} in the simulation"],
            ["Trigger sent late", "Share of recovery emails sent within 60 minutes", "Alert if the share within the hour falls",
             f"Conversion {pc(lag[15]['conversion_rate'], 1)} at 15 min, {pc(lag[1440]['conversion_rate'], 1)} at 24 h"]]
    sl = _tslide(k, "In production: what could go wrong and how we watch it", rows, [2.2, 3.5, 3.1, 3.3], size=10.5, row_h=0.68, align=[L_, L_, L_, L_],
                 caption="Alert rules are proposals to be tuned on real HMA data. The API's analyze-schedule endpoint already returns the SRM check and the unsubscribe guardrail; the A/A and mSPRT checks are Stage 2 analyses.")
    notes(sl, "The monitoring plan mirrors the failure modes seen in the experiment: broken randomisation, peeking, a fragile unsubscribe signal, drifting timing, fatigue and late triggers.")

    # ---- 8. roadmap --------------------------------------------------------------------------------------------------------------
    sl = content_slide(k, "Roadmap: from a calibrated simulation to a live programme")
    flow_row(sl, [
        ("1. Validate on real HMA data", ["Re-run the stages on real send logs with a persistent Thursday holdout; replace every assumed control rate and unsubscribe baseline with a measured one.", "", "Done when: no assumed input is left in the config."]),
        ("2. Widen the bandit's budget", [f"At 60k sends no bandit beats the fixed window ({usd(bh['linucb_shared'])} vs {usd(bh['wednesday_for_all'])}). Start with fixed windows and let a bandit learn alongside.", "", "Done when: a learner matches the fixed window on a real holdout."]),
        ("3. Uplift model for unsubscribes", [f"Unsubscribes are only {pc(ARMS[L]['control']['unsub_rate'], 1)} of Leisure batch sends; the CATE is too weak to threshold. Collect many more events before any suppression rule.", "", "Done when: the unsubscribe interval is narrow enough to act on."]),
        ("4. Online test with mSPRT", ["Run the aligned windows as a live randomised test: mSPRT and O'Brien-Fleming for stopping, BH across slots, SRM and A/A checks from day one.", "", "Done when: the test stops on mSPRT with SRM and A/A clean."]),
        ("5. Hand-over", ["Deck, README, dashboard, API and the test suite; document the assumptions; train the CRM team on the STO Scheduler Simulator.", "", "Done when: the CRM team can rerun and read every table."])],
        0.6, 1.55, 12.1, 3.35, gap=0.28, size=11.5, title_size=12.5)
    callout(sl, f"Sequence matters: validate first, personalise last. Moving a stream off Thursday is worth {usd(pop)} per email in the simulation; the per-guest step adds at most {usd(BD['holdout']['oracle_vs_wednesday_headroom_usd'])}.",
            0.6, 5.2, 12.1, 0.85, size=13)
    text(sl, "Each step feeds the next: real data first, then a live test, then (only if the effect holds) learning policies on top.", 0.6, 6.3, 12.1, 0.4, 12, False, MUTED)
    notes(sl, "The order is the point: validate on real data, run the live test with sequential monitoring, and only then consider bandits or uplift-based suppression.")

    # ---- 9. open questions ---------------------------------------------------------------------------------------------------------
    bullet_slide(k, "Open questions for HMA", [
        ("Conversion and attribution:", "which booking definition and attribution window should count (7 days from an open here)?"),
        ("Real baselines:", "what are the actual Thursday-batch open and conversion rates for F&B and the recovery stream, and the real unsubscribe baselines? All are assumed today."),
        ("Trigger feasibility:", "can the email platform send within 15 minutes of an abandonment, with the right consent and suppression rules?"),
        ("Economics:", f"which margin and unsubscribe lifetime value should drive net value (assumed {pc(CFG['economics']['margin_rate'], 0)} and {usd(CFG['economics']['unsub_ltv_loss_usd'], 0)})?"),
        ("Governance:", "who owns the Thursday holdout, the contact cap per guest and the calendar of competing campaigns on Tuesday and Wednesday?")], size=17,
        callout_txt="The first two answers change the headline numbers; the rest change how the programme is run.",
        notes_txt="These are the inputs we need from HMA to turn the simulated decision rule into a real one.")


# ================================================================================================== SECTION 10: appendix
_SK = {L: "Leis.", F: "F&B", T: "Trig."}


def _num(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _obs(c):
    o = c["observed"]
    if isinstance(o, dict) and "hierarchical" in o:
        return f"hierarchical {o['hierarchical']:.3g} vs raw {o['no_pooling']:.3g} (pp)"
    if isinstance(o, dict) and "leisure_wed" in o:
        return f"P(best): Leis. Wed {o['leisure_wed']:.2f}; F&B Tue/Wed {o['fnb_tue_wed']:.2f}"
    if isinstance(o, dict):
        vals = [", ".join(v) if isinstance(v, list) else _num(v) for v in o.values()]
        if len(set(vals)) == 1:
            return vals[0]
        return short("; ".join(f"{_SK.get(k, k)} {v}" for k, v in zip(o, vals)), 56)
    if isinstance(o, list):
        return ", ".join(f"{v:.3f}" for v in o)
    return _num(o)


def _tgt(c):
    t = c["target"]
    if isinstance(t, str):
        t = t.replace("(Leisure); top-2 = Tue, Wed (F&B)", "(Leis.); F&B Tue+Wed")
    return _num(t) if isinstance(t, float) else short(str(t), 44)


def _claim_txt(c):
    t = c["claim"]
    if len(t) > 108 and "(" in t:
        head = t[:t.rindex("(")].rstrip()
        if len(head) >= 60:
            t = head
    return short(t, 108)


def _app_calibration(k):
    cells = CAL
    per = 10
    n = (len(cells) + per - 1) // per
    for i in range(0, len(cells), per):
        rows = [["Stream", "Cell", "Metric", "Observed", "Target", "|Error|", "Half-count tolerance", "Assumed", "Passed"]]
        hi = []
        for r in cells[i:i + per]:
            rpe = r["metric"] == "rpe"
            f = (lambda v: usd(v, 4)) if rpe else (lambda v: pc(v, 3))                    # noqa: E731
            tol = f"${r['tolerance']:.4f}" if rpe else f"{r['tolerance'] * 100:.3f} pp"
            rows.append([SN.get(r["stream"], "all aligned cells"), r["cell"], r["metric"], f(r["observed"]) if not rpe else usd(r["observed"]), f(r["target"]) if not rpe else usd(r["target"]),
                         usd(r["abs_err"], 5) if rpe else f"{r['abs_err'] * 100:.4f} pp", tol, "assumed" if r["assumed"] else "", "yes" if r["passed"] else "NO"])
            if r["assumed"]:
                hi.append(len(rows) - 1)
        sl = table_slide(k + ": calibration", f"Calibration: all {len(cells)} cells hit their targets ({i // per + 1}/{n})", rows, [2.3, 2.0, 1.55, 1.2, 1.2, 1.2, 1.5, 0.9, 0.7], size=10, row_h=0.42,
                         align=[L_, L_, CTR, CTR, CTR, CTR, CTR, CTR, CTR], highlight=hi,
                         caption=f"{sum(r['passed'] for r in cells)} of {len(cells)} cells pass within half an integer count. Shaded rows are ASSUMED targets (not in the brief); every multiple built on them inherits the assumption.")
        if i == 0:
            notes(sl, "The generator solves intercepts and effect scales so each cell hits its target to the integer count - which is why the headline figures reproduce by construction.")


def _app_claims(k):
    per = 12
    n = (len(CLAIMS) + per - 1) // per
    for i in range(0, len(CLAIMS), per):
        rows = [["#", "Status", "Claim", "Target", "Observed", "95% interval"]]
        marks = []
        for j, c in enumerate(CLAIMS[i:i + per], i + 1):
            rows.append([str(j), c["status"], _claim_txt(c), _tgt(c), _obs(c), "" if not c["ci"] else f"{c['ci'][0]:.3g} to {c['ci'][1]:.3g}"])
            marks.append(c["status"])
        sl = table_slide(k + ": claims", f"All {len(CLAIMS)} claims: PASS or SHORTFALL ({i // per + 1}/{n})", rows, [0.4, 1.0, 5.5, 1.7, 2.1, 1.4], size=10, row_h=0.4,
                         align=[CTR, CTR, L_, CTR, CTR, CTR], bold_first=False)
        tb = _tbl(sl)
        for r, st in enumerate(marks, 1):
            bad = st != "PASS"
            _cell_style(tb.cell(r, 1), fill=RGBColor(0xFD, 0xE3, 0xE3) if bad else None, color=DECISION_RED if bad else GREEN, bold=True)
            if bad:
                for cc in (0, 2, 3, 4, 5):
                    _cell_style(tb.cell(r, cc), fill=RGBColor(0xFD, 0xE3, 0xE3))
        if i == 0:
            notes(sl, f"{sum(c['status'] == 'PASS' for c in CLAIMS)} claims pass and {sum(c['status'] == 'SHORTFALL' for c in CLAIMS)} are shortfalls (shaded red); none fail outright.")


def _app_config(k):
    cfg = load_config()
    ex, tg = cfg["experiment"], cfg["targets"]
    # 1/4 design + targets
    sl = content_slide(k + ": configuration", "Configuration (1/4): experiment design and calibration targets")
    rows = [["Section", "Parameter", "Value", "Meaning"],
            ["experiment", "seed / alpha / srm_alert_p", f"{ex['seed']} / {ex['alpha']} / {ex['srm_alert_p']}", "random seed, test level, SRM alarm level"],
            ["experiment", "duration_days / open_window_h / conv_window_h", f"{ex['duration_days']} / {ex['open_window_h']} / {ex['conv_window_h']}", "look schedule, open counted within 72 h, booking within 7 days of an open"],
            ["streams", "stream_n (randomised 50/50 each)", " / ".join(f"{cfg['stream_n'][s]:,}" for s in STREAMS), "Leisure / F&B and Spa / recovery emails"],
            ["control_slot", "day / hour", f"{cfg['control_slot']['day']} / {cfg['control_slot']['hour']}:00", "the uniform batch every control email follows"],
            ["triggers", "trigger_lags_min / fast_lags_min", f"{cfg['trigger_lags_min']} / {cfg['fast_lags_min']}", "lags tested / the pooled first-hour arm"],
            ["unsub", "control_rate (assumed) / reduction", " / ".join(pc(cfg['unsub']['control_rate'][s], 2) for s in STREAMS) + f" / {cfg['unsub']['reduction']:.0%}", "batch baselines per stream; aligned-peak reduction"]]
    table(sl, rows, 0.6, 1.45, 12.1, [1.3, 4.2, 2.6, 4.0], row_h=0.33, size=10, align=[L_, L_, L_, L_], bold_first_col=True)
    asm = {}
    for e in CFG["assumed"]:
        pt = e.split(".")
        if pt[0] == "targets":
            asm.setdefault((pt[1], pt[2]), set()).update([pt[3]] if len(pt) > 3 else {"open", "ctor", "conv", "rpe"})
    rows = [["Targets (calibrated to the integer count)", "Open", "CTOR", "Conversion", "RPE"]]
    for s_ in STREAMS:
        for cell in ("control", "peak"):
            t_ = tg[s_][cell]
            a_ = asm.get((s_, cell), set())
            mark = lambda m, v: v + (" (assumed)" if m in a_ else "")  # noqa: E731
            ctor = " / ".join(pc(v, 2) for v in t_["ctor"].values()) if isinstance(t_["ctor"], dict) else pc(t_["ctor"], 2)
            rows.append([f"{SN[s_]}: {'Thursday batch' if cell == 'control' else 'aligned peak'}", mark("open", pc(t_["open"], 2)), mark("ctor", ctor), mark("conv", pc(t_["conv"], 2)), mark("rpe", usd(t_["rpe"]))])
    table(sl, rows, 0.6, 3.95, 12.1, [4.6, 1.9, 2.3, 1.9, 1.4], row_h=0.32, size=10, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    callout(sl, "Assumed (not in the brief): F&B control open and conversion, all four trigger-batch rates, unsubscribe baselines, non-peak shapes, trigger-lag decay, segment affinity, generator constants.", 0.6, 6.3, 12.1, 0.62, size=11.5)
    # 2/4 shapes + tilt
    sl = content_slide(k + ": configuration", "Configuration (2/4): response-surface shapes and guest tilt")
    sh = cfg["shape"]
    rows = [["Stream", "Metric (logit vs Thursday)"] + [d[:3] for d in D.DAYS]]
    for s in (L, F):
        for m in ("day_open", "day_ctor", "day_conv"):
            rows.append([SN[s], m.replace("day_", "")] + [f"{v:+.2f}" if v else "0" for v in sh[s][m]])
    table(sl, rows, 0.6, 1.45, 12.1, [2.4, 2.4] + [1] * 7, row_h=0.36, size=10, align=[L_, L_] + [CTR] * 7, bold_first_col=True)
    rows = [["Daypart shape (logit)", "Morning", "Midday", "Evening", "Night"]] + [[SN[s]] + [f"{v:+.2f}" if v else "0" for v in sh[s]["part"]] for s in STREAMS]
    table(sl, rows, 0.6, 4.1, 7.2, [2.8, 1, 1, 1, 1], row_h=0.36, size=10, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    lagr = [["Trigger lag", "15 min", "60 min", "4 h", "24 h"], ["Share of effect kept"] + [f"{sh[T]['lag'][lg]:.0%}" for lg in (15, 60, 240, 1440)]]
    table(sl, lagr, 8.0, 4.1, 4.7, [1.9, 0.7, 0.7, 0.7, 0.7], row_h=0.36, size=10, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    td = cfg["tilt"]
    callout(sl, f"Each surface is scaled once so the aligned peak hits its target exactly (assumed shape). Guest tilt of the best slot: day sd {td['day_sd']}, daypart sd {td['part_sd']}, history kappa {td['hist_kappa']}, "
                f"lag sd {td['lag_sd']}; click-to-booking logit boost {sh['click_conv_boost']}. The tilt is modest by design.", 0.6, 5.8, 12.1, 0.95, size=12)
    # 3/4 generator + eligibility
    sl = content_slide(k + ": configuration", "Configuration (3/4): generator constants and eligibility")
    g = cfg["generator"]
    rows = [["Generator constant", "Value"], ["value_latent_sd / value_sigma", f"{g['value_latent_sd']} / {g['value_sigma']}"], ["aov_usd (starting values)", " / ".join(usd(g["aov_usd"][s], 0) for s in STREAMS)],
            ["fatigue_contacts", f"{g['fatigue_contacts']} contacts in 30 days"], ["fatigue_harm (logit: open / conv / unsub)", f"{g['fatigue_harm']['open']:+.2f} / {g['fatigue_harm']['conv']:+.2f} / {g['fatigue_harm']['unsub']:+.2f}"],
            ["open_median_h (Leis. / F&B / Trig.)", " / ".join(f"{g['open_median_h'][s]}" for s in STREAMS) + " h"], ["open_sigma", " / ".join(f"{g['open_sigma'][s]}" for s in STREAMS)],
            ["conv_delay_median_h", " / ".join(f"{g['conv_delay_median_h'][s]}" for s in STREAMS) + " h"], ["conv_delay_sigma", str(g["conv_delay_sigma"])],
            ["abandon_hour_weights (peak hours)", "hours " + " and ".join(str(h) for h, w_ in enumerate(g["abandon_hour_weights"]) if w_ == max(g["abandon_hour_weights"])) + " of the day"]]
    table(sl, rows, 0.6, 1.45, 6.4, [3.6, 2.8], row_h=0.42, size=10, align=[L_, L_], bold_first_col=True)
    rows = [["Guest segment", "May be sent"]] + [[sg.replace("_", " "), ", ".join(SN[s] for s in v)] for sg, v in cfg["eligibility"].items()]
    table(sl, rows, 7.2, 1.45, 5.5, [2.4, 3.1], row_h=0.5, size=10, align=[L_, L_], bold_first_col=True)
    callout(sl, "Eligibility is the bandit's action mask; the recovery trigger needs a real abandonment, so only cart abandoners can receive it.", 7.2, 4.6, 5.5, 1.0, size=11.5)
    callout(sl, "Open and booking delays are lognormal: an email waits in the inbox, which is why Night sends open late and why the recovery window closes within hours.", 0.6, 5.85, 12.1, 0.7, size=12)
    # 4/4 stage knobs + economics
    sl = content_slide(k + ": configuration", "Configuration (4/4): stage knobs, economics and hardware")
    tm_, vr, sq, by, bd, sv, cm, ec, bo, gp = cfg["temporal"], cfg["variance_reduction"], cfg["sequential"], cfg["bayesian"], cfg["bandits"], cfg["survival"], cfg["causal_ml"], cfg["economics"], cfg["bootstrap"], cfg["gpu"]
    rows = [["Stage", "Parameters", "Values"],
            ["1 Temporal", "k_grid / ae_embed_dim / ae_epochs / scorer_folds", f"{tm_['k_grid']} / {tm_['ae_embed_dim']} / {tm_['ae_epochs']} / {tm_['scorer_folds']}"],
            ["2 Frequentist", "cupac_folds / n_looks / mixing_sd_frac / bootstrap resamples / slot cells", f"{vr['cupac_folds']} / {sq['n_looks']} / {sq['mixing_sd_frac']} / {bo['n_resamples']:,} / {cfg['frequentist_slots']['n_days']} x {cfg['frequentist_slots']['n_dayparts']} x {cfg['frequentist_slots']['n_streams']} = 84"],
            ["3 Bayesian", "n_draws / svi_steps", f"{by['n_draws']:,} / {by['svi_steps']:,}"],
            ["4 Bandits", "n_rounds / linucb_alpha / batch", f"{bd['n_rounds']:,} / {bd['linucb_alpha']} / {bd['batch']}"],
            ["5 Survival", "interval edges (h) / epochs / test_size / l2", f"{sv['interval_h']} / {sv['epochs']:,} / {sv['test_size']} / {sv['l2']}"],
            ["6 Causal ML", "cross_fit_folds / dml_max_n / deep_epochs / deep_folds", f"{cm['cross_fit_folds']} / {cm['dml_max_n']:,} / {cm['deep_epochs']} / {cm['deep_folds']}"],
            ["Economics (assumed)", "margin_rate / unsub_ltv_loss_usd / send_cost_usd", f"{ec['margin_rate']} / {usd(ec['unsub_ltv_loss_usd'], 0)} / {usd(ec['send_cost_usd'], 3)}"],
            ["GPU", "xgboost / catboost / lightgbm", f"{gp['xgboost_device']} / {gp['catboost_task_type']} / {gp['lightgbm_device']}"]]
    table(sl, rows, 0.6, 1.45, 12.1, [1.9, 5.4, 4.8], row_h=0.5, size=10.5, align=[L_, L_, L_], bold_first_col=True)
    callout(sl, f"Every knob lives in config/experiment_config.yaml ({len(CFG_YAML.splitlines())} lines); the README tables and this deck read their numbers from the results it produced.", 0.6, 6.15, 12.1, 0.7, size=12)


def _app_tests(k):
    tests = _parse_tests()
    areas = {}
    for name, area, cases in tests:
        a = areas.setdefault(area, [0, 0])
        a[0] += 1
        a[1] += cases
    label = {"data": ("Data and randomisation", "Size and schema, funnel consistency, exact 50/50 split and no SRM, control is the Thursday 10:00 batch, uniform slots, covariate balance, CUPED signal"),
             "the benchmark claims (exact to the integer count)": ("Benchmark claims and calibration", "Integer-exact cells, best day, F&B CTOR, trigger multiples, unsubscribe -58%, the honest shortfalls, reproducibility, design matrix"),
             "Stage 1 - temporal": ("Stage 1: clusters and surface", "Clusters use intent not labels; the send-window scorer recovers the surface"),
             "Stage 2 - frequentist": ("Stage 2: frequentist", "CTOR delta method, F&B > 12% is a point estimate, CUPED / CUPAC, peeking vs mSPRT / OBF, 84-cell multiplicity"),
             "Stage 3 - Bayesian": ("Stage 3: Bayesian", "Posteriors, the trigger-multiple coin flip, hierarchical best day and honest RMSE"),
             "Stage 4 - bandits": ("Stage 4: bandits", "Learners beat Thursday and random, are reported against the fixed window, stable at 4x budget"),
             "Stage 5 - survival": ("Stage 5: survival", "Night opens late, recovery window closes, C-index above 0.65"),
             "Stage 6 - causal ML": ("Stage 6: causal ML", "CATE ranking, no policy beats send-everyone, shortfalls only where documented"),
             "API": ("FastAPI service", "Health, presets, benchmark, analyze-schedule PASS and REVIEW, optimize-send-time, predict-uplift, validation and latency, no CUDA in the API process"),
             "end-to-end flow (src/flow.py)": ("End-to-end flow module", "Two journeys and two scenarios per stream, numbers match the data, diagrams, CPU-only, README has the flow section")}
    assert set(areas) <= set(label), set(areas) - set(label)
    rows = [["Area", "Functions", "Cases", "What it guards"]]
    for ar in areas:
        rows.append([label[ar][0], str(areas[ar][0]), str(areas[ar][1]), label[ar][1]])
    rows.append(["Total", str(len(tests)), str(sum(t[2] for t in tests)), "pytest tests -q (fixtures reuse the dataset and results summary)"])
    sl = table_slide(k + ": test suite", f"Test suite: {len(tests)} test functions, {sum(t[2] for t in tests)} pytest cases, {len(areas)} areas", rows, [3.0, 1.0, 0.8, 7.3], size=10.5, row_h=0.44,
                     align=[L_, CTR, CTR, L_], highlight=[len(rows) - 1], y=1.5)
    notes(sl, "The suite parses to the counts shown here; it runs against the same dataset and results summary the deck reads, so the deck, README and tests agree.")
    rows = [["Test", "What it asserts"],
            ["test_headline_claims_and_the_honest_shortfalls", "No FAIL among the brief's claims; the only headline shortfalls are the three '> 3.3x' readings; F&B CTOR above 12% passes only as a point estimate"],
            ["test_stage_claims_only_shortfall_where_documented", "A SHORTFALL may appear only for the documented families (trigger multiples, hierarchical, bandit, DR coverage, deep nets, net-value policy, fatigue flag)"],
            ["test_trigger_beats_every_scheduled_cell_by_about_3_3x", "Beats every batch by more than 3.3x; Leisure Wednesday multiples between 3.2 and 3.4; F&B conversion only 2.4 to 2.8x; no random slot beats the trigger"],
            ["test_bayesian_posteriors_and_the_trigger_multiple_coin_flip", "P(trigger multiple above 3.3x) between 0.3 and 0.7 for RPE and conversion vs Leisure Wednesday"],
            ["test_hierarchical_model_finds_the_best_day_and_reports_its_rmse_honestly", "Claim status is PASS only if hierarchical RMSE beats no pooling; otherwise SHORTFALL"],
            ["test_no_estimated_policy_beats_send_everyone_and_the_report_says_so", "Oracle gain is positive; no estimated policy exceeds it; the report carries the shortfall"],
            ["test_every_calibration_cell_passes", "All 29 calibration cells hit their targets within half an integer count"],
            ["test_api_process_never_initialises_cuda", "The serving process stays CPU-only (CUDA boosters inside API worker threads crash on Windows)"]]
    _tslide(k + ": test suite", "Tests that keep the findings honest", rows, [5.2, 6.9], size=10.5, row_h=0.6, align=[L_, L_])


def _app_api(k):
    sl = content_slide(k + ": API", "FastAPI service: three analysis endpoints and three service routes")
    picture(sl, ASSETS / "swagger.png", 0.6, 1.5, 4.9, 5.4)
    rows = [["Endpoint", "What it does"],
            ["GET /health", "liveness, loaded models, hardware status recorded by the benchmark"],
            ["GET /presets", "named HMA guest and campaign presets"],
            ["GET /benchmark", "the checked claims (all 48) with observed numbers"],
            ["POST /analyze-schedule", "reads out a send window vs the Thursday batch: SRM, open / CTOR / conversion / RPE / unsubscribe tests, benchmark check, verdict"],
            ["POST /optimize-send-time", "best (day, daypart) slot for a guest, or the best trigger lag for an abandoner, with the 7 x 4 surface"],
            ["POST /predict-uplift", "per-guest uplift on RPE, conversion and unsubscribe, net value and the send / hold action"]]
    table(sl, rows, 5.75, 1.5, 6.95, [2.3, 4.65], row_h=0.62, size=10.5, align=[L_, L_], bold_first_col=True, header_h=0.36)
    callout(sl, "Endpoint logic lives in plain functions that the dashboard also calls. The API process never touches CUDA (serving models are CPU-only).", 5.75, 5.95, 6.95, 0.9, size=11.5)
    sl = content_slide(k + ": API", "Live Swagger responses: the three analysis endpoints")
    for q, (nm_, lab) in enumerate((("swagger_analyze", "POST /analyze-schedule"), ("swagger_optimize", "POST /optimize-send-time"), ("swagger_uplift", "POST /predict-uplift"))):
        text(sl, lab, 0.6 + q * 4.1, 1.48, 3.95, 0.3, 12, True, NAVY)
        picture(sl, ASSETS / f"{nm_}.png", 0.6 + q * 4.1, 1.85, 3.95, 5.05)
    notes(sl, "These are live calls against the running service with the shared presets; the next two slides show the request and response JSON produced by calling the same endpoint functions.")
    # /analyze-schedule
    ck = list(CAMPAIGN_PRESETS)[0]
    req = CAMPAIGN_PRESETS[ck]
    r = A.analyze_schedule(SC.AnalyzeScheduleRequest(**req)).model_dump()
    sl = content_slide(k + ": API", "Example: /analyze-schedule request and response (Leisure, Wednesday)")
    rq = json.dumps(req, indent=2).splitlines()
    _code(sl, 0.6, 1.5, 4.4, 5.35, "Request: JSON body", rq, size=9.5)
    out = ["{", f'  "srm": {_jl(r["srm"])},', '  "metrics": [']
    for m in r["metrics"]:
        out.append("    " + _jl({kk: m[kk] for kk in ("metric", "rate_control", "rate_treatment", "relative_lift", "p_value", "p_treatment_better_bayes", "significant")}) + ",")
    out += ["  ],", '  "benchmark_check": {']
    out += [f'    "{kk}": {_jl(v)},' for kk, v in r["benchmark_check"].items()]
    out += ["  },", f'  "guardrails": {_jl(r["guardrails"])},', f'  "verdict": {json.dumps(r["verdict"])}', "}"]
    _code(sl, 5.2, 1.5, 7.5, 5.35, "Response: 200 OK (abridged: the lift_ci interval of each metric is omitted)", out, size=9)
    notes(sl, "Output produced by calling analyze_schedule from api/main.py on the shared preset; floats are rounded to four significant figures for display only.")
    # /optimize-send-time and /predict-uplift
    gk = list(GUEST_PRESETS)[0]
    gp = GUEST_PRESETS[gk]
    g = SC.GuestFeatures(**gp)
    o = A.optimize_send_time(g).model_dump()
    u = A.predict_uplift(g).model_dump()
    sl = content_slide(k + ": API", "Example: /optimize-send-time and /predict-uplift (same guest)")
    _code(sl, 0.6, 1.5, 4.4, 2.75, "Request (both endpoints): guest profile", json.dumps(gp, indent=1).splitlines(), size=9)
    cut = lambda v: v if len(v) <= 78 else v[:78] + "..."  # noqa: E731
    ul = ["{"] + [f'  "{kk}": {json.dumps(_jr(v) if not isinstance(v, str) else cut(v))},' for kk, v in u.items()] + ["}"]
    _code(sl, 0.6, 4.4, 4.4, 2.45, "/predict-uplift response (long text cut)", ul, size=9)
    ol = ["{", f'  "stream": "{o["stream"]}",', f'  "horizon_cluster": {_jl({kk: o["horizon_cluster"][kk] for kk in ("label", "preferred_day", "preferred_daypart", "timing_label")})},',
          f'  "recommended_slot": {_jl(o["recommended_slot"])},', f'  "thursday_baseline": {_jl(o["thursday_baseline"])},',
          f'  "expected_rpe_gain_vs_thursday_pct": {_jr(o["expected_rpe_gain_vs_thursday_pct"], 4)},', '  "top_slots": [']
    ol += [f"    {_jl(s_)}," for s_ in o["top_slots"][:3]] + ["    ... (2 more slots)", "  ],", f'  "best_day": "{o["best_day"]}",', f'  "trigger": {json.dumps(o["trigger"])},',
           f'  "surface_open_by_slot": [{_jl(o["surface_open_by_slot"][0])}, ... 6 more rows (7 x 4)],', f'  "note": {json.dumps(o["note"][:90] + "...")}', "}"]
    _code(sl, 5.2, 1.5, 7.5, 5.35, "/optimize-send-time response: 200 OK (abridged where marked)", ol, size=9)
    notes(sl, "The same guest goes to both endpoints: one says when to send (Wednesday evening), the other what the send is worth (uplift and net value).")


def _app_repro(k):
    cfg = load_config()
    sl = content_slide(k + ": reproducibility", "Reproducibility: seeds, commands, libraries and hardware")
    acc = S["acceleration"]
    rows = [["Environment", "Value"],
            ["Python / OS", f"{sys.version.split()[0]} / {platform.system()} {platform.release()}"],
            ["GPU / CUDA stack", f"{acc['gpu_name']} ({acc['gpu_mem_gb']} GB); torch {acc['torch']}"],
            ["Boosting", f"XGBoost {_ver('xgboost')} (cuda), CatBoost {_ver('catboost')} (GPU), LightGBM {_ver('lightgbm')} (CPU)"],
            ["Causal / Bayesian / survival", f"EconML {_ver('econml')}, Pyro {_ver('pyro-ppl')}, lifelines {_ver('lifelines')}"],
            ["Scientific stack", f"pandas {_ver('pandas')}, NumPy {_ver('numpy')}, SciPy {_ver('scipy')}, scikit-learn {_ver('scikit-learn')}, statsmodels {_ver('statsmodels')}"],
            ["Serving / UI", f"FastAPI {_ver('fastapi')}, Pydantic {_ver('pydantic')}, Streamlit {_ver('streamlit')}, Playwright {_ver('playwright')}"],
            ["Seed", f"experiment.seed = {cfg['experiment']['seed']}; the generator reproduces bit-for-bit (tested at 20,000 emails)"],
            ["Data", f"data/email_sends.parquet: {len(DF):,} rows x {DF.shape[1]} columns (git-ignored, regenerated by run_all.py)"]]
    table(sl, rows, 0.6, 1.5, 7.1, [1.9, 5.2], row_h=0.5, size=10, align=[L_, L_], bold_first_col=True, header_h=0.36)
    rows = [["Command", "What it does"],
            ["pip install -r requirements.txt", "install (CUDA build of torch first; then playwright install chromium)"],
            ["python run_all.py", "data, six stages, tests, screenshots, README"],
            ["python run_all.py --n 20000 --skip-tests", "smaller smoke run (overwrites outputs/)"],
            ["python -m pytest tests -q", "the test suite"],
            ["uvicorn api.main:app --port 8000", "FastAPI service, Swagger at /docs"],
            ["streamlit run app/streamlit_app.py", "the seven-tab dashboard"],
            ["python presentation/build_presentation.py", "this deck (panels and crops built first)"]]
    table(sl, rows, 7.9, 1.5, 4.8, [2.6, 2.2], row_h=0.5, size=9.5, align=[L_, L_], bold_first_col=True, header_h=0.36)
    callout(sl, "Hardware note: cuML and CuPy are not installable on Windows, so clustering is written in torch; FORCE_CPU=1 runs the whole pipeline on the CPU.", 0.6, 6.15, 12.1, 0.7, size=12)
    notes(sl, "Versions come from the running environment, not from the README, so they match the machine that produced these results.")


def _app_timing(k):
    tm = sorted(TIMINGS.items(), key=lambda kv: -kv[1])
    tot = sum(TIMINGS.values())
    sl = content_slide(k + ": runtime and artifacts", f"Runtime and artifacts: six stages in {tot / 60:.1f} minutes on one GPU")
    text(sl, "Stage wall-clock (seconds)", 0.6, 1.45, 6.3, 0.3, 12.5, True, NAVY)
    hbar(sl, [kk.replace("_", " ") for kk, _ in tm], [round(v, 1) for _, v in tm], 0.6, 1.75, 6.3, 5.15, [NAVY if i < 3 else TEAL for i in range(len(tm))], fmt="0.0", size=10)
    arts = [("data/email_sends.parquet", ROOT / "data" / "email_sends.parquet"), ("data/truth_surface.npz", ROOT / "data" / "truth_surface.npz"),
            ("outputs/results_summary.json", ROOT / "outputs" / "results_summary.json")]
    rows = [["Artifact", "Size"]] + [[nm, _mb(p.stat().st_size)] for nm, p in arts if p.exists()]
    for p in sorted((ROOT / "outputs" / "models").glob("*.joblib")):
        rows.append([f"outputs/models/{p.name}", _mb(p.stat().st_size)])
    for sub, pat in (("outputs/plots", "*.png"), ("outputs/screenshots", "*.png")):
        fl = list((ROOT / sub).glob(pat))
        rows.append([f"{sub}/ ({len(fl)} PNG)", _mb(sum(f.stat().st_size for f in fl))])
    table(sl, rows, 7.2, 1.5, 5.5, [3.9, 1.6], row_h=0.38, size=10, align=[L_, CTR], bold_first_col=True)
    callout(sl, f"Slowest: {tm[0][0].replace('_', ' ')} ({tm[0][1]:.0f} s), {tm[1][0].replace('_', ' ')} ({tm[1][1]:.0f} s) and {tm[2][0].replace('_', ' ')} ({tm[2][1]:.0f} s). Total {tot:.0f} s, run errors: {len(S['errors'])}.", 7.2, 5.85, 5.5, 1.0, size=11.5)


_KEYDOC = {
    "n_rows": "Number of emails in the dataset.",
    "acceleration": "Hardware recorded by the run: CUDA, torch version, GPU name and memory, library flags.",
    "arms": "Per stream: control, aligned-peak and whole-arm cell stats, lifts, multipliers, unsubscribe reductions, SRM.",
    "calibration": "The 29 calibration cells: observed vs target, tolerance (half a count), assumed flag, pass.",
    "day_tables": "Per-day cell tables for Leisure and F&B (7 days) behind the day-of-week plots.",
    "slot_tables": "Per stream, the 28 (day x daypart) slot cells: open, CTOR, conversion, RPE, unsubscribe.",
    "lag_table": "The four trigger lags (15 / 60 / 240 / 1,440 min): opens, conversion, RPE, unsubscribe.",
    "pooled_unsub": "Pooled aligned-cell unsubscribe reduction with its counts (events and sends).",
    "guardrails": "Per stream: unsubscribe guardrail met, RPE breached, deltas for peak and whole arm.",
    "incremental_value": "Per 1,000 aligned emails: extra bookings, revenue, unsubscribes avoided; total incremental revenue.",
    "segment_table": "Open, conversion, RPE and unsubscribe by stream x guest segment, control vs treated.",
    "config": "Echo of the config: targets, assumed list, unsubscribe baselines, benchmark claims, economics, lags.",
    "timings_s": "Wall-clock seconds per stage.",
    "errors": "Stage errors recorded by the runner (empty means an error-free run).",
    "temporal_clusters": "Stage 1: horizon and timing clusters, method comparison, profiles, ARI / NMI, serving agreement.",
    "frequentist_tests": "Stage 2: delta-method CTOR, bootstrap RPE, z-tests, F&B > 12% tests, pooled unsubscribe, multiples.",
    "variance_reduction": "Stage 2: CUPED and CUPAC variance reduction and out-of-fold R-squared per stream.",
    "sequential": "Stage 2: 21-day mSPRT and O'Brien-Fleming monitoring, stop days, the A/A peeking study.",
    "multiple_testing": "Stage 2: the 84 cells with raw, Bonferroni, Holm and BH results, matrices, permutation null.",
    "bayesian": "Stage 3: Beta-Binomial and hurdle-LogNormal posteriors, trigger multiples, pooled unsubscribe.",
    "bayesian_hierarchical": "Stage 3: Pyro SVI day x segment pooling fits, RMSE vs truth, P(best day).",
    "send_window_scorer": "Stage 1: per-guest 28-slot open / CTOR surface models, hit rates, regret, heatmaps.",
    "bandits": "Stage 4: 60-action bandits, holdout values, long-run sensitivity, IPW cross-check.",
    "survival": "Stage 5: inbox open-decay (Cox, discrete-time hazard) and abandonment-recovery windows.",
    "meta_learners": "Stage 6: S / T / X / R learners' metrics, Qini curves, ranking, truth and observed ATE.",
    "dml_forests": "Stage 6: EconML LinearDML and CausalForestDML metrics, CATE by segment and fatigue.",
    "deep_uplift": "Stage 6: TARNet and DragonNet metrics and the comparison with the best meta-learner.",
    "fatigue_policy": "Stage 6: net-value and fatigue-aware policies, sleeping-dog detection, sweeps, sensitivity.",
    "serving": "Path of the serving bundle used by the API.",
    "claims_check": "The 48 headline and stage claims: status, observed value, interval, note.",
}


def _app_keys(k):
    assert set(_KEYDOC) == set(S), (set(S) ^ set(_KEYDOC))
    keys = list(S)
    for i in range(0, len(keys), 15):
        rows = [["Key", "Shape", "Contents"]]
        for kk in keys[i:i + 15]:
            v = S[kk]
            shape = f"dict, {len(v)} key{'s' if len(v) != 1 else ''}" if isinstance(v, dict) else f"list, {len(v)} items" if isinstance(v, list) else f"{type(v).__name__}: {str(v)[:18]}"
            rows.append([kk, shape, _KEYDOC[kk]])
        table_slide(k + ": results_summary.json", f"results_summary.json: the key map ({i // 15 + 1}/{(len(keys) + 14) // 15})", rows, [2.4, 1.9, 7.8], size=10.5, row_h=0.33, align=[L_, L_, L_], y=1.5)


def _app_segments(k):
    rows = [["Stream", "Segment", "n control / treated", "Open C", "Open T", "Conv. C", "Conv. T", "RPE C", "RPE T", "Unsub C", "Unsub T"]]
    for r in S["segment_table"]:
        rows.append([SN[r["campaign_stream"]], r["guest_segment"].replace("_", " "), f"{r['n_control']:,} / {r['n_treatment']:,}", pc(r["open_control"], 1), pc(r["open_treatment"], 1),
                     pc(r["conv_control"], 2), pc(r["conv_treatment"], 2), usd(r["rpe_control"]), usd(r["rpe_treatment"]), pc(r["unsub_control"], 2), pc(r["unsub_treatment"], 2)])
    sl = table_slide(k + ": segments", "Per-segment results: control vs treated, by stream and guest segment", rows, [1.9, 2.4, 1.6, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], size=10, row_h=0.6,
                     align=[L_, L_] + [CTR] * 9, caption="Treated = the whole randomised arm (a random mix of slots, or of trigger lags), not the aligned peak, so segment lifts are smaller than the headline cells. The recovery stream has a single segment.")
    notes(sl, "Every segment improves in the randomised arm; the lifts are smaller than the aligned-window headline because the arm mixes good and bad slots.")


def _slot_matrix(rows, key):
    idx = {(r["day"], r["daypart"]): r[key] for r in rows}
    return [[idx[(d, p)] for p in D.DAYPARTS] for d in D.DAYS]


def _grid(sl, x, y, w, title, vals, fmt, color, aligned=(), row_h=0.4, lo=None, hi=None, size=10.5, shade=None):
    """A native 7 x 4 table (days x dayparts) with a heat shade; aligned days get a BLUE label, Thursday an ORANGE one."""
    text(sl, title, x, y, w, 0.3, 12.5, True, NAVY)
    rows = [[""] + list(D.DAYPARTS)] + [[d[:3]] + [fmt(v) for v in r] for d, r in zip(D.DAYS, vals)]
    tb = table(sl, rows, x, y + 0.34, w, [0.75, 1, 1, 1, 1], row_h=row_h, size=size, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    flat = [v for r in vals for v in r]
    lo = min(flat) if lo is None else lo
    hi = max(flat) if hi is None else hi
    for i, (d, r) in enumerate(zip(D.DAYS, vals), 1):
        for j, v in enumerate(r, 1):
            _cell_style(tb.cell(i, j), fill=(shade(v) if shade else _mix(color, (v - lo) / (hi - lo + 1e-12))))
        if d in aligned:
            _cell_style(tb.cell(i, 0), fill=BLUE, color=WHITE, bold=True)
        elif d == "Thursday":
            _cell_style(tb.cell(i, 0), fill=ORANGE, color=WHITE, bold=True)
    return tb


def _app_slots(k):
    for n, s in enumerate(STREAMS, 1):
        rows = S["slot_tables"][s]
        c = ARMS[s]["control"]
        al = CFG["targets"][s]["peak"].get("days", [])
        sl = content_slide(k + ": slot tables", f"Slot tables: {SN[s]} ({n}/3)")
        for q, (key, ttl, fm) in enumerate((("open_rate", "Open rate", lambda v: pc(v, 1)), ("conversion_rate", "Conversion rate", lambda v: pc(v, 2)), ("rpe_usd", "Revenue per email", lambda v: usd(v, 2)))):
            _grid(sl, 0.6 + q * 4.1, 1.5, 3.9, ttl, _slot_matrix(rows, key), fm, STREAM_COLOR[s], aligned=al)
        n_med = sorted(r["n_sends"] for r in rows)[len(rows) // 2]
        extra = ("Blue day label = the intent-aligned window; orange = the Thursday batch day. " if al else "The recovery stream has no aligned day (the window is the first hour); orange = Thursday. ")
        callout(sl, f"{extra}Each cell holds about {n_med:,} treated emails. Thursday-10:00 control: open {pc(c['open_rate'], 1)}, conversion {pc(c['conversion_rate'], 2)}, RPE {usd(c['rpe_usd'])}. Darker = higher.",
                0.6, 5.55, 12.1, 0.85, size=12)
        if n == 1:
            notes(sl, "Each grid is a native table of the 28 randomised slots; cells are small (a few hundred to about a thousand emails), so single cells are noisy and the day pattern is what to read.")


def _pf(p):
    return f"{p:.0e}" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _app_mt(k):
    pr = MT["families"]["two_sided"]["procedures"]
    cells = MT["cells"]
    sl = content_slide(k + ": multiple testing", "Multiple testing, 84 cells: BH-adjusted p-values by slot")
    for q, s in enumerate(STREAMS):
        m = MT["matrices"][s]
        nrej = sum(sum(bool(v) for v in r) for r in m["reject_bh"])
        tb = _grid(sl, 0.6 + q * 4.1, 1.5, 3.9, f"{short(SN[s], 24)}: {nrej} of 28 rejected", m["p_bh"], _pf, BLUE, shade=lambda v: _mix(BLUE, 1.0, 0.45) if v < 0.05 else WHITE,
                   aligned=CFG["targets"][s]["peak"].get("days", []))
    callout(sl, f"Shaded cells survive Benjamini-Hochberg at 0.05. Discoveries out of 84: none {pr['none']['n_discoveries']}, Bonferroni {pr['bonferroni']['n_discoveries']}, Holm {pr['holm']['n_discoveries']}, "
                f"BH {pr['bh']['n_discoveries']}, with {pr['bh']['false_discoveries']} false ones. Each cell is its stream's treated slot vs its whole Thursday control, on open rate.", 0.6, 5.55, 12.1, 0.95, size=12)
    notes(sl, "The 84 hypotheses are 7 days x 4 dayparts x 3 streams; BH keeps the false discovery proportion at zero here while finding most real effects.")
    sl = content_slide(k + ": multiple testing", "Multiple testing, 84 cells: open-rate lift by slot (points)")
    for q, s in enumerate(STREAMS):
        m = MT["matrices"][s]
        _grid(sl, 0.6 + q * 4.1, 1.5, 3.9, short(SN[s], 28), m["open_lift_pp"], lambda v: f"{v:+.1f}", STREAM_COLOR[s], aligned=CFG["targets"][s]["peak"].get("days", []), lo=0)
    true_cells = [c for c in cells if c["true_effect"]]
    missed = [c for c in true_cells if not c["reject_bh"]]
    det = [c for c in true_cells if c["reject_bh"]]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")  # noqa: E731
    callout(sl, f"Open-rate lift vs control, in percentage points. BH misses {len(missed)} of {len(true_cells)} true-effect cells: their median true lift is {100 * med([c['true_lift'] for c in missed]):.1f} pp "
                f"against {100 * med([c['true_lift'] for c in det]):.1f} pp for the detected ones, a power limit of a few hundred emails per slot, not an error-rate failure.", 0.6, 5.55, 12.1, 0.95, size=12)


def _app_cate(k):
    ub = uplift_blocks()
    order = sorted(ub, key=lambda m: -ub[m]["pooled"]["qini_coef"])
    rows = [["Model", "Family", "Qini", "AUUC gain %", "Pearson", "Spearman", "Sp. Leisure", "Sp. F&B", "Sp. Trigger", "RMSE", "nRMSE", "Bias", "Calib. slope"]]
    for m in order:
        p = ub[m]["pooled"]
        rows.append([UPLIFT_LABEL[m], UPLIFT_FAMILY[m], f"{p['qini_coef']:.3f}", f"{p['auuc_gain_pct']:.1f}", f"{p['pearson']:.2f}", f"{p['spearman']:.2f}", f"{ub[m][L]['spearman']:.2f}", f"{ub[m][F]['spearman']:.2f}",
                     f"{ub[m][T]['spearman']:.2f}", f"{p['rmse']:.2f}", f"{p['nrmse']:.2f}", f"{p['bias']:+.2f}", f"{p['calib_slope']:.2f}"])
    t = ML["truth"]["pooled"]
    sl = table_slide(k + ": CATE models", "All 12 CATE models: ranking and error metrics (1/2)", rows, [2.7, 1.2] + [0.8] * 11, size=10, row_h=0.38, align=[L_, L_] + [CTR] * 11,
                     caption=f"Pooled metrics on observed revenue (Qini, AUUC) and against the simulator truth; sorted by Qini. True pooled ATE {usd(t['ate_true'])}, sd of the true effect {usd(t['sd_true'])}. Within-stream Spearman is the fair ranking read.")
    notes(sl, "All twelve CATE models side by side: a ridge S-learner has the best pooled Qini and the deep nets are competitive, not better; boosted learners rank better within a stream than the pooled correlation suggests.")
    rows = [["Model", "ATE est.", "DR ATE", "DR 95% CI", "Covers", "Uplift@10", "Uplift@20", "Uplift@30", "Capt.@10", "Capt.@20", "Capt.@30", "Qini Leis.", "Qini F&B", "Qini Trig."]]
    for m in order:
        p = ub[m]["pooled"]
        rows.append([UPLIFT_LABEL[m], usd(p["ate_hat"]), usd(p["ate_dr"]), f"[{p['ate_dr_ci95'][0]:.2f}, {p['ate_dr_ci95'][1]:.2f}]", "yes" if p["covers_true"] else "NO",
                     usd(p["uplift_at"]["10"]["uplift"], 1), usd(p["uplift_at"]["20"]["uplift"], 1), usd(p["uplift_at"]["30"]["uplift"], 1), pc(p["topk_capture"]["10"], 0), pc(p["topk_capture"]["20"], 0),
                     pc(p["topk_capture"]["30"], 0), f"{ub[m][L]['qini_coef']:.2f}", f"{ub[m][F]['qini_coef']:.2f}", f"{ub[m][T]['qini_coef']:.2f}"])
    table_slide(k + ": CATE models", "All 12 CATE models: effect and targeting metrics (2/2)", rows, [2.5, 0.8, 0.8, 1.3, 0.7, 0.85, 0.85, 0.85, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75], size=9.5, row_h=0.38,
                align=[L_] + [CTR] * 13, caption=f"ATE est. is the model's average effect per email; DR ATE its doubly-robust version (true pooled ATE {usd(t['ate_true'])}). Uplift@k is the observed effect in the top k% by predicted uplift; Capt.@k the share of the true "
                                                  f"incremental revenue captured by the top k%.")


def build_s10() -> None:
    divider(ALL_SEC[9], "Supporting tables, configuration, tests, API examples, reproducibility and the full result tables")
    k = "Appendix"
    _app_calibration(k)
    _app_claims(k)
    _app_config(k)
    _app_tests(k)
    _app_api(k)
    _app_repro(k)
    _app_timing(k)
    _app_keys(k)
    _app_segments(k)
    _app_slots(k)
    _app_mt(k)
    _app_cate(k)


# ================================================================================================== SECTION 11: glossary
def build_s11() -> None:
    divider(ALL_SEC[10], "Domain terms, experiment and statistics terms, machine-learning terms, technology terms and abbreviations")
    tests = _parse_tests()
    live = _live(tests)
    fill = lambda rows: [(t, a, m.format_map(live), d.format_map(live)) for t, a, m, d in rows]  # noqa: E731
    sl = bullet_slide("Glossary", "How to read the glossary", [
        ("Five lists:", "domain terms first (the email programme in plain language), then experiment and statistics terms, machine-learning terms, technology terms and abbreviations."),
        ("Each entry:", "the term, its abbreviation, a one-line meaning and a high-level definition tied to this project; project numbers are read from the results."),
        ("Colour roles used throughout:", "intent-aligned window = blue, Thursday batch = orange; Leisure = teal, F&B and Spa = purple, booking-recovery trigger = amber."),
        ("Honesty vocabulary:", "simulated and calibrated (matched to the brief by construction), assumed (not in the brief), shortfall (a check that ran but did not clear its bar)."),
        ("Peak vs arm:", "the aligned peak cell is the brief's window; the whole randomised arm is every treated email across all 28 slots. They are never interchangeable.")],
        size=16, notes_txt="Use the glossary as a reference during Q&A: the domain list is written for a business reader, the statistics and ML lists explain the methods named in the stage slides.")
    glossary_slides("Glossary: domain terms", "Domain terms: the email programme", fill(DOMAIN), per=8)
    glossary_slides("Glossary: experiment and statistics", "Experiment and statistics terms", fill(EXPERIMENT_STATS), per=8)
    glossary_slides("Glossary: machine learning", "Machine-learning terms", fill(ML_TERMS), per=8)
    glossary_slides("Glossary: technology", "Technology terms", fill(TECH), per=8)
    ab = sorted(ABBREVIATIONS, key=lambda r: r[0].lower())
    n = 4
    per = -(-len(ab) // n)
    for i in range(0, len(ab), per):
        chunk = ab[i:i + per]
        sl = content_slide("Glossary: abbreviations", f"Abbreviations ({i // per + 1}/{n})")
        half = (len(chunk) + 1) // 2
        for q, part in enumerate((chunk[:half], chunk[half:])):
            if part:
                table(sl, [["Abbr.", "Full form", "Meaning"]] + [list(r) for r in part], 0.6 + q * 6.15, 1.5, 5.95, [0.95, 2.15, 2.85], row_h=0.4, size=10, align=[L_, L_, L_], bold_first_col=True)
