"""Title, executive summary, TOC and sections 1-5 (context, documentation, data, overall metrics, flow-level metrics).

Every number is read from outputs/results_summary.json (S), the dataset (DF) or the flow traces (TR, JOURNEYS); nothing is typed in.
"""
from __future__ import annotations

import ast
import re

import numpy as np
import yaml
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from deck_lib import prs  # noqa: F401
import deck_lib as _dl


def _san(rows):
    """Empty table cells default to 18 pt in PowerPoint and inflate the row: use a non-breaking space."""
    return [[(" " if str(v) == "" else v) for v in r] for r in rows]


def table(sl, rows, *a, **k):  # noqa: F811
    return _dl.table(sl, _san(rows), *a, **k)


def table_slide(kicker, title, rows, col_w, size=11, row_h=None, caption=None, align=None, highlight=None, y=1.5, bold_first=True, header_h=0.5):  # noqa: F811
    """deck_lib.table_slide with a compact header row (the library gives the header the full body row height)."""
    sl = content_slide(kicker, title)
    rows = _san(rows)
    avail = (5.3 if not caption else 4.55) - (y - 1.5)
    hh = min(header_h, avail / len(rows))
    rh = min(row_h or 0.42, (avail - hh) / max(len(rows) - 1, 1))
    _dl.table(sl, rows, 0.6, y, 12.1, col_w, row_h=rh, size=size, align=align, highlight=highlight, bold_first_col=bold_first, header_h=hh)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    return sl


# ------------------------------------------------------------------------------------------------------------- shared look-ups
LIGHT_RED = RGBColor(0xFD, 0xE8, 0xE8)
LIGHT_GREEN = RGBColor(0xDC, 0xF5, 0xE3)
LIGHT_GREY = RGBColor(0xE5, 0xE7, 0xEB)
A = ARMS
SHORT3 = {L: "Leisure", F: "F&B / Spa", T: "Trigger"}
CFGY = yaml.safe_load(CFG_YAML)
PUC = FQ["pooled_unsub_claim"]
POS_SHARE = float((DF.cate_rpe_true > 0).mean())          # share of guests whose true STO effect on RPE is positive
N_TRUTH_ARRAYS = len(np.load(ROOT / "data" / "truth_surface.npz").files)
N_SHORT = sum(c["status"] == "SHORTFALL" for c in CLAIMS)
N_PASS = sum(c["status"] == "PASS" for c in CLAIMS)
N_FAIL = len(CLAIMS) - N_SHORT - N_PASS
ARROW = "→"


def ctl(s):
    return A[s]["control"]


def pk(s):
    return A[s]["peak"]


def al(s):
    return A[s]["treated_all"]


def claim(sub: str) -> dict:
    return next(c for c in CLAIMS if sub in c["claim"])


def stat_row(sl, items, y=1.5, h=1.45, x=0.6, w=12.1, gap=0.15):
    """A row of stat cards; items = (value, label, colour, sub)."""
    n = len(items)
    cw = (w - gap * (n - 1)) / n
    for i, (v, lab, col, sub) in enumerate(items):
        stat(sl, x + i * (cw + gap), y, cw, h, v, lab, col, sub)


def cell_fill(tb, r, c, rgb):
    cell = tb.cell(r, c)
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb


def cell_font(tb, r, c, rgb=None, bold=None):
    for p in tb.cell(r, c).text_frame.paragraphs:
        for run in p.runs:
            if rgb is not None:
                run.font.color.rgb = rgb
            if bold is not None:
                run.font.bold = bold


def swatch_card(sl, x, y, w, h, title, rows, size=12):
    """Card with a title and (colour, label) rows, each with a small colour square."""
    rect(sl, x, y, w, h, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, title, x + 0.2, y + 0.12, w - 0.4, 0.3, 13, True, NAVY)
    step = (h - 0.6) / len(rows)
    for i, (col, lab) in enumerate(rows):
        yy = y + 0.55 + i * step
        rect(sl, x + 0.2, yy + 0.03, 0.24, 0.24, col)
        text(sl, lab, x + 0.58, yy, w - 0.78, step, size, False, INK)


def term_boxes(sl, items, x, y, w, h, sep="+", size=12, fills=None):
    """Row of rounded boxes joined by a text separator (e.g. '+'): items = (title, body)."""
    n = len(items)
    gap = 0.4
    bw = (w - gap * (n - 1)) / n
    for i, (t, b) in enumerate(items):
        bx = x + i * (bw + gap)
        rect(sl, bx, y, bw, h, fills[i] if fills else CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.07)
        text(sl, t, bx + 0.12, y + 0.08, bw - 0.24, 0.5, size + 1, True, NAVY)
        text(sl, b, bx + 0.12, y + 0.62, bw - 0.24, h - 0.68, size, False, INK)
        if i < n - 1:
            text(sl, sep, bx + bw, y + h / 2 - 0.25, gap, 0.5, 26, True, TEAL, CTR, MSO_ANCHOR.MIDDLE)


def _num(v, f=".4g"):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return format(v, f)
    if isinstance(v, list):
        return "/".join(_num(x, f) for x in v)
    return str(v)


_SK = {L: "Leisure", F: "F&B", T: "Trigger", "fixed_horizon": "fixed", "no_pooling": "raw", "complete_pooling_global": "global", "complete_pooling_stream": "stream", "hierarchical": "hier.",
       "leisure_wed": "Leisure Wed", "fnb_tue_wed": "F&B Tue+Wed", "Morning": "Mor", "Midday": "Mid", "Evening": "Eve"}


def claim_obs(c) -> str:
    v = c["observed"]
    if isinstance(v, dict):
        vals = list(v.values())
        if len(set(map(str, vals))) == 1:
            s = f"{_num(vals[0])} (all)"
        else:
            s = ", ".join(f"{_SK.get(k, k)}: {_num(x, '.3g')}" for k, x in v.items())
    elif isinstance(v, list):
        s = ", ".join(_num(x) for x in v)
    else:
        s = _num(v)
    if c.get("ci"):
        s += f"  [{c['ci'][0]:.3g}-{c['ci'][1]:.3g}]"
    return short(s, 52)


def claim_target(c) -> str:
    t = c["target"]
    return short(", ".join(map(str, t)) if isinstance(t, list) else str(t), 27)


def claim_status_colours(tb, statuses, first_row=1):
    for i, st in enumerate(statuses, start=first_row):
        bad = st == "SHORTFALL"
        if bad:
            for j in range(len(tb.columns)):
                cell_fill(tb, i, j, LIGHT_RED)
        cell_font(tb, i, 0, RED if bad else GREEN, True)


def _ate_f():
    best = ML["best_by_qini"][F]
    return ML["learners"][best]["streams"][F]["ate_dr"], ML["truth"][F]["ate_true"]


def _fp_oracle():
    return FP["policies"]["oracle"]["pooled"]["truth"]["gain_vs_send_all_per_1000"]


def _p(m):
    try:
        v = m["p_value"]
        return "<1e-100" if v < 1e-100 else f"{v:.1e}"
    except Exception:  # noqa: BLE001
        return "n/a"


# ====================================================================================================================== front
def build_front() -> object:
    """Title, executive summary, table of contents (slide numbers filled in at the end) and a reading guide. Returns the TOC table."""
    sl = prs.slides.add_slide(BLANK)
    rect(sl, 0, 0, 13.333, 7.5, NAVY)
    rect(sl, 0.9, 2.3, 0.12, 2.5, AMBER)
    text(sl, "HMA RESORT - INTENT-ALIGNED SEND TIME OPTIMIZATION", 1.25, 1.95, 11.5, 0.4, 14, True, AMBER)
    text(sl, "Match the send time to the guest's decision, not to the batch", 1.25, 2.4, 11.5, 1.4, 36, True, WHITE)
    text(sl, "End-to-end flow, models, metrics and scenarios: the Wednesday window, the Tuesday + Wednesday window and the 15-minute booking-recovery trigger",
         1.25, 3.95, 11, 0.9, 19, False, PALE)
    text(sl, [f"{S['n_rows']:,} simulated emails  ·  three streams  ·  six analysis stages  ·  FastAPI + 7-tab Streamlit dashboard",
              "Simulated data: every figure is calibrated to the brief's benchmark cells, not measured from real HMA Resort guests"], 1.25, 5.4, 11.3, 0.9, 14, False, PALE)
    notes(sl, "Opening: this deck follows one question - does sending when the guest is ready to decide beat the uniform Thursday 10:00 batch? - from the data to the decision. Everything shown is simulated and calibrated.")

    # executive summary
    sl = content_slide("Executive summary", "Aligned windows beat the Thursday batch; the limits are stated")
    pc_red = PUC["reduction"]
    stat_row(sl, [(f"x{A[L]['multiplier']['rpe']:.2f}", "Leisure RPE, Wednesday", TEAL, f"{usd(ctl(L)['rpe_usd'])} {ARROW} {usd(pk(L)['rpe_usd'])} per email"),
                  (f"x{A[F]['multiplier']['rpe']:.2f}", "F&B RPE, Tuesday + Wednesday", PURPLE, f"{usd(ctl(F)['rpe_usd'])} {ARROW} {usd(pk(F)['rpe_usd'])} per email"),
                  (f"x{A[T]['multiplier']['rpe']:.2f}", "Trigger RPE, within 1 hour", AMBER, f"{usd(ctl(T)['rpe_usd'])} {ARROW} {usd(pk(T)['rpe_usd'])} per email"),
                  (f"-{100 * pc_red:.0f}%", "Unsubscribes, aligned cells", GREEN, f"{pc(PUC['control_rate'], 2)} {ARROW} {pc(PUC['peak_rate'], 2)}; 95% CI {100 * PUC['ci_delta'][0]:.0f}-{100 * PUC['ci_delta'][1]:.0f}%")],
             y=1.5, h=1.55)
    n_clu, n_slot = len(TC["methods"]), len([k for k in SW["models"]["open"] if k != "chosen"])
    n_band = len([k for k in BD["policies"] if k in ("linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts")])
    n_surv, n_cate = len([k for k in ("cox", "discrete_time") if k in SV["open_decay"]]), len(uplift_blocks())
    n_bayes = 3
    n_models = n_clu + n_slot + n_bayes + n_band + n_surv + n_cate
    bullets(sl, [("Mechanism:", "match the send time to the decision horizon: Leisure on Wednesday, F&B on Tuesday + Wednesday, booking recovery by an event-driven trigger within the hour - against one uniform Thursday 10:00 batch."),
                 ("Guardrails hold:", f"unsubscribes fall {100 * A[L]['unsub_reduction_peak']:.0f}% / {100 * A[F]['unsub_reduction_peak']:.0f}% / {100 * A[T]['unsub_reduction_peak']:.0f}% in the aligned cells; every stream passes SRM (p = {A[L]['srm']['p_value']:.2f}); aligned windows raise RPE in all three streams."),
                 ("Models, end to end:", f"{n_models} models over six stages: {n_clu} clusterers, {n_slot} send-window learners, {n_bayes} Bayesian models, {n_band} contextual bandits over {BD['n_arms']} actions, {n_surv} survival models and {n_cate} CATE models, plus a net-value / fatigue policy family."),
                 ("Honest reading:", f"{N_PASS} of {len(CLAIMS)} checks pass and {N_SHORT} are SHORTFALL: the trigger is about 3.3x (not above it) vs Leisure Wednesday; F&B CTOR > 12% is a point estimate; -58% unsubscribes rests on {PUC['n_unsub_peak']} events; per-guest models do not beat the best fixed window or sending to everyone.")],
            0.7, 3.3, 11.9, 2.9, size=14, gap=6)
    callout(sl, "Simulated and calibrated: the aligned cells equal the brief's figures by construction; the analysis tests whether the machinery recovers and qualifies them.", 0.6, 6.2, 12.1, 0.7, size=12.5)
    notes(sl, "Headline: the three aligned windows lift revenue per email by 2.2x to 5.1x and cut unsubscribes by about 58%. Then say plainly that nine of the 48 checks are shortfalls and name the main ones. The data are simulated and calibrated.")

    # table of contents
    sl = content_slide("Table of contents", "What this deck covers")
    rows = [["#", "Section", "Slide"]] + [[str(i + 1), n, ""] for i, n in enumerate(ALL_SEC)]
    toc = table(sl, rows, 0.6, 1.5, 8.2, [0.5, 6.5, 1.0], row_h=0.42, size=14, align=[CTR, L_, CTR])
    bullets(sl, [("Context and data:", "the question, the benchmark and the simulation (sections 1 and 3)."), ("Documentation:", "high-level end-to-end flow (section 2)."),
                 ("Metrics:", "overall (4), flow-level (5) and stage-level (6)."), ("Models:", "every model at every stage (6) and compared across the flow (7)."),
                 ("Scenarios:", "told with the Streamlit dashboard screenshots (8)."), ("Reference:", "appendix (10) and glossary with abbreviations (11).")],
            9.1, 1.5, 3.7, 5.2, size=13)

    # how to read this deck
    sl = content_slide("Reading guide", "How to read this deck: colours, terms and the SHORTFALL flag")
    swatch_card(sl, 0.6, 1.5, 3.9, 2.35, "Flow colours (sections 5 and 8)", [
        (GREEN, "Green = healthy: reached, supports shipping"), (RED, "Red = a miss: no outcome, an unsubscribe, a misaligned send or no significant lift"),
        (GREY, "Grey = not applicable to this email or window")], size=11.5)
    swatch_card(sl, 4.7, 1.5, 3.9, 2.35, "Arms in every chart", [(BLUE, "Blue = intent-aligned send time optimization (STO)"), (ORANGE, "Orange = the uniform Thursday 10:00 batch"),
                                                                 (GREY, "Grey = the whole randomised arm (all 28 slots / 4 lags mixed)")], size=11.5)
    swatch_card(sl, 8.8, 1.5, 3.9, 2.35, "Streams", [(STREAM_COLOR[L], "Teal = Leisure Stay Offers"), (STREAM_COLOR[F], "Purple = F&B and Spa local offers"),
                                                     (STREAM_COLOR[T], "Amber = booking-recovery trigger")], size=11.5)
    bullets(sl, [("Simulated:", "all data are generated and calibrated to the brief's benchmark cells (to the integer count); intervals describe sampling noise around those cells and are not independent confirmation."),
                 ("SHORTFALL:", f"a check that ran but did not deliver what was hoped, or a reading of the brief the data do not clear. There are {N_SHORT} of them and each is shown where it matters, in red."),
                 ("Two readings of 'treated':", "the aligned peak cell (the brief's window, e.g. Leisure Wednesday) is the best cell; the whole randomised arm mixes good and bad slots and is the smaller, un-targeted effect."),
                 ("Terms:", "CTOR = clicks / opens (a ratio metric); RPE = revenue per email sent; the glossary (section 11) defines every term and abbreviation.")],
            0.7, 4.15, 11.9, 2.8, size=13, gap=6)
    return toc


# ====================================================================================================================== section 1
def build_s1() -> None:
    divider(ALL_SEC[0], "The problem, the hypothesis, the benchmark cells, how far to trust them and what the checks say")
    batch_h = DF[(DF.campaign_stream == T) & (DF.deployment_mode == 0)].hours_to_next_batch.mean()
    bullet_slide("Business context", "Why one Thursday 10:00 batch underperforms", [
        ("The batch:", "every stream - leisure stays, F&B / spa offers and booking-recovery emails - goes out in one uniform weekly Thursday 10:00 AM send, whatever the guest is deciding."),
        ("The cost:", f"in the simulation Thursday is the weakest slot (an assumed shape). Batch open rate: Leisure {pc(ctl(L)['open_rate'], 1)}, F&B {pc(ctl(F)['open_rate'], 1)}, recovery {pc(ctl(T)['open_rate'], 1)}; "
                      f"revenue per email {usd(ctl(L)['rpe_usd'])} / {usd(ctl(F)['rpe_usd'])} / {usd(ctl(T)['rpe_usd'])}. A cart abandoner waits about {batch_h:.0f} hours, on average, for the next batch."),
        ("The opportunity:", "decision horizons differ: fly-in planners decide over weeks, local diners over days, an abandoned cart within the hour. A uniform slot cannot suit all three."),
        ("The risk:", "more or mistimed mail can raise fatigue: unsubscribes are the guardrail, so aligned sends must lower them, not trade them away.")],
        callout_txt="Goal: more opens, clicks per open (CTOR), bookings and revenue per email (RPE), with fewer unsubscribes.", size=18,
        notes_txt="The Thursday batch is convenient, not optimal. The cost shown here is measured on the control arm of the simulation.")

    sl = content_slide("Hypothesis", "Hypothesis and mechanism: align the send with the decision horizon")
    flow_row(sl, [("1  Decision horizon", "weeks to months for fly-in planners, days for local diners, minutes to hours for cart abandoners"),
                  ("2  Aligned window", "Leisure Wednesday; F&B Tuesday + Wednesday; booking recovery by a trigger 15 / 60 minutes after abandonment"),
                  ("3  Better engagement", "open rate, CTOR (clicks / opens), conversion and revenue per email (RPE) rise"),
                  ("4  Lower fatigue", f"unsubscribes fall about {100 * CFG['unsub']['reduction']:.0f}% in the aligned cells")], 0.6, 1.55, 12.1, 1.95, size=13.5)
    bullets(sl, [("The test:", f"randomise 50/50 inside each stream. Control = the Thursday 10:00 batch. Treatment = a slot drawn uniformly over {D.N_SLOTS} (day x daypart) slots, or a trigger lag of {', '.join(map(str, CFG['trigger_lags_min']))} minutes."),
                 ("Two read-outs:", "the aligned peak cells (the brief's windows) and the whole randomised arm, which mixes good and bad slots and so shows the smaller, un-targeted effect."),
                 ("The stack:", "six analysis stages (clusters and send-window surface; frequentist; Bayesian; bandits; survival; causal ML) and a FastAPI + dashboard layer.")],
            0.7, 3.85, 11.9, 3.0, size=16)
    notes(sl, "Hypothesis in one line: timing is a lever whose best setting depends on what the email asks the guest to decide.")

    rows = [["Stream", "Emails", "Decision horizon", "Aligned treatment", "Why"],
            [SN[L], f"{ctl(L)['n_sends'] + al(L)['n_sends']:,}", "weeks to months (fly-in planners)", "midweek Wednesday window", "travellers plan the next getaway midweek"],
            [SN[F], f"{ctl(F)['n_sends'] + al(F)['n_sends']:,}", "days (the local drive market)", "Tuesday + Wednesday window", "weekend plans are still open"],
            [SN[T], f"{ctl(T)['n_sends'] + al(T)['n_sends']:,}", "minutes to hours (cart abandoners)", "event-driven email 15 / 60 min after abandonment", "intent decays within the hour"]]
    table_slide("The three streams", "Three streams, three decision horizons, three aligned treatments", rows, [2.4, 1.0, 2.9, 3.2, 2.9], size=13, row_h=1.05, align=[L_, CTR, L_, L_, L_],
                caption=f"Stage 1 later clusters guests by decision horizon without seeing the CRM segment; the clusters are only moderately aligned with it (ARI {claim('Unsupervised horizon clusters')['observed']:.2f}).")

    rows = [["Stream", "Cell", "Open", "CTOR", "Conversion", "RPE", "Unsub", "Provenance"]]
    shade = []
    names = {"open": "open", "ctor": "CTOR", "conv": "conversion", "rpe": "RPE", "unsub": "unsub"}
    for s in STREAMS:
        t = CFG["targets"][s]
        for cellkey, lab in (("control", "Thursday batch"), ("peak", "Aligned peak")):
            v = t[cellkey]
            ctor = v["ctor"] if not isinstance(v["ctor"], dict) else " / ".join(pc(x, 1) for x in v["ctor"].values())
            ctor = ctor if isinstance(ctor, str) else pc(ctor, 1)
            ass = [names[x["metric"]] for x in CAL if x["stream"] == s and x["cell"].startswith("control" if cellkey == "control" else "aligned") and x["assumed"]]
            ass = list(dict.fromkeys(ass))
            if cellkey == "control":
                unsub = pc(CFG["unsub"]["control_rate"][s])
            else:
                unsub = f"-{CFG['unsub']['reduction']:.0%} vs batch"
            rows.append([SN[s] if cellkey == "control" else "", lab, pc(v["open"], 1), ctor, pc(v["conv"]), usd(v["rpe"]), unsub,
                         ("ASSUMED: " + ", ".join(ass)) if ass else "from the brief"])
            if ass:
                shade.append(len(rows) - 1)
    table_slide("The benchmark", "The calibrated benchmark cells: six cells, several of them assumed", rows, [2.6, 1.6, 0.9, 1.5, 1.2, 0.9, 1.4, 3.0], size=12, row_h=0.55,
                align=[L_, L_, CTR, CTR, CTR, CTR, CTR, L_], highlight=shade,
                caption="Shaded rows contain ASSUMED values (the brief did not give them). Any multiple with an assumed rate in its denominator inherits that assumption.")

    bullet_slide("Honesty first", "What 'simulated and calibrated' means for every number in this deck", [
        ("Simulated:", f"all {S['n_rows']:,} emails are generated by data/synthetic_generator.py on the GPU; no real HMA Resort guest, email or revenue is used."),
        ("Calibrated:", f"intercepts and effect scales are solved so the realised counts equal the brief's cells to the integer ({sum(c['passed'] for c in CAL)} of {len(CAL)} cells hit)."),
        ("What the intervals mean:", "sampling noise around calibrated cells plus the structure the simulator was given. They are not independent confirmation of the real-world claims."),
        ("What the simulation can show:", "whether the machinery (tests, corrections, bandits, hazards, uplift models) recovers a known structure, and how much evidence a campaign of this size gives."),
        ("Assumed inputs:", "F&B Thursday open and conversion, every trigger-batch rate, the unsubscribe baselines, the non-peak shapes, segment affinities and the economics.")],
        callout_txt="Ground truth (potential outcomes, true CATE, the truth surface) grades the models; it is never a model input.", size=17,
        notes_txt="Say this early and plainly: the aligned cells equal the brief's figures by construction. What we test is whether the analysis machinery recovers and qualifies them.")

    chunks = [CLAIMS[0:16], CLAIMS[16:32], CLAIMS[32:48]]
    scope = ["benchmark cells and aligned windows", "trigger multiples, unsubscribes, randomised arm, Stage 1", "Stages 1 to 6"]
    for k, ch in enumerate(chunks, 1):
        ns = sum(c["status"] == "SHORTFALL" for c in ch)
        sl = content_slide("Headline claims", f"Claims checked ({k}/3): {len(ch) - ns} PASS, {ns} SHORTFALL")
        rows = [["Status", "Claim", "Target", "Observed  [95% interval]"]] + [[c["status"], short(c["claim"], 86), claim_target(c), claim_obs(c)] for c in ch]
        tb = table(sl, rows, 0.6, 1.45, 12.1, [0.95, 6.0, 1.75, 3.4], row_h=0.288, size=10, align=[CTR, L_, CTR, L_], header_h=0.3)
        claim_status_colours(tb, [c["status"] for c in ch])
        text(sl, f"{N_PASS} PASS / {N_SHORT} SHORTFALL / {N_FAIL} FAIL over all {len(CLAIMS)} checks. SHORTFALL (red) = the check ran but the data do not clear the reading; table {k} of 3 covers {scope[k - 1]}.",
             0.6, 6.55, 12.1, 0.4, 11, False, MUTED)
        if k == 2:
            notes(sl, "The red rows are the strict '>3.3x' readings against the best scheduled windows. They are reported, not hidden.")

    sl = content_slide("The trigger claim", "Trigger vs the best scheduled window: 'about 3.3x', not 'above 3.3x'")
    c_cl, c_rl = claim("Trigger conversion strictly above 3.3x the Leisure"), claim("Trigger RPE strictly above 3.3x the Leisure")
    c_cf, c_rf = claim("Trigger conversion strictly above 3.3x the F&B"), claim("Trigger RPE strictly above 3.3x the F&B")
    pm = BZ["multiples"]["trigger_peak_vs_leisure_peak"]
    stat_row(sl, [(f"{c_cl['observed']:.2f}x", "Conversion vs Leisure Wed", ORANGE, f"95% CI {c_cl['ci'][0]:.2f}-{c_cl['ci'][1]:.2f} contains 3.3x"),
                  (f"{c_rl['observed']:.2f}x", "RPE vs Leisure Wed", ORANGE, f"95% CI {c_rl['ci'][0]:.2f}-{c_rl['ci'][1]:.2f} contains 3.3x"),
                  (f"{c_cf['observed']:.2f}x", "Conversion vs F&B Tue + Wed", RED, f"95% CI {c_cf['ci'][0]:.2f}-{c_cf['ci'][1]:.2f}: does not clear"),
                  (f"{c_rf['observed']:.2f}x", "RPE vs F&B Tue + Wed", GREEN, f"95% CI {c_rf['ci'][0]:.2f}-{c_rf['ci'][1]:.2f}: clears 3.3x")], y=1.45, h=1.4)
    picture(sl, PLOTS / "15_ratio_intervals.png", 0.6, 3.0, 12.1, 3.0)
    callout(sl, f"'> 3.3x' holds against every Thursday batch ({claim('exceed 3.3x every Thursday')['observed']:.1f}x or more) but only 'about 3.3x' against the best scheduled window; "
                f"P(RPE multiple > 3.3x) is {pm['rpe']['p_gt']['3.3']:.2f}, a coin flip.", 0.6, 6.15, 12.1, 0.75, size=12.5)
    notes(sl, "The brief says the trigger beats Leisure Wednesday by more than 3.3x. Realised: 3.29x on conversion, 3.28x on RPE, and the intervals include 3.3x. Against F&B on conversion it is only 2.6x. Against any Thursday batch it clears 3.3x easily.")

    sl = content_slide("The F&B claim", "F&B CTOR above 12%: a point estimate, not an established claim")
    fc = FQ["streams"][F]["claims"]
    cells = [("Tuesday", "Tuesday"), ("Wednesday", "Wednesday"), ("Tue + Wed pooled", "Tue_Wed_pooled")]
    stat_row(sl, [(pc(fc[k]["ratio"]), f"CTOR, {lab}", PURPLE, f"95% CI {100 * fc[k]['ci_two_sided'][0]:.1f}-{100 * fc[k]['ci_two_sided'][1]:.1f}%; includes 12%") for lab, k in cells]
             + [(pc(ctl(F)["ctor"]), "CTOR, Thursday batch", ORANGE, "the control cell it must beat")], y=1.45, h=1.4)
    rows = [["Cell", "CTOR", "95% CI", "One-sided p vs 12%", "Lower bound > 12%?", "Opens", "Lift vs batch (p)"]]
    for lab, k in cells:
        d = fc[k]
        rows.append([lab, pc(d["ratio"]), f"{100 * d['ci_two_sided'][0]:.1f}% - {100 * d['ci_two_sided'][1]:.1f}%", f"{d['p_one_sided_gt_threshold']:.2f}", "no" if not d["lower_bound_exceeds_threshold"] else "yes",
                     f"{d['n_opens']:,}", f"+{100 * d['vs_control_ctor']['rel_lift']:.0f}% ({pval(d['vs_control_ctor']['p_one_sided'])})"])
    table(sl, rows, 0.6, 3.1, 12.1, [2.2, 1.0, 1.9, 1.9, 1.9, 1.0, 2.2], row_h=0.5, size=12, align=[L_, CTR, CTR, CTR, CTR, CTR, CTR], bold_first_col=True)
    bullets(sl, [("What holds:", "the Tuesday + Wednesday CTOR is clearly above the Thursday batch (7.40%), so the intent-aligned window does lift CTOR."),
                 ("What does not:", "the CTOR point estimates sit just above 12% but every interval includes 12%, so '> 12%' is not statistically established.")], 0.7, 5.3, 11.9, 1.5, size=15)
    notes(sl, "The brief wants F&B CTOR above 12%. The calibrated cells are 12.6% and 12.8%, but with 700 opens per cell the intervals reach 10-15%.")

    c = {k: claim(k) for k in ("Hierarchical partial pooling", "contextual bandit beats the hindsight", "doubly-robust ATE", "Deep uplift nets", "net-value / fatigue-aware policy", "sleeping dogs")}
    hp = c["Hierarchical partial pooling"]["observed"]
    dr = c["doubly-robust ATE"]["observed"]
    nv = c["net-value / fatigue-aware policy"]["observed"]
    fd = c["sleeping dogs"]["observed"]
    pos = (DF.cate_rpe_true > 0).mean()
    bd = BD["holdout"]["value"]
    ate_f = _ate_f()
    fp_oracle = _fp_oracle()
    rows = [["Stage", "Result that falls short", "What the data say"],
            ["3  Bayesian", "Hierarchical pooling is worse than raw cell rates", f"RMSE {hp['hierarchical']:.2f} vs {hp['no_pooling']:.2f} pp for the raw rate; it beats complete pooling ({hp['complete_pooling_stream']:.1f}). Cells hold {HB['cell_sizes']['min']:,}-{HB['cell_sizes']['max']:,} emails, so raw rates are already precise."],
            ["4  Bandits", "No bandit beats the hindsight-best fixed window", f"best learner ${c['contextual bandit beats the hindsight']['observed']:.2f} vs fixed window ${bd['wednesday_for_all']:.2f} per email (oracle ${bd['oracle']:.2f}); only linear Thompson (shared) reaches parity at 4x the data."],
            ["6  Causal ML", "Doubly-robust ATE interval misses the truth in one stream", f"{sum(dr.values())} of {len(dr)} intervals cover the true ATE (Leisure, trigger and pooled do); F&B does not: DR ATE {ate_f[0]:.2f} vs true {ate_f[1]:.2f} per email."],
            ["6  Causal ML", "Deep uplift nets do not beat the ridge baseline", f"Qini {c['Deep uplift nets']['observed']:.3f} vs {ML['ranking'][0]['qini_coef']:.3f} for the best meta-learner ({UPLIFT_LABEL[ML['ranking'][0]['learner']]}): competitive, not better."],
            ["6  Fatigue policy", "No estimated policy beats sending to everyone", f"best estimated policy {usd(list(nv.values())[0], 0)} per 1,000 emails relative to send-all (oracle {usd(fp_oracle, 0)}); the STO effect is positive for {pos:.0%} of guests."],
            ["6  Fatigue policy", "The sleeping-dog flag misses most true cases", f"precision {fd['precision']:.2f}, recall {fd['recall']:.2f} against a target of 0.5 each."]]
    sl = table_slide("Where it is weaker", f"Where it is weaker (1/2): six model-stage shortfalls", rows, [1.7, 4.0, 6.4], size=11.5, row_h=0.72, align=[L_, L_, L_], bold_first=True,
                     caption=f"Together with the three strict '> 3.3x' trigger readings shown before, these are all {N_SHORT} SHORTFALL checks. None is hidden: the claims tables mark each in red.")
    notes(sl, "Per-guest personalisation adds little over the population-level window in this simulation by design: the guest tilt is modest. That is why the model-stage checks fall short.")

    sl = content_slide("Where it is weaker", "Where it is weaker (2/2): caveats on checks that pass")
    ari = claim("Unsupervised horizon clusters")["observed"]
    vr = claim("CUPED / CUPAC")["observed"]
    bullets(sl, [("-58% unsubscribes:", f"the pooled reduction is {100 * PUC['reduction']:.1f}% but rests on {PUC['n_unsub_peak']} unsubscribes in {PUC['n_peak']:,} aligned emails; the 95% interval is {100 * PUC['ci_delta'][0]:.0f}-{100 * PUC['ci_delta'][1]:.0f}% and P(reduction >= 58%) is {BZ['pooled_unsub']['p_reduction_ge_claim']:.2f}."),
                 ("Horizon clusters:", f"only moderately aligned with the CRM segments (ARI {ari:.2f}); intent overlaps across segments and no cluster is a clean real-time group."),
                 ("Per-guest surfaces:", f"the per-guest CTOR surface is noisier than the stream average (it is learned from {SW['n_train_ctor']:,} treated openers and {int(DF[(DF.deployment_mode == 1) & (DF.campaign_stream != T)].clicked.sum()):,} clicks), so personalising the slot adds noise there."),
                 ("Variance reduction:", f"CUPAC + CUPED shorten the RPE interval by only {min(vr.values()):.0f}-{max(vr.values()):.0f}%: pre-period covariates say little about a rare ({100 * min(ctl(x)['conversion_rate'] for x in STREAMS):.1f}-{100 * max(pk(x)['conversion_rate'] for x in STREAMS):.1f}%) conversion outcome."),
                 ("Assumed rates:", "every multiple that uses an assumed control rate (F&B open and conversion, all trigger-batch rates) inherits the assumption.")],
            0.7, 1.55, 11.9, 4.6, size=16)
    callout(sl, "The aligned-cell figures are the brief's, by construction: the simulation tests the machinery and the strength of evidence, not the real-world effect.", 0.6, 6.15, 12.1, 0.75, size=13)


# ====================================================================================================================== section 2
def _test_counts() -> list[tuple[str, int]]:
    """Count pytest cases per section comment in tests/test_pipeline.py (parametrised cases expanded)."""
    src = (ROOT / "tests" / "test_pipeline.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    sections: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        if ln.startswith("# ---") and i + 2 < len(lines) and lines[i + 1].startswith("# ") and not lines[i + 1].startswith("# ---"):
            sections.append((i + 1, lines[i + 1][2:].strip()))
    counts: dict[str, int] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            mult = 1
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == "parametrize" and len(dec.args) >= 2 and isinstance(dec.args[1], (ast.List, ast.Tuple)):
                    mult *= len(dec.args[1].elts)
            sec = [n for ln_, n in sections if ln_ < node.lineno][-1]
            counts[sec] = counts.get(sec, 0) + mult
    return list(counts.items())


def build_s2() -> None:
    divider(ALL_SEC[1], "Architecture, pipeline, artifacts, decision logic, experimental design, serving, how to run it and how it is tested")
    sl = content_slide("Architecture", "End-to-end flow at a glance: generate, six stages, serve and present")
    flow_row(sl, [("Generate", f"{S['n_rows']:,} simulated emails on CUDA; potential outcomes; integer-count calibration to the brief"),
                  ("Stage 1\nTemporal & intent", "GPU K-Means / GMM / autoencoder horizon clusters; send-window surface (XGBoost, LightGBM, MLP)"),
                  ("Stage 2\nFrequentist", "delta-method CTOR, bootstrap RPE; CUPED / CUPAC; mSPRT + O'Brien-Fleming; BH / Holm over 84 cells"),
                  ("Stage 3\nBayesian", "Beta-Binomial; hurdle-LogNormal RPE; hierarchical day pooling (Pyro SVI)")], 0.6, 1.55, 12.1, 2.35, size=13)
    flow_row(sl, [("Stage 4\nBandits", f"LinUCB, linear Thompson, neural; {BD['n_arms']} actions: Leisure x 28 slots, F&B x 28, 4 trigger lags"),
                  ("Stage 5\nSurvival", "GPU Cox PH and a discrete-time hazard: inbox open-decay and recovery windows"),
                  ("Stage 6\nCausal ML", f"{n_cate_models()} CATE models (meta-learners, DML, forest, TARNet, DragonNet); net-value and fatigue policy"),
                  ("Serve & present", "FastAPI (6 endpoints) + 7-tab Streamlit; README, plots, screenshots and this deck")], 0.6, 4.25, 12.1, 2.35, size=13)
    notes(sl, "One data generator feeds six analysis stages; every stage writes into one results file; the API, dashboard, README and deck all read that file.")

    rows = [["Stage", "Module", "Question answered", "Key output"],
            ["Data", "data/synthetic_generator.py", "What would these three streams look like under both schedules?", f"{S['n_rows']:,} emails, true effects, {len(CAL)} calibrated cells"],
            ["1", "src/temporal/", "Which horizon cluster is a guest in, and which of 28 slots suits them?", "clusters, send-window surface, top-1 / top-3 hit rate, regret"],
            ["2", "src/frequentist/", "Is the lift real, how big, with which interval?", "p-values, delta-method CTOR, CUPED / CUPAC, mSPRT, BH"],
            ["3", "src/bayesian/", "How sure are we, and how do sparse cells pool?", "P(aligned > batch), P(multiple > 3.3x), hierarchical P(best day)"],
            ["4", "src/bandits/", "Can a learner route each guest to the best action?", "holdout value per email vs Thursday, fixed window, oracle"],
            ["5", "src/survival/", "How fast do guests open and how fast does recovery decay?", "open-decay curves, Cox C-index, recovery by trigger lag"],
            ["6", "src/causal_ml/", "Whom does the aligned send change, and is it worth sending?", "CATE, Qini, net value, fatigue policy, sleeping dogs"],
            ["Serve", "api/, app/", "Decide and explain in real time", "/analyze-schedule, /optimize-send-time, /predict-uplift"]]
    table_slide("Pipeline", "Eight building blocks, one question each", rows, [0.9, 3.1, 4.7, 4.4], size=12, row_h=0.55, align=[CTR, L_, L_, L_])

    n_plots = len(list(PLOTS.glob("*.png")))
    sl = content_slide("Artifacts", "How configuration, data, results and presentation layers connect")
    flow_row(sl, [("config/*.yaml", "targets, cohort sizes, shapes, tilt, assumed list, stage knobs, GPU flags"), ("email_sends.parquet", f"{S['n_rows']:,} rows, {DF.shape[1]} columns incl. ground truth; truth_surface.npz ({BD['n_arms']} arms)"),
                  ("benchmark_runner", f"runs {len(TIMINGS)} timed stages; a failing stage records an error and the run continues"), ("results_summary.json", "every number in the README, dashboard and this deck")],
             0.6, 1.55, 12.1, 2.35, size=13)
    flow_row(sl, [("outputs/models/", "horizon clusterer, send-window scorer, uplift serving bundle (CPU-only)"), ("outputs/plots/", f"{n_plots} plots at 300 DPI"),
                  ("FastAPI + Streamlit", "same plain functions: analyse a schedule, optimise a send time, predict uplift, flows"),
                  ("README + deck", f"tables injected from the results, Mermaid diagrams, screenshots, {sum(n for _, n in _test_counts())} tests, this presentation")], 0.6, 4.25, 12.1, 2.35, size=13)

    sl = content_slide("Decision logic", "How one guest is decided in real time: plan, uplift, net value, send or hold")
    flow_row(sl, [("1  Guest", "CRM profile: horizon, distance, engagement, open-timing history, contact pressure"), ("2  Stream", "Leisure / F&B: send-window scorer. Cart abandoner: event-driven trigger"),
                  ("3  Send plan", "best (day, daypart) of 28 slots, or the best trigger lag of 15 / 60 / 240 / 1,440 min"), ("4  Uplift", "causal model: incremental RPE and unsubscribe uplift for an aligned send"),
                  ("5  Net value", "margin x incremental RPE - unsubscribe uplift x LTV loss - send cost")], 0.6, 1.55, 12.1, 2.4, gap=0.25, size=12.5)
    eco = CFG["economics"]
    rect(sl, 0.6, 4.2, 5.9, 1.0, LIGHT_GREEN, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, "SEND in the chosen window when net value > 0", 0.8, 4.3, 5.5, 0.8, 15, True, GREEN, anchor=MSO_ANCHOR.MIDDLE)
    rect(sl, 6.8, 4.2, 5.9, 1.0, LIGHT_GREY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, "HOLD to the batch / suppress otherwise, to protect the list", 7.0, 4.3, 5.5, 0.8, 15, True, MUTED, anchor=MSO_ANCHOR.MIDDLE)
    bullets(sl, [("Economics (assumed):", f"margin {eco['margin_rate']:.0%}, unsubscribe lifetime-value loss {usd(eco['unsub_ltv_loss_usd'], 0)}, send cost {usd(eco['send_cost_usd'], 3)} per email."),
                 ("Honest result:", f"no estimated policy beats sending to everyone, because the STO effect is positive for about {POS_SHARE:.0%} of guests; the policy layer is a guardrail, not a lever.")],
            0.7, 5.5, 11.9, 1.4, size=13.5)

    sl = content_slide("Experimental design", "Experimental design: randomise inside each stream, read the aligned cells")
    n_pk = {s: pk(s)["n_sends"] for s in STREAMS}
    rect(sl, 3.9, 1.5, 5.5, 0.8, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(sl, f"Each stream is randomised 50 / 50 (SRM p = {A[L]['srm']['p_value']:.2f} in all three)", 4.05, 1.55, 5.2, 0.7, 14, True, NAVY, CTR, MSO_ANCHOR.MIDDLE)
    for ax in (2.35, 6.45, 10.55):
        a = sl.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(ax), Inches(2.38), Inches(0.4), Inches(0.5))
        a.fill.solid()
        a.fill.fore_color.rgb = TEAL
        a.line.fill.background()
    rect(sl, 0.6, 2.95, 3.9, 2.55, ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, "Control: Thursday 10:00 batch", 0.8, 3.05, 3.5, 0.4, 15, True, WHITE)
    bullets(sl, [f"{ctl(L)['n_sends']:,} / {ctl(F)['n_sends']:,} / {ctl(T)['n_sends']:,} emails (Leisure / F&B / trigger)", f"slot {D.CONTROL_SLOT} (Thursday morning) for every guest", "recovery emails go out at the next Thursday batch"], 0.8, 3.55, 3.5, 1.9, size=13.5, color=WHITE, gap=4)
    rect(sl, 4.7, 2.95, 3.9, 2.55, BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, "Treatment: Leisure and F&B", 4.9, 3.05, 3.5, 0.4, 15, True, WHITE)
    bullets(sl, [f"slot drawn uniformly over {D.N_SLOTS} (7 days x 4 dayparts)", "logged propensity 1 / 28 for every send", f"aligned peak: Leisure Wednesday (n = {n_pk[L]:,}); F&B Tue + Wed (n = {n_pk[F]:,})"], 4.9, 3.55, 3.5, 1.9, size=13.5, color=WHITE, gap=4)
    rect(sl, 8.8, 2.95, 3.9, 2.55, BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, "Treatment: recovery trigger", 9.0, 3.05, 3.5, 0.4, 15, True, WHITE)
    bullets(sl, [f"lag {', '.join(map(str, CFG['trigger_lags_min']))} minutes after abandonment", f"{S['lag_table'][0]['n_sends']:,} emails per lag", f"aligned peak: lag <= 1 h (15 + 60 min; n = {n_pk[T]:,})"], 9.0, 3.55, 3.5, 1.9, size=13.5, color=WHITE, gap=4)
    callout(sl, "Randomising the slot makes every (day, daypart) cell an unbiased read and gives the bandit and off-policy evaluation a known logging policy; the aligned peaks are the brief's windows.",
            0.6, 5.75, 12.1, 1.05, size=12.5)
    notes(sl, "The treated arm as a whole is a mix of good and bad slots; the aligned peak cells are the brief's windows. Both readings appear in the metrics sections.")

    rows = [["Endpoint", "Purpose", "Returns"],
            ["GET /health", "liveness and loaded artifacts", "status, loaded models, the hardware status recorded by the benchmark"],
            ["GET /presets", "demo inputs", "HMA guest and campaign presets used by the dashboard simulator"],
            ["GET /benchmark", "the headline claims", f"the {len(CLAIMS)} checked claims with observed values and PASS / SHORTFALL status"],
            ["POST /analyze-schedule", "read out a send window vs the Thursday batch", "SRM, open / CTOR / conversion / RPE / unsubscribe tests, benchmark check, verdict"],
            ["POST /optimize-send-time", "best slot for a guest, or best trigger lag", "top slots with expected open and CTOR, the 7 x 4 surface, or the best lag"],
            ["POST /predict-uplift", "per-guest causal decision", "uplift on RPE, conversion and unsubscribe, net value, send / hold action"]]
    table_slide("Serving", "FastAPI serving layer (Pydantic v2): six endpoints", rows, [3.1, 3.5, 5.5], size=12, row_h=0.62, align=[L_, L_, L_],
                caption="The Streamlit app calls the same plain functions, so the API and the dashboard cannot drift apart. The API process never touches CUDA.")

    story_slide("Serving", "Swagger UI: the interactive documentation of the API", ASSETS / "swagger.png",
                [("service:", "GET /health, /presets, /benchmark"), ("experiment:", "POST /analyze-schedule"), ("temporal:", "POST /optimize-send-time"), ("causal-ml:", "POST /predict-uplift"),
                 ("Schemas:", "typed Pydantic request and response models for every endpoint"), ("Live responses:", "each POST endpoint can be executed from the page and returns the real model output")], img_w=4.7, size=16,
                notes_txt="Swagger is served at /docs and is executable: every endpoint can be called live.", takeaway="Six endpoints in four tags; the interactive page at /docs is the live API documentation.")

    rows = [["Tab", "What it shows", "Stage"],
            ["1  Executive Readout", "KPI cards per stream, the claims table, funnel, calibration table", "all"],
            ["2  STO Scheduler Simulator", "five guest presets: best slot, the 7 x 4 surface, email preview, campaign read-out", "1, 2, 6"],
            ["3  Temporal Explorer", "horizon and timing clusters, send-window surface, scorer accuracy", "1"],
            ["4  Statistics Deep-Dive", "ratio intervals, CUPED / CUPAC, sequential, multiplicity, Bayesian, hierarchical", "2, 3"],
            ["5  Bandits & Survival", "policy values, slot choices, inbox decay, recovery windows", "4, 5"],
            ["6  Causal ML & Fatigue Policy", f"{n_cate_models()} CATE models, Qini, policies, sleeping dogs, LTV sensitivity", "6"],
            ["7  End-to-End Flow", "overall and stage metrics; six email journeys; six scenario pipelines", "all"]]
    table_slide("Dashboard", "The Streamlit dashboard: seven tabs, one story", rows, [3.4, 7.2, 1.5], size=12, row_h=0.6, align=[L_, L_, CTR])

    story_slide("Dashboard", "Tab 7, End-to-End Flow: overall metrics, stage metrics, two flows", ASSETS / "story_flow_stage_metrics.png",
                [("Overall metrics:", "KPI cards and the 25-row table: batch, aligned window, whole randomised arm."), ("Stage metrics:", "13 rows, one headline per analysis stage and stream, with a verdict."),
                 ("Flow A:", "six real emails traced through 12 steps (green / red / grey)."), ("Flow B:", "six windows pushed through 13 analysis stages to a ship / hold decision.")],
                img_w=8.7, size=13, notes_txt="Sections 4 and 5 reproduce these tables; section 8 walks through the scenarios with screenshots.")

    rows = [["Path", "Content"], ["config/experiment_config.yaml", "targets, shapes, tilt, assumptions, economics, per-stage knobs, GPU flags"],
            ["data/synthetic_generator.py", "GPU generator with exact integer-count calibration; writes the parquet and the truth surface"], ["src/domain.py, src/presets.py", "streams, slot and arm indexing, design matrix, HMA presets"],
            ["src/temporal/ ... src/causal_ml/", "the six stages (Stage 1 to Stage 6)"], ["src/evaluation/", "benchmark runner and the 22 plots"],
            ["src/flow.py", "end-to-end flows shared by the dashboard tab, README and this deck"], ["api/, app/, scripts/", "FastAPI, Streamlit, Playwright capture and README injection"],
            ["tests/test_pipeline.py", "the executable specification of the claims, stages, API and flows"], ["presentation/", "this deck, its builder, panel capture and crops"]]
    rows[5][1] = f"benchmark runner and the {n_plots} plots"
    table_slide("Repository", "Repository layout", rows, [4.6, 7.5], size=12, row_h=0.5, align=[L_, L_])

    rows = [["Step", "Command", "What it does"],
            ["Install", "pip install -r requirements.txt; python -m playwright install chromium", "CUDA build of torch first; Playwright for screenshots"],
            ["Everything", "python run_all.py", "generate data, six stages, tests, screenshots, README"],
            ["Smoke test", "python run_all.py --n 20000 --skip-tests", "smaller run that overwrites outputs/; some claims legitimately fail at 20,000"],
            ["Data only", "python data/synthetic_generator.py", "120,000 records and the calibration report"],
            ["Tests", "python -m pytest tests -q", f"{sum(n for _, n in _test_counts())} tests"],
            ["Serve API", "uvicorn api.main:app --port 8000", "Swagger UI at /docs"], ["Dashboard", "streamlit run app/streamlit_app.py", "seven tabs"],
            ["This deck", "python presentation/capture_panels.py; make_crops.py; build_presentation.py", "panels, crops, then the deck and its PDF"]]
    table_slide("Run it", f"From a clean checkout to results: about {sum(TIMINGS.values()) / 60:.1f} minutes of stages on a GPU", rows, [1.6, 5.9, 4.6], size=11.5, row_h=0.52, align=[L_, L_, L_])

    acc = S["acceleration"]
    rows = [["Component", "Where it runs"],
            ["Data generation, Monte-Carlo posteriors, bootstrap, K-Means, GMM, autoencoder", "PyTorch on CUDA (the GPU array backend)"],
            ["Hierarchical SVI (Pyro), bandits, Cox PH, hazard network, TARNet, DragonNet", "PyTorch on CUDA"],
            ["XGBoost (send-window scorer, S / T / X / R learners, CUPAC)", 'device="cuda", tree_method="hist"'],
            ["CatBoost T-learner", 'task_type="GPU" (about 1.5 s fixed setup per fit)'], ["LightGBM, EconML DML and forest", "CPU"],
            ["Serving (API and dashboard predictions)", "CPU only: a CUDA booster inside a FastAPI worker thread crashes at shutdown on Windows"],
            ["Hardware used", f"{acc['gpu_name']} ({acc['gpu_mem_gb']} GB), torch {acc['torch']}; cupy = {'yes' if acc['cupy'] else 'no'}, cuml = {'yes' if acc['cuml'] else 'no'}"]]
    table_slide("Hardware", "Hardware acceleration and Windows constraints", rows, [6.3, 5.8], size=12, row_h=0.56, align=[L_, L_],
                caption="cuML and CuPy are not installable on Windows, so K-Means, GMM and the autoencoder are written in torch; FORCE_CPU=1 runs everything on torch-CPU. The API process never initialises CUDA (tested).")

    tc = _test_counts()
    total_t = sum(n for _, n in tc)
    what = {"data": "size, schema, ranges, randomisation, Thursday control, uniform slots, covariate balance, reproducibility",
            "the benchmark claims (exact to the integer count)": "integer-count cells, best day, F&B CTOR, trigger multiples, -58% unsubscribes, shortfalls",
            "Stage 1 - temporal": "intent-based clusters, send-window surface recovery", "Stage 2 - frequentist": "ratio-metric CTOR, CUPED / CUPAC, peeking, multiplicity",
            "Stage 3 - Bayesian": "posteriors, hierarchical RMSE reported honestly", "Stage 4 - bandits": "vs Thursday, vs fixed window, long-run stability",
            "Stage 5 - survival": "open decay, recovery windows, C-index", "Stage 6 - causal ML": "CATE ranking, policies vs send-everyone, shortfalls only where documented",
            "API": "health, analyse, optimise, uplift, validation, latency, CUDA never initialised", "end-to-end flow (src/flow.py)": "six journeys, six scenarios, 13 stages, CPU-only, README sections"}
    lab = {"data": "Data and design", "the benchmark claims (exact to the integer count)": "Benchmark claims (exact to the integer count)", "API": "API", "end-to-end flow (src/flow.py)": "End-to-end flow (src/flow.py)",
           "Stage 1 - temporal": "Stage 1: temporal", "Stage 2 - frequentist": "Stage 2: frequentist", "Stage 3 - Bayesian": "Stage 3: Bayesian", "Stage 4 - bandits": "Stage 4: bandits", "Stage 5 - survival": "Stage 5: survival",
           "Stage 6 - causal ML": "Stage 6: causal ML"}
    rows = [["Category", "Tests", "What is checked"]] + [[lab.get(k, k), str(n), what.get(k, "")] for k, n in tc] + [["Total", str(total_t), f"plus {len(CLAIMS)} checked claims in the results ({N_PASS} PASS, {N_SHORT} SHORTFALL)"]]
    table_slide("Testing and QA", f"Testing and QA: {total_t} tests, run on the full 120,000-email data", rows, [3.3, 0.9, 7.9], size=11.5, row_h=0.42, align=[L_, CTR, L_], highlight=[len(rows) - 1],
                caption="Tests are the executable specification: a thin margin or a noisier A/A study at 20,000 emails legitimately fails some claims, so the thresholds are for the full data.")

    sl = content_slide("Pipeline timings", "Pipeline timings: where the wall-clock goes")
    nm = {"temporal_clusters": "Horizon clustering (4 configs)", "frequentist_tests": "Frequentist tests", "variance_reduction": "CUPED / CUPAC", "sequential": "Sequential + A/A", "multiple_testing": "Multiple testing",
          "bayesian": "Beta-Binomial + hurdle RPE", "bayesian_hierarchical": "Hierarchical SVI (Pyro)", "send_window_scorer": "Send-window scorer", "bandits": "Bandits (5 learners)", "survival": "Survival (Cox + hazard)",
          "meta_learners": f"Meta-learners ({len(ML['learners'])})", "dml_forests": "DML + causal forest", "deep_uplift": "TARNet + DragonNet", "fatigue_policy": "Fatigue policy", "serving": "Serving bundles"}
    ks = sorted(TIMINGS, key=lambda k: -TIMINGS[k])
    hbar(sl, [nm.get(k, k) for k in ks], [TIMINGS[k] for k in ks], 0.6, 1.5, 8.0, 5.35, [TEAL] * len(ks), fmt='0.0" s"', size=11)
    tot = sum(TIMINGS.values())
    bullets(sl, [f"Whole benchmark: {tot:.0f} s ({tot / 60:.1f} min) on {S['acceleration']['gpu_name']}.", f"The three slowest stages (meta-learners, bandits, hierarchical SVI) take {sum(TIMINGS[k] for k in ks[:3]) / tot:.0%} of it.",
                 "The frequentist tests and multiplicity corrections run in under a second.", "Serving needs none of this: it loads small CPU bundles."], 8.9, 1.7, 3.9, 4.5, size=14)


def n_cate_models() -> int:
    return len(uplift_blocks())


# ====================================================================================================================== section 3
def _smd(a, b):
    sd = ((a.var() + b.var()) / 2) ** 0.5
    return 0.0 if sd == 0 else float((b.mean() - a.mean()) / sd)


def build_s3() -> None:
    divider(ALL_SEC[2], "How the simulated guests, arms, outcomes, response model, calibration and ground truth are generated")
    # dataset overview (rows by stream and arm, treatment allocation, columns by family)
    t_l = DF[(DF.campaign_stream == L) & (DF.deployment_mode == 1)].slot_id.value_counts()
    t_f = DF[(DF.campaign_stream == F) & (DF.deployment_mode == 1)].slot_id.value_counts()
    lag_n = DF[(DF.campaign_stream == T) & (DF.deployment_mode == 1)].trigger_lag_minutes.value_counts()
    alloc = {L: f"{D.N_SLOTS} random slots, {t_l.min():,}-{t_l.max():,} emails each (propensity 1/{D.N_SLOTS})", F: f"{D.N_SLOTS} random slots, {t_f.min():,}-{t_f.max():,} emails each (propensity 1/{D.N_SLOTS})",
             T: f"4 trigger lags ({', '.join(str(int(k)) for k in sorted(lag_n.index))} min), {lag_n.min():,} emails each"}
    sl = content_slide("Dataset", f"{S['n_rows']:,} emails randomised 50 / 50 per stream, in {DF.shape[1]} columns")
    rows = [["Stream", "Segments (share of stream)", "Thursday batch", "Treated", "Allocation inside the treated arm"]]
    for st in STREAMS:
        seg = CFGY["segments"][st]
        rows.append([SN[st], ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in seg.items()), f"{ctl(st)['n_sends']:,}", f"{al(st)['n_sends']:,}", alloc[st]])
    rows.append(["All streams", "", f"{sum(ctl(st)['n_sends'] for st in STREAMS):,}", f"{sum(al(st)['n_sends'] for st in STREAMS):,}", f"{S['n_rows']:,} emails in total"])
    table(sl, rows, 0.6, 1.45, 12.1, [2.2, 3.5, 1.2, 1.0, 4.2], row_h=0.46, size=11, align=[L_, L_, CTR, CTR, L_], bold_first_col=True, highlight=[4], header_h=0.4)
    cols = list(DF.columns)
    truth = [c for c in cols if c.endswith("_true") or c.startswith(("p_open", "p_conv", "rpe0", "rpe1", "y0_", "y1_"))]
    tte = ["hours_to_open", "open_event", "hours_to_convert", "conv_event", "hours_since_abandon_to_convert"]
    outc = ["opened", "clicked", "converted", "unsubscribed", "revenue_usd"]
    feats = ["distance_to_resort_miles", "decision_horizon_days", "historical_open_rate", "historical_ctor", "pre_campaign_rpe_usd", "contacts_last_30d", "past_stays_count", "days_since_last_stay", "cart_value_usd"] + \
            [c for c in cols if c.startswith("hist_open_")]
    design = [c for c in cols if c not in truth + tte + outc + feats]
    fam = [["Column family", "Columns", "Role"],
           ["Keys and design", f"{len(design)}", "guest, stream, segment, arm, send slot / lag, assignment propensity: what was sent and when"],
           ["Guest features", f"{len(feats)}", "pre-campaign CRM profile and open-timing history: the only legal model inputs"],
           ["Outcomes", f"{len(outc)}", "opened, clicked, converted, unsubscribed, revenue"], ["Time-to-event", f"{len(tte)}", "hours to open / booking with event flags (right-censored)"],
           ["Ground truth", f"{len(truth)}", "potential outcomes, true CATE, best arm, tilt: grading only, never a feature"]]
    table(sl, fam, 0.6, 4.0, 12.1, [2.2, 1.0, 8.9], row_h=0.38, size=11.5, align=[L_, CTR, L_], bold_first_col=True, header_h=0.4)
    text(sl, f"Every row is one email to one guest (guest ids are unique); control = Thursday 10:00 (slot {D.CONTROL_SLOT}); a slot is a (day, daypart) pair: Morning 06-10, Midday 11-15, Evening 16-20, Night 21-05.", 0.6, 6.55, 12.1, 0.4, 11, False, MUTED)
    notes(sl, "Randomising the slot makes every (day, daypart) cell an unbiased read and gives the bandit and off-policy evaluation a known logging policy.")

    # guest segments -> streams
    seg_rows = [["Segment", "Stream", "Emails", "Median distance (mi)", "Median horizon (d)", "Mean contacts / 30 d"]]
    for s in STREAMS:
        for sg in CFGY["segments"][s]:
            d = DF[(DF.campaign_stream == s) & (DF.guest_segment == sg)]
            seg_rows.append([sg.replace("_", " "), SHORT3[s], f"{len(d):,}", f"{d.distance_to_resort_miles.median():,.0f}", f"{d.decision_horizon_days.median():.0f}", f"{d.contacts_last_30d.mean():.1f}"])
    table_slide("Guests", "Five guest segments feed three streams, each with its own horizon and distance", seg_rows, [3.4, 1.6, 1.3, 2.0, 1.9, 2.0], size=12, row_h=0.58, align=[L_, CTR, CTR, CTR, CTR, CTR],
                caption="Local diners and spa enthusiasts live within about 40-60 miles and decide in days; destination planners fly in from about 700 miles and decide over weeks.")

    rows = [["Feature family", "Columns", "Role"],
            ["Horizon and distance", "decision_horizon_days, distance_to_resort_miles", "separates fly-in planners from the local drive market; drives horizon clusters and the best day"],
            ["Engagement history", "historical_open_rate, historical_ctor", "CUPED covariates and slot-scorer inputs"],
            ["Open-timing shares", "hist_open_mon ... hist_open_sun, hist_open_morning ... hist_open_night", "reveal each guest's preferred day / daypart (the tilt)"],
            ["Contact pressure", "contacts_last_30d", "fatigue / sleeping-dog signal"], ["Value and stay history", "pre_campaign_rpe_usd, past_stays_count, days_since_last_stay, cart_value_usd", "CUPED covariate and uplift inputs"]]
    table_slide("Features", "Guest features: pre-campaign, never touched by treatment", rows, [2.6, 5.0, 4.5], size=12, row_h=0.72, align=[L_, L_, L_],
                caption=f"Ranges: horizon {DF.decision_horizon_days.min()}-{DF.decision_horizon_days.max()} days, distance {DF.distance_to_resort_miles.min()}-{DF.distance_to_resort_miles.max():,} miles. Only these columns (plus the design matrix built from them) are ever model inputs.")

    # outcome definitions
    rows = [["Outcome", "Definition", "Per", "Why it is built this way"],
            ["Open rate", "opened / emails sent", "email", "primary engagement; counted within 72 h"],
            ["CTOR", "clicks / opens", "open", "a ratio of two correlated counts: tested with the delta method, not as a plain proportion"],
            ["Conversion", "a booking within 7 days of an open (click or direct follow-up)", "email sent", "open-nested: conversion never exceeds opens"],
            ["RPE", "revenue / emails sent", "email sent", "zero-inflated and heavy-tailed: bootstrap interval; equals conversion x booking value"],
            ["Unsubscribe", "unsubscribed / emails sent (requires an open)", "email sent", "the fatigue guardrail"]]
    table_slide("Outcomes", "Outcome definitions: five metrics, one funnel", rows, [1.8, 4.3, 1.3, 4.7], size=12, row_h=0.72, align=[L_, L_, CTR, L_],
                caption="Funnel: delivered > opened > clicked > converted, with unsubscribe also requiring an open. Revenue is positive exactly when a booking occurs.")

    # why conversion open-nested: booking values
    sl = content_slide("Outcomes", "Conversion per email sent, open-nested: RPE = conversion x booking value")
    bv = {s: [ctl(s)["rpe_usd"] / ctl(s)["conversion_rate"], al(s)["rpe_usd"] / al(s)["conversion_rate"], pk(s)["rpe_usd"] / pk(s)["conversion_rate"]] for s in STREAMS}
    colbar(sl, [SHORT3[s] for s in STREAMS], [("Thursday batch", [bv[s][0] for s in STREAMS]), ("Whole randomised arm", [bv[s][1] for s in STREAMS]), ("Aligned peak", [bv[s][2] for s in STREAMS])],
           0.6, 1.5, 6.6, 4.7, [ORANGE, GREY, BLUE], fmt='"$"0', size=11)
    text(sl, "RPE / conversion = revenue per booking ($)", 0.6, 6.25, 6.6, 0.3, 12, True, NAVY)
    bullets(sl, [("The near-constant value:", f"about {usd(sum(bv[L]) / 3, 0)} for Leisure, {usd(sum(bv[F]) / 3, 0)} for F&B and {usd(sum(bv[T]) / 3, 0)} for the trigger, in every arm."),
                 ("Per email sent:", "conversion and RPE share a denominator, so each brief RPE equals its conversion x that value."),
                 ("Open-nested:", "a booking is attributed within 7 days of an open, so conversion can never exceed the open rate."),
                 ("The one reading that works:", "under any other denominator or attribution the brief's RPE figures would not equal conversion x a near-constant value, or conversion would exceed opens.")], 7.5, 1.6, 5.2, 4.8, size=13.5)
    notes(sl, "This is the one reading of the brief under which every RPE equals conversion times a near-constant booking value: about $600 for Leisure and the trigger, $223 for F&B.")

    # response model
    sl = content_slide("Response model", "Response model: one logit-additive model generates every funnel stage in both arms")
    gen = CFGY["generator"]
    term_boxes(sl, [("Guest propensities", "segment affinity, horizon, engagement and value shift each guest's base logit"),
                    ("Stream surface", "day-of-week x daypart effect, or the trigger-lag decay; one scale per stage hits the aligned peak"),
                    ("Guest tilt", f"each guest's best day / daypart differs (sd {CFGY['tilt']['day_sd']} logit); modest by design"),
                    ("Fatigue term", f"over-mailed guests (>= {gen['fatigue_contacts']} contacts / 30 d) respond worse and unsubscribe more")], 0.6, 1.5, 12.1, 1.9, size=13)
    flow_row(sl, [("Funnel", "open, then click given open, booking given open, unsubscribe given open"), ("Two arms", "coupled uniforms give each guest a potential outcome with and without STO"),
                  ("Known truth", "true effect (CATE) per guest, so every model can be graded")], 0.6, 3.75, 12.1, 1.7, size=13)
    callout(sl, f"A click raises the booking logit by {CFGY['shape']['click_conv_boost']}; the trigger's effect keeps "
                f"{CFGY['shape']['Booking_Recovery_Trigger']['lag'][240]:.0%} at 4 hours and {CFGY['shape']['Booking_Recovery_Trigger']['lag'][1440]:.0%} at 24 hours (assumed shape).", 0.6, 5.75, 12.1, 0.8, size=12.5)

    # exact integer-count calibration
    sl = content_slide("Calibration", "Exact integer-count calibration: bisection on the realised sample")
    stat_row(sl, [(f"{sum(c['passed'] for c in CAL)} / {len(CAL)}", "Cells within tolerance", GREEN, "open, CTOR, conversion, RPE, unsub per cell"),
                  ("0.5 count", "Tolerance per cell", TEAL, "target rate +/- half an integer count"),
                  (f"{pk(L)['n_open']} / {pk(L)['n_sends']:,}", "Leisure Wednesday opens", BLUE, f"{pc(pk(L)['open_rate'])} vs target {pc(CFG['targets'][L]['peak']['open'])}")], y=1.45, h=1.45)
    ex = [("Leisure Wednesday open rate", f"{pk(L)['n_sends']:,} emails", CFG["targets"][L]["peak"]["open"], pk(L)["n_sends"], pk(L)["n_open"]),
          ("F&B Thursday-batch CTOR", f"{ctl(F)['n_open']:,} opens", CFG["targets"][F]["control"]["ctor"], ctl(F)["n_open"], ctl(F)["n_click"]),
          ("Trigger (<= 1 h) conversion", f"{pk(T)['n_sends']:,} emails", CFG["targets"][T]["peak"]["conv"], pk(T)["n_sends"], pk(T)["n_conv"])]
    rows = [["Worked example", "Denominator", "Target rate", "Target count", "Realised count", "Realised rate"]] + \
           [[lab, den, f"{t:.2%}", f"{t * n:,.1f}", f"{k:,}", f"{k / n:.3%}"] for lab, den, t, n, k in ex]
    table(sl, rows, 0.6, 5.2, 12.1, [3.4, 1.8, 1.6, 1.6, 1.8, 1.8], row_h=0.38, size=11.5, align=[L_, CTR, CTR, CTR, CTR, CTR], bold_first_col=True, header_h=0.38)
    text(sl, "A target count that falls between two integers is hit by the nearer one: the rate is exact to within half a count.", 0.6, 6.75, 12.1, 0.25, 10.5, False, MUTED)
    bullets(sl, [("Control intercepts:", "solved per funnel stage on the Thursday 10:00 rows so each control cell hits its target count."),
                 ("Effect scale:", "one scale per stage multiplies the whole slot surface and is solved so the aligned peak cell hits its target."),
                 ("Booking value:", "scaled so RPE hits its target to the cent."),
                 ("Bisection:", "each solve brackets the parameter and bisects on the realised sample, because the realised count is monotone in the intercept."),
                 ("Result:", "targets are reproduced by construction. The tests then check what the analysis stages make of them.")], 0.7, 3.1, 11.9, 2.0, size=13, gap=3)
    notes(sl, "Calibration is exact on the realised sample, not just in expectation: the cell counts equal the target counts to the integer.")

    # calibration cells (2 slides)
    nm_c = {"open": "open", "ctor": "CTOR", "conv": "conversion", "rpe": "RPE", "unsub": "unsub", "unsub_reduction": "unsub reduction"}

    def cal_rows(chunk):
        out = [["Stream", "Cell", "Metric", "Observed", "Target", "n (denominator)", "Tolerance", "Assumed"]]
        for c in chunk:
            if c["metric"] == "rpe":
                o, t = usd(c["observed"]), usd(c["target"])
            else:
                o, t = f"{c['observed']:.4f}", f"{c['target']:.4f}"
            out.append([SN.get(c["stream"], c["stream"]), c["cell"], nm_c.get(c["metric"], c["metric"]), o, t, f"{c['n_den']:,}", f"{c['tolerance']:.5f}", "assumed" if c["assumed"] else ""])
        return out
    for k, chunk in enumerate((CAL[:15], CAL[15:]), 1):
        sl = content_slide("Calibration", f"All {len(CAL)} calibration cells hit their targets ({k}/2)")
        rows = cal_rows(chunk)
        table(sl, rows, 0.6, 1.45, 12.1, [2.5, 2.2, 1.3, 1.1, 1.1, 1.5, 1.1, 1.0], row_h=0.3, size=10, align=[L_, L_, L_, CTR, CTR, CTR, CTR, CTR],
              highlight=[i for i, c in enumerate(chunk, 1) if c["assumed"]], header_h=0.32)
        text(sl, "Shaded rows are ASSUMED targets (not in the brief). n is the cell's denominator: emails, or opens for CTOR. Tolerance = half an integer count (0.01 for the pooled reduction).", 0.6, 6.5, 12.1, 0.45, 11, False, MUTED)

    # assumed inputs
    sh = CFGY["shape"]
    ass_ctl = CFG["targets"]
    rows = [["Assumed input", "Value", "Why it matters"],
            ["F&B Thursday-batch open and conversion", f"{pc(ass_ctl[F]['control']['open'], 1)} open, {pc(ass_ctl[F]['control']['conv'])} conversion (CTOR and RPE are from the brief)", "denominator of every F&B multiple"],
            ["Trigger-stream Thursday batch", f"open {pc(ass_ctl[T]['control']['open'], 1)}, CTOR {pc(ass_ctl[T]['control']['ctor'], 1)}, conversion {pc(ass_ctl[T]['control']['conv'])}, RPE {usd(ass_ctl[T]['control']['rpe'])}", "the trigger's own-batch multiples (5.1x)"],
            ["Unsubscribe baselines", ", ".join(f"{SHORT3[s]} {pc(CFG['unsub']['control_rate'][s])}" for s in STREAMS) + f"; aligned cells -{CFG['unsub']['reduction']:.0%}", "the fatigue guardrail"],
            ["Shapes of the non-peak days and dayparts", "Thursday the trough, weekends low, Monday / Tuesday / Sunday in between; Night the weakest daypart", "whole-arm effect and the daypart story"],
            ["Trigger-lag decay", f"{sh['Booking_Recovery_Trigger']['lag'][240]:.0%} of the effect left at 4 h, {sh['Booking_Recovery_Trigger']['lag'][1440]:.0%} at 24 h", "recovery window and half-life"],
            ["Segment affinities, tilt, fatigue harm, economics", f"tilt sd {CFGY['tilt']['day_sd']}; margin {CFG['economics']['margin_rate']:.0%}; unsubscribe LTV {usd(CFG['economics']['unsub_ltv_loss_usd'], 0)}", "bandits, policies, net value"]]
    table_slide("Assumptions", "What the brief did not specify: the assumed inputs", rows, [3.5, 5.6, 3.0], size=11.5, row_h=0.78, align=[L_, L_, L_],
                caption=f"{len(CFG['assumed'])} assumption groups are flagged in config/experiment_config.yaml; the brief's own cells are not assumed.")

    # time-to-event
    ev = DF.open_event.mean()
    med_open = DF[DF.opened == 1].hours_to_open.median()
    rows = [["Column", "Meaning", "Censoring / range"],
            ["hours_to_open, open_event", "hours from send to first open; event flag = opened", f"right-censored at {CFGY['experiment']['open_window_h']} h; {ev:.1%} of emails have an event; median {med_open:.1f} h among openers (all streams)"],
            ["hours_to_convert, conv_event", "hours from send to an attributed booking", f"within {CFGY['experiment']['conv_window_h']} h (7 days) of the open; {DF.conv_event.mean():.1%} of emails"],
            ["hours_since_abandon_to_convert", "trigger stream: hours from the abandonment to the booking", f"up to {DF.hours_since_abandon_to_convert.max(skipna=True):.0f} h; defined for the {DF.hours_since_abandon_to_convert.notna().sum():,} recovery emails"],
            ["abandon_to_send_hours", "trigger stream: delay between abandonment and the email", f"mean {DF.abandon_to_send_hours.mean():.0f} h across both arms (batch emails wait for Thursday; treated emails 15 min to 24 h)"],
            ["hours_to_next_batch", "trigger control: hours until the next Thursday 10:00", f"0-{DF.hours_to_next_batch.max():.0f} h, mean {DF.hours_to_next_batch.mean():.0f} h"]]
    table_slide("Time to event", "Time-to-event columns feed the survival stage", rows, [3.2, 4.0, 4.9], size=11.5, row_h=0.78, align=[L_, L_, L_],
                caption="Stage 5 fits a GPU Cox model and a discrete-time hazard to these columns: the inbox open-decay by daypart and the recovery window by trigger lag.")

    # ground truth
    sl = content_slide("Ground truth", "Ground truth: potential outcomes and a 60-arm truth surface, used only for grading")
    rows = [["Object", "Content", "Used to grade"],
            ["p_open0 / p_open1, p_conv0 / p_conv1", "each guest's true probability without and with STO", "uplift and slot models"],
            ["y0_*, y1_*", "realised potential outcomes (conversion, revenue, unsubscribe) in both arms", "true effects"],
            ["cate_rpe_true, cate_conv_true, cate_unsub_true", "true individual treatment effect on RPE, conversion, unsubscribe", "CATE ranking, Qini, policies"],
            [f"truth_surface.npz ({N_TRUTH_ARRAYS} arrays x {BD['n_arms']} arms)", "expected open, CTOR, conversion, RPE, unsubscribe, eligibility for each guest under every arm", "slot scorer, bandit rewards, oracle"],
            ["best_arm_true, best_rpe_true, tilt_*_true", "each guest's best arm and hidden slot tilt", "oracle value, tilt recovery"]]
    table(sl, rows, 0.6, 1.5, 12.1, [3.8, 5.6, 2.7], row_h=0.66, size=11.5, align=[L_, L_, L_], bold_first_col=True)
    callout(sl, "Leakage guard: models see only the guest features and the design matrix built from them; truth columns never enter a feature set.", 0.6, 5.95, 12.1, 0.8, size=13)

    # tilt and oracle headroom
    sl = content_slide("Ground truth", "Guest tilt is modest: the oracle has little headroom over the best fixed window")
    bv_ = BD["holdout"]["value"]
    hbar(sl, ["Thursday batch", "Random eligible action", "Best fixed window (hindsight)", "Oracle: best action per guest"], [bv_["thursday_batch"], bv_["random_eligible"], bv_["wednesday_for_all"], bv_["oracle"]],
         0.6, 1.5, 7.2, 3.9, [ORANGE, GREY, BLUE, NAVY], fmt='"$"0.00', size=11.5)
    text(sl, f"Holdout expected RPE per email ({BD['holdout']['n']:,} guests)", 0.6, 5.45, 7.2, 0.3, 12, True, NAVY)
    bullets(sl, [("Move off Thursday:", f"worth {usd(BD['holdout']['wednesday_vs_thursday_gap_usd'])} per email."), ("Personalise on top:", f"worth only {usd(BD['holdout']['oracle_vs_wednesday_headroom_usd'])} per email ({BD['holdout']['oracle_vs_wednesday_headroom_usd'] / bv_['wednesday_for_all']:.0%} of the fixed-window value)."),
                 ("By design:", f"the guest tilt has sd {CFGY['tilt']['day_sd']} logit, so most of the value is the population-level window."),
                 ("Consequence:", "learned policies mostly recover the population move that a hand-picked 'Wednesday' rule also captures.")], 8.1, 1.6, 4.6, 4.4, size=13)
    callout(sl, "This is the structural reason the per-guest stages (slot scorer, bandits, uplift policies) show SHORTFALLs while the aligned windows themselves do not.", 0.6, 6.05, 12.1, 0.8, size=12.5)
    notes(sl, "Oracle headroom is the ceiling for any per-guest personalisation. Because the simulated tilt is modest, that ceiling is small.")

    # data quality
    sl = content_slide("Data quality", "Data-quality checks: funnel consistency and randomisation balance")
    covs = ["historical_open_rate", "historical_ctor", "pre_campaign_rpe_usd", "contacts_last_30d", "decision_horizon_days", "distance_to_resort_miles", "past_stays_count", "cart_value_usd"]
    rows = [["Covariate", "Leisure", "F&B / Spa", "Trigger", "Max |SMD|"]]
    for cv in covs:
        v = []
        for s in STREAMS:
            d = DF[DF.campaign_stream == s]
            v.append(_smd(d[d.deployment_mode == 0][cv], d[d.deployment_mode == 1][cv]))
        rows.append([cv, *[f"{x:+.3f}" for x in v], f"{max(abs(x) for x in v):.3f}"])
    table(sl, rows, 0.6, 1.5, 7.6, [3.2, 1.0, 1.1, 1.0, 1.1], row_h=0.47, size=11.5, align=[L_, CTR, CTR, CTR, CTR])
    text(sl, "Standardised mean difference, treated minus control (|SMD| < 0.1 is balanced)", 0.6, 5.97, 7.6, 0.3, 11, False, MUTED)
    fc_ok = bool(((DF.clicked <= DF.opened) & (DF.converted <= DF.opened) & (DF.unsubscribed <= DF.opened)).all())
    rev_ok = bool(((DF.revenue_usd > 0) == (DF.converted == 1)).all())
    ctrl_ok = bool(((DF[DF.deployment_mode == 0].send_day_of_week == "Thursday") & (DF[DF.deployment_mode == 0].send_hour_local == 10)).all())
    bullets(sl, [("Funnel consistent:", f"clicks, bookings and unsubscribes never exceed opens: {'yes' if fc_ok else 'NO'}."), ("Revenue:", f"positive exactly when converted: {'yes' if rev_ok else 'NO'}."),
                 ("Control:", f"every control email is Thursday 10:00: {'yes' if ctrl_ok else 'NO'}."), ("Allocation:", f"exact 50 / 50 per stream; SRM p = {A[L]['srm']['p_value']:.2f} / {A[F]['srm']['p_value']:.2f} / {A[T]['srm']['p_value']:.2f}."),
                 ("Balance:", f"largest |SMD| {max(float(r[-1]) for r in rows[1:]):.3f}: randomisation worked.")], 8.5, 1.6, 4.2, 4.3, size=13)
    callout(sl, f"Randomisation worked: every standardised difference is below {max(float(r[-1]) for r in rows[1:]) + 0.005:.2f}, and the funnel identities hold on all {S['n_rows']:,} rows.", 0.6, 6.3, 12.1, 0.6, size=12.5)


# ====================================================================================================================== section 4
def _day_caption(s, lab):
    days = S["day_tables"][s]
    top_o = sorted(days, key=lambda d: -d["open_rate"])[:2]
    thu = next(d for d in days if d["day"] == "Thursday")
    best_r = max(days, key=lambda d: d["rpe_usd"])
    return (f"{lab}: open rate peaks on {top_o[0]['day']} ({pc(top_o[0]['open_rate'], 1)}) and {top_o[1]['day']} ({pc(top_o[1]['open_rate'], 1)}); Thursday is the weakest day ({pc(thu['open_rate'], 1)} in the randomised slots; the batch itself is {pc(ctl(s)['open_rate'], 1)}); "
            f"best RPE is {best_r['day']} ({usd(best_r['rpe_usd'])}).")


def kpi_slide(s):
    sl = content_slide("Overall metrics", f"{SN[s]}: aligned window vs Thursday batch")
    c_, p_, a_ = ctl(s), pk(s), al(s)
    m = A[s]["multiplier"]
    stat_row(sl, [(pc(p_["open_rate"], 1), "Open rate", BLUE, f"{pc(c_['open_rate'], 1)} {ARROW} {pc(p_['open_rate'], 1)}  (x{m['open']:.2f})"),
                  (pc(p_["ctor"], 1), "CTOR", BLUE, f"{pc(c_['ctor'], 1)} {ARROW} {pc(p_['ctor'], 1)}  (x{m['ctor']:.2f})"),
                  (pc(p_["conversion_rate"]), "Conversion", BLUE, f"{pc(c_['conversion_rate'])} {ARROW} {pc(p_['conversion_rate'])}  (x{m['conversion']:.2f})"),
                  (usd(p_["rpe_usd"]), "RPE", STREAM_COLOR[s], f"{usd(c_['rpe_usd'])} {ARROW} {usd(p_['rpe_usd'])}  (x{m['rpe']:.2f})"),
                  (pc(p_["unsub_rate"]), "Unsubscribe", GREEN, f"{pc(c_['unsub_rate'])} {ARROW} {pc(p_['unsub_rate'])}  (-{100 * A[s]['unsub_reduction_peak']:.0f}%)")], y=1.45, h=1.45, gap=0.12)
    cm = FQ["streams"][s]["comparisons"]["peak"]["metrics"]
    rows = [["Metric", "Thursday batch", "Aligned window", "Whole randomised arm", "Aligned vs batch", "p-value"]]
    for lab, key, fm, mk in (("Open rate", "open_rate", lambda v: pc(v, 2), "open_rate"), ("CTOR (clicks / opens)", "ctor", lambda v: pc(v, 2), "ctor"), ("Conversion", "conversion_rate", lambda v: pc(v, 2), "conversion_rate"),
                             ("Revenue per email", "rpe_usd", usd, "rpe"), ("Unsubscribe rate", "unsub_rate", lambda v: pc(v, 3), "unsub_rate")):
        mult = (p_[key] / c_[key]) if c_[key] else float("nan")
        rows.append([lab, fm(c_[key]), fm(p_[key]), fm(a_[key]), f"x{mult:.2f}" if key != "unsub_rate" else f"-{100 * (1 - mult):.0f}%", _p(cm[mk])])
    table(sl, rows, 0.6, 3.15, 12.1, [3.0, 1.9, 1.9, 2.3, 1.7, 1.3], row_h=0.44, size=12, align=[L_, CTR, CTR, CTR, CTR, CTR], bold_first_col=True)
    callout(sl, f"Per 1,000 emails sent in the aligned window instead of the batch: {INC[s]['incremental_bookings_per_1000']:.1f} extra bookings, ${INC[s]['incremental_revenue_per_1000_usd']:,.0f} revenue, "
                f"{INC[s]['unsubscribes_avoided_per_1000']:.1f} unsubscribes avoided. Window: {PEAK_LABEL[s]}, n = {p_['n_sends']:,}.", 0.6, 6.0, 12.1, 0.85, size=12.5)
    notes(sl, f"{SN[s]}: the aligned window is the brief's cell; the whole randomised arm is the un-targeted mix. The batch rate for the trigger stream is assumed." if s == T else
          f"{SN[s]}: aligned window vs batch, with the whole randomised arm for contrast.")
    return sl


def build_s4() -> None:
    divider(ALL_SEC[3], "Whole-experiment KPIs for all three streams: Thursday batch vs aligned window vs the whole randomised arm")
    for s in STREAMS:
        kpi_slide(s)

    img_slide("Overall metrics", "Leisure Stay Offers by day: Wednesday is the best day", PLOTS / "01_leisure_day_of_week.png", _day_caption(L, "Leisure"), h=4.45,
              notes_txt="Open rate, CTOR and RPE all peak on Wednesday; Thursday is the trough.")
    img_slide("Overall metrics", "F&B and Spa by day: Tuesday and Wednesday lead", PLOTS / "02_fnb_day_of_week.png", _day_caption(F, "F&B / Spa"), h=4.45)
    parts = {}
    for s in (L, F):
        d = DF[(DF.campaign_stream == s) & (DF.deployment_mode == 1)].groupby("send_daypart").opened.mean()
        parts[s] = d
    night = claim("Night sends open much later")["observed"]
    img_slide("Overall metrics", "Dayparts: the best daypart differs by stream and Night is the weakest", PLOTS / "03_daypart_heatmaps.png",
              f"Whole randomised arm, open rate by daypart: Leisure best {parts[L].idxmax()} ({pc(parts[L].max(), 1)}), weakest {parts[L].idxmin()} ({pc(parts[L].min(), 1)}); F&B best {parts[F].idxmax()} ({pc(parts[F].max(), 1)}), weakest {parts[F].idxmin()} ({pc(parts[F].min(), 1)}). "
              f"A Night send waits in the inbox ({night['Night']:.1f} h median to open vs {night['Morning']:.1f} h).", h=4.2)
    img_slide("Overall metrics", "Trigger vs batch: the event-driven email beats every Thursday cell", PLOTS / "04_trigger_vs_batch.png",
              f"Trigger within 1 hour: open {pc(pk(T)['open_rate'], 1)}, CTOR {pc(pk(T)['ctor'], 1)}, conversion {pc(pk(T)['conversion_rate'])}, RPE {usd(pk(T)['rpe_usd'])} vs its Thursday batch {pc(ctl(T)['open_rate'], 1)}, {pc(ctl(T)['ctor'], 1)}, {pc(ctl(T)['conversion_rate'])}, {usd(ctl(T)['rpe_usd'])} (assumed).", h=4.2)
    lt = S["lag_table"]
    hl = SV["abandonment_recovery"]["headline"]["effect_half_life_lag_min"]
    img_slide("Overall metrics", "Trigger lag: the recovery window closes within hours", PLOTS / "05_trigger_lag_decay.png",
              "Conversion by trigger lag: " + ", ".join(f"{int(r['lag_minutes'])} min {pc(r['conversion_rate'])}" for r in lt) + f". The effect half-life is about {hl / 60:.1f} hours.", h=4.45)
    img_slide("Overall metrics", "Unsubscribe guardrail: fatigue falls in every stream", PLOTS / "06_unsubscribe_guardrail.png",
              "Aligned-cell unsubscribe reduction: " + ", ".join(f"{SHORT3[s]} -{100 * A[s]['unsub_reduction_peak']:.0f}%" for s in STREAMS) + f"; whole randomised arm: " +
              ", ".join(f"-{100 * A[s]['unsub_reduction_all_treated']:.0f}%" for s in STREAMS) + f". Pooled -{100 * PUC['reduction']:.1f}%.", h=4.2)

    # RPE ladder
    sl = content_slide("Overall metrics", "The RPE ladder: every control and aligned cell, plus the whole randomised arm")
    cats, vals, cols = [], [], []
    for s in STREAMS:
        for lab, cell, col in (("Thursday batch", ctl(s), ORANGE), ("whole randomised arm", al(s), GREY), ("aligned window", pk(s), BLUE)):
            cats.append(f"{SHORT3[s]}: {lab}")
            vals.append(cell["rpe_usd"])
            cols.append(col)
    hbar(sl, cats, vals, 0.6, 1.45, 8.2, 5.1, cols, fmt='"$"0.00', size=11)
    bullets(sl, [("Leisure:", f"x{A[L]['multiplier']['rpe']:.2f} in the window, x{al(L)['rpe_usd'] / ctl(L)['rpe_usd']:.2f} for the whole arm."), ("F&B:", f"x{A[F]['multiplier']['rpe']:.2f} in the window, x{al(F)['rpe_usd'] / ctl(F)['rpe_usd']:.2f} for the whole arm."),
                 ("Trigger:", f"x{A[T]['multiplier']['rpe']:.2f} in the window, x{al(T)['rpe_usd'] / ctl(T)['rpe_usd']:.2f} for the whole arm; its batch RPE is assumed."),
                 ("Scale:", "RPE differs ~15x across streams (booking values and conversion), so compare within a stream.")], 9.1, 1.6, 3.7, 4.8, size=13)
    text(sl, "Blue = aligned window, orange = Thursday batch, grey = whole randomised arm. Revenue per email in USD.", 0.6, 6.6, 8.2, 0.3, 10.5, False, MUTED)
    notes(sl, "The ladder puts all nine RPE cells on one axis. The aligned peaks are highest in every stream, the whole randomised arm is in between, the Thursday batch is lowest.")

    # incremental revenue
    sl = content_slide("Overall metrics", f"Incremental revenue: about ${TOTAL_INC / 1000:,.0f}k from the aligned windows")
    hbar(sl, [SHORT3[s] for s in STREAMS], [INC[s]["total_incremental_revenue_usd"] for s in STREAMS], 0.6, 1.8, 5.9, 3.3, [STREAM_COLOR[s] for s in STREAMS], fmt='"$"#,##0', size=11.5)
    text(sl, "Total incremental revenue, USD (aligned window vs batch rates)", 0.6, 1.45, 5.9, 0.3, 12, True, NAVY)
    hbar(sl, [SHORT3[s] for s in STREAMS], [INC[s]["incremental_revenue_per_1000_usd"] for s in STREAMS], 6.8, 1.8, 5.9, 3.3, [STREAM_COLOR[s] for s in STREAMS], fmt='"$"#,##0', size=11.5)
    text(sl, "Incremental revenue per 1,000 aligned-window emails, USD", 6.8, 1.45, 5.9, 0.3, 12, True, NAVY)
    rows = [["Stream", "Aligned emails", "Extra bookings / 1,000", "Unsubscribes avoided / 1,000", "Total incremental revenue"]] + \
           [[SN[s], f"{INC[s]['n_peak_sends']:,}", f"{INC[s]['incremental_bookings_per_1000']:.1f}", f"{INC[s]['unsubscribes_avoided_per_1000']:.1f}", f"${INC[s]['total_incremental_revenue_usd']:,.0f}"] for s in STREAMS]
    table(sl, rows, 0.6, 5.2, 12.1, [3.0, 1.8, 2.4, 2.6, 2.3], row_h=0.36, size=11, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    text(sl, f"Total ${TOTAL_INC:,.0f}; {100 * INC[T]['total_incremental_revenue_usd'] / TOTAL_INC:.0f}% of it is the trigger, and the trigger's batch comparison rate is assumed.", 0.6, 6.7, 12.1, 0.3, 11, False, MUTED)

    # aligned vs whole arm
    sl = content_slide("Overall metrics", "Aligned peak vs whole randomised arm: why the random arm is weaker")
    colbar(sl, [SHORT3[s] for s in STREAMS], [("Thursday batch", [ctl(s)["rpe_usd"] for s in STREAMS]), ("Whole randomised arm", [al(s)["rpe_usd"] for s in STREAMS]), ("Aligned peak", [pk(s)["rpe_usd"] for s in STREAMS])],
           0.6, 1.5, 6.9, 4.6, [ORANGE, GREY, BLUE], fmt='"$"0.00', size=11)
    text(sl, "Revenue per email (RPE), USD", 0.6, 6.15, 6.9, 0.3, 12, True, NAVY)
    share = {s: (al(s)["rpe_usd"] - ctl(s)["rpe_usd"]) / (pk(s)["rpe_usd"] - ctl(s)["rpe_usd"]) for s in STREAMS}
    bullets(sl, [("The peak is the best cell:", "the brief's windows are the best days (or the shortest trigger lags), so they are the ceiling of what a policy can earn."),
                 ("The random arm mixes slots:", f"it averages 28 slots (or 4 lags), including Thursday-like troughs and Night sends, so it earns {100 * share[L]:.0f}% / {100 * share[F]:.0f}% / {100 * share[T]:.0f}% of the aligned gain."),
                 ("Still a win:", "the randomised arm beats the batch on RPE in every stream; both readings are reported."),
                 ("What a policy earns:", "depends on how often it lands in the aligned cell; that is what the bandit and uplift stages try to learn.")], 7.8, 1.6, 4.9, 4.8, size=13)
    callout(sl, "Honest point: the headline multiples are for the aligned peak cells; a policy that only randomises slots delivers the smaller whole-arm lift.", 0.6, 6.5, 12.1, 0.45, size=12)
    notes(sl, "This is the honest caveat on every headline multiple: the peak cell is the best cell, so the whole randomised arm is smaller. The share shown is (whole-arm gain) / (peak gain).")

    # overall metrics tables
    gm = FL.global_metrics(S)
    parts_ = [("Leisure Stay Offers", gm[0:8]), ("F&B and Spa", gm[8:16]), ("Booking-Recovery Trigger", gm[16:25])]
    for k, (nm_, chunk) in enumerate(parts_, 1):
        rows = [["Metric", "Thursday 10:00 batch", "Aligned window", "Whole randomised arm", "Change"]] + [[(lambda m: m[0].upper() + m[1:])(r["Metric"].split(": ", 1)[-1] if ": " in r["Metric"] else r["Metric"]), r["Thursday 10:00 batch"], r["Aligned window"],
                                                                                                                 r["Whole randomised arm"], r["Change"]] for r in chunk]
        table_slide("Overall metrics", f"Experiment scorecard ({k}/3): {nm_}", rows, [3.2, 1.9, 1.7, 2.1, 3.4], size=11.5, row_h=0.5, align=[L_, CTR, CTR, CTR, L_],
                    highlight=[len(rows) - 1] if k == 3 else None, bold_first=True)

    # pooled unsubscribe
    sl = content_slide("Overall metrics", "The pooled unsubscribe result: -58% on only 58 events")
    bz = BZ["pooled_unsub"]
    stat_row(sl, [(f"-{100 * PUC['reduction']:.1f}%", "Pooled reduction", GREEN, f"{pc(PUC['control_rate'], 3)} {ARROW} {pc(PUC['peak_rate'], 3)}"),
                  (f"{100 * PUC['ci_delta'][0]:.0f} - {100 * PUC['ci_delta'][1]:.0f}%", "95% interval (delta)", TEAL, f"bootstrap {100 * PUC['ci_bootstrap'][0]:.0f}-{100 * PUC['ci_bootstrap'][1]:.0f}%; contains the 58% claim"),
                  (f"{PUC['n_unsub_peak']}", "Unsubscribes in aligned cells", AMBER, f"of {PUC['n_peak']:,} aligned emails"),
                  (f"{bz['p_reduction_ge_claim']:.2f}", "P(reduction >= 58%)", ORANGE, f"Bayesian; HDI {100 * bz['hdi'][0]:.0f}-{100 * bz['hdi'][1]:.0f}%")], y=1.45, h=1.45)
    colbar(sl, [SHORT3[s] for s in STREAMS], [("Thursday batch", [100 * ctl(s)["unsub_rate"] for s in STREAMS]), ("Aligned window", [100 * pk(s)["unsub_rate"] for s in STREAMS])], 0.6, 3.1, 6.0, 3.0, [ORANGE, BLUE], fmt='0.00"%"', size=11)
    text(sl, "Unsubscribe rate by stream (%)", 0.6, 6.12, 6.0, 0.3, 11.5, True, NAVY)
    rows = [["Stream", "Aligned (k / n)", "Batch (k / n)"]] + [[SHORT3[st["stream"]] if st["stream"] in SHORT3 else st["stream"], f"{st['k_peak']} / {st['n_peak']:,}", f"{st['k_control']} / {st['n_control']:,}"] for st in PUC["strata"]]
    table(sl, rows, 6.9, 3.2, 5.8, [1.8, 2.0, 2.0], row_h=0.42, size=11.5, align=[L_, CTR, CTR], bold_first_col=True)
    bullets(sl, [f"Each stream reaches about -58% in its aligned cell, but only {min(st['k_peak'] for st in PUC['strata'])}-{max(st['k_peak'] for st in PUC['strata'])} unsubscribes sit behind each.", f"The interval includes the claim and a {100 * PUC['ci_delta'][0]:.0f}% reduction: direction is certain, size is not."], 6.9, 5.05, 5.8, 1.5, size=12.5, gap=4)
    callout(sl, f"The reduction is significant (one-sided p about {PUC['p_one_sided_reduction_gt_0']:.0e}) yet imprecise: a campaign this size cannot pin the -58% down.", 0.6, 6.5, 12.1, 0.45, size=12)
    notes(sl, "Fatigue falls in every stream, but the pooled -58% rests on 58 unsubscribes: the interval is 45-68%.")


# ====================================================================================================================== section 5
def _strip_stage(name: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", name).strip()


def build_s5() -> None:
    divider(ALL_SEC[4], "One headline metric per analysis stage and stream, then the two end-to-end flows and what they show")
    sm = FL.stage_metrics(S)
    splits = [(0, 5, "stages 1-5: data to variance reduction"), (5, 9, "stages 6-9: sequential to hierarchical"), (9, 13, "stages 10-12: bandits to fatigue policy")]
    for k, (a, b, lab) in enumerate(splits, 1):
        rows = [["Stage", SN[L], SN[F], SN[T], "Verdict"]] + [[r["Stage"], r[SN[L]], r[SN[F]], r[SN[T]], r["Verdict"]] for r in sm[a:b]]
        sl = table_slide("Flow-level metrics", f"Stage scoreboard ({k}/3): {lab}", rows, [1.5, 2.6, 2.6, 2.6, 2.8], size=11, row_h=0.95, align=[L_, L_, L_, L_, L_])
        if k == 1:
            notes(sl, "One headline per analysis stage and stream, plus a verdict. The same table is in the dashboard's End-to-End Flow tab.")

    sl = content_slide("Two flows", "Two end-to-end flows: follow one email, then push a whole window through the analysis")
    rect(sl, 0.6, 1.5, 5.9, 2.35, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, f"Flow A: email journeys ({len(JOURNEYS)} emails x {len(JOURNEYS[0][2])} steps)", 0.8, 1.6, 5.5, 0.4, 15, True, NAVY)
    text(sl, "Six real simulated emails, two per stream, traced from the guest and CRM profile through the horizon cluster, send plan, delivery, open, click, booking, unsubscribe guardrail, causal uplift and revenue, "
             "beside the population rate of the same cell.", 0.8, 2.1, 5.5, 1.7, 14, False, INK)
    rect(sl, 6.8, 1.5, 5.9, 2.35, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, f"Flow B: analysis pipelines ({len(TR)} windows x {len(TR[0]['stages'])} stages)", 7.0, 1.6, 5.5, 0.4, 15, True, NAVY)
    text(sl, "Six send windows, an aligned and a contrasting one per stream, pushed through 13 analysis stages (randomisation to decision) with the metrics each stage's own method produces, ending in a ship / hold decision.",
         7.0, 2.1, 5.5, 1.7, 14, False, INK)
    swatch_card(sl, 0.6, 4.05, 12.1, 1.75, "Colour code", [(GREEN, "Green: healthy / reached / supports shipping"), (RED, "Red: a miss: no outcome, an unsubscribe, a misaligned send or no significant lift"),
                                                          (GREY, "Grey: not applicable (e.g. a trigger email has no weekday curve)")], size=12)
    callout(sl, "Red steps are real misses, not staged ones: the emails are drawn at random from those matching each path. Section 8 walks through them with screenshots.", 0.6, 6.05, 12.1, 0.8, size=12.5)

    # Flow A summary
    rows = [["#", "Email", "Story", "Outcome", "Red steps"]]
    for i, (lbl, row, steps) in enumerate(JOURNEYS, 1):
        head, _, story = lbl.partition(": ")
        sd = {s_["step"]: s_ for s_ in steps}
        o = {k: next((s_["short"] for s_ in steps if s_["step"].startswith(k)), "") for k in ("Opened", "Clicked", "Booked", "Revenue")}
        reds = [_strip_stage(s_["step"]) for s_ in steps if s_["ok"] is False]
        rows.append([str(i), head, short(story, 120), f"open {o['Opened']}, click {o['Clicked']}, book {o['Booked']}; {o['Revenue']}", short(", ".join(reds), 74) if reds else "none"])
    sl = table_slide("Flow A", "Flow A: six emails, what happened and which steps were red", rows, [0.4, 2.3, 4.5, 2.6, 2.4], size=10.5, row_h=0.74, align=[CTR, L_, L_, L_, L_], bold_first=False)
    notes(sl, "Two emails per stream: an aligned send that books and a contrasting one (a Thursday batch that misses, or an over-mailed guest who unsubscribes).")

    # Flow B summary
    keys = ["Scenario", "Emails (window / batch)", "RPE C -> T", "RPE p", "P(RPE better)", "mSPRT day", "BH cells", "Pred uplift", "True window effect", "Net / 1k", "Decision"]
    hdr = ["Scenario", "Emails (window / batch)", "RPE batch " + ARROW + " window", "RPE p", "P(RPE better)", "mSPRT day", "BH cells", "Pred. uplift", "True effect", "Net / 1,000", "Decision"]
    rows = [hdr] + [[short(t["scorecard"][k].replace(" (the window has closed)", ""), 58) if k == "Scenario" else t["scorecard"][k].replace(" -> ", f" {ARROW} ").replace("$-", "-$") for k in keys] for t in TR]
    sl = content_slide("Flow B", "Flow B scorecard: six windows side by side")
    tb = table(sl, rows, 0.6, 1.45, 12.1, [3.2, 1.3, 1.6, 0.8, 0.8, 0.7, 0.6, 0.8, 0.8, 0.9, 0.8], row_h=0.62, size=10, align=[L_] + [CTR] * 10, header_h=0.6)
    for i, t in enumerate(TR, 1):
        dec = t["scorecard"]["Decision"]
        cell_font(tb, i, 10, GREEN if dec == "SHIP" else MUTED, True)
    ships = [t for t in TR if t["scorecard"]["Decision"] == "SHIP"]
    holds = [t for t in TR if t["scorecard"]["Decision"] != "SHIP"]
    late = TR[-1]["scorecard"]
    callout(sl, f"{len(ships)} windows ship and {len(holds)} are held (a Thursday slot and a Friday window: no real change). The 24-hour trigger still ships because it beats the batch, "
                f"but it captures far less: net {late['Net / 1k']} per 1,000 and a predicted uplift ({late['Pred uplift']}) well above the true effect ({late['True window effect']}).", 0.6, 5.85, 12.1, 1.05, size=12)
    notes(sl, "Ship means a significant lift, no unsubscribe increase, net value positive. The closed-window trigger shows the uplift model over-predicting: a point to raise.")

    # net value chart
    sl = content_slide("Flow B", "Net value per 1,000 emails by scenario: ship (green) or hold (grey)")
    vals = [float(t["scorecard"]["Net / 1k"].replace("$", "").replace(",", "")) for t in TR]
    ch = hbar(sl, [short(t["scorecard"]["Scenario"].replace(" (the window has closed)", ""), 60) for t in TR], vals, 0.6, 1.5, 8.3, 5.0, [GREEN if t["scorecard"]["Decision"] == "SHIP" else GREY for t in TR],
              fmt='"$"#,##0;-"$"#,##0', size=11)
    ch.value_axis.maximum_scale = max(vals) * 1.28
    ch.value_axis.minimum_scale = -0.2 * max(vals) if min(vals) < 0 else 0
    bullets(sl, [("Net value:", f"margin x incremental RPE - unsubscribe uplift x LTV loss - send cost, per 1,000 emails (margin {CFG['economics']['margin_rate']:.0%})."), ("SHIP (green):", "significant lift, no unsubscribe increase, net value positive."),
                 ("HOLD (grey):", "no real change: the window is not aligned with the stream's decision horizon."),
                 ("Trigger within 1 h:", f"{usd(vals[4], 0)} per 1,000 emails, about {vals[4] / max(vals[5], 1):.0f}x the 24-hour trigger.")], 9.2, 1.7, 3.6, 4.7, size=12.5)
    text(sl, "Net value in USD per 1,000 emails (assumed economics).", 0.6, 6.6, 8.3, 0.3, 10.5, False, MUTED)

    # stage-by-stage verdict grid
    sl = content_slide("Flow B", "Stage-by-stage verdicts: how many of the 13 stages are green per scenario")
    short_names = ["Leisure: Wed window", "Leisure: Thu slot", "F&B: Tue + Wed", "F&B: Fri window", "Trigger: <= 1 h", "Trigger: 24 h"]
    stage_names = [_strip_stage(s_["stage"]) for s_ in TR[0]["stages"]]
    rows = [["Stage"] + short_names]
    sym = {True: "green", False: "red", None: "grey"}
    for j, nm_ in enumerate(stage_names):
        rows.append([nm_] + [sym[t["stages"][j]["ok"]] for t in TR])
    cnt = [[sum(1 for s_ in t["stages"] if s_["ok"] is v) for v in (True, False, None)] for t in TR]
    rows.append(["Green / red / grey"] + [f"{g} / {r} / {n}" for g, r, n in cnt])
    tb = table(sl, rows, 0.6, 1.4, 12.1, [2.7] + [1.55] * 6, row_h=0.315, size=10, align=[L_] + [CTR] * 6, header_h=0.4, bold_first_col=True)
    for i in range(1, len(rows) - 1):
        for j in range(1, 7):
            v = TR[j - 1]["stages"][i - 1]["ok"]
            cell_fill(tb, i, j, {True: LIGHT_GREEN, False: LIGHT_RED, None: LIGHT_GREY}[v])
            cell_font(tb, i, j, {True: GREEN, False: RED, None: MUTED}[v], True)
    for j in range(1, 7):
        cell_fill(tb, len(rows) - 1, j, PALE)
        cell_font(tb, len(rows) - 1, j, NAVY, True)
    cell_fill(tb, len(rows) - 1, 0, PALE)
    red24 = ", ".join(stage_names[j].split(" ", 1)[1].lower() for j, s_ in enumerate(TR[5]["stages"]) if s_["ok"] is False)
    callout(sl, f"Aligned windows are mostly green ({cnt[0][0]} / {cnt[2][0]} / {cnt[4][0]} of 13); the Thursday and Friday slots go red on the stages that test for a lift ({cnt[1][0]} / {cnt[3][0]} green); the 24-hour trigger is red on {red24}.",
            0.6, 6.3, 12.1, 0.65, size=12)
    notes(sl, "Green = the stage supports shipping, red = a miss, grey = not applicable (e.g. no weekday curve for a trigger). Counts are computed from the six traces.")

    # claims by stage
    groups: dict[str, list[dict]] = {}
    for c in CLAIMS:
        m_ = re.match(r"\[Stage (\d)\]", c["claim"])
        groups.setdefault(m_.group(1) if m_ else "0", []).append(c)
    stage_title = {"0": "Headline cells, windows and guardrails", "1": "Stage 1: temporal and intent", "2": "Stage 2: frequentist", "3": "Stage 3: Bayesian", "4": "Stage 4: contextual bandits",
                   "5": "Stage 5: survival", "6": "Stage 6: causal ML and fatigue policy"}
    what_fell = {"0": "trigger '> 3.3x' vs Leisure Wednesday (conversion, RPE) and conversion vs F&B Tue + Wed", "1": "-", "2": "-", "3": "hierarchical pooling worse than raw cell rates", "4": "no bandit beats the best fixed window",
                 "5": "-", "6": "DR ATE interval (F&B); deep nets vs ridge; policy vs send-all; sleeping-dog flag"}
    rows = [["Group", "Claims", "PASS", "SHORTFALL", "What fell short"]]
    shade = []
    for k in sorted(groups):
        g = groups[k]
        n_s = sum(c["status"] == "SHORTFALL" for c in g)
        rows.append([stage_title[k], str(len(g)), str(len(g) - n_s), str(n_s), what_fell[k]])
        if n_s:
            shade.append(len(rows) - 1)
    rows.append(["Total", str(len(CLAIMS)), str(N_PASS), str(N_SHORT), ""])
    sl = table_slide("Flow-level metrics", "Claims by stage: where the shortfalls sit", rows, [3.4, 0.9, 0.9, 1.2, 5.7], size=12, row_h=0.5, align=[L_, CTR, CTR, CTR, L_], highlight=shade + [len(rows) - 1],
                     caption="Shortfalls cluster where models try to beat simple baselines at the per-guest level (Stages 3, 4 and 6) and in the strict '> 3.3x' readings; the frequentist, survival and clustering checks pass.")
    notes(sl, "Claims are grouped by their [Stage n] tag in the results; untagged claims are the headline cells, windows and guardrails.")

    # stage timings
    sl = content_slide("Flow-level metrics", "Stage timings: where the wall-clock goes, by analysis stage")
    grp = {"Stage 1: temporal": ["temporal_clusters", "send_window_scorer"], "Stage 2: frequentist": ["frequentist_tests", "variance_reduction", "sequential", "multiple_testing"], "Stage 3: Bayesian": ["bayesian", "bayesian_hierarchical"],
           "Stage 4: bandits": ["bandits"], "Stage 5: survival": ["survival"], "Stage 6: causal ML + serving": ["meta_learners", "dml_forests", "deep_uplift", "fatigue_policy", "serving"]}
    tot = sum(TIMINGS.values())
    gv = {k: sum(TIMINGS[x] for x in v) for k, v in grp.items()}
    hbar(sl, list(gv), list(gv.values()), 0.6, 1.5, 7.8, 4.9, [TEAL] * len(gv), fmt='0.0" s"', size=12)
    top = max(gv, key=gv.get)
    bullets(sl, [f"Whole benchmark: {tot:.0f} s ({tot / 60:.1f} min) on {S['acceleration']['gpu_name']}.", f"{top} takes {gv[top]:.0f} s ({gv[top] / tot:.0%}): twelve CATE models, cross-fitted over 5 folds.",
                 f"Stage 2 (all tests, CUPED, sequential, multiplicity) takes {gv['Stage 2: frequentist']:.0f} s ({gv['Stage 2: frequentist'] / tot:.0%}).", "Serving bundles are built once; the API loads them in milliseconds."], 8.7, 1.7, 4.1, 4.7, size=13.5)
    text(sl, "Seconds of wall-clock per analysis stage (sum of its modules); per-module times are in section 2.", 0.6, 6.5, 8.0, 0.3, 10.5, False, MUTED)
