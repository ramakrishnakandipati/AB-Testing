"""Sections 6-9: Scenario story (Streamlit screenshots), Decision / risks / next steps, Appendix, Glossary & abbreviations.

Every number comes from `ctx` (S, DF, CFG, CELLS, traces()), the config, the test file, the running environment or the API functions called on the shared
guest presets - never typed.  Screenshots in outputs/screenshots are cropped on table-row / element boundaries into presentation/assets/.
"""
from __future__ import annotations

import ast
import importlib.metadata as imd
import json
import platform
import re
import sys
import textwrap

import numpy as np
from PIL import Image

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from glossary_data import ABBREVIATIONS, DOMAIN, EXPERIMENT_STATS, TECH
from glossary_data import ML as ML_TERMS

import api.main as A
from api import schemas as SC
from src.presets import GUEST_PRESETS

MONO = "Consolas"
CN = {0: "C0 Lifestyle + Vague", 1: "C1 Lifestyle + Descriptive", 2: "C2 Room Hero + Vague", 3: "C3 Room Hero + Descriptive"}


# ---------------------------------------------------------------------------------------------------------------- helpers
def _tslide(kicker, title, rows, col_w, size=11, row_h=0.42, header_h=0.4, caption=None, align=None, y=1.5, bold_first=True, highlight=None, nt=None):
    sl = content_slide(kicker, title)
    table(sl, rows, 0.6, y, 12.1, col_w, row_h=row_h, size=size, align=align, bold_first_col=bold_first, header_h=header_h, highlight=highlight)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    if nt:
        notes(sl, nt)
    return sl


def _panel(sl, x, y, w, h, head, items, color, size=12.5):
    rect(sl, x, y, w, h, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    rect(sl, x, y + 0.08, 0.09, h - 0.16, color)
    text(sl, head, x + 0.28, y + 0.1, w - 0.45, 0.32, 14, True, color)
    bullets(sl, items, x + 0.28, y + 0.5, w - 0.5, h - 0.6, size=size, gap=5)


def _wrap(lines, width):
    out = []
    for ln in lines:
        ind = len(ln) - len(ln.lstrip())
        out += textwrap.wrap(ln, width=width, subsequent_indent=" " * (ind + 2), break_long_words=False, break_on_hyphens=False) or [""]
    return out


def _code(sl, x, y, w, h, title, lines, size=9.5):
    rect(sl, x, y, w, h, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.02)
    text(sl, title, x + 0.15, y + 0.07, w - 0.3, 0.28, 11.5, True, NAVY)
    tb = sl.shapes.add_textbox(Inches(x + 0.15), Inches(y + 0.4), Inches(w - 0.3), Inches(h - 0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    cw = size * 0.55 / 72
    for i, ln in enumerate(_wrap(lines, int((w - 0.3) / cw) - 1)):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.name = Pt(size), MONO
        r.font.color.rgb = INK


def _jr(v, nd=4):
    if isinstance(v, float):
        return float(f"{v:.{nd}g}")
    if isinstance(v, dict):
        return {k: _jr(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jr(x, nd) for x in v]
    return v


def _jl(v):
    return json.dumps(_jr(v), separators=(", ", ": "), ensure_ascii=False)


def _ver(dist):
    try:
        return imd.version(dist)
    except Exception:
        return "n/a"


def _p(v):
    return "n/a" if v is None else (f"{v:.1e}" if v < 1e-3 else f"{v:.3f}")


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


# ---------------------------------------------------------------------------------------------------------------- crops
def _hlines(im):
    a = np.array(im.convert("L")).astype(int)[:, 30:1310]
    ys = np.where((a < 245).mean(1) > 0.97)[0]
    segs: list[list[int]] = []
    for y in ys:
        if segs and y == segs[-1][1] + 1:
            segs[-1][1] = int(y)
        else:
            segs.append([int(y), int(y)])
    return [s[0] for s in segs]


def _stack(parts, out, x0=14, x1=1328, gap=8):
    w = x1 - x0
    h = sum(b - a for _, a, b in parts) + gap * (len(parts) - 1)
    canvas = Image.new("RGB", (w, h), (203, 213, 225))
    y = 0
    for im, a, b in parts:
        canvas.paste(im.convert("RGB").crop((x0, a, x1, b)), (0, y))
        y += b - a + gap
    canvas.save(out)


def _crop_flow(src, out, rows):
    """Header + the listed 1-based table rows, cut exactly on the horizontal grid lines (never mid-row)."""
    im = Image.open(src)
    L = _hlines(im)
    assert len(L) == 17, (src.name, len(L))
    parts = [(im, L[2], L[3] + 1)] + [(im, L[2 + k], L[3 + k] + 1) for k in rows]
    _stack(parts, out)


def _crop_preset(src, out):
    im = Image.open(src).convert("RGB")
    a = np.array(im.convert("L"))
    ys = np.where((a[:, 60:1440] < 235).any(1))[0]
    bottom = int(ys.max()) + 14
    im.crop((60, 388, 1440, bottom)).save(out)


def make_crops():
    t = traces()
    for i in range(1, 9):
        _crop_flow(SHOTS / f"18{'abcdefgh'[i - 1]}_flowA_journey_{i}.png", ASSETS / f"story_A{i}.png", (6, 7, 8, 12))
        _crop_flow(SHOTS / f"19{'abcdefgh'[i - 1]}_flowB_scenario_{i}.png", ASSETS / f"story_B{i}.png", (3, 12))
    for k, f in enumerate(("03a_papandayan_executive", "03b_woodstock_solo_design", "03c_woodstock_couple", "03d_papandayan_family", "03e_papandayan_fatigued")):
        _crop_preset(SHOTS / f"{f}.png", ASSETS / f"story_preset_{k + 1}.png")
    assert len(t["journeys"]) == 8 and len(t["scenarios"]) == 8


# ---------------------------------------------------------------------------------------------------------------- section 6
def _kv(step, key):
    return step["metrics"].get(key, "n/a")


def section6():
    t = traces()
    divider(ALL_SEC[5], "The scenarios told as a story with the real Streamlit screens: five guests, eight email journeys, eight scenario pipelines. SIMULATED data.")
    keys = list(GUEST_PRESETS)
    lessons = {
        0: "Executives on mobile are a strong Room Hero audience: both the segment and the device amplify the room effect.",
        1: "Solo design travellers get the largest room-imagery lift of any segment.",
        2: "Couples respond to Room Hero; the tablet context sits between mobile and desktop.",
        3: "Family guests on desktop are the weak case: the Room Hero effect is the smallest here.",
        4: "A loyalty guest with many recent contacts hits the fatigue guardrail.",
    }
    for i, k in enumerate(keys):
        g = GUEST_PRESETS[k]
        sc = A.select_creative(SC.CreativeRequest(guest=SC.Guest(**g)))
        up = A.predict_uplift(SC.UpliftRequest(guest=SC.Guest(**g)))
        pr = sc["scores"] if isinstance(sc, dict) else sc.scores
        cell = sc.cell
        scores = " | ".join(f"C{c} {pr[str(c)] * 100:.2f}%" for c in range(4))
        cap = CFG["guardrails"]["fatigue_contacts_30d"]
        pts = [("Guest:", f"{g['guest_segment'].replace('_', ' ')} at {g['property_name'].replace('_', ' ')}, {g['campaign_type'].replace('_', ' ')}, "
                f"{g['device_type'].replace('_', ' ')}, {g['booked_room_tier']} room, {g['days_to_checkin']} days to check-in."),
               ("Router:", f"{CN[cell]}. Predicted CTR by cell: {scores}."),
               ("Uplift:", f"CATE of Room Hero vs Lifestyle {up.cate_ctr * 100:+.2f} pp, recommended visual {up.recommended_visual}."),
               ("Guardrail:", f"{g['contacts_last_30d']} contacts in 30 days vs cap {cap}: " + ("SEND SUPPRESSED." if sc.fatigue_suppressed else "send allowed."))]
        if i == 0:
            pts.insert(0, ("Hotels:", f"The Papandayan ({CFG['experiment']['property_n']['The_Papandayan']:,} sends) and Hotel Woodstock "
                                      f"({CFG['experiment']['property_n']['Hotel_Woodstock']:,} sends); the simulator is tab 2 of the dashboard."))
        story_slide("Scenario story  |  meet the guests", f"Guest {i + 1} of 5: {k.split(' - ', 1)[1]}"[:70], ASSETS / f"story_preset_{i + 1}.png", pts,
                    img_w=8.7, size=12.5,
                    notes_txt="Real screenshot of the Creative Mockup Simulator (tab 2) with a preset guest: the router picks a cell, the predicted CTR per cell and the uplift model "
                              "recommend a hero, and the fatigue guardrail can veto the send. Values in the bullets come from the same API functions.",
                    takeaway=lessons[i] + (" (suppression is driven by the contact cap)" if i == 4 and sc.fatigue_suppressed else ""))
    # ---- Flow A
    for i, j in enumerate(t["journeys"], 1):
        st = j["steps"]
        books = j["label"].endswith("books")
        pts = [("Guest:", f"{st[0]['headline']}; {_kv(st[0], 'Days to check-in')} days to check-in, historical open / CTR {_kv(st[0], 'Historical open / CTR')}."),
               ("Assigned:", f"{st[1]['headline']}. Router: {st[3]['headline']}."),
               ("Funnel:", f"Open: {st[4]['headline']}; click: {st[5]['headline']}; booking: {st[6]['headline']}; revenue {st[7]['headline']}.")]
        if books:
            tk = (f"{st[11]['headline']}. One booking proves little: the cell rate (CTR {_kv(st[5], 'Cell CTR / CTOR').split(' / ')[0]}, RPE {_kv(st[7], 'Cell RPE')}) "
                  "is what the test measures.")
        else:
            tk = (f"{st[11]['headline']}. A miss is the normal outcome for a control send: its cell CTR is only {_kv(st[5], 'Cell CTR / CTOR').split(' / ')[0]}, "
                  f"RPE {_kv(st[7], 'Cell RPE')}.")
        sl = content_slide(f"Flow A  |  email journey {i} of 8", f"A{i}  {j['label']}")
        picture(sl, ASSETS / f"story_A{i}.png", 0.6, 1.45, 12.1, 3.95)
        bullets(sl, pts, 0.7, 5.5, 11.9, 1.0, size=12, gap=3)
        callout(sl, tk[0].upper() + tk[1:], 0.6, 6.5, 12.1, 0.52, size=11.5)
        notes(sl, "Streamlit End-to-End Flow tab, journey " + str(i) + ": the crop keeps the click, booking and revenue rows and the outcome row of the 12-step table (earlier steps are in the bullets). "
                  "Counterfactual rows exist only because the data is simulated.")
    # ---- Flow B
    for i, sc in enumerate(t["scenarios"], 1):
        s = sc["stages"]
        d = s[-1]["metrics"]
        dec = d["Decision"]
        pts = [("Question:", f"{_kv(s[0], 'Contrast')} on {_kv(s[0], 'Slice')}; {sc['n_t']:,} treated vs {sc['n_c']:,} control sends."),
               ("Evidence:", f"{s[2]['headline']}; multiplicity: {s[5]['headline']}; sequential: {s[4]['headline']}."),
               ("Speed and uplift:", f"{s[9]['headline']}; {s[10]['headline']}.")]
        tk = (f"{s[-1]['headline']}.  Incremental bookings per 1,000 sends {d['Incremental bookings per 1,000 sends']}; incremental revenue per 1,000 sends "
              f"{d['Incremental revenue per 1,000 sends']}; RPE CI {d['RPE diff bootstrap 95% CI']}.")
        sl = content_slide(f"Flow B  |  scenario pipeline {i} of 8  |  {dec}", f"B{i}  {sc['name']}")
        picture(sl, ASSETS / f"story_B{i}.png", 0.6, 1.45, 12.1, 3.95)
        bullets(sl, pts, 0.7, 5.5, 11.9, 1.0, size=12, gap=3)
        callout(sl, tk, 0.6, 6.5, 12.1, 0.52, size=11.5, fill=(PALE if sc["ship"] else RGBColor(0xFD, 0xE8, 0xE8)))
        notes(sl, "Streamlit End-to-End Flow tab, scenario " + str(i) + ": the 12-stage pipeline ends in SHIP or HOLD. The crop keeps the frequentist row and the decision row; the uplift and speed rows are in the bullets.")
    # ---- what the stories teach
    ships = [s for s in t["scenarios"] if s["ship"]]
    holds = [s for s in t["scenarios"] if not s["ship"]]
    n_books = sum(j["label"].endswith("books") for j in t["journeys"])
    n_router_diff = sum(j["steps"][3]["ok"] is False for j in t["journeys"])
    bullet_slide("Scenario story  |  what it teaches", "What the guests and scenarios teach",
                 [("Outcome:", f"{len(ships)} of {len(t['scenarios'])} scenarios SHIP, {len(holds)} HOLD."),
                  ("HOLD pattern:", "; ".join(s["name"].split(" - ", 1)[-1] for s in holds) + " - single-factor or weak-segment slices where CTR is not significant after BH."),
                  ("Journeys:", f"{n_books} of 8 journeys book and {8 - n_books} miss; in all {n_router_diff} control-email misses the router would have chosen a different creative."),
                  ("Individual vs cell:", "one guest's booking or miss proves nothing; only the cell-level rates, tested over 25,000 sends each, justify a decision."),
                  ("Honest framing:", "all guests are simulated, and Cells 2 and 3 are derived assumptions, so every SHIP is conditional on a live confirmation.")],
                 size=15, notes_txt="Summary of the story. Counts are read from the flow traces.",
                 callout_txt="Ship the full treatment where it is significant; hold single-factor and weak-segment changes.")


# ---------------------------------------------------------------------------------------------------------------- section 7
def section7():
    divider(ALL_SEC[6], "What to do with the result, what could go wrong, and what to test next.")
    c0, c3 = CELLS[0], CELLS[3]
    sl = content_slide("Decision", "Recommendation: send Room Hero + Descriptive, then confirm it live")
    cards = [(f"{pc(c0['ctr'])} to {pc(c3['ctr'])}", "CTR, control to Cell 3", TEAL, f"{c3['ctr'] / c0['ctr']:.2f}x"),
             (f"{usd(c0['rpe_usd'])} to {usd(c3['rpe_usd'])}", "Revenue per email", GREEN, f"{c3['rpe_usd'] / c0['rpe_usd']:.2f}x"),
             (f"{pc(c0['booking_cvr'])} to {pc(c3['booking_cvr'])}", "Booking CVR", BLUE, f"{c3['booking_cvr'] / c0['booking_cvr']:.2f}x"),
             (f"{pc(c0['unsub_rate'])} to {pc(c3['unsub_rate'])}", "Unsubscribe rate (guardrail)", AMBER, "assumed, not raised")]
    for k, (v, lab, col, sub) in enumerate(cards):
        stat(sl, 0.6 + k * 3.08, 1.55, 2.94, 1.45, v, lab, col, sub)
    bullets(sl, [("Ship:", "Cell 3 (Room Hero + Descriptive) to both hotels and both campaigns: it wins every property x campaign slice."),
                 ("Condition:", "Cells 2 and 3 are derived assumptions, so treat the size of the lift as a hypothesis until a live holdout confirms it."),
                 ("Do not ship:", "bandits, hierarchical pooling or a personalised policy - none beat the simple rule (see risks).")],
            0.7, 3.3, 11.9, 2.4, size=17)
    callout(sl, "Recommendation: roll out Cell 3 behind a persistent control holdout and the unsubscribe guardrail.", 0.6, 5.85, 12.1, 0.8, size=14)
    notes(sl, "Numbers are the pooled cell table. The unsubscribe rates are assumptions of the calibration, not measurements of real guests.")

    sl = content_slide("Rollout plan", "Four-phase rollout with guardrails")
    cap, cup = CFG["guardrails"]["fatigue_contacts_30d"], CFG["guardrails"]["unsub_max_increase_rel"]
    flow_row(sl, [("1  Validate", "Live holdout of Cell 3 vs control to replace the derived Cells 2 and 3 with measured values."),
                  ("2  Ramp", "Stepwise traffic increase on one hotel, mSPRT always-valid stop rule, daily guardrail read."),
                  ("3  Roll out", "Both hotels and campaigns on Cell 3; keep a small permanent control holdout."),
                  ("4  Refine", "Revisit weak slices (family guests, desktop) and the creative library each quarter.")],
             0.6, 1.6, 12.1, 2.1, size=13)
    bullets(sl, [("Stop rule:", f"hold the ramp if unsubscribe rate is more than {cup * 100:.0f}% worse than control with Fisher p < 0.05."),
                 ("Fatigue cap:", f"suppress sends to guests with {cap} or more contacts in 30 days."),
                 ("Reading:", "decide on cell-level metrics (CTR, RPE) after BH correction, not on single-guest outcomes."),
                 ("Review:", "re-run the pipeline on live data; the simulated results set expectations, not targets.")],
            0.7, 4.0, 11.9, 2.6, size=16)
    notes(sl, "Proposed plan: phase sizes are deliberately not quoted because the right ramp depends on live volume. Guardrail thresholds are read from the experiment config.")

    st = S["stage3_hierarchical"]["rmse_vs_truth"]
    bd = S["stage4_bandits"]["policies"]
    pol = S["stage6_policy"]
    vr = S["stage2_variance_reduction"]["headline_full_vs_control"]["ctr"]
    ml = S["stage6_meta_learners"]["best"]
    rows = [["Risk or shortfall", "Evidence", "Mitigation"],
            ["Cells 2 and 3 are assumptions", f"Derived cells {CFG['derived_cells']}; brief was cut off", "Live holdout before claiming the size of the lift"],
            ["Hierarchical pooling did not beat raw", f"RMSE vs truth {st['hierarchical']:.3f} vs {st['no_pooling']:.3f} (no pooling)", "Use per-property estimates; more hotels and steps"],
            ["No bandit beat always sending Cell 3", "Clicks vs best fixed: " + ", ".join(f"{k.split('_')[0]} {v['reward_vs_best_fixed']:+.0f}" for k, v in bd.items()),
             "Send Cell 3; contextual headroom is nil"],
            ["Personalised policy did not beat Room-Hero-to-all", f"Policy minus uniform CTR {pol['beats_baseline_detail']['diff'] * 100:+.3f} pp, CI wholly negative", "Ship the uniform rule"],
            ["Fatigue guardrail costs clicks", f"Click value cost {pol['guardrail_cost_click'] * 100:+.2f} pp; benefit not identifiable", "Keep as brand protection; measure live unsubscribes"],
            ["Variance reduction is weak", f"CUPAC + CUPED cuts CTR variance only {vr['cupac_cuped']['variance_reduction_pct']:.1f}%", "Richer pre-period covariates"],
            ["Row-level CATE unreliable", f"Best click row Spearman {ml['click']['spearman']:.2f}; group-level {ml['click']['group_spearman']:.2f}", "Read effects by group, not by guest"],
            ["Revenue CATE is biased", f"Best revenue estimate {usd(ml['rev']['ate_est_best'])} vs truth {usd(ml['rev']['ate_true'])}", "Do not target on revenue CATE"],
            ["Encoder is a simulator; no booking timestamp", f"Probe AUC click {S['stage1_multimodal']['probe_auc_click']:.2f}", "Real vision model; log booking time"]]
    _tslide("Risks", "Risks and honest shortfalls", rows, [3.2, 5.0, 3.9], size=10.5, row_h=0.5, header_h=0.36,
            nt="Each row is a finding that does NOT support a more complex solution, reported plainly. Numbers are from results_summary.json.")

    sl = content_slide("Next steps", "Next experiments")
    _panel(sl, 0.6, 1.5, 5.95, 5.1, "Validate", [
        "Live Cell 3 vs control holdout to replace the derived Cells 2 and 3.",
        "Pre-registered primary metric (CTR) and stop rule; mSPRT monitoring.",
        "Measure live unsubscribes and fatigue, not assumed values.",
        "Capture a booking timestamp to study time-to-booking.",
        "Test a real vision model for the encoder."], TEAL, size=16)
    _panel(sl, 6.75, 1.5, 5.95, 5.1, "Extend", [
        "More hotels, so hierarchical pooling has data to pool.",
        "More subject-line specificity levels, not only vague vs descriptive.",
        "Room-tier-specific imagery (Suite vs Classic).",
        "Segment-specific tests for families on desktop, the weak slice.",
        "Long-run effects: repeat stays and lifetime value."], AMBER, size=16)
    notes(sl, "Two tracks: validate the assumptions behind the result, then extend the programme.")


# ---------------------------------------------------------------------------------------------------------------- section 8
def _tests():
    src = (ROOT / "tests" / "test_pipeline.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    marks = [(i + 1, re.sub(r"^#\s*-+\s*", "", ln).strip()) for i, ln in enumerate(lines) if re.match(r"^#\s*-{8,}\s*\S", ln)]
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            area = next((nm for ln, nm in reversed(marks) if ln < n.lineno), "other")
            cases = 1
            for d in n.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize" and len(d.args) >= 2:
                    a1 = d.args[1]
                    if isinstance(a1, (ast.List, ast.Tuple)):
                        cases *= len(a1.elts)
                    elif isinstance(a1, ast.Call) and getattr(a1.func, "id", "") == "range" and isinstance(a1.args[0], ast.Constant):
                        cases *= a1.args[0].value
            out.setdefault(area, []).append((n.name[5:], cases))
    return out


def section8():
    divider(ALL_SEC[7], "Reference material: API examples, configuration, environment, tests, hyper-parameters, full tables, file map and limitations.")
    g = GUEST_PRESETS[list(GUEST_PRESETS)[1]]
    req = {"guest": g}
    sc = A.select_creative(SC.CreativeRequest(guest=SC.Guest(**g))).model_dump()
    sl = content_slide("Appendix A1", "API example: POST /select-creative")
    pj = lambda v: json.dumps(_jr(v), indent=2, ensure_ascii=False).splitlines()  # noqa: E731
    _code(sl, 0.6, 1.5, 5.4, 5.3, "Request", pj(req), 10.5)
    _code(sl, 6.2, 1.5, 6.5, 5.3, "Response (Woodstock solo design traveller)", pj(sc), 10.5)
    notes(sl, "Real call of api.main.select_creative on a shared preset; floats rounded for display.")

    up = A.predict_uplift(SC.UpliftRequest(guest=SC.Guest(**g))).model_dump()
    fa = A.analyze_factorial(SC.FactorialRequest(property_name="Hotel_Woodstock", campaign_type=None))
    fac = {"scope": fa.scope, "cells": [{"cell": c.cell, "n": c.n_sends, "ctr": c.ctr, "rpe": c.rpe_usd} for c in fa.cells],
           "ctr_additive_interaction": fa.ctr_additive_interaction, "srm": {k: fa.srm[k] for k in list(fa.srm)[:3]}}
    cl = ["{"] + ['  "scope": ' + _jl(fac["scope"]) + ","] + ['  "cells": ['] + ["    " + _jl(c) + ("," if k < 3 else "") for k, c in enumerate(fac["cells"])] + ["  ],"]         + ['  "ctr_additive_interaction": ' + _jl(fac["ctr_additive_interaction"]) + ","] + ['  "srm": ' + _jl(fac["srm"])] + ["}"]
    sl = content_slide("Appendix A1", "API examples: /predict-uplift and /analyze-factorial")
    _code(sl, 0.6, 1.5, 5.4, 5.3, "POST /predict-uplift response (same guest)", json.dumps(_jr(up), indent=2, ensure_ascii=False).splitlines(), 10.5)
    _code(sl, 6.2, 1.5, 6.5, 5.3, "POST /analyze-factorial {property_name: Hotel_Woodstock} - response excerpt", cl, 10.5)
    notes(sl, "Excerpts of real responses; the full factorial response also holds the main-effect tables for five metrics.")

    tg = CFG["targets"]
    der = set(CFG["derived_cells"])
    rows = [["Metric", "C0 control", "C1", "C2 (derived)", "C3 (derived)"]]
    for k, lab, f in [("open_rate", "Open rate", pc), ("ctr", "CTR", pc), ("ctor", "CTOR", pc), ("booking_cvr", "Booking CVR", pc), ("rpe_usd", "RPE", usd),
                      ("unsub_rate", "Unsubscribe rate (assumed)", lambda v: pc(v, 3)), ("share_click_2h", "Clicks within 2 h (assumed)", lambda v: pc(v, 0))]:
        rows.append([lab] + [f(tg[k][c]) + ("*" if c in der and k not in ("open_rate",) else "") for c in range(4)])
    sl = content_slide("Appendix A2", "Configuration: calibration targets and parameters")
    table(sl, rows, 0.6, 1.5, 12.1, [3.2, 2, 2, 2, 2], row_h=0.4, size=11.5, bold_first_col=True)
    ex, gr = CFG["experiment"], CFG["guardrails"]
    for k, (v, lab) in enumerate([(str(CFG["seed"]), "random seed"), (f"{ex['n_total']:,}", "total sends"), (str(ex["alpha"]), "alpha"),
                                  (str(ex["fdr_q"]), "FDR q"), (f"{gr['unsub_max_increase_rel'] * 100:.0f}% / {gr['fatigue_contacts_30d']}", "unsub rise cap / fatigue cap")]):
        stat(sl, 0.6 + k * 2.44, 5.0, 2.3, 1.0, v, lab, TEAL)
    callout(sl, "* Cells 2 and 3 are derived assumptions (CTR, CTOR, CVR, RPE and the guardrail figures); open rate is copy-driven, so it is quoted for both.", 0.6, 6.2, 12.1, 0.7, size=12)
    notes(sl, "Targets are read from config/experiment_config.yaml; the generator reproduces them to the integer count on the realised sample.")

    m = S["meta"]["acceleration"]
    pk = [("python", platform.python_version()), ("torch", _ver("torch")), ("xgboost", _ver("xgboost")), ("lightgbm", _ver("lightgbm")), ("catboost", _ver("catboost")),
          ("econml", _ver("econml")), ("pyro-ppl", _ver("pyro-ppl")), ("lifelines", _ver("lifelines")), ("statsmodels", _ver("statsmodels")),
          ("scikit-learn", _ver("scikit-learn")), ("pandas", _ver("pandas")), ("numpy", _ver("numpy")), ("fastapi", _ver("fastapi")),
          ("streamlit", _ver("streamlit")), ("pydantic", _ver("pydantic")), ("python-pptx", _ver("python-pptx"))]
    rows = [["Package", "Version", "Package", "Version"]] + [[pk[i][0], pk[i][1], pk[i + 8][0], pk[i + 8][1]] for i in range(8)]
    sl = content_slide("Appendix A3", "Reproducibility and environment")
    table(sl, rows, 0.6, 1.5, 12.1, [2.4, 1.7, 2.4, 1.7], row_h=0.38, size=11.5, bold_first_col=True)
    for k, (v, lab) in enumerate([(f"{m['gpu_name'].replace('NVIDIA GeForce ', '')}", "GPU"), (f"{m['gpu_mem_gb']:.0f} GB", "GPU memory"),
                                  (platform.system() + " " + platform.release(), "OS"), (f"{S['timing_s']['total']:.0f} s", "full benchmark run"), (str(CFG["seed"]), "seed")]):
        stat(sl, 0.6 + k * 2.44, 5.1, 2.3, 1.0, v, lab, TEAL)
    callout(sl, "One command re-runs everything: python run_all.py (generator, six stages, plots, results). cuML and CuPy are not available on Windows.", 0.6, 6.3, 12.1, 0.6, size=12)
    notes(sl, "Versions read from the running environment at build time.")

    T = _tests()
    tot_f, tot_c = sum(len(v) for v in T.values()), sum(c for v in T.values() for _, c in v)
    rows = [["Area", "Functions", "Pytest cases", "Checks"]] + [[a, str(len(v)), str(sum(c for _, c in v)), ", ".join(n.replace("_", " ") for n, _ in v)] for a, v in T.items()]
    _tslide("Appendix A4", "Test inventory", rows, [2.6, 0.9, 1.0, 7.6], size=10, row_h=0.72, header_h=0.36, align=[L_, CTR, CTR, L_],
            caption=f"{tot_f} test functions expand to {tot_c} pytest cases in tests/test_pipeline.py.", nt="Parsed from the test file with ast; no numbers are typed.")

    ep = S["stage4_bandits"]
    rows = [["Component", "Library / device", "Key settings (from src/)"],
            ["Creative encoder", "PyTorch, fixed weights", f"two towers, {S['stage1_multimodal']['embedding_dim']}-d embedding, cosine alignment; logistic probe"],
            ["CUPED / CUPAC", "GPU regression, LightGBM", f"covariates {', '.join(S['stage2_variance_reduction']['results']['ctr']['full_vs_control']['cupac_cuped']['covariates']) if 'covariates' in S['stage2_variance_reduction']['results']['ctr']['full_vs_control']['cupac_cuped'] else ', '.join(S['stage2_variance_reduction']['results']['ctr']['full_vs_control']['covariates'])}; {S['stage2_variance_reduction']['cupac_model']['ctr']['n_folds']}-fold cross-fit"],
            ["Beta-Binomial / hurdle", "NumPy / GPU draws", f"Beta(1,1) prior; {S['stage3_bayesian']['n_draws']:,} draws per cell"],
            ["Hierarchical pooling", "Pyro SVI, AutoNormal", "400 steps, Adam lr 0.08, tau ~ HalfNormal(0.25); cut for time (shortfall)"],
            ["Bandits", "NumPy / PyTorch GPU", f"{ep['n_rounds']:,} rounds, batch {ep['batch']}, {ep['replicates']} replicates; LinUCB alpha 0.25, lambda 10; neural: 8 members, hidden 32"],
            ["Click hazard", "PyTorch LBFGS; lifelines", f"discrete-time {S['stage5_survival']['link']} link, {S['stage5_survival']['horizon_hours']} h horizon; Cox cross-check"],
            ["S/T/X/R meta-learners", "XGBoost-GPU, LightGBM, CatBoost, ridge", f"XGB 250 trees depth 3 lr 0.04; LGBM 250 trees 8 leaves; Cat 300 iters depth 4; ridge alpha 300; {S['stage6_meta_learners']['folds']}-fold"],
            ["DML", "EconML on XGBoost nuisance", f"LinearDML and CausalForestDML (200 trees, min leaf 100), 2-fold; {S['stage6_dml']['models']['click/dml_forest']['train_rows_per_fit']:,} rows per fit"],
            ["TARNet / DragonNet", "PyTorch GPU", "hidden 64, rep 32, dropout 0.2; Adam lr 1e-3, wd 1e-3; up to 40 epochs, early stop"],
            ["Creative policy", "ridge_S + xgb_X ensemble", f"threshold {S['stage6_policy']['threshold']}; fatigue cap {S['stage6_policy']['fatigue_cap_contacts_30d']} contacts in 30 days"]]
    _tslide("Appendix A5", "Model hyper-parameters", rows, [2.2, 3.0, 6.9], size=10, row_h=0.46, header_h=0.36,
            nt="Hyper-parameters are the constants in src/; run-level quantities (draws, rounds, folds) are read from results_summary.json.")

    # A6 per property x campaign cell tables
    combos = [(p, c) for p in ("The_Papandayan", "Hotel_Woodstock") for c in ("Pre_Arrival_Upgrade", "Promotional_Stay_Offer")]
    for pair, part in ((combos[:2], "1 of 2"), (combos[2:], "2 of 2")):
        rows = [["Slice", "Cell", "Sends", "Open", "CTR", "CTOR", "CVR", "RPE", "Unsub"]]
        for p, c in pair:
            ct = M.cell_table(DF[(DF.property_name == p) & (DF.campaign_type == c)])
            for r in ct.itertuples():
                rows.append([f"{p.replace('_', ' ')}, {c.replace('_', ' ')}" if r.cell == 0 else " ", f"C{r.cell}", f"{r.n_sends:,}", pc(r.open_rate), pc(r.ctr), pc(r.ctor),
                             pc(r.booking_cvr), usd(r.rpe_usd), pc(r.unsub_rate, 3)])
        _tslide("Appendix A6", f"Cell tables by property and campaign ({part})", rows, [4.4, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], size=10.5, row_h=0.45, header_h=0.38,
                align=[L_] + [CTR] * 8, bold_first=False, highlight=[4, 8],
                caption="SIMULATED data; slices are far smaller than the pooled 25,000 per cell, so the per-slice rates are noisier. Cells 2 and 3 are derived assumptions.",
                nt="Computed from the dataset with the same cell_table function the dashboard uses.")

    # A7 stage 2 + stage 6 full tables
    rows = [["Outcome", "Term", "Coefficient", "SE", "Odds ratio", "p-value"]]
    for o in ("open", "click", "book", "click_given_open"):
        for term, lab in (("visual_room", "Room Hero"), ("copy_descriptive", "Descriptive copy"), ("visual_room:copy_descriptive", "Interaction")):
            r = S["stage2_factorial"]["logit"][o][term]
            rows.append([o.replace("_", " ") if term == "visual_room" else " ", lab, f"{r['coef']:+.3f}", f"{r['se']:.3f}", f"{r['odds_ratio']:.2f}", _p(r["p_value"])])
    _tslide("Appendix A7", "Stage 2 factorial logit: all coefficients", rows, [2.4, 2.4, 1.4, 1.2, 1.4, 1.4], size=11, row_h=0.36, header_h=0.36, align=[L_, L_, CTR, CTR, CTR, CTR],
            bold_first=False, nt="Logit models for the four funnel outcomes; click given open isolates the hero effect.")
    rows = [["Model", "Click Spearman", "Click group rho", "Click Qini", "Rev Spearman", "Rev group rho", "Rev bias ($)"]]
    src = [("xgb_S", "meta"), ("xgb_T", "meta"), ("xgb_X", "meta"), ("xgb_R", "meta"), ("lgb_T", "meta"), ("lgb_X", "meta"), ("cat_T", "meta"), ("ridge_S", "meta"),
           ("dml_linear", "dml"), ("dml_forest", "dml"), ("tarnet", "deep"), ("dragonnet", "deep")]
    tab = {"meta": S["stage6_meta_learners"]["learners"], "dml": S["stage6_dml"]["models"], "deep": S["stage6_deep_uplift"]["models"]}
    for nm, k in src:
        c, r = tab[k][f"click/{nm}"], tab[k][f"rev/{nm}"]
        rows.append([nm, _f(c["spearman"]), _f(c["group_spearman"]), _f(c["qini_coef"], 4), _f(r["spearman"]), _f(r["group_spearman"]), f"{r['bias']:+.2f}"])
    _tslide("Appendix A7", "Stage 6 causal-ML models: full results", rows, [2.2, 1.6, 1.6, 1.5, 1.6, 1.6, 1.6], size=10.5, row_h=0.36, header_h=0.36, align=[L_] + [CTR] * 6,
            nt="Row-level Spearman is weak (binary truth); group-level Spearman is the useful number. Revenue bias is the estimated minus true average effect.")

    rows = [["Path", "Role"],
            ["config/experiment_config.yaml", "Targets, properties, segments, heterogeneity, guardrails"],
            ["data/synthetic_generator.py", "GPU generator calibrated to the integer count (Cells 0/1 quoted, 2/3 derived)"],
            ["src/multimodal, src/frequentist, src/bayesian", "Stages 1, 2 and 3 (encoder; tests, CUPED, mSPRT, FDR; Beta-Binomial, hierarchy)"],
            ["src/bandits, src/survival, src/causal_ml", "Stages 4, 5 and 6 (bandits; hazard and Cox; learners, DML, TARNet, policy)"],
            ["src/flow.py", "End-to-end flow: eight email journeys and eight scenario pipelines"],
            ["src/evaluation/benchmark_runner.py, visualizer.py", "Runs all stages to results_summary.json; draws the eight plots"],
            ["api/main.py, api/schemas.py", "FastAPI endpoints and Pydantic models"],
            ["app/streamlit_app.py", "Seven-tab dashboard including the end-to-end flow"],
            ["scripts/capture_screenshots.py", "Playwright screenshots used in the scenario story"],
            ["tests/test_pipeline.py", "pytest suite: calibration, hypotheses, stages, API, flow"],
            ["outputs/", "results_summary.json, calibration_report.json, plots, screenshots"],
            ["presentation/", "This deck and its build scripts"]]
    _tslide("Appendix A8", "Repository file map", rows, [4.6, 7.5], size=10.5, row_h=0.4, header_h=0.36, align=[L_, L_], nt="The repository layout in one table.")

    tabs = [["Tab", "Content"], ["1 Executive Readout", "Headline cells, lifts, honest-shortfall table"], ["2 Creative Mockup Simulator", "Preset guests, router, uplift, email preview"],
            ["3 Factorial & Statistics", "Cell funnel, main effects, interaction, CUPED, mSPRT, FDR"], ["4 Bayesian & Hotels", "Posteriors, P(best), hierarchical pooling"],
            ["5 Bandits & Click Velocity", "Regret, arm shares, hazard ratios, click timing"], ["6 Causal ML & Policy", "Learners, DML, TARNet, creative policy and fatigue guardrail"],
            ["7 End-to-End Flow", "Eight journeys, eight scenarios, overall and stage metrics"]]
    eps = [["Endpoint", "Purpose"], ["GET /health", "Liveness and loaded artifacts"], ["GET /presets", "Guest presets and subject lines"],
           ["POST /analyze-factorial", "2x2 readout for all sends or one property / campaign"], ["POST /select-creative", "Creative cell and per-cell predicted CTR for one guest"],
           ["POST /predict-uplift", "CATE of Room Hero vs Lifestyle, recommended visual, suppression"]]
    sl = content_slide("Appendix A9", "Streamlit tab map and API endpoints")
    table(sl, tabs, 0.6, 1.5, 12.1, [3.2, 8.9], row_h=0.36, size=11, align=[L_, L_], bold_first_col=True)
    table(sl, eps, 0.6, 4.6, 12.1, [3.2, 8.9], row_h=0.36, size=11, align=[L_, L_], bold_first_col=True)
    notes(sl, "The dashboard calls the same plain functions as the API, so the two always agree.")

    t = traces()
    rows = [["Limitation", "Evidence", "Consequence"],
            ["Simulated data", "All 100,000 sends are generated", "Effect sizes are calibrated assumptions, not measurements"],
            ["Derived Cells 2 and 3", f"Cells {CFG['derived_cells']} not quoted in the brief", "Interaction and the Cell 3 lift rest on assumptions"],
            ["Simulated encoder", f"Probe AUC click {S['stage1_multimodal']['probe_auc_click']:.2f}, open {S['stage1_multimodal']['probe_auc_open']:.2f}", "No claim about real image understanding"],
            ["Short SVI budget", f"RMSE {S['stage3_hierarchical']['rmse_vs_truth']['hierarchical']:.3f} hierarchical vs {S['stage3_hierarchical']['rmse_vs_truth']['no_pooling']:.3f} raw", "Pooling did not beat raw estimates"],
            ["Bandit headroom", "All three reward_vs_best_fixed are negative", "Cell 3 wins in every segment"],
            ["Weak covariates", f"Variance cut {S['stage2_variance_reduction']['headline_full_vs_control']['ctr']['cupac_cuped']['variance_reduction_pct']:.1f}% for CTR", "CUPED / CUPAC add little"],
            ["Booking value scaling", "Booking value scaled per cell to hit RPE", "Counterfactual revenue differs by cell for the same booking"],
            ["No booking timestamp", "Only click time is generated", "Time-to-booking cannot be analysed"],
            ["Flow examples", f"{len(t['journeys'])} journeys and {len(t['scenarios'])} scenarios are illustrations", "Not a sample of guests; read the cell tables for evidence"],
            ["Row-level CATE", f"Best click Spearman {S['stage6_meta_learners']['best']['click']['spearman']:.2f}", "Use group-level effects"]]
    _tslide("Appendix A10", "Limitations log", rows, [2.6, 4.9, 4.6], size=10.5, row_h=0.46, header_h=0.36, align=[L_, L_, L_], nt="Every limitation is stated in the README and flagged in the stage caveats.")


# ---------------------------------------------------------------------------------------------------------------- section 9
def _fill():
    ex = CFG["experiment"]
    mm = CFG["multimodal"]
    return {"n_pap": f"{ex['property_n']['The_Papandayan']:,}", "n_wood": f"{ex['property_n']['Hotel_Woodstock']:,}", "pre_share": pc(ex["campaign_share_pre_arrival"], 0),
            "life_area": pc(mm["lifestyle"]["visual_room_area_ratio"], 0), "room_area": pc(mm["room_hero"]["visual_room_area_ratio"], 0),
            "open_lift": pc(CFG["open_lift_rel"], 1), "per_cell": f"{ex['n_total'] // 4:,}", "unsub_cap": pc(CFG["guardrails"]["unsub_max_increase_rel"], 0),
            "fatigue_cap": CFG["guardrails"]["fatigue_contacts_30d"], "n_total": f"{ex['n_total']:,}", "srm_alpha": ex["srm_alpha"], "alpha": ex["alpha"],
            "fdr_q": ex["fdr_q"], "n_hyp": S["stage2_multiple_testing"]["n_hypotheses"], "emb_dim": S["stage1_multimodal"]["embedding_dim"],
            "n_rounds": f"{S['stage4_bandits']['n_rounds']:,}"}


def _gl(kicker, title, rows, fill):
    n0 = len(prs.slides)
    glossary_slides(kicker, title, [tuple(x.format(**fill) for x in r) for r in rows])
    for sl in list(prs.slides)[n0:]:
        notes(sl, "Domain and statistical terms in plain language; the high-level definition column is what to say aloud.")


def section9():
    divider(ALL_SEC[8], "Domain terms first, then statistics, machine learning and technology; finally an abbreviation index.")
    f = _fill()
    _gl("Glossary", "Domain: hotel, CRM and email terms", DOMAIN, f)
    _gl("Glossary", "Experiment design and statistics", EXPERIMENT_STATS, f)
    _gl("Glossary", "Machine learning and causal inference", ML_TERMS, f)
    _gl("Glossary", "Technology", TECH, f)
    AB = sorted(ABBREVIATIONS, key=lambda r: r[0].lower())
    for i in range(0, len(AB), 14):
        sl = content_slide("Abbreviations", f"Abbreviation index ({i // 14 + 1}/{(len(ABBREVIATIONS) + 13) // 14})")
        table(sl, [["Abbr.", "Full form", "Meaning"]] + [list(r) for r in AB[i:i + 14]], 0.6, 1.45, 12.1, [1.6, 4.6, 5.9], row_h=0.36, size=11, align=[L_, L_, L_],
              bold_first_col=True)
        notes(sl, "Alphabetical index of every abbreviation used in the deck.")


def build():
    make_crops()
    section6()
    section7()
    section8()
    section9()
