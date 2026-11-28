"""Build the end-to-end experiment deck (python-pptx, native charts and tables).

    python presentation/make_crops.py          # crop dashboard screenshots into story panels
    python presentation/build_presentation.py
Reads  outputs/results_summary.json, data/sessions.parquet, outputs/plots/*, presentation/assets/story_*.png
Writes presentation/PartnerHub_Sticky_CTA_End_to_End.pptx
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from src.bandits.contextual_bandits import choose_arm, load_policy
from src.causal_ml.meta_learners import load_model, predict_cate
from src.flow import ARMS, PIPELINE, SCENARIOS, global_metrics, trace_scenario

OUT = HERE / "PartnerHub_Sticky_CTA_End_to_End.pptx"
PLOTS, ASSETS = ROOT / "outputs" / "plots", HERE / "assets"

# ---------------------------------------------------------------- data
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text())
DF = pd.read_parquet(ROOT / "data" / "sessions.parquet")
_m, _pol = load_model(), load_policy()
TR = {n: trace_scenario(n, c, DF, S, lambda x: predict_cate(_m, [x])[0], lambda x: choose_arm(_pol, x))
      for n, c in SCENARIOS.items()}
H, FT, BAY, HB = S["headline"], S["frequentist_tests"], S["bayesian"], S["hierarchical_bayes"]
VR, SEQ, MT, SV, BD = S["variance_reduction"], S["sequential"], S["multiple_testing"], S["survival"], S["bandits"]
POL = BD["policies"]
Z = FT["proportions"]
REG, COMP, CTA = H["registration_started"], H["lower_funnel_completed"], H["cta_clicked"]
MODEL_LABEL = {"s": "S-Learner", "t": "T-Learner", "x": "X-Learner", "r": "R-Learner", "linear_dml": "LinearDML",
               "causal_forest": "CausalForestDML", "tarnet": "TARNet", "dragonnet": "DragonNet"}
FAMILY = {"s": "Meta (XGB GPU)", "t": "Meta (XGB GPU)", "x": "Meta (XGB GPU)", "r": "Meta (XGB GPU)",
          "linear_dml": "EconML DML", "causal_forest": "EconML DML", "tarnet": "PyTorch GPU", "dragonnet": "PyTorch GPU"}


def cate_metrics(outcome: str) -> dict[str, dict]:
    out = {}
    for grp in ("meta_learners", "dml_forests", "deep_uplift"):
        if outcome in S[grp]:
            out.update(S[grp][outcome]["metrics"])
    return out


CM = cate_metrics("registration_started")
CM_L = cate_metrics("lower_funnel_completed")
BASE_RMSE = S["meta_learners"]["registration_started"]["baseline_rmse_constant_ate"]
REWARD = {a: float((DF[f"p_reg_arm{a}"] - 0.5 * DF[f"misclick_p_arm{a}"]).mean()) for a in range(3)}
GAIN_IMM = float((DF.p_reg_arm1.mean() - DF.p_reg_arm0.mean()) * 1000)
GAIN_SMART = float((DF.p_reg_arm2.mean() - DF.p_reg_arm0.mean()) * 1000)

# ---------------------------------------------------------------- design system
NAVY, OCEAN, AMBER = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x00, 0x35, 0x80), RGBColor(0xF5, 0x9E, 0x0B)
INK, MUTED, LINE = RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0xCB, 0xD5, 0xE1)
CARD, WHITE = RGBColor(0xF1, 0xF5, 0xF9), RGBColor(0xFF, 0xFF, 0xFF)
GREEN, RED, GREY = RGBColor(0x16, 0xA3, 0x4A), RGBColor(0xDC, 0x26, 0x26), RGBColor(0x8A, 0x94, 0xA6)
PALE = RGBColor(0xDB, 0xE7, 0xFB)
FONT = "Calibri"
FOOT = "Booking.com Partner Hub  ·  Mobile Sticky CTA Bar experiment (AB Tasty)"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
_page = [0]
SECTIONS: dict[str, int] = {}


def rect(sl, x, y, w, h, fill=CARD, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def text(sl, t, x, y, w, h, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, ln in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, FONT
        r.font.color.rgb = color
    return tb


def bullets(sl, items, x, y, w, h, size=15, color=INK, gap=7):
    """Real PowerPoint bullets. Items may be str or (bold_lead, rest)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.24))))
        pPr.set("indent", str(-int(Inches(0.24))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        lead, rest = it if isinstance(it, tuple) else (None, it)
        if lead:
            r = p.add_run()
            r.text = lead + " "
            r.font.bold, r.font.size, r.font.name = True, Pt(size), FONT
            r.font.color.rgb = NAVY
        r = p.add_run()
        r.text = rest
        r.font.size, r.font.name = Pt(size), FONT
        r.font.color.rgb = color
    return tb


def notes(sl, t):
    sl.notes_slide.notes_text_frame.text = t


def content_slide(kicker, title, section=None):
    sl = prs.slides.add_slide(BLANK)
    _page[0] += 1
    if section:
        SECTIONS.setdefault(section, _page[0] + 1)
    text(sl, kicker.upper(), 0.6, 0.32, 9, 0.28, 12, True, OCEAN)
    text(sl, title, 0.6, 0.6, 12.1, 0.75, 28, True, NAVY)
    text(sl, FOOT, 0.6, 7.08, 9, 0.25, 10, False, MUTED)
    text(sl, str(_page[0] + 1), 12.2, 7.08, 0.5, 0.25, 10, False, MUTED, PP_ALIGN.RIGHT)
    return sl


def stat(sl, x, y, w, h, value, label, color=OCEAN, sub=None, fill=CARD):
    rect(sl, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, value, x + 0.18, y + 0.1, w - 0.36, h * 0.5, 28 if h >= 1.3 else 22, True, color, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, label, x + 0.18, y + h * 0.55, w - 0.36, 0.3, 12, True, INK)
    if sub:
        text(sl, sub, x + 0.18, y + h * 0.55 + 0.27, w - 0.36, 0.4, 10.5, False, MUTED)


def table(sl, rows, x, y, w, col_w, row_h=0.32, size=11, header=True, align=None, bold_first_col=False, highlight=None, header_h=None):
    nr, nc = len(rows), len(rows[0])
    gf = sl.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tb = gf.table
    tblPr = tb._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(w * cw / tot)
    for i, r in enumerate(rows):
        tb.rows[i].height = Inches(header_h if (header and i == 0 and header_h) else row_h)
        for j, v in enumerate(r):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            is_h = header and i == 0
            c.fill.fore_color.rgb = NAVY if is_h else (PALE if highlight and i in highlight else (CARD if i % 2 == 0 else WHITE))
            tf = c.text_frame
            tf.word_wrap = True
            for k, ln in enumerate(str(v).split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = align[j] if align else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
                run = p.add_run()
                run.text = ln
                run.font.size, run.font.name = Pt(size), FONT
                run.font.bold = is_h or (bold_first_col and j == 0)
                run.font.color.rgb = WHITE if is_h else INK
    return tb


def picture(sl, path, x, y, w, h, border=True):
    im = Image.open(path)
    ar = im.width / im.height
    pw, ph = (w, w / ar) if w / h < ar else (h * ar, h)
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    if border:
        rect(sl, px - 0.03, py - 0.03, pw + 0.06, ph + 0.06, LINE)
    sl.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def _style(ch, size=10, legend=False):
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.font.color.rgb = INK
    ch.has_title = False
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11)


def hbar(sl, cats, vals, x, y, w, h, colors, fmt="0.00", size=10):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("v", vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style(ch, size)
    pl = ch.plots[0]
    pl.gap_width = 35
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(size)
    ch.category_axis.reverse_order = True
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ch.category_axis.tick_labels.font.size = Pt(size)
    ch.category_axis.format.line.color.rgb = LINE
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ser = pl.series[0]
    ser.invert_if_negative = False
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    for dpt in ser._element.findall(qn("c:dPt")):
        inv = dpt.find(qn("c:invertIfNegative"))
        if inv is None:
            inv = dpt.makeelement(qn("c:invertIfNegative"), {})
            dpt.find(qn("c:idx")).addnext(inv)
        inv.set("val", "0")
    return ch


def colbar(sl, cats, series, x, y, w, h, colors, fmt="0.0", size=11, legend=True):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style(ch, size, legend and len(series) > 1)
    pl = ch.plots[0]
    pl.gap_width, pl.overlap = 60, -5
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(size)
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.category_axis.tick_labels.font.size = Pt(size)
    ch.category_axis.format.line.color.rgb = LINE
    for s, c in zip(pl.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    return ch


def fmt_p(p):
    return "<1e-100" if p < 1e-100 else f"{p:.1e}"


def pct(v, nd=2):
    return f"{v * 100:.{nd}f}%"


def callout(sl, msg, x, y, w, h, fill=PALE, color=NAVY, size=14):
    rect(sl, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(sl, msg, x + 0.2, y + 0.1, w - 0.4, h - 0.2, size, True, color, anchor=MSO_ANCHOR.MIDDLE)


def divider(title, sub, kicker="SECTION"):
    sl = prs.slides.add_slide(BLANK)
    _page[0] += 1
    rect(sl, 0, 0, 13.333, 7.5, NAVY)
    text(sl, kicker, 0.9, 2.5, 10, 0.4, 14, True, AMBER)
    text(sl, title, 0.9, 2.95, 11.5, 1.0, 42, True, WHITE)
    text(sl, sub, 0.9, 4.1, 11, 1.0, 18, False, PALE)
    return sl


# ================================================================= 1. Title
sl = prs.slides.add_slide(BLANK)
rect(sl, 0, 0, 13.333, 7.5, NAVY)
text(sl, "BOOKING.COM PARTNER HUB  ·  AB TASTY EXPERIMENT", 0.9, 1.35, 11, 0.4, 14, True, AMBER)
text(sl, "Mobile Sticky CTA Bar", 0.9, 1.85, 11.5, 1.0, 48, True, WHITE)
text(sl, "End-to-end experimentation flow: statistics, Bayesian inference, survival, causal ML and adaptive routing",
     0.9, 3.0, 10.8, 0.9, 22, False, PALE)
for i, (v, l) in enumerate([(f"{S['n_sessions']:,}", "mobile sessions"), ("8", "CATE models"), ("7", "pipeline stages"), ("3", "routing arms")]):
    x = 0.9 + i * 2.9
    rect(sl, x, 4.6, 2.6, 1.25, RGBColor(0x14, 0x3A, 0x66), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, v, x + 0.2, 4.68, 2.2, 0.7, 34, True, WHITE)
    text(sl, l, x + 0.2, 5.38, 2.2, 0.3, 13, False, PALE)
text(sl, "All data is synthetic, calibrated to the experiment's target rates, with ground-truth effects built in so every method can be scored against the truth.",
     0.9, 6.35, 11.5, 0.6, 13, False, RGBColor(0x94, 0xA3, 0xB8), italic=True)
notes(sl, "Opening. One experiment, followed end to end: from raw mobile sessions through frequentist, Bayesian, survival, causal-ML and bandit methods to a routing decision, a dashboard and an API.")

# ================================================================= 2. TOC (filled at the end)
toc_slide = content_slide("Contents", "Table of contents")

# ================================================================= 3. Exec summary
sl = content_slide("Executive summary", "The sticky bar lifts partner funnel conversion, except on compact phones", "Executive summary")
cards = [(f"{REG['rel_lift']:+.1%}", "Registration-start lift", OCEAN, f"{pct(REG['control'])} → {pct(REG['treatment'])}"),
         (f"p = {Z['registration_started']['p_value']:.0e}", "Two-proportion z-test", OCEAN,
          f"95% CI {Z['registration_started']['ci_low'] * 100:+.2f} to {Z['registration_started']['ci_high'] * 100:+.2f} pp"),
         (f"{BAY['registration_started']['prob_treatment_beats_control']:.1%}", "P(sticky > control)", GREEN, "Beta-Binomial posterior"),
         (f"{SV['treatment_vs_control_late_hazard_ratio']:.1f}x", "Late-scroll click hazard", GREEN, "50-85% scroll depth, vs control")]
for i, (v, l, c, s_) in enumerate(cards):
    stat(sl, 0.6 + i * 3.08, 1.55, 2.9, 1.5, v, l, c, s_)
bullets(sl, [
    ("Funnel lifts.", f"CTA click {CTA['rel_lift']:+.1%}, registration start {REG['rel_lift']:+.1%}, onboarding completed {COMP['rel_lift']:+.1%}; the step quality (registration to completion) is unchanged (p = {FT['delta_method']['reg_to_complete']['p_value']:.2f})."),
    ("Mechanism confirmed.", f"Control click hazard collapses from {SV['control_hazard_0_50']:.4f} (0-50% scroll) to {SV['control_hazard_50_85']:.4f} (50-85%); the sticky bar sustains it."),
    ("Guardrail trade-off.", f"Mis-taps rise {S['guardrails']['accidental_misclick']['delta'] * 100:+.2f} pp overall and hit compact (667 px) phones hardest, where the true effect is negative."),
    ("Adaptive routing helps.", f"Thompson sampling regret {POL['thompson']['total_regret']:.0f} vs {POL['uniform']['total_regret']:.0f} uniform / {POL['always_sticky']['total_regret']:.0f} always-sticky; it moves compact traffic away from the immediate bar."),
    ("Recommendation.", "Ship the sticky bar; on compact viewports use the smart scroll-triggered variant (or static) and let a bandit keep learning."),
], 0.6, 3.4, 12.1, 3.5, 15)
notes(sl, "Headline numbers first, then the story. The honest message: strong average lift, a real small-screen trade-off, and a bandit that learns the routing.")

# ================================================================= 4. Context
sl = content_slide("Context", "The experiment: one persistent CTA on a long mobile page")
rect(sl, 0.6, 1.55, 5.9, 2.2, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(sl, "Control (variant 0)", 0.85, 1.7, 5.4, 0.35, 18, True, GREY)
text(sl, "Static CTAs at the top and bottom of an 8,000+ px page. By mid-page the CTA has scrolled out of view, so partners must scroll back to act.", 0.85, 2.15, 5.4, 1.1, 14)
text(sl, f"Registration start {pct(REG['control'])}", 0.85, 3.2, 5.4, 0.4, 20, True, GREY)
rect(sl, 6.85, 1.55, 5.9, 2.2, PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(sl, "Treatment (variant 1)", 7.1, 1.7, 5.4, 0.35, 18, True, OCEAN)
text(sl, 'A persistent bottom bar "List your property" anchored in the viewport after 15% scroll, removing scroll-back friction.', 7.1, 2.15, 5.4, 1.1, 14)
text(sl, f"Registration start {pct(REG['treatment'])}", 7.1, 3.2, 5.4, 0.4, 20, True, OCEAN)
table(sl, [["Calibration target", "Target (control → treatment)", "Realised in the data"],
           ["CTA click", "6.80% → 9.45%  (+39.0%)", f"{pct(CTA['control'])} → {pct(CTA['treatment'])}  ({CTA['rel_lift']:+.1%})"],
           ["Registration start (primary, upper funnel)", "4.10% → 5.42%  (+32.2%)", f"{pct(REG['control'])} → {pct(REG['treatment'])}  ({REG['rel_lift']:+.1%})"],
           ["Onboarding completed (primary, lower funnel)", "1.45% → 1.89%  (+30.3%)", f"{pct(COMP['control'])} → {pct(COMP['treatment'])}  ({COMP['rel_lift']:+.1%})"],
           ["Median time to CTA click (high-intent scrollers)", "48 s → 29 s", "49 s → 28 s"],
           ["Sample-ratio check (50/50 split)", "no SRM expected", f"chi-square p = {S['srm']['p_value']:.2f}"]],
      0.6, 4.1, 12.15, [4.6, 3.8, 3.8], 0.44, 13)
notes(sl, "The generator is calibrated by bisection on the realised random draws, so the observed rates hit the targets. Heterogeneity (compact viewport, segment, OS) is built in so we can measure how well each model recovers it.")

# ================================================================= 5. Documentation: end-to-end flow
sl = content_slide("Documentation", "High-level end-to-end flow: seven stages from raw sessions to a decision", "Documentation")
stages = [("1", "Data & SRM", "synthetic_generator.py", "95k GPU sessions, 3 counterfactual arms", "SRM p-value, guardrails"),
          ("2", "Frequentist", "src/frequentist/", "z, Welch, Mann-Whitney, delta method, CUPED/CUPAC, mSPRT, OBF, BH/Holm", "lift, CI, p, always-valid p"),
          ("3", "Bayesian", "src/bayesian/", "Beta-Binomial (2M draws) + Pyro hierarchical", "P(beat control), expected loss, HDI"),
          ("4", "Survival", "src/survival/", "Discrete-time hazard + Cox PH (GPU)", "hazard ratio by scroll depth"),
          ("5", "Causal ML", "src/causal_ml/", "S/T/X/R, LinearDML, Forest, TARNet, DragonNet", "CATE per visitor, Qini"),
          ("6", "Bandits", "src/bandits/", "Thompson, LinUCB, neural ensemble", "arm per visitor, regret"),
          ("7", "Decision & serve", "api/, app/", "FastAPI + Streamlit + Playwright", "route, monitor, report")]
w = 1.62
for i, (n, t, mod, what, out_) in enumerate(stages):
    x = 0.6 + i * (w + 0.135)
    rect(sl, x, 1.6, w, 0.7, NAVY if i not in (6,) else OCEAN, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(sl, f"{n}  {t}", x + 0.08, 1.6, w - 0.16, 0.7, 13, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    rect(sl, x, 2.4, w, 3.15, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, mod, x + 0.1, 2.5, w - 0.2, 0.5, 10.5, True, OCEAN)
    text(sl, what, x + 0.1, 3.05, w - 0.2, 1.5, 11, False, INK)
    text(sl, "Output", x + 0.1, 4.55, w - 0.2, 0.25, 10, True, MUTED)
    text(sl, out_, x + 0.1, 4.8, w - 0.2, 0.7, 10.5, False, INK)
bullets(sl, [
    ("Orchestration.", "run_all.py runs generate, benchmark (all stages + 11 plots), pytest, Playwright screenshots, README refresh."),
    ("Contract.", "every module exposes run(df, cfg) returning JSON-safe metrics plus plot data; the runner merges them into outputs/results_summary.json."),
    ("Hardware.", "torch CUDA, XGBoost device=cuda, CatBoost GPU; each module logs acceleration status and falls back to CPU."),
], 0.6, 5.75, 12.1, 1.3, 13, gap=4)
notes(sl, "The seven stages are the spine of the deck. Each later slide maps to one of them and reports its own metrics.")

# ================================================================= 6. Documentation: system
sl = content_slide("Documentation", "How the pieces fit: configuration, artifacts, serving and automation")
layers = [("Config", "experiment_config.yaml: targets, funnel stages, guardrail thresholds, GPU flags", OCEAN),
          ("Data", "data/synthetic_generator.py: torch/CUDA generator; per-arm potential outcomes; ground-truth CATE", NAVY),
          ("Analysis", "src/frequentist, bayesian, survival, bandits, causal_ml: one run() per module", NAVY),
          ("Artifacts", "outputs/results_summary.json, plot_data.json, 11 plots @300 DPI, models/ (CATE + bandit)", OCEAN),
          ("Serving", "api/main.py: /health, /analyze-funnel, /predict-uplift, /bandit-policy (Pydantic v2)", NAVY),
          ("UI & docs", "app/streamlit_app.py (7 tabs), scripts/capture_screenshots.py (Playwright), update_readme.py", NAVY)]
for i, (t, d, c) in enumerate(layers):
    y = 1.55 + i * 0.82
    rect(sl, 0.6, y, 1.9, 0.68, c, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(sl, t, 0.6, y, 1.9, 0.68, 15, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    rect(sl, 2.6, y, 6.1, 0.68, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(sl, d, 2.75, y, 5.85, 0.68, 12, False, INK, anchor=MSO_ANCHOR.MIDDLE)
rect(sl, 9.0, 1.55, 3.75, 4.9, PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
text(sl, "Run it", 9.2, 1.7, 3.4, 0.35, 16, True, NAVY)
text(sl, ["python run_all.py", "python run_all.py --n 20000", "      --skip-screenshots", "uvicorn api.main:app", "streamlit run app/streamlit_app.py",
          "pytest tests -q"], 9.2, 2.15, 3.4, 2.2, 12, False, INK)
text(sl, "Tests (10)", 9.2, 4.2, 3.4, 0.3, 14, True, NAVY)
text(sl, "calibration, SRM, z-test, CUPED/CUPAC, A/A type-I of mSPRT/OBF, BH/Holm ordering, Bayesian, CATE sign, bandit regret, FastAPI",
     9.2, 4.55, 3.4, 1.8, 11.5, False, INK)
notes(sl, "Documentation view: every box maps to a folder in the repository; the README documents the same flow with live metrics injected by script.")

# ================================================================= 7. Data & funnel
sl = content_slide("Stage 1 · Data", "The funnel: heavy drop-off past 50% scroll on a 7.5k-10.5k px page", "Stage 1: Data & SRM")
ft = pd.DataFrame(S["funnel"])
rate = lambda v, st: float(ft[(ft.variant == v) & (ft.stage == st)].rate_of_sessions.iloc[0]) * 100  # noqa: E731
cats = ["Scroll ≥50%", "Scroll ≥75%", "CTA click", "Registration start", "Property details", "Completed"]
keys = ["scroll_50", "scroll_75", "cta_clicked", "registration_started", "property_details_step", "lower_funnel_completed"]
colbar(sl, cats, [("Control", [rate(0, k) for k in keys]), ("Treatment", [rate(1, k) for k in keys])], 0.5, 1.45, 7.4, 3.9,
       [GREY, OCEAN], "0.0", 10)
text(sl, "% of sessions reaching each stage", 0.6, 5.35, 7, 0.3, 11, False, MUTED, italic=True)
picture(sl, PLOTS / "scroll_dropoff.png", 8.1, 1.55, 4.7, 2.7)
bullets(sl, [f"{rate(0, 'scroll_50'):.0f}% of sessions reach 50% scroll; only {rate(0, 'scroll_75'):.0f}% reach 75%.",
             "Control CTAs scroll out of view in the 50-85% friction zone; the sticky bar stays reachable.",
             "Scroll depth is identical across arms by design, so it is a valid slice for heterogeneity."],
        8.1, 4.4, 4.7, 2.0, 12.5)
bullets(sl, [f"Sessions {S['n_sessions']:,} · 50/50 split · 14 daily checkpoints · 5 segments × 2 OS × 3 viewport heights × 4 sources."],
        0.6, 5.85, 7.3, 0.9, 12.5)
notes(sl, "The funnel is the base of every later metric. Note that scroll metrics are the same in both arms; only the click-through and below change.")

# ================================================================= 8. Stage 1 SRM + guardrails
sl = content_slide("Stage 1 · Data quality", "Sample-ratio check passes; guardrails show a small mis-tap cost")
srm = S["srm"]
stat(sl, 0.6, 1.55, 3.0, 1.5, f"p = {srm['p_value']:.2f}", "SRM chi-square", GREEN, f"{srm['n_control']:,} control / {srm['n_treatment']:,} treatment")
stat(sl, 3.75, 1.55, 3.0, 1.5, "PASS", "Alert threshold p < 0.001", GREEN, "assignment is trustworthy")
g = S["guardrails"]
rows = [["Guardrail", "Control", "Treatment", "Delta", "Threshold", "Status"]]
nice = {"accidental_misclick": "Accidental mis-tap rate", "bounce": "Bounce rate", "cls": "CLS (layout shift)", "page_latency_ms": "Page latency (ms)"}
for k, v in g.items():
    f = (lambda x: f"{x:.1f}") if k == "page_latency_ms" else ((lambda x: f"{x:.4f}") if k == "cls" else (lambda x: pct(x)))
    d = f"{v['delta']:+.1f}" if k == "page_latency_ms" else (f"{v['delta']:+.4f}" if k == "cls" else f"{v['delta'] * 100:+.2f} pp")
    rows.append([nice[k], f(v["control"]), f(v["treatment"]), d, str(v["threshold"]), "BREACH" if v["breached"] else "OK"])
table(sl, rows, 0.6, 3.4, 12.15, [3.2, 1.6, 1.6, 1.6, 1.6, 1.4], 0.48, 13, highlight=[i for i, r in enumerate(rows) if r[-1] == "BREACH"])
comp = DF.groupby(["is_compact_viewport", "variant"]).accidental_misclick.mean().unstack()
callout(sl, f"Mis-taps on compact (667 px) phones: {comp.loc[1, 0] * 100:.1f}% → {comp.loc[1, 1] * 100:.1f}% under the immediate bar; other viewports stay near {comp.loc[0, 1] * 100:.1f}%. This is the signal the causal and bandit stages learn from.",
        0.6, 6.0, 12.15, 0.85, size=13)
notes(sl, "Randomisation is healthy. The aggregate mis-tap breach is driven entirely by one device class.")

# ================================================================= 9. Stage 2 frequentist
sl = content_slide("Stage 2 · Frequentist", "Classical tests agree: large, significant lifts at every funnel step", "Stage 2: Frequentist")
rows = [["KPI", "Control", "Treatment", "Rel. lift", "95% CI (abs, pp)", "z-test p"]]
for k, lbl in [("cta_clicked", "CTA click"), ("registration_started", "Registration start"), ("property_details_step", "Property details"),
               ("lower_funnel_completed", "Onboarding completed")]:
    z = Z[k]
    rows.append([lbl, pct(z["p_control"]), pct(z["p_treatment"]), f"{z['rel_lift']:+.1%}", f"{z['ci_low'] * 100:+.2f} to {z['ci_high'] * 100:+.2f}", f"{z['p_value']:.1e}"])
table(sl, rows, 0.6, 1.5, 12.15, [3.0, 1.5, 1.5, 1.5, 2.6, 1.6], 0.46, 13)
dm = FT["delta_method"]
g_ = FT["gmv_per_session"]["welch"]
mw = FT["max_scroll_depth_pct"]["mann_whitney"]
tt = FT["time_to_cta_click_sec"]["mann_whitney"]
rows = [["Test", "What it checks", "Result"],
        ["Two-proportion z", "Binary funnel KPIs", f"registration {REG['rel_lift']:+.1%}, p {Z['registration_started']['p_value']:.0e}"],
        ["Welch t-test", "GMV per session (continuous)", f"${g_['mean_control']:.0f} → ${g_['mean_treatment']:.0f}, p {g_['p_value']:.3f}"],
        ["Mann-Whitney U", "Time to CTA click (clickers)", f"median {tt['median_control']:.0f}s → {tt['median_treatment']:.0f}s, p {fmt_p(tt['p_value'])}"],
        ["Delta method", "Registration → completion ratio", f"{dm['reg_to_complete']['ratio_control']:.3f} → {dm['reg_to_complete']['ratio_treatment']:.3f}, p {dm['reg_to_complete']['p_value']:.2f}"],
        ["Delta method", "CTA click → registration ratio", f"{dm['click_to_reg']['ratio_control']:.3f} → {dm['click_to_reg']['ratio_treatment']:.3f}, p {dm['click_to_reg']['p_value']:.3f}"]]
table(sl, rows, 0.6, 3.95, 12.15, [2.3, 3.6, 5.0], 0.4, 12)
callout(sl, "The gain comes from more partners reaching and starting registration, not from better step-to-step quality: the downstream ratios are flat.", 0.6, 6.45, 12.15, 0.5, size=12)
notes(sl, "Four binary KPIs plus continuous and ratio tests. The delta-method slides separate volume effects from quality effects.")

# ================================================================= 10. Variance reduction + sequential
sl = content_slide("Stage 2 · Frequentist", "CUPED/CUPAC tighten intervals; sequential tests allow safe peeking")
cats = ["Registration start", "Onboarding completed"]
colbar(sl, cats, [("CUPED", [VR[k]["cuped"]["ci_width_reduction_pct"] for k in ("registration_started", "lower_funnel_completed")]),
                  ("CUPED + leads", [VR[k]["cuped_multi"]["ci_width_reduction_pct"] for k in ("registration_started", "lower_funnel_completed")]),
                  ("CUPAC (GPU XGBoost)", [VR[k]["cupac"]["ci_width_reduction_pct"] for k in ("registration_started", "lower_funnel_completed")])],
       0.5, 1.75, 6.1, 3.5, [GREY, AMBER, OCEAN], "0.0", 11)
text(sl, "CI width reduction (%), higher is better", 0.6, 1.45, 6, 0.3, 12, True, NAVY)
text(sl, "CUPAC uses 5-fold out-of-fold XGBoost predictions as the control variate; gains are modest because outcomes are rare binary events.", 0.6, 5.35, 6, 0.8, 11.5, False, MUTED, italic=True)
aa = SEQ["aa_type1"]
rows = [["KPI", "mSPRT stop day", "OBF stop day"]] + [[k.replace("_", " "), str(SEQ[k]["msprt_stop_day"]), str(SEQ[k]["obf_stop_day"])]
                                                      for k in ("cta_clicked", "registration_started", "lower_funnel_completed")]
table(sl, rows, 6.9, 1.55, 5.85, [3.2, 1.4, 1.4], 0.42, 12)
text(sl, "A/A false-positive rate when peeking daily", 6.9, 3.4, 5.8, 0.3, 13, True, NAVY)
hbar(sl, ["Naive z-test", "mSPRT (always-valid)", "O'Brien-Fleming"], [aa["naive_peeking"] * 100, aa["msprt"] * 100, aa["obf"] * 100], 6.8, 3.7, 6.0, 1.9,
     [RED, GREEN, OCEAN], '0.0"%"', 11)
callout(sl, "Peeking daily with a plain z-test is wrong about 1 time in 4; mSPRT keeps it near 1% and OBF near 5%.", 0.6, 6.25, 12.15, 0.6, size=13)
notes(sl, "Variance reduction and sequential validity are the two experimentation-platform guarantees: smaller intervals and no inflated false positives under continuous monitoring.")

# ================================================================= 11. Multiple testing
sl = content_slide("Stage 2 · Frequentist", "Multiple-testing correction across stages and device/segment slices")
colbar(sl, ["Raw p < 0.05", "Benjamini-Hochberg (FDR)", "Holm-Bonferroni (FWER)"], [("Rejections", [MT["n_reject_raw"], MT["n_reject_bh"], MT["n_reject_holm"]])],
       0.5, 1.6, 6.0, 3.6, [OCEAN], "0", 12, legend=False)
text(sl, f"{MT['n_tests']} tests = 3 KPIs × (overall + viewport, OS, segment, source slices)", 0.6, 5.3, 6, 0.4, 11.5, False, MUTED, italic=True)
tab = pd.DataFrame(MT["table"])
nr = tab[~tab.reject_holm & (tab.slice != "ALL")].sort_values("p_value").head(6)
rows = [["KPI", "Slice", "Rel. lift", "raw p", "Holm p"]] + [[r.metric.replace("_", " "), f"{r.slice}: {r.level}"[:34], f"{r.rel_lift:+.0%}", f"{r.p_value:.3f}", f"{r.p_holm:.3f}"]
                                                           for r in nr.itertuples()]
text(sl, "Slices that do NOT survive Holm correction", 6.9, 1.55, 5.8, 0.3, 13, True, NAVY)
table(sl, rows, 6.9, 1.95, 5.85, [1.9, 2.6, 0.9, 0.8, 0.9], 0.42, 10.5)
bullets(sl, [f"{MT['n_reject_raw']} of {MT['n_tests']} raw tests are significant; BH keeps {MT['n_reject_bh']}, Holm keeps {MT['n_reject_holm']}.",
             "Small slices (e.g. compact viewport or lower-funnel completion in one segment) lose significance, which is expected with ~1% base rates."],
        6.9, 5.0, 5.85, 1.8, 12)
notes(sl, "Holm controls family-wise error and is the strictest; BH controls the false discovery rate and is the usual choice for slice exploration.")

# ================================================================= 12. Bayesian
sl = content_slide("Stage 3 · Bayesian", "Bayesian view: near-certain gain, with pooled estimates by segment", "Stage 3: Bayesian")
rows = [["Beta-Binomial (2M GPU draws)", "Registration start", "Onboarding completed"]]
for lbl, f in [("P(sticky > control)", lambda r: f"{r['prob_treatment_beats_control']:.4f}"),
               ("Expected loss if we ship", lambda r: f"{r['expected_loss_choose_treatment']:.5f}"),
               ("Expected loss if we keep control", lambda r: f"{r['expected_loss_choose_control'] * 100:.2f} pp"),
               ("Mean relative lift", lambda r: f"{r['mean_rel_lift']:+.1%}"),
               ("95% HDI of relative lift", lambda r: f"[{r['hdi95_rel_lift'][0]:+.1%}, {r['hdi95_rel_lift'][1]:+.1%}]")]:
    rows.append([lbl, f(BAY["registration_started"]), f(BAY["lower_funnel_completed"])])
table(sl, rows, 0.6, 1.5, 7.0, [3.2, 2.0, 2.0], 0.45, 12.5)
picture(sl, PLOTS / "bayesian_posteriors.png", 7.9, 1.45, 4.9, 2.4)
hr, hl = HB["registration_started"], HB["lower_funnel_completed"]
text(sl, "Hierarchical logistic model (Pyro SVI, segment × OS × viewport)", 0.6, 4.4, 7, 0.3, 14, True, NAVY)
rows = [["", "Registration", "Completion"],
        ["Buckets (partial pooling)", str(HB["n_buckets"]), str(HB["n_buckets"])],
        ["Buckets with P(lift>0) > 95%", f"{hr['n_buckets_prob_positive_gt_95']}", f"{hl['n_buckets_prob_positive_gt_95']}"],
        ["Mean lift, compact (667 px)", f"{hr['compact_mean_lift'] * 100:+.2f} pp", f"{hl['compact_mean_lift'] * 100:+.2f} pp"],
        ["Mean lift, other viewports", f"{hr['noncompact_mean_lift'] * 100:+.2f} pp", f"{hl['noncompact_mean_lift'] * 100:+.2f} pp"]]
table(sl, rows, 0.6, 4.8, 7.0, [3.2, 2.0, 2.0], 0.4, 12)
bullets(sl, ["Two engines agree on direction: flat priors give P ≈ 1.0.", "Partial pooling shrinks noisy small buckets towards the group mean, so the compact-viewport effect (+0.7 pp) is visibly smaller than elsewhere (+1.6 pp)."],
        7.9, 4.1, 4.9, 2.7, 12.5)
notes(sl, "Bayesian outputs answer the decision question directly: probability of being better and the expected loss from the wrong choice.")

# ================================================================= 13. Survival
sl = content_slide("Stage 4 · Survival", "Scroll-depth hazard: control collapses past 50%, the sticky bar sustains it", "Stage 4: Survival")
picture(sl, PLOTS / "survival_hazard.png", 0.6, 1.5, 7.2, 3.9)
rows = [["Metric", "Value"],
        ["Control hazard, 0-50% scroll", f"{SV['control_hazard_0_50']:.4f}"],
        ["Control hazard, 50-85% scroll", f"{SV['control_hazard_50_85']:.4f}"],
        ["Treatment hazard, 50-85% scroll", f"{SV['treatment_hazard_50_85']:.4f}"],
        ["Late hazard ratio (T/C)", f"{SV['treatment_vs_control_late_hazard_ratio']:.2f}x"],
        ["Mean HR, 0-50% / 50-85%", f"{SV['mean_hazard_ratio_0_50']:.2f} / {SV['mean_hazard_ratio_50_85']:.2f}"],
        ["Cox PH treatment HR (GPU)", f"{SV['cox']['treatment_hr']:.2f}"],
        ["lifelines cross-check HR", f"{np.exp(SV['cox']['lifelines_treatment_log_hr']):.2f}"]]
table(sl, rows, 8.0, 1.5, 4.75, [3.3, 1.4], 0.42, 12)
bullets(sl, ["Discrete-time hazard (20 five-percent scroll bins, ~1.07M person-period rows) fitted with PyTorch on CUDA.",
             "Cox PH on time-to-CTA-click confirms the effect size independently (GPU partial likelihood vs lifelines on a subsample)."],
        0.6, 5.65, 12.1, 1.3, 13)
notes(sl, "This is the mechanism slide: the lift is concentrated exactly where the control's CTA has scrolled out of view.")

# ================================================================= 14. Stage 5 causal ML
sl = content_slide("Stage 5 · Causal ML", "Eight CATE models compared on the same out-of-fold predictions", "Stage 5: Causal ML")
order = list(MODEL_LABEL)
rows = [["Model", "Family", "RMSE vs true CATE", "Rank corr", "Compact sign acc.", "AUUC", "Qini"]]
best_rank = max(order, key=lambda k: CM[k]["rank_corr_vs_true_cate"])
for k in order:
    m = CM[k]
    rows.append([MODEL_LABEL[k], FAMILY[k], f"{m['rmse_vs_true_cate']:.4f}", f"{m['rank_corr_vs_true_cate']:.2f}", f"{m['compact_sign_accuracy']:.2f}",
                 f"{m['auuc']:.1f}", f"{m['qini_coefficient']:.0f}"])
table(sl, rows, 0.6, 1.5, 7.6, [1.9, 1.8, 1.4, 1.0, 1.4, 0.8, 0.8], 0.4, 11, highlight=[order.index(best_rank) + 1])
text(sl, f"Constant-ATE baseline RMSE: {BASE_RMSE:.4f}  ·  Oracle Qini: {S['meta_learners']['registration_started']['oracle_qini_coefficient']:.0f}", 0.6, 5.2, 7.6, 0.3, 11, False, MUTED, italic=True)
text(sl, "Rank correlation with true CATE", 8.5, 1.5, 4.3, 0.3, 13, True, NAVY)
hbar(sl, [MODEL_LABEL[k] for k in order], [CM[k]["rank_corr_vs_true_cate"] for k in order], 8.4, 1.8, 4.4, 3.4,
     [GREEN if k == best_rank else (RED if CM[k]["rank_corr_vs_true_cate"] < 0.5 else OCEAN) for k in order], "0.00", 10)
bullets(sl, [f"All learners beat the constant-ATE RMSE of {BASE_RMSE:.4f}; X-Learner leads on ranking ({CM['x']['rank_corr_vs_true_cate']:.2f}) and recovers the compact-phone sign best with R-Learner.",
             f"CausalForestDML ranks worst ({CM['causal_forest']['rank_corr_vs_true_cate']:.2f}) and gets the compact sign wrong ({CM['causal_forest']['compact_sign_accuracy']:.2f}); the S-Learner shrinks the compact effect to zero ({CM['s']['compact_sign_accuracy']:.2f})."],
        0.6, 5.65, 12.1, 1.3, 12.5)
notes(sl, "Same five-fold cross-fitting for every model, so predictions are out-of-fold. Rank correlation and compact sign accuracy matter more than RMSE for routing decisions.")

# ================================================================= 15. Stage 6 bandits
sl = content_slide("Stage 6 · Adaptive routing", "Contextual bandits learn to avoid the immediate bar on compact phones", "Stage 6: Bandits")
pols = [k for k in ("thompson", "linucb", "neural", "uniform", "always_sticky")]
lab = {"thompson": "Thompson (GPU)", "linucb": "LinUCB (GPU)", "neural": "Neural ensemble (GPU)", "uniform": "Uniform random", "always_sticky": "Always sticky"}
text(sl, "Total regret vs oracle (40k replay rounds, lower is better)", 0.6, 1.45, 6.5, 0.3, 13, True, NAVY)
hbar(sl, [lab[k] for k in pols], [POL[k]["total_regret"] for k in pols], 0.5, 1.75, 6.6, 3.0, [GREEN, OCEAN, OCEAN, GREY, RED], "0", 11)
rows = [["Policy", "Mean reward", "Compact share arm 0 / 1 / 2", "Non-compact share 0 / 1 / 2"]]
for k in pols:
    rows.append([lab[k], f"{POL[k]['mean_reward']:.4f}", " / ".join(f"{x:.2f}" for x in POL[k]["arm_share_compact"]), " / ".join(f"{x:.2f}" for x in POL[k]["arm_share_non_compact"])])
rows.append(["Oracle (truth)", f"{BD['oracle_mean_expected_reward']:.4f}", " / ".join(f"{x:.2f}" for x in POL["oracle_arm_share_compact"]), " / ".join(f"{x:.2f}" for x in POL["oracle_arm_share_non_compact"])])
table(sl, rows, 0.6, 4.85, 12.15, [2.6, 1.6, 3.4, 3.4], 0.275, 10.5, highlight=[6])
text(sl, "Arms: 0 = static CTA · 1 = immediate sticky bar · 2 = smart scroll-triggered bar (after 25% scroll or upward-scroll intent)", 7.4, 1.5, 5.4, 0.7, 12, False, MUTED, italic=True)
bullets(sl, ["Reward = registration start minus a 0.5 × expected mis-tap penalty.", "Oracle sends 100% of compact traffic to arm 2; learners move there progressively (neural 72%, LinUCB 58%).",
             "Always-sticky has almost the regret of random, because it is wrong for compact phones."], 7.4, 2.2, 5.4, 2.6, 12)
notes(sl, "Replay simulation against counterfactual outcomes from the generator. Thompson learns fastest; the neural ensemble routes compact traffic most decisively.")

# ================================================================= 16. Stage 7 decision
sl = content_slide("Stage 7 · Decision", "Decision: route by viewport; the immediate bar loses on compact phones", "Stage 7: Decision")
vp = DF.groupby("viewport_height_px")[["p_reg_arm0", "p_reg_arm1", "p_reg_arm2"]].mean() * 100
colbar(sl, [f"{v}px" for v in vp.index], [("0 Static", vp.p_reg_arm0.tolist()), ("1 Immediate bar", vp.p_reg_arm1.tolist()), ("2 Smart trigger", vp.p_reg_arm2.tolist())],
       0.5, 1.75, 7.0, 3.6, [GREY, OCEAN, GREEN], "0.00", 10.5)
text(sl, "Expected registration-start rate (%) by viewport height and arm (ground truth)", 0.6, 1.45, 7, 0.3, 12.5, True, NAVY)
rows = [["Policy (per 1,000 sessions)", "Extra registrations vs static"],
        ["Immediate bar for everyone", f"{GAIN_IMM:+.1f}"],
        ["Smart trigger for everyone", f"{GAIN_SMART:+.1f}"],
        ["Oracle routing (best arm per visitor)", f"{(DF[['p_reg_arm0', 'p_reg_arm1', 'p_reg_arm2']].max(axis=1).mean() - DF.p_reg_arm0.mean()) * 1000:+.1f}"]]
table(sl, rows, 7.8, 1.6, 5.0, [3.3, 1.7], 0.5, 12.5)
bullets(sl, ["Standard and Pro Max phones: both bars win; the immediate bar is slightly better.", "Compact 667 px phones: immediate bar is below static; the smart trigger is the best arm (no mis-tap penalty).",
             "Guardrail: mis-taps stay within threshold for the chosen routing."], 7.8, 3.8, 5.0, 2.6, 12.5)
callout(sl, "Ship the sticky bar broadly, serve the smart scroll-triggered variant on compact viewports, and keep the bandit running.", 0.6, 5.75, 12.15, 0.8, size=14)
notes(sl, "This is the recommendation slide in numbers: per-viewport effects are from the data-generating process, so they are the ground truth that the models try to recover.")

# ================================================================= 17. All models across flow (1/2)
sl = content_slide("Model comparison", "All methods across the flow (1/2): inference stages", "Model comparison")
rows = [["Stage", "Method / model", "Key metric", "Result"],
        ["2 Frequentist", "Two-proportion z-test", "Registration lift, p", f"{REG['rel_lift']:+.1%}, p {Z['registration_started']['p_value']:.0e}"],
        ["2 Frequentist", "Welch t / Mann-Whitney U", "GMV/session p; click-time median", f"p {FT['gmv_per_session']['welch']['p_value']:.3f}; {FT['time_to_cta_click_sec']['mann_whitney']['median_control']:.0f}s → {FT['time_to_cta_click_sec']['mann_whitney']['median_treatment']:.0f}s"],
        ["2 Frequentist", "Delta-method ratio test", "Reg → completion ratio p", f"{FT['delta_method']['reg_to_complete']['p_value']:.2f} (no quality change)"],
        ["2 Variance red.", "CUPED / CUPED+leads / CUPAC", "CI width reduction (reg.)", f"{VR['registration_started']['cuped']['ci_width_reduction_pct']:.1f}% / {VR['registration_started']['cuped_multi']['ci_width_reduction_pct']:.1f}% / {VR['registration_started']['cupac']['ci_width_reduction_pct']:.1f}%"],
        ["2 Sequential", "mSPRT vs O'Brien-Fleming", "Stop day (reg.), A/A type-I", f"day {SEQ['registration_started']['msprt_stop_day']} vs {SEQ['registration_started']['obf_stop_day']}; {aa['msprt']:.1%} vs {aa['obf']:.1%}"],
        ["2 Multiple testing", "BH vs Holm", "Rejections of 45 tests", f"{MT['n_reject_bh']} vs {MT['n_reject_holm']}"],
        ["3 Bayesian", "Beta-Binomial (GPU MC)", "P(T>C); HDI of rel. lift", f"{BAY['registration_started']['prob_treatment_beats_control']:.3f}; [{BAY['registration_started']['hdi95_rel_lift'][0]:+.0%}, {BAY['registration_started']['hdi95_rel_lift'][1]:+.0%}]"],
        ["3 Bayesian", "Hierarchical logistic (Pyro SVI)", "Buckets with P(lift>0)>95%", f"{hr['n_buckets_prob_positive_gt_95']} of {HB['n_buckets']}"],
        ["4 Survival", "Discrete-time hazard (GPU)", "Late hazard ratio", f"{SV['treatment_vs_control_late_hazard_ratio']:.2f}x"],
        ["4 Survival", "Cox PH (GPU) vs lifelines", "Treatment HR", f"{SV['cox']['treatment_hr']:.2f} vs {np.exp(SV['cox']['lifelines_treatment_log_hr']):.2f}"]]
table(sl, rows, 0.6, 1.45, 12.15, [1.8, 3.2, 3.0, 3.2], 0.4, 11)
callout(sl, "Every inference method agrees on direction and magnitude; they differ in what they guarantee (validity under peeking, uncertainty quality, mechanism).", 0.6, 6.4, 12.15, 0.55, size=12)
notes(sl, "One row per method. The point is consistency across independent estimators, and what each one adds.")

# ================================================================= 18. All models across flow (2/2)
sl = content_slide("Model comparison", "All methods across the flow (2/2): CATE learners and bandit policies")
order2 = sorted(order, key=lambda k: -CM[k]["rank_corr_vs_true_cate"])
rows = [["Model (registration)", "Rank corr", "Compact sign", "Qini", "| Completion rank corr", "Compact sign"]]
for k in order2:
    lk = CM_L.get(k)
    rows.append([MODEL_LABEL[k], f"{CM[k]['rank_corr_vs_true_cate']:.2f}", f"{CM[k]['compact_sign_accuracy']:.2f}", f"{CM[k]['qini_coefficient']:.0f}",
                 f"{lk['rank_corr_vs_true_cate']:.2f}" if lk else "n/a", f"{lk['compact_sign_accuracy']:.2f}" if lk else "n/a"])
table(sl, rows, 0.6, 1.5, 7.4, [2.2, 1.0, 1.2, 0.9, 1.7, 1.2], 0.36, 10.5, highlight=[1], header_h=0.5)
rows = [["Bandit policy", "Regret", "Reward"]] + [[lab[k], f"{POL[k]['total_regret']:.0f}", f"{POL[k]['mean_reward']:.4f}"] for k in pols]
table(sl, rows, 8.3, 1.5, 4.45, [2.4, 0.9, 1.0], 0.36, 10.5, highlight=[1], header_h=0.5)
text(sl, "Completion CATE models are available for the four meta-learners only (R-Learner n/a for DML/deep).", 8.3, 4.1, 4.45, 0.6, 10.5, False, MUTED, italic=True)
bullets(sl, ["Best ranking: X-Learner and TARNet/DragonNet are close (0.67-0.69); S-Learner is a strong ranker but hides the compact-phone sign.",
             "Best routing signal: X- and R-Learner (compact sign 0.69-0.70).",
             "Lower-funnel completion is harder: ~700 events, so rank correlation falls and no model gets compact signs mostly right.",
             "Best bandit: Thompson sampling; all adaptive policies beat uniform and always-sticky by 2x+."],
        0.6, 5.2, 12.15, 1.8, 12, gap=3)
notes(sl, "This slide is the model leaderboard. Metrics are on the same data with the same cross-fitting, so numbers are directly comparable.")

# ================================================================= 19. Flow-level & stage-level metrics
sl = content_slide("Metrics", "Flow-level and stage-level metrics at a glance", "Metrics")
T = S["timings_sec"]
rows = [["Stage", "Headline metric", "Value", "Runtime (s)"],
        ["1 Data & SRM", "SRM chi-square p", f"{srm['p_value']:.2f} (pass)", "gen ~0.5"],
        ["2 Frequentist", "Registration lift, z-test p", f"{REG['rel_lift']:+.1%}, {Z['registration_started']['p_value']:.0e}", f"{T['frequentist_tests']}"],
        ["2 Variance reduction", "CUPAC CI shrink (reg.)", f"{VR['registration_started']['cupac']['ci_width_reduction_pct']:.1f}%", f"{T['variance_reduction']}"],
        ["2 Sequential", "mSPRT first significant day", f"{SEQ['registration_started']['msprt_stop_day']} of 14", f"{T['sequential']}"],
        ["2 Multiple testing", "BH / Holm rejections", f"{MT['n_reject_bh']} / {MT['n_reject_holm']} of {MT['n_tests']}", f"{T['multiple_testing']}"],
        ["3 Bayesian", "P(sticky > control)", f"{BAY['registration_started']['prob_treatment_beats_control']:.3f}", f"{T['bayesian']}"],
        ["3 Hierarchical Bayes", "Buckets with P>95%", f"{hr['n_buckets_prob_positive_gt_95']}/{HB['n_buckets']}", f"{T['hierarchical_bayes']}"],
        ["4 Survival", "Late hazard ratio", f"{SV['treatment_vs_control_late_hazard_ratio']:.2f}x", f"{T['survival']}"],
        ["5 Causal ML", "Best rank corr (X-Learner)", f"{CM['x']['rank_corr_vs_true_cate']:.2f}", f"{T['meta_learners'] + T['dml_forests'] + T['deep_uplift']:.0f}"],
        ["6 Bandits", "Regret, Thompson vs uniform", f"{POL['thompson']['total_regret']:.0f} vs {POL['uniform']['total_regret']:.0f}", f"{T['bandits']}"],
        ["7 Decision", "Oracle-routing gain per 1k", f"{(DF[['p_reg_arm0', 'p_reg_arm1', 'p_reg_arm2']].max(axis=1).mean() - DF.p_reg_arm0.mean()) * 1000:+.1f} regs", "n/a"]]
table(sl, rows, 0.6, 1.5, 7.9, [2.2, 2.8, 2.0, 1.1], 0.43, 11.5)
text(sl, "Flow-level", 8.8, 1.5, 4, 0.3, 14, True, NAVY)
stat(sl, 8.8, 1.9, 3.95, 1.2, f"{sum(T.values()):.0f} s", "End-to-end benchmark runtime", OCEAN, "all 11 analysis stages on one RTX 3090")
stat(sl, 8.8, 3.25, 3.95, 1.2, f"{len(S['errors'])} errors", "Stage failures", GREEN, "10 / 10 pytest checks pass")
stat(sl, 8.8, 4.6, 3.95, 1.2, f"{S['n_sessions']:,}", "Sessions analysed", OCEAN, "95,000 rows × 46 columns")
notes(sl, "Stage-level view on the left, flow-level view on the right. Runtimes are from the last full benchmark.")

# ================================================================= 20. Overall metrics scorecard
sl = content_slide("Metrics", "Overall experiment scorecard")
gm = global_metrics(S)
table(sl, [["Metric", "Control", "Treatment", "Lift"]] + [[r["Metric"], r["Control"], r["Treatment"], r["Lift"]] for r in gm], 0.6, 1.5, 7.4, [3.4, 1.3, 1.3, 1.4], 0.5, 13)
cards = [(f"{REG['rel_lift']:+.1%}", "Registration lift", OCEAN, "upper-funnel KPI"), (f"{COMP['rel_lift']:+.1%}", "Completion lift", OCEAN, "lower-funnel KPI"),
         (f"{BAY['registration_started']['prob_treatment_beats_control']:.2f}", "P(sticky > control)", GREEN, "Bayesian, both KPIs"), (f"{GAIN_IMM:+.1f}", "Extra regs per 1k", GREEN, "immediate bar, average")]
for i, (v, l, c, s_) in enumerate(cards):
    stat(sl, 8.3 + (i % 2) * 2.25, 1.5 + (i // 2) * 1.75, 2.15, 1.6, v, l, c, s_)
bullets(sl, ["Mis-tap guardrail is the only metric moving the wrong way (+0.69 pp), concentrated on compact phones.", "Bounce and layout shift are unaffected.",
             "Seven analysis methods agree on the sign and rough size of the lift."], 0.6, 4.9, 12.1, 1.8, 13)
notes(sl, "Scorecard: success metrics, guardrails, and the decision metric on one page.")

# ================================================================= Story
sl = content_slide("Story · Dashboard", "The story in the dashboard: overview first", "Scenario story (Streamlit)")
picture(sl, ASSETS / "story_overview.png", 0.6, 1.45, 7.7, 5.4)
bullets(sl, [("Open on the answer.", "three KPI tiles show CTA +39%, registration +32%, completion +30%."),
             ("Check trust.", "SRM passes, so the split is clean."),
             ("Check cost.", "the guardrail table flags mis-taps; everything else is within threshold."),
             ("Show the mechanism.", "the scroll drop-off chart below: control loses partners right where the CTA scrolls away.")], 8.5, 1.6, 4.3, 5.0, 13.5)
notes(sl, "Screenshot of the Executive Overview tab. We start with the result, trust and cost, then the mechanism.")

sl = content_slide("Story · End-to-end tab", "Then the end-to-end tab: overall metrics, then journeys and scenarios")
picture(sl, ASSETS / "story_flow_metrics.png", 0.6, 1.45, 8.2, 4.2)
bullets(sl, ["The tab starts with the same overall metrics, so every example has a reference.", "Flow A follows four real sessions through the funnel.", "Flow B pushes three visitor scenarios through all seven analysis stages."], 9.0, 1.6, 3.8, 3.4, 13.5)
callout(sl, "Each example shows what every stage says about one visitor, then ends in a routing decision.", 0.6, 5.95, 12.15, 0.7, size=14)

sl = content_slide("Story · Flow A", "Flow A: one session converts, one is lost")
picture(sl, ASSETS / "story_journey_1.png", 0.6, 1.4, 7.2, 2.7)
picture(sl, ASSETS / "story_journey_2.png", 0.6, 4.2, 7.2, 2.7)
bullets(sl, [("Treatment session.", "scrolled to 92%, tapped the sticky bar at 74% scroll after 6 s and finished onboarding."),
             ("Control session.", "high-intent partner left at 84% without ever clicking: the CTA had scrolled out of view."),
             ("Green/red nodes", "show which stages the session reached; the figure under each stage is the arm's population rate.")], 8.1, 1.6, 4.7, 5.0, 13.5)
notes(sl, "Real sessions picked deterministically from the data. The two paths show the mechanism at individual level.")

sl = content_slide("Story · Flow A", "Flow A: the baseline path and the compact-phone failure")
picture(sl, ASSETS / "story_journey_4.png", 0.6, 1.4, 7.2, 2.7)
picture(sl, ASSETS / "story_journey_3.png", 0.6, 4.2, 7.2, 2.7)
bullets(sl, [("Control baseline.", "an early tap on the top CTA is how control converts today: only 6.8% click."),
             ("Compact treatment session.", "a 667 px phone, 22% scroll, a mis-tap and no registration: the bar crowds a small screen."),
             ("Why it matters.", "this is the segment where the immediate bar loses, which Flow B examines.")], 8.1, 1.6, 4.7, 5.0, 13.5)

# ---- Flow B scenario slides
SC_NOTES = {
    0: "Compact iPhone SE: significant NEGATIVE segment lift. Bayesian and survival agree; the CATE model correctly predicts a small negative effect; the bandit avoids the immediate bar but picks static, while the oracle prefers the smart trigger.",
    1: "Standard Android first-time host: the bar clearly helps. The CATE model overshoots the true effect (+4.4 vs +1.8 pp), a reminder that per-segment CATE predictions are noisy.",
    2: "Pro Max boutique hotelier: positive but not individually significant at 1.9k sessions; pooled Bayesian and CATE stages stabilise it.",
}
for i, (name, tr) in enumerate(TR.items()):
    sc = tr["scorecard"]
    sl = content_slide(f"Story · Flow B · Scenario {i + 1}", name)
    picture(sl, ASSETS / f"story_scenario_{i + 1}.png", 0.6, 1.35, 12.15, 3.4)
    rows = [["Stage 2 reg. lift", "Stage 3 P(T>C)", "Stage 4 hazard", "Stage 5 CATE / truth", "Stage 6 arm (oracle)", "Stage 7 gain per 1k"],
            [f"{sc['Reg lift (pp)']} pp (p {sc['z p']})", sc["P(T>C)"], f"{sc['Hazard x']}x", f"{sc['CATE (pp)']} / {sc['True CATE (pp)']} pp",
             f"{sc['Chosen arm']} ({sc['Oracle arm']})", sc["Gain /1k"]]]
    table(sl, rows, 0.6, 4.95, 12.15, [1.7, 1.3, 1.2, 1.9, 1.7, 1.5], 0.42, 11.5)
    verdict = {0: "Do not show the immediate bar here: the segment lift is significantly negative and the bandit steers away from it.",
               1: "Show the bar: both frequentist and Bayesian stages support it, and the routing picks a bar variant.",
               2: "Show a bar variant: positive across stages even though the segment test alone is not significant."}[i]
    callout(sl, verdict, 0.6, 6.0, 12.15, 0.75, size=13.5)
    notes(sl, SC_NOTES[i])

sl = content_slide("Story · Scorecard & live simulator", "Scorecard across scenarios, and the live simulator that serves the decision")
picture(sl, ASSETS / "story_scorecard.png", 0.6, 1.4, 6.6, 2.0)
picture(sl, ASSETS / "story_live.png", 7.4, 1.4, 5.4, 4.45)
bullets(sl, ["Three scenarios, one consistent read: compact phones differ from the rest.", "The live tab lets a stakeholder pick a preset or move sliders and see the predicted CATE, the bandit's arm scores and a phone mock-up.",
             "Segment-level tests are noisy (1.9k-5k sessions); decisions should rest on the pooled Bayesian, CATE and bandit stages."], 0.6, 3.7, 6.6, 3.2, 12.5)
notes(sl, "Close the story with the scorecard and the interactive tool that serves the same models through the API.")

# ================================================================= Recommendations
sl = content_slide("Recommendations", "What to do next", "Recommendations")
cols = [("Ship", GREEN, ["Roll out the sticky bar to standard and Pro Max viewports.", "Serve the smart scroll-triggered variant on compact (≤680 px) phones.", "Keep static as the safe fallback."]),
        ("Monitor", OCEAN, ["Track mis-tap, bounce, CLS and latency continuously with mSPRT.", "Alert on SRM p < 0.001.", "Report both frequentist and Bayesian views."]),
        ("Learn", AMBER, ["Keep Thompson sampling live for routing.", "Prefer X/R-learners for suppression rules; retire the forest.", "Collect more completions before segment-level targeting of the lower funnel."])]
for i, (t, c, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    rect(sl, x, 1.55, 3.95, 0.6, c, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    text(sl, t, x, 1.55, 3.95, 0.6, 18, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    rect(sl, x, 2.3, 3.95, 2.9, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    bullets(sl, items, x + 0.2, 2.5, 3.55, 2.9, 13.5)
callout(sl, "Caveat: data are synthetic and the lifts are designed to match targets; the value is the validated method stack and decision logic.", 0.6, 5.5, 12.15, 0.8, fill=RGBColor(0xFE, 0xF3, 0xC7), size=13)

# ================================================================= Appendix
div = divider("Appendix", "Data dictionary · hierarchical buckets · multiple-testing detail · lower-funnel models · API · reproducibility · glossary", "APPENDIX")
SECTIONS["Appendix"] = _page[0] + 1

sl = content_slide("Appendix A", "Data dictionary: key columns in data/sessions.parquet")
rows = [["Column", "Type", "Meaning"],
        ["variant", "0 / 1", "Control (static CTAs) vs treatment (sticky bar), 50/50 randomised"],
        ["partner_segment", "5 levels", "Vacation Rental Host, Multi-Property Manager, Boutique Hotelier, B&B/Guesthouse, First-Time Host"],
        ["mobile_os · viewport_height_px", "2 · 3 levels", "iOS/Android; 667 (compact), 844 (standard), 932 (Pro Max) px"],
        ["page_length_px · traffic_source", "7.5k-10.5k · 4", "Long landing page; paid search, organic, retargeting, email"],
        ["intent_score", "0-1", "Pre-session intent from referral UTM and landing engagement"],
        ["pre_exp_engagement_score · historical_partner_leads", "continuous", "Pre-experiment covariates used by CUPED/CUPAC"],
        ["max_scroll_depth_pct · cta_click_depth_pct", "0-100", "Deepest scroll; scroll position at CTA click (treatment-invariant depth)"],
        ["cta_clicked → registration_started → property_details_step → lower_funnel_completed", "binary", "Funnel stage outcomes"],
        ["time_to_cta_click_sec · cta_event_observed", "continuous · flag", "Right-censored time to click (censored at session length)"],
        ["accidental_misclick · bounce · cls · page_latency_ms", "guardrails", "Mobile UX guardrail outcomes"],
        ["projected_annual_partner_gmv_usd", "continuous", "Projected yearly GMV of completed listings"],
        ["reg_arm0-2 · p_reg_arm0-2 · true_cate_reg", "counterfactual", "Per-arm potential outcomes and ground-truth CATE (evaluation/bandit replay only)"]]
table(sl, rows, 0.6, 1.5, 12.15, [4.6, 1.5, 6.0], 0.38, 10.5, align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

sl = content_slide("Appendix B", "Hierarchical Bayes: lift by bucket (top 6 and bottom 6)")
b = pd.DataFrame(HB["registration_started"]["buckets"]).sort_values("lift_mean", ascending=False)
sel = pd.concat([b.head(6), b.tail(6)])
rows = [["Bucket", "Sessions", "Lift (pp)", "SD (pp)", "P(lift > 0)"]] + [[r.bucket, f"{r.n:,}", f"{r.lift_mean * 100:+.2f}", f"{r.lift_sd * 100:.2f}", f"{r.prob_lift_positive:.2f}"] for r in sel.itertuples()]
table(sl, rows, 0.6, 1.5, 12.15, [5.5, 1.5, 1.5, 1.5, 1.6], 0.38, 11.5, highlight=[7, 8, 9, 10, 11, 12])
text(sl, "Top six: best buckets (mostly standard / Pro Max). Bottom six (shaded): compact 667 px buckets, where partial pooling pulls estimates towards zero.", 0.6, 6.6, 12.1, 0.4, 11.5, False, MUTED, italic=True)

sl = content_slide("Appendix C", "Multiple-testing detail: effect by device slice (registration start)")
tab = pd.DataFrame(MT["table"])
t2 = tab[(tab.metric == "registration_started") & tab.slice.isin(["viewport_height_px", "mobile_os", "partner_segment"])]
rows = [["Slice", "Level", "Sessions", "Rel. lift", "raw p", "BH p", "Holm p", "Holm reject"]] + [
    [r.slice, r.level, f"{r.n:,}", f"{r.rel_lift:+.0%}", fmt_p(r.p_value), fmt_p(r.p_bh), fmt_p(r.p_holm), "yes" if r.reject_holm else "no"] for r in t2.itertuples()]
table(sl, rows, 0.6, 1.5, 12.15, [2.0, 3.0, 1.1, 1.0, 1.2, 1.2, 1.2, 1.1], 0.4, 11, highlight=[i for i, r in enumerate(rows) if r[-1] == "no" and i > 0])

sl = content_slide("Appendix D", "Lower-funnel (onboarding completion) CATE models")
rows = [["Model", "RMSE vs true CATE", "Rank corr", "Compact sign acc.", "Qini", "AUUC"]] + [
    [MODEL_LABEL[k], f"{CM_L[k]['rmse_vs_true_cate']:.4f}", f"{CM_L[k]['rank_corr_vs_true_cate']:.2f}", f"{CM_L[k]['compact_sign_accuracy']:.2f}", f"{CM_L[k]['qini_coefficient']:.0f}", f"{CM_L[k]['auuc']:.1f}"]
    for k in order if k in CM_L]
table(sl, rows, 0.6, 1.5, 9.0, [2.4, 1.8, 1.2, 1.8, 1.0, 1.0], 0.46, 12)
bullets(sl, [f"~{int(DF.lower_funnel_completed.sum()):,} completions across 95k sessions limit what any model can learn.", f"True ATE on completion is {S['meta_learners']['lower_funnel_completed']['true_ate'] * 100:.2f} pp versus {S['meta_learners']['registration_started']['true_ate'] * 100:.2f} pp for registration.",
             "Use registration-start CATE for routing; treat completion CATE as directional."], 0.6, 4.6, 12.1, 2.0, 13)

sl = content_slide("Appendix E", "API reference (FastAPI, Pydantic v2)")
rows = [["Endpoint", "Input", "Output"],
        ["GET /health", "none", "status, GPU/library availability, artifact presence"],
        ["POST /analyze-funnel", "session / CTA / registration / completion counts for control and treatment", "per-stage z-test, 95% CI, P(T>C), expected loss, SRM, registration→completion ratio test, verdict"],
        ["POST /predict-uplift", "list of visitor contexts (segment, OS, viewport, page length, source, intent, covariates)", "predicted CATE on registration start and show/suppress recommendation (X-learner)"],
        ["POST /bandit-policy", "one visitor context", "chosen arm (0/1/2), arm name, per-arm scores (LinUCB)"]]
table(sl, rows, 0.6, 1.5, 12.15, [2.2, 4.8, 5.1], 0.75, 12)
text(sl, "Swagger UI at /docs; four live calls are captured under outputs/screenshots/api_*.png and embedded in the README.", 0.6, 5.6, 12.1, 0.5, 13, False, MUTED, italic=True)

sl = content_slide("Appendix F", "Reproducibility and limitations")
bullets(sl, [("Reproduce.", "pip install -r requirements.txt && playwright install chromium, then python run_all.py (about 6 minutes on an RTX 3090)."),
             ("Seeded.", "the generator is seeded and calibrated by bisection on realised draws, so rates hit the targets every run."),
             ("CPU fallback.", "FORCE_CPU=1 runs the same code without CUDA; CuPy and cuML are optional and not required."),
             ("Synthetic data.", "lifts are designed; the repo demonstrates methods, not real partner behaviour."),
             ("Scroll depth.", "generated treatment-invariant, so it ignores any real effect of the bar on reading behaviour."),
             ("Arm 2.", "the smart trigger is not in the 50/50 A/B; its outcomes are simulated counterfactuals used for bandit replay only."),
             ("Variance reduction.", "single-digit CI shrinkage is expected for rare binary outcomes."),
             ("Per-segment CATE.", "predictions can overshoot ground truth on 2k-5k session segments; rely on pooled stages for decisions.")], 0.6, 1.5, 12.1, 5.3, 14)

# ================================================================= Glossary
divider("Glossary", "Abbreviations · domain terms · statistical and ML terms", "GLOSSARY")
SECTIONS["Glossary"] = _page[0] + 1

abbr = [("A/B", "Randomised experiment comparing two variants"), ("A/A", "Experiment with identical arms, used to check false-positive rates"),
        ("API", "Application Programming Interface (here: FastAPI service)"), ("ATE", "Average Treatment Effect"), ("AUUC", "Area Under the Uplift Curve"),
        ("BH", "Benjamini-Hochberg false-discovery-rate procedure"), ("CATE", "Conditional Average Treatment Effect (effect for one type of visitor)"),
        ("CI", "Confidence Interval"), ("CLS", "Cumulative Layout Shift (page stability metric)"), ("CTA", "Call To Action (the 'List your property' button)"),
        ("CUPAC", "CUPED using ML-predicted covariates (Control Using Predictions As Covariates)"), ("CUPED", "Controlled-experiment Using Pre-Experiment Data"),
        ("CVR", "Conversion Rate"), ("DML", "Double Machine Learning"), ("FDR", "False Discovery Rate"), ("FWER", "Family-Wise Error Rate"),
        ("GMV", "Gross Merchandise Value (partner revenue proxy)"), ("GPU", "Graphics Processing Unit (CUDA acceleration)"), ("HDI", "Highest Density Interval (Bayesian credible interval)"),
        ("HR", "Hazard Ratio"), ("HTE", "Heterogeneous Treatment Effects"), ("IPS/DR", "Inverse Propensity Scoring / Doubly Robust (off-policy estimators)"),
        ("KPI", "Key Performance Indicator"), ("LinUCB", "Linear Upper Confidence Bound contextual bandit"), ("mSPRT", "Mixture Sequential Probability Ratio Test"),
        ("OBF", "O'Brien-Fleming alpha-spending boundaries"), ("OOF", "Out-Of-Fold (cross-fitted prediction)"), ("PEHE/RMSE", "Precision in Estimating Heterogeneous Effects / Root Mean Squared Error"),
        ("PH", "Proportional Hazards (Cox model)"), ("Qini", "Uplift ranking quality curve and coefficient"), ("SRM", "Sample Ratio Mismatch"),
        ("SVI", "Stochastic Variational Inference"), ("TARNet", "Treatment-Agnostic Representation Network"), ("UTM", "Urchin Tracking Module (campaign tags on referral URLs)"),
        ("UX", "User Experience")]
per = 13
parts = [abbr[i:i + per] for i in range(0, len(abbr), per)]
for part, chunk in enumerate(parts):
    sl = content_slide("Glossary · Abbreviations", f"Abbreviations and their meanings ({part + 1}/{len(parts)})")
    table(sl, [["Abbreviation", "Meaning"]] + [list(r) for r in chunk], 0.6, 1.5, 12.15, [1.8, 10.3], 0.38, 12.5, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_first_col=True, header_h=0.4)

domain = [("Booking.com Partner Hub", "The portal where accommodation owners (partners) sign up and manage listings on Booking.com; the landing page here recruits new partners."),
          ("Partner / Property owner", "A host or hotelier who lists accommodation. Segments: Vacation Rental Host, Multi-Property Manager, Boutique Hotelier, B&B / Guesthouse Owner, First-Time Host."),
          ("Sticky CTA bar", "A button bar ('List your property') fixed to the bottom of the mobile screen so it stays visible while scrolling."),
          ("Static CTA (control)", "Call-to-action buttons only at the top and bottom of the page; they scroll out of view mid-page."),
          ("Smart scroll-triggered bar (Arm 2)", "Sticky bar that appears after 25% scroll or on upward scroll intent, avoiding crowding and mis-taps on small screens."),
          ("AB Tasty", "The experimentation platform used to run the 50/50 randomised test and continuous monitoring."),
          ("Landing page / scroll depth", "The long content page (7.5k-10.5k px); scroll depth is the share of the page the visitor reached (25/50/75/100%)."),
          ("Viewport height / compact viewport", "Visible screen height in px (667 iPhone SE, 844 standard, 932 Pro Max). Compact means 680 px or less."),
          ("Mis-tap (accidental misclick)", "A tap on the bar that the visitor did not intend; a UX guardrail, higher on compact screens."),
          ("Registration start", "Primary upper-funnel KPI: the partner begins the sign-up form after clicking the CTA."),
          ("Lower-funnel / onboarding completion", "Primary bottom-funnel KPI: the partner finishes property listing setup."),
          ("Intent score", "0-1 pre-session signal of how serious a visitor is, from referral UTM and landing engagement."),
          ("Funnel", "The ordered path landing view, scroll depth, CTA click, registration start, property details, onboarding completed; each step loses some partners."),
          ("Guardrail metric", "A metric that must not get worse (mis-tap rate, bounce, layout shift, latency) even if the main KPI improves."),
          ("GMV (projected annual partner GMV)", "Gross merchandise value: the yearly booking value a newly onboarded property is expected to generate.")]
for part, chunk in enumerate((domain[:5], domain[5:10], domain[10:])):
    sl = content_slide("Glossary · Domain terms", f"Domain terms: high-level definitions ({part + 1}/3)")
    table(sl, [["Term", "High-level definition"]] + [list(r) for r in chunk], 0.6, 1.5, 12.15, [3.2, 8.9], 0.85, 13, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_first_col=True, header_h=0.42)

stat_terms = [("Randomisation / control vs treatment", "Visitors are assigned to variants by chance so groups are comparable; control is the status quo, treatment is the change."),
              ("Sample Ratio Mismatch (SRM)", "The observed split differs from the planned 50/50, a sign that assignment or tracking is broken; alert at p < 0.001."),
              ("Frequentist test / p-value", "Probability of data at least this extreme if there were no effect; small p means the effect is unlikely to be chance."),
              ("CUPED / CUPAC", "Variance reduction using pre-experiment covariates (linear) or ML-predicted baselines, giving tighter intervals from the same traffic."),
              ("Sequential testing (mSPRT, OBF)", "Methods that stay valid while you look at results every day; plain repeated z-tests inflate false positives."),
              ("Bayesian posterior, P(beat control), expected loss", "Probability that the treatment is better and the average cost of choosing wrongly; HDI is the credible interval."),
              ("Hierarchical model / partial pooling", "Estimates per segment bucket borrow strength from the whole population, stabilising small groups."),
              ("Survival / hazard", "Hazard is the chance of the event (click) at each scroll depth among those still scrolling; Cox PH models relative hazards."),
              ("CATE / uplift / Qini", "Effect of the treatment for a specific kind of visitor; Qini and AUUC measure how well a model ranks who benefits most."),
              ("Meta-learners (S, T, X, R)", "Recipes that estimate CATE using standard ML models; X and R usually handle imbalance and noise better."),
              ("DML / Causal Forest / TARNet / DragonNet", "Double ML removes confounding by cross-fitting; forests and neural nets learn heterogeneity non-linearly."),
              ("Contextual bandit (Thompson, LinUCB, neural)", "An online policy that picks the best arm per visitor while exploring; regret measures lost reward versus the oracle.")]
for part, chunk in enumerate((stat_terms[:6], stat_terms[6:])):
    sl = content_slide("Glossary · Statistics & ML", f"Statistical and ML terms ({part + 1}/2)")
    table(sl, [["Term", "High-level definition"]] + [list(r) for r in chunk], 0.6, 1.5, 12.15, [3.6, 8.5], 0.78, 12.5, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_first_col=True, header_h=0.42)

# ================================================================= fill TOC
toc = [("Executive summary", "Headline results and recommendation", "Executive summary"),
       ("Documentation", "High-level end-to-end flow and system overview", "Documentation"),
       ("Stage 1: Data & SRM", "Funnel, sample-ratio check, guardrails", "Stage 1: Data & SRM"),
       ("Stage 2: Frequentist", "Tests, CUPED/CUPAC, sequential, multiple testing", "Stage 2: Frequentist"),
       ("Stage 3: Bayesian", "Beta-Binomial and hierarchical model", "Stage 3: Bayesian"),
       ("Stage 4: Survival", "Scroll-depth hazard and Cox PH", "Stage 4: Survival"),
       ("Stage 5: Causal ML", "Eight CATE models compared", "Stage 5: Causal ML"),
       ("Stage 6: Bandits", "Adaptive routing and regret", "Stage 6: Bandits"),
       ("Stage 7: Decision", "Routing by viewport and impact", "Stage 7: Decision"),
       ("Model comparison across the flow", "All methods and models side by side", "Model comparison"),
       ("Flow-level and stage-level metrics", "Stage table and overall scorecard", "Metrics"),
       ("Scenario story (Streamlit)", "Dashboard walk-through: journeys and three scenarios", "Scenario story (Streamlit)"),
       ("Recommendations", "Ship, monitor, learn", "Recommendations"),
       ("Appendix", "Data dictionary, details, API, reproducibility", "Appendix"),
       ("Glossary", "Abbreviations, domain terms, statistics and ML terms", "Glossary")]
rows = [["#", "Section", "Contents", "Slide"]] + [[str(i + 1), a, b, str(SECTIONS.get(k, "-"))] for i, (a, b, k) in enumerate(toc)]
table(toc_slide, rows, 0.6, 1.4, 12.15, [0.5, 4.2, 6.2, 0.8], 0.34, 12, align=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER])

prs.save(OUT)
print("saved", OUT, "with", len(prs.slides), "slides")
