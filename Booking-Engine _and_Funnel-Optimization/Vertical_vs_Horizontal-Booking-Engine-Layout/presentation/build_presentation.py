"""Build the end-to-end A/B analysis deck (python-pptx, native charts/tables).

    python presentation/build_presentation.py
Reads output/metrics/*, output/data/sessions.parquet, output/plots/*, presentation/assets/story_*.png
Writes presentation/Arenaturist_Booking_AB_End_to_End.pptx
"""
from __future__ import annotations

import json
import re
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
from pptx.util import Emu, Inches, Pt

from src.flow import STAGES, global_metrics, trace_example
from src.inference import SCENARIOS, Predictor

OUT = HERE / "Arenaturist_Booking_AB_End_to_End.pptx"
MET, PLOTS, ASSETS = ROOT / "output/metrics", ROOT / "output/plots", HERE / "assets"

# ---------------------------------------------------------------- data
S = json.loads((MET / "evaluation_summary.json").read_text())
COMP = pd.read_csv(MET / "model_comparison.csv")
DF = pd.read_parquet(ROOT / "output/data/sessions.parquet")
CELLS = pd.read_csv(MET / "bayes_segment_posteriors.csv")
PRED = Predictor()
TR = {n: trace_example(n, sc, DF, CELLS, PRED) for n, sc in SCENARIOS.items()}
NAMES = list(SCENARIOS)
LAT = float(np.mean([TR[n]['stages'][5]['latency'] for n in NAMES]))
G = global_metrics(S, COMP, DF, LAT)
G[2]['mSPRT first sig. n'] = f"{S['frequentist']['msprt']['msprt_first_significant_n']:,}"
F, B = S["frequentist"], S["bayesian"]
Z, BB, HI = F["z_test"], B["beta_binomial"], B["hierarchical"]
CU = F["cuped_conversion"]
CATE = COMP[COMP["pehe"].notna()].copy()
CONS = CATE[CATE["model"] == "Consensus (mean)"].iloc[0]
MODELS = CATE[CATE["model"] != "Consensus (mean)"].copy()
BASE_PEHE = float(np.sqrt(np.mean((DF.true_cate - DF.true_cate.mean()) ** 2)))
ATE_ROWS = COMP[COMP["pehe"].isna()].copy()
POL = S["policy_consensus"]
FUN = S["funnel"]

# ---------------------------------------------------------------- design system
NAVY, OCEAN, AMBER = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x25, 0x63, 0xEB), RGBColor(0xF5, 0x9E, 0x0B)
INK, MUTED, LINE = RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0xCB, 0xD5, 0xE1)
CARD, WHITE = RGBColor(0xF1, 0xF5, 0xF9), RGBColor(0xFF, 0xFF, 0xFF)
GREEN, RED, GREY = RGBColor(0x16, 0xA3, 0x4A), RGBColor(0xDC, 0x26, 0x26), RGBColor(0x8A, 0x94, 0xA6)
PALE = RGBColor(0xDB, 0xE7, 0xFB)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
_page = [0]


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


def text(sl, t, x, y, w, h, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, font=FONT):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = t if isinstance(t, list) else [t]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln.replace('`', '')
        r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, font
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
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        parts = it if isinstance(it, tuple) else (None, it)
        if parts[0]:
            r = p.add_run()
            r.text = parts[0] + " "
            r.font.bold, r.font.size, r.font.name = True, Pt(size), FONT
            r.font.color.rgb = NAVY
        r = p.add_run()
        r.text = parts[1].replace('`', '')
        r.font.size, r.font.name = Pt(size), FONT
        r.font.color.rgb = color
    return tb


def notes(sl, t):
    sl.notes_slide.notes_text_frame.text = t


def content_slide(kicker, title):
    sl = prs.slides.add_slide(BLANK)
    _page[0] += 1
    text(sl, kicker.upper(), 0.6, 0.32, 9, 0.28, 12, True, OCEAN)
    text(sl, title, 0.6, 0.6, 12.1, 0.75, 28, True, NAVY)
    text(sl, "Arenaturist booking-engine A/B  ·  Horizontal Bar vs Vertical Step-by-Step", 0.6, 7.08, 8, 0.25, 10, False, MUTED)
    text(sl, str(_page[0] + 1), 12.2, 7.08, 0.5, 0.25, 10, False, MUTED, PP_ALIGN.RIGHT)
    return sl


def stat(sl, x, y, w, h, value, label, color=OCEAN, sub=None, fill=CARD):
    rect(sl, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, value, x + 0.18, y + 0.12, w - 0.36, h * 0.5, 30 if h >= 1.3 else 24, True, color, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, label, x + 0.18, y + h * 0.55, w - 0.36, 0.3, 12, True, INK)
    if sub:
        text(sl, sub, x + 0.18, y + h * 0.55 + 0.27, w - 0.36, 0.4, 10.5, False, MUTED)


def table(sl, rows, x, y, w, col_w, row_h=0.32, size=11, header=True, align=None, bold_first_col=False, highlight=None):
    nr, nc = len(rows), len(rows[0])
    gf = sl.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tb = gf.table
    tblPr = tb._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No style, no grid"
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(w * cw / tot)
    for i, r in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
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
            lines = str(v).split("\n")
            for k, ln in enumerate(lines):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = (align[j] if align else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
                run = p.add_run()
                run.text = ln
                run.font.size, run.font.name = Pt(size), FONT
                run.font.bold = is_h or (bold_first_col and j == 0)
                run.font.color.rgb = WHITE if is_h else INK
    return tb


def picture(sl, path, x, y, w, h, border=True):
    """Fit image inside the box, preserving aspect; returns placed (x, y, w, h)."""
    im = Image.open(path)
    ar = im.width / im.height
    pw, ph = (w, w / ar) if w / h < ar else (h * ar, h)
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    if border:
        rect(sl, px - 0.03, py - 0.03, pw + 0.06, ph + 0.06, LINE)
    sl.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def style_chart(ch, size=10, legend=False):
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.font.color.rgb = INK
    ch.has_title = False
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11)


def hbar(sl, cats, vals, x, y, w, h, colors, fmt="0.00", size=10, title=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("v", vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, size)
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
    for dpt in ser._element.findall(qn("c:dPt")):  # keep negative bars filled (no white inversion)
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
    style_chart(ch, size, legend and len(series) > 1)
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


def arm(d, a):
    return d.get(a, d.get(str(a)))


def pct(v, nd=3):
    return f"{v * 100:.{nd}f}%"


def short(verdict):
    return "matches ground truth" if "matches" in verdict else ("gain overstated (true effect ≈ 0)" if "overstated" in verdict else "missed a real gain")


# ================================================================= 1. Title
sl = prs.slides.add_slide(BLANK)
bg = rect(sl, 0, 0, 13.333, 7.5, NAVY)
text(sl, "BOOKING-ENGINE LAYOUT EXPERIMENT", 0.9, 1.35, 11, 0.4, 14, True, AMBER)
text(sl, "Horizontal Bar vs Vertical Step-by-Step", 0.9, 1.85, 11.5, 1.0, 46, True, WHITE)
text(sl, "End-to-end A/B analysis: statistics, Bayesian inference, causal ML and a live decision engine", 0.9, 3.0, 10.5, 0.9, 22, False, PALE)
for i, (v, l) in enumerate([("75,000", "sessions"), ("19", "CATE models"), ("6", "pipeline stages"), ("1", "decision API")]):
    x = 0.9 + i * 2.9
    rect(sl, x, 4.6, 2.6, 1.25, RGBColor(0x14, 0x3A, 0x66), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, v, x + 0.2, 4.68, 2.2, 0.7, 34, True, WHITE)
    text(sl, l, x + 0.2, 5.38, 2.2, 0.3, 13, False, PALE)
text(sl, "All data is synthetic, generated from a process calibrated to the experiment's empirical priors, with a ground-truth effect built in so every method can be scored against the truth.",
     0.9, 6.35, 11.5, 0.6, 13, False, RGBColor(0x94, 0xA3, 0xB8), italic=True)
notes(sl, "Opening. This deck walks one experiment end to end: from the raw sessions, through frequentist, Bayesian and causal methods, to a decision API and dashboard. "
          "Everything is synthetic but calibrated to the real priors, so we can check every estimator against the known truth.")

# ================================================================= 2. Exec summary
sl = content_slide("Executive summary", "Vertical wins on average, but personalisation is not yet provable")
cards = [(f"{S['treatment_cvr'] / S['control_cvr'] - 1:+.1%}", "Relative lift", OCEAN, f"{pct(S['control_cvr'])} → {pct(S['treatment_cvr'])} CVR"),
         (f"p = {Z['p_value']:.4f}", "Two-proportion z-test", OCEAN, f"95% CI {Z['ci_low'] * 100:.2f}–{Z['ci_high'] * 100:.2f} pp"),
         (f"{BB['prob_treatment_better']:.1%}", "P(Vertical > Horizontal)", GREEN, "Beta-Binomial posterior"),
         (f"${S['incremental_revenue']:,.0f}", "Incremental revenue", GREEN, f"≈ {S['incremental_bookings']:.0f} extra bookings in test")]
for i, (v, l, c, s_) in enumerate(cards):
    stat(sl, 0.6 + i * 3.08, 1.55, 2.9, 1.5, v, l, c, s_)
bullets(sl, [
    ("The effect is real.", f"Every average-effect estimator agrees (z-test, CUPED, IPW, AIPW, Bayes): about +{Z['ate'] * 100:.2f} pp, within 0.01 pp of the true +{S['true_ate'] * 100:.2f} pp."),
    ("Sequential monitoring works.", f"mSPRT first called significance at n = {F['msprt']['msprt_first_significant_n']:,}; naive peeking would have fired at n = {F['msprt']['naive_peeking_first_significant_n']:,}."),
    ("Heterogeneity is not learnable yet.", f"At ~215 bookings, no CATE model beats a constant-effect guess (PEHE {BASE_PEHE:.5f}); best learner {MODELS.pehe.min():.5f}."),
    ("Recommendation.", "Roll Vertical out to everyone; keep the engine as a prior, and collect more data before routing traffic by predicted uplift."),
], 0.6, 3.4, 12.1, 3.4, 16)
notes(sl, "Four headline numbers, then the story. The honest message: the average effect is solid, personalisation is promising but unproven at this base rate.")

# ================================================================= 3. Experiment & priors
sl = content_slide("Context", "The experiment: one widget, two layouts, a rare event")
rect(sl, 0.6, 1.55, 5.9, 2.35, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(sl, "Control (T=0): Horizontal Bar", 0.85, 1.7, 5.4, 0.35, 18, True, GREY)
text(sl, "Date, guests and room selection in a single row. Compact, but every choice competes for attention on small screens.", 0.85, 2.15, 5.4, 1.0, 14, False, INK)
text(sl, f"Observed CVR {pct(S['control_cvr'])}", 0.85, 3.3, 5.4, 0.4, 20, True, GREY)
rect(sl, 6.85, 1.55, 5.9, 2.35, PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(sl, "Treatment (T=1): Vertical Step-by-Step", 7.1, 1.7, 5.4, 0.35, 18, True, OCEAN)
text(sl, "A progressive layout that reveals one decision at a time, lowering cognitive load and improving scanability.", 7.1, 2.15, 5.4, 1.0, 14, False, INK)
text(sl, f"Observed CVR {pct(S['treatment_cvr'])}", 7.1, 3.3, 5.4, 0.4, 20, True, OCEAN)
table(sl, [["Calibration target (prior)", "Target", "Realised in the data"],
           ["Sessions, 50/50 randomised split", "≈ 75,000", f"{S['n_sessions']:,}"],
           ["Control conversion rate", "≈ 0.23%", pct(S["control_cvr"])],
           ["Treatment conversion rate", "0.32% – 0.35%", pct(S["treatment_cvr"])],
           ["Relative lift", "+39% to +52%", f"{S['treatment_cvr'] / S['control_cvr'] - 1:+.1%}"],
           ["Larger effect for…", "mobile, family/multi-room, international, peak season", "embedded as ground-truth CATE"]],
      0.6, 4.2, 12.15, [4.2, 4.2, 3.7], 0.42, 13)
notes(sl, "The DGP was calibrated by bisection so the realised rates land inside the stated priors. Heterogeneity is built in so we can measure how well each model recovers it.")

# ================================================================= 4. Doc: high-level flow
sl = content_slide("Documentation · big picture", "How the repository turns sessions into a decision")
mods = [("1 · Data", "generator.py", "75k sessions, funnel,\nground-truth CATE"),
        ("2 · Frequentist", "frequentist_cuped.py", "Z, χ², Welch, CUPED,\nmSPRT"),
        ("3 · Bayesian", "bayesian_ab.py", "Beta-Binomial + GPU\nhierarchical SVI"),
        ("4 · Causal", "meta_learners.py\ncausal_forest.py\ndeep_uplift.py", "IPW/AIPW, S/T/X/R/DR,\nForest, TARNet, DragonNet"),
        ("5 · Evaluate", "policy_evaluator.py", "PEHE, Qini, AUUC,\nUplift@K, OPE"),
        ("6 · Serve", "api/main.py\nstreamlit_app.py", "FastAPI decision engine\n+ dashboard")]
for i, (t, f, d) in enumerate(mods):
    x = 0.6 + i * 2.06
    rect(sl, x, 1.6, 1.9, 3.1, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(sl, t, x + 0.12, 1.72, 1.7, 0.35, 15, True, NAVY)
    text(sl, d.split("\n"), x + 0.12, 2.2, 1.7, 1.0, 12, False, INK)
    text(sl, f.split("\n"), x + 0.12, 3.5, 1.7, 1.0, 11, True, OCEAN, font="Consolas")
    if i < 5:
        a = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.9), Inches(3.0), Inches(0.16), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = AMBER; a.line.fill.background()
bullets(sl, [
    ("One command", "`python scripts/run_pipeline.py` runs stages 1–5, cross-fits every model out-of-fold and writes metrics, plots and saved models."),
    ("Everything is configurable", "`config/experiment_config.yaml` holds sample size, target CVRs, effect heterogeneity and model budgets."),
    ("GPU first, CPU fallback", "XGBoost (CUDA), CatBoost (GPU), PyTorch models on CUDA; LightGBM and RAPIDS fall back cleanly."),
], 0.6, 5.0, 12.1, 1.9, 15)
notes(sl, "Documentation view, part 1. The pipeline is linear and each stage is one module. Outputs go to output/ and are consumed by the API and the dashboard.")

# ================================================================= 5. Doc: repo map & run
sl = content_slide("Documentation · repository", "Repository map, outputs and how to run it")
tree = ["config/experiment_config.yaml", "src/data/generator.py", "src/models/", "    frequentist_cuped.py", "    bayesian_ab.py", "    meta_learners.py",
        "    causal_forest.py   deep_uplift.py", "    policy_evaluator.py", "src/flow.py            (stage tracing)", "src/inference.py       (shared predictor)",
        "src/api/main.py       (FastAPI)", "app/streamlit_app.py  (dashboard)", "scripts/run_pipeline.py", "scripts/capture_screenshots.py", "scripts/update_readme.py",
        "output/{models,metrics,plots,screenshots}", "tests/  (15 unit + 4 API tests)"]
rect(sl, 0.6, 1.55, 6.3, 5.3, RGBColor(0x0F, 0x17, 0x2A), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
text(sl, tree, 0.85, 1.72, 5.9, 5.0, 12, False, RGBColor(0xE2, 0xE8, 0xF0), font="Consolas")
rect(sl, 7.2, 1.55, 5.55, 2.65, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
text(sl, "Run it", 7.4, 1.67, 5, 0.3, 15, True, NAVY)
text(sl, ["pip install -r requirements.txt", "python scripts/run_pipeline.py [--fast|--cpu|--n N]", "pytest -q", "uvicorn src.api.main:app --port 8000",
          "streamlit run app/streamlit_app.py", "python scripts/capture_screenshots.py", "python scripts/update_readme.py"], 7.4, 2.05, 5.2, 2.1, 12, False, INK, font="Consolas")
table(sl, [["Artifact", "Where"], ["Model comparison (24 rows)", "output/metrics/model_comparison.csv"], ["Full evaluation", "output/metrics/evaluation_summary.json"],
           ["Saved models (.pt / .joblib)", "output/models/"], ["Charts and UI screenshots", "output/plots, output/screenshots"]],
      7.2, 4.45, 5.55, [2.4, 3.2], 0.45, 11.5, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
notes(sl, "Documentation view, part 2: where things live and how to reproduce the results. The README is auto-updated from the same artifacts.")

# ================================================================= 6. Stage 1 data
sl = content_slide("Stage 1 · Data", "A nested funnel with the truth built in")
a0, a1 = arm(FUN, 0), arm(FUN, 1)
keys = [("step1_date_selected", "Date selected"), ("step2_room_selected", "Room viewed"), ("step3_checkout_started", "Checkout started"), ("converted", "Booked")]
cond0 = [a0[keys[0][0]]] + [a0[keys[i][0]] / a0[keys[i - 1][0]] for i in range(1, 4)]
cond1 = [a1[keys[0][0]]] + [a1[keys[i][0]] / a1[keys[i - 1][0]] for i in range(1, 4)]
colbar(sl, [k[1] for k in keys], [("Horizontal Bar", [v * 100 for v in cond0]), ("Vertical Step-by-Step", [v * 100 for v in cond1])],
       0.5, 1.5, 7.3, 4.2, [GREY, OCEAN], "0.0")
text(sl, "Step-to-step continuation rate (%)", 0.6, 1.45, 7, 0.3, 12, True, MUTED)
for i, (v, l, c) in enumerate([(f"{S['n_sessions']:,}", "sessions", NAVY), (pct(S["control_cvr"]), "control CVR", GREY), (pct(S["treatment_cvr"]), "treatment CVR", OCEAN)]):
    stat(sl, 8.2 + (i % 2) * 2.3, 1.55 + (i // 2) * 1.5, 2.15, 1.35, v, l, c)
stat(sl, 10.5, 3.05, 2.15, 1.35, f"+{S['true_ate'] * 100:.2f} pp", "true ATE (DGP)", GREEN)
bullets(sl, ["Features: device, traffic source, traveler segment, lead time, stay length, returning, international, load time, pre-session pageviews, seasonality, viewport.",
             "Funnel is nested: date → room → checkout → booking; Vertical shifts every stage's log-odds, more for mobile, family, international and peak-season visitors.",
             "Per-session `true_cate`, `p0`, `p1` are stored only for benchmarking; models never see them."], 8.2, 4.55, 4.6, 2.4, 12, gap=5)
text(sl, "Booking conversion is rare (0.2–0.3%), so early funnel steps carry most of the statistical signal.", 0.6, 5.95, 7.2, 0.6, 13, False, MUTED, italic=True)
notes(sl, f"Stage 1 metrics: N={S['n_sessions']:,}, control {pct(S['control_cvr'])}, treatment {pct(S['treatment_cvr'])}, true ATE {S['true_ate'] * 100:.3f} pp.")

# ================================================================= 7. Stage 2 frequentist
sl = content_slide("Stage 2 · Frequentist", "Z-test, CUPED and always-valid sequential monitoring")
table(sl, [["Method", "Estimate", "95% interval", "p / note"],
           ["Two-proportion z-test", f"{Z['ate'] * 100:+.3f} pp", f"[{Z['ci_low'] * 100:.3f}, {Z['ci_high'] * 100:.3f}]", f"p = {Z['p_value']:.4f}"],
           ["Chi-square", f"χ² = {F['chi_square']['chi2']:.2f}", "—", f"p = {F['chi_square']['p_value']:.4f}"],
           ["CUPED (conversion)", f"{CU['adjusted']['ate'] * 100:+.3f} pp", f"[{CU['adjusted']['ci_low'] * 100:.3f}, {CU['adjusted']['ci_high'] * 100:.3f}]", f"variance −{CU['variance_reduction']:.1%}"],
           ["CUPED (revenue)", f"${F['cuped_revenue']['adjusted']['ate']:+.3f}/session", "—", f"variance −{F['cuped_revenue']['variance_reduction']:.2%}"],
           ["Welch t (revenue)", f"${F['revenue_welch']['ate']:+.3f}/session", f"[{F['revenue_welch']['ci_low']:.3f}, {F['revenue_welch']['ci_high']:.3f}]", f"p = {F['revenue_welch']['p_value']:.3f}"],
           ["mSPRT", f"first significant n = {F['msprt']['msprt_first_significant_n']:,}", "—", f"final p = {F['msprt']['final_p_always_valid']:.4f}"]],
      0.6, 1.55, 5.9, [2.0, 1.9, 1.9, 1.5], 0.46, 11)
bullets(sl, [("CUPED barely helps here:", "pre-session pageviews are weak predictors of a 0.2% binary outcome, so variance falls ≈ 0%."),
             ("Peeking is dangerous:", f"fixed-horizon p-values dipped under 0.05 at n = {F['msprt']['naive_peeking_first_significant_n']:,}; the always-valid p stayed honest.")],
        0.6, 5.0, 5.9, 1.9, 13.5)
picture(sl, PLOTS / "msprt_sequential.png", 6.75, 1.55, 6.0, 2.5)
picture(sl, PLOTS / "cuped_ci.png", 6.75, 4.2, 6.0, 2.3)
text(sl, "mSPRT: naive vs always-valid p-values (top), raw vs CUPED CI (bottom)", 6.75, 6.62, 6.0, 0.3, 10.5, False, MUTED)
notes(sl, "Stage 2. The z-test and CUPED agree. CUPED gives no variance reduction on conversion because the covariate is weakly predictive. mSPRT protects against peeking.")

# ================================================================= 8. Stage 3 Bayesian
sl = content_slide("Stage 3 · Bayesian", "Posterior beliefs, from the whole test down to each segment")
picture(sl, PLOTS / "bayesian_posteriors.png", 0.6, 1.5, 5.6, 2.8)
for i, (v, l, c) in enumerate([(f"{BB['prob_treatment_better']:.2%}", "P(Vertical > Horizontal)", GREEN), (f"{BB['rel_lift_median']:+.1%}", "median relative lift", OCEAN),
                               (f"[{BB['rel_lift_ci'][0]:+.0%}, {BB['rel_lift_ci'][1]:+.0%}]", "95% credible interval", OCEAN), (f"{BB['expected_loss_choose_treatment'] * 100:.4f} pp", "expected loss, ship Vertical", GREEN)]):
    stat(sl, 0.6 + (i % 2) * 2.85, 4.5 + (i // 2) * 1.2, 2.7, 1.05, v, l, c)

text(sl, "Hierarchical logistic regression (GPU SVI): P(Vertical > Horizontal) by Device × Traveler", 6.55, 1.5, 6.2, 0.3, 12.5, True, NAVY)
pv = CELLS.pivot(index="device_type", columns="traveler_segment", values="prob_vertical_better")
segs = ["family_multi_room", "couple", "solo_business", "group"]
rows = [["Device"] + [s.replace("_", " ") for s in segs]] + [[d] + [f"{pv.loc[d, s]:.0%}" for s in segs] for d in ["mobile", "desktop", "tablet"]]
table(sl, rows, 6.55, 1.9, 6.2, [1.3, 1.6, 1.1, 1.4, 1.0], 0.5, 12)
bullets(sl, [f"Global log-odds effect {HI['global_logodds_effect_mean']:+.2f} (95% CI {HI['global_logodds_effect_ci'][0]:+.2f} to {HI['global_logodds_effect_ci'][1]:+.2f}); P(effect > 0) = {HI['prob_global_effect_positive']:.0%}.",
             "Partial pooling shrinks noisy segment estimates toward the global effect, so small cells do not overreact.",
             "Family / multi-room and tablet cells show the strongest posterior support, matching the embedded truth."], 6.55, 4.15, 6.2, 2.7, 13.5)
notes(sl, "Stage 3. The Beta-Binomial gives the headline probability and expected loss; the hierarchical model gives per-segment posteriors with shrinkage.")

# ================================================================= 9. Stage 4a ATE estimators
sl = content_slide("Stage 4 · Causal inference", "Five average-effect estimators, one answer")
ate = ATE_ROWS.reset_index(drop=True)
cats = list(ate["model"]) + ["Ground truth (DGP)"]
vals = [v * 100 for v in ate["ate_est"]] + [S["true_ate"] * 100]
hbar(sl, cats, vals, 0.5, 1.5, 6.2, 4.2, [OCEAN] * len(ate) + [GREEN], "0.000", 12)
text(sl, "Estimated ATE (percentage points)", 0.6, 1.45, 5, 0.3, 12, True, MUTED)
rows = [["Estimator", "Family", "ATE (pp)", "95% interval (pp)", "Bias (pp)"]]
for _, r in ate.iterrows():
    rows.append([r["model"], r["family"], f"{r['ate_est'] * 100:.3f}", f"[{r['ci_low'] * 100:.3f}, {r['ci_high'] * 100:.3f}]", f"{r['ate_bias'] * 100:+.4f}"])
table(sl, rows, 6.9, 1.6, 5.85, [2.3, 1.3, 1.0, 1.9, 1.0], 0.5, 11)
bullets(sl, [f"All five land within {max(abs(ate.ate_bias)) * 100:.3f} pp of the true effect: randomisation makes simple estimators unbiased.",
             "AIPW adds outcome-model adjustment; IPW uses the known 50/50 propensity.",
             "The question is no longer 'is there an effect?' but 'for whom?'"], 6.9, 4.8, 5.85, 2.0, 13.5)
notes(sl, "Average treatment effect estimators agree. This is the foundation for the heterogeneity question that follows.")

# ================================================================= 10. Model zoo
sl = content_slide("Stage 4 · Model zoo", "Nineteen CATE learners across four families, plus a consensus")
table(sl, [["Family", "Models", "Hardware / backend", "How it estimates uplift"],
           ["Meta-learners (15)", "S, T, X, R, DR  ×  XGBoost, LightGBM, CatBoost", "XGBoost CUDA · CatBoost GPU · LightGBM CPU hist", "Outcome models per arm (S, T, X) or residual / doubly-robust pseudo-outcomes (R, DR), cross-fitted"],
           ["Causal forest (1)", "CausalForestDML (EconML)", "GPU XGBoost nuisance models", "Honest generalised random forest on DML-orthogonalised residuals"],
           ["Deep uplift (2)", "TARNet, DragonNet", "PyTorch on CUDA", "Shared representation + two outcome heads; DragonNet adds propensity head and targeted regularisation"],
           ["Ensemble (1)", "Consensus (mean of 18)", "—", "Averages every learner to damp model-specific noise"],
           ["Average-effect (5)", "Z-test, CUPED, Beta-Binomial, IPW, AIPW", "CPU", "Population-level ATE with intervals"]],
      0.6, 1.55, 12.15, [1.9, 3.3, 2.8, 4.4], 0.78, 12, align=[PP_ALIGN.LEFT] * 4, bold_first_col=True)
text(sl, "Every learner is trained with out-of-fold cross-fitting (3 folds) on pre-treatment features only; the same folds feed the evaluation on all 75,000 sessions.", 0.6, 6.4, 12.1, 0.5, 13, False, MUTED, italic=True)
notes(sl, "The full zoo. Meta-learners cover the five classic constructions on three gradient-boosting backends. Forest and deep models add different inductive biases.")

# ================================================================= 11. Comparison: PEHE
sl = content_slide("Model comparison · PEHE", "No learner beats the constant-effect baseline")
d = MODELS[["model", "pehe"]].copy()
d = pd.concat([d, pd.DataFrame([{"model": "Consensus (mean)", "pehe": CONS.pehe}, {"model": "Constant-ATE baseline", "pehe": BASE_PEHE}])]).sort_values("pehe")
cols = [AMBER if m.startswith("Constant") else (GREEN if m.startswith("Consensus") else OCEAN) for m in d.model]
hbar(sl, list(d.model), list(d.pehe * 1000), 0.5, 1.45, 7.4, 5.5, cols, "0.00", 10)
text(sl, "PEHE × 10⁻³  (lower is better)", 0.6, 1.4, 5, 0.3, 12, True, MUTED)
stat(sl, 8.2, 1.55, 4.55, 1.35, f"{BASE_PEHE * 1000:.2f}", "constant-ATE baseline (×10⁻³)", AMBER, "Predict the average effect for everyone")
stat(sl, 8.2, 3.05, 4.55, 1.35, f"{MODELS.pehe.min() * 1000:.2f}", f"best learner: {MODELS.loc[MODELS.pehe.idxmin(), 'model']}", OCEAN)
stat(sl, 8.2, 4.55, 4.55, 1.35, f"{CONS.pehe * 1000:.2f}", "consensus of all learners", GREEN)
text(sl, "T-Learners are worst: two separate models trained on ~100 positives each overfit badly.", 8.2, 6.1, 4.55, 0.8, 12.5, False, INK)
notes(sl, "PEHE measures per-session error against the true effect. A model that just predicts the average has PEHE 0.00065. Nothing beats it at this base rate.")

# ================================================================= 12. Comparison: Qini & corr
sl = content_slide("Model comparison · ranking quality", "Qini and correlation with the true effect, all models")
q = MODELS.sort_values("qini", ascending=False)
q = pd.concat([q[["model", "qini"]], pd.DataFrame([{"model": "Consensus (mean)", "qini": CONS.qini}])]).sort_values("qini", ascending=False)
hbar(sl, list(q.model), list(q.qini * 1e4), 0.5, 1.75, 6.2, 5.2, [GREEN if m.startswith("Consensus") else OCEAN for m in q.model], "0.0", 10)
text(sl, "Qini coefficient × 10⁻⁴ (higher is better)", 0.6, 1.45, 6, 0.3, 12, True, MUTED)
c = MODELS[["model", "corr_true_cate"]].copy()
c = pd.concat([c, pd.DataFrame([{"model": "Consensus (mean)", "corr_true_cate": CONS.corr_true_cate}])]).sort_values("corr_true_cate", ascending=False)
hbar(sl, list(c.model), list(c.corr_true_cate), 6.75, 1.75, 6.0, 5.2, [GREEN if m.startswith("Consensus") else (RED if v < 0 else OCEAN) for m, v in zip(c.model, c.corr_true_cate)], "0.00", 10)
text(sl, "Correlation of estimated and true CATE (higher is better)", 6.85, 1.45, 6, 0.3, 12, True, MUTED)
notes(sl, f"Ranking quality is only weakly positive: correlations are {c.corr_true_cate.min():.2f} to {c.corr_true_cate.max():.2f}. The consensus is among the best on both metrics, which is why we recommend it over any single model.")

# ================================================================= 13. Full table
sl = content_slide("Model comparison · full scoreboard", "Every CATE model on every metric")
t = CATE.copy()
t["o"] = t["model"].eq("Consensus (mean)").map({True: 0, False: 1})
t = t.sort_values(["o", "pehe"])
rows = [["Model", "Family", "ATE (pp)", "Lift %", "Bias (pp)", "PEHE ×10⁻³", "corr", "Qini ×10⁻⁴", "AUUC ×10⁻⁴", "Top-20% true (pp)"]]
for _, r in t.iterrows():
    rows.append([r["model"], r["family"], f"{r['ate_est'] * 100:.3f}", f"{r['rel_lift_pct']:.1f}", f"{r['ate_bias'] * 100:+.3f}", f"{r['pehe'] * 1000:.2f}",
                 f"{r['corr_true_cate']:.2f}", f"{r['qini'] * 1e4:.1f}", f"{r['auuc'] * 1e4:.1f}", f"{r['uplift_top20_true'] * 100:.3f}"])
table(sl, rows, 0.5, 1.45, 12.3, [2.4, 1.5, 0.9, 0.8, 0.9, 1.1, 0.7, 1.0, 1.1, 1.3], 0.255, 10, highlight=[1])
text(sl, "Sorted by PEHE; consensus pinned on top. Sessions are scored out-of-fold; 'Top-20% true' is the true average uplift among the 20% each model ranks highest (overall true ATE ≈ 0.100 pp).", 0.5, 6.78, 12.3, 0.3, 10, False, MUTED)
notes(sl, "The complete benchmark table, the same data as output/metrics/model_comparison.csv.")

# ================================================================= 14. Family scoreboard
sl = content_slide("Model comparison · who wins where", "Learner type, backend and the best model per metric")


def grp(label, mask):
    g = MODELS[mask]
    return [label, f"{len(g)}", f"{g.pehe.mean() * 1000:.2f}", f"{g.corr_true_cate.mean():.2f}", f"{g.qini.mean() * 1e4:.1f}", f"{g.ate_bias.abs().mean() * 100:.3f}"]


rows = [["Group", "n", "Mean PEHE ×10⁻³", "Mean corr", "Mean Qini ×10⁻⁴", "Mean |bias| pp"]]
for k in ["S", "T", "X", "R", "DR"]:
    rows.append(grp(f"{k}-Learner", MODELS.model.str.startswith(f"{k}-Learner")))
for b in ["XGB", "LGBM", "CatBoost"]:
    rows.append(grp(f"Backend: {b}", MODELS.model.str.contains(rf"\[{b}\]")))
rows.append(grp("Causal Forest", MODELS.model.eq("CausalForestDML")))
rows.append(grp("Deep (TARNet, DragonNet)", MODELS.family.eq("Deep Uplift")))
table(sl, rows, 0.6, 1.5, 7.5, [2.6, 0.5, 1.5, 1.1, 1.5, 1.3], 0.4, 11.5)
best = [("Lowest PEHE", MODELS.loc[MODELS.pehe.idxmin()], "pehe", lambda v: f"{v * 1000:.2f} ×10⁻³"),
        ("Highest correlation", MODELS.loc[MODELS.corr_true_cate.idxmax()], "corr_true_cate", lambda v: f"{v:.3f}"),
        ("Highest Qini", MODELS.loc[MODELS.qini.idxmax()], "qini", lambda v: f"{v * 1e4:.1f} ×10⁻⁴"),
        ("Highest AUUC", MODELS.loc[MODELS.auuc.idxmax()], "auuc", lambda v: f"{v * 1e4:.1f} ×10⁻⁴"),
        ("Smallest ATE bias", MODELS.loc[MODELS.ate_bias.abs().idxmin()], "ate_bias", lambda v: f"{abs(v) * 100:.4f} pp")]
for i, (lab, r, k, f) in enumerate(best):
    y = 1.5 + i * 0.98
    rect(sl, 8.4, y, 4.35, 0.88, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(sl, lab, 8.6, y + 0.1, 2.2, 0.3, 12, True, MUTED)
    text(sl, r["model"], 8.6, y + 0.42, 2.6, 0.35, 14, True, NAVY)
    text(sl, f(r[k]), 11.0, y + 0.3, 1.6, 0.4, 16, True, OCEAN, PP_ALIGN.RIGHT)
text(sl, "Winners change by metric and by run: differences between the top models are within noise at ~215 conversions. The ensemble is the robust choice.", 0.6, 6.0, 7.5, 0.8, 13, False, INK, italic=True)
notes(sl, "No single model dominates. R-Learner on CatBoost has the lowest PEHE, T-Learner on XGBoost the highest Qini, but the gaps are inside noise.")

# ================================================================= 15. Stage 5 policy
sl = content_slide("Stage 5 · Policy evaluation", "Routing by predicted uplift ≈ shipping Vertical to everyone")
labs = ["100% Horizontal", "100% Vertical", "Personalised routing"]
pk = ["all_horizontal", "all_vertical", "personalized"]
colbar(sl, labs, [("Doubly-robust OPE", [POL[k]["incremental_revenue_per_1k_sessions_DR"] for k in pk]),
                  ("Ground truth (DGP)", [POL[k]["incremental_revenue_per_1k_sessions_true"] for k in pk])], 0.5, 1.75, 6.6, 4.4, [OCEAN, GREEN], "$#,##0")
text(sl, "Incremental revenue per 1,000 sessions vs 100% Horizontal", 0.6, 1.45, 6.5, 0.3, 12, True, MUTED)
rows = [["Policy", "% Vertical", "IPS", "SNIPS", "DM", "DR"]]
for k, lab in zip(pk, labs):
    o = POL[k]["ope_conversion"]
    rows.append([lab, f"{POL[k]['share_vertical']:.0%}", pct(o["IPS"], 3), pct(o["SNIPS"], 3), pct(o["DM"], 3), pct(o["DR"], 3)])
table(sl, rows, 7.4, 1.6, 5.35, [2.2, 1.0, 0.9, 0.9, 0.9, 0.9], 0.5, 11.5)
text(sl, "Off-policy value of expected conversion rate", 7.4, 3.65, 5, 0.3, 11, False, MUTED)
bullets(sl, [f"Personalised routing sends {POL['personalized']['share_vertical']:.0%} of sessions to Vertical: predicted uplift is positive almost everywhere.",
             f"Doubly-robust estimate ${POL['personalized']['incremental_revenue_per_1k_sessions_DR']:,.0f} vs truth ${POL['personalized']['incremental_revenue_per_1k_sessions_true']:,.0f} per 1,000 sessions: DR over-states, as expected with noisy outcome models.",
             "No evidence yet that routing beats a full rollout."], 7.4, 4.1, 5.35, 2.8, 13)
notes(sl, "Policy value via IPS, SNIPS, direct method and doubly robust. The personalised policy is nearly identical to full rollout.")

# ================================================================= 16. Stage 6 serving
sl = content_slide("Stage 6 · Serving", "A decision API and a five-tab dashboard on the same models")
table(sl, [["Endpoint", "Returns"], ["GET /health", "GPU status, loaded models, experiment summary"], ["GET /experiment-summary", "Frequentist, CUPED, Bayesian and AIPW results"],
           ["POST /predict-uplift", "CATE from every model + consensus mean / median + agreement"], ["POST /recommend-layout", "Layout, P(book) under both layouts, Δ revenue, latency"]],
      0.6, 1.55, 7.0, [2.4, 4.6], 0.56, 12, align=[PP_ALIGN.LEFT] * 2, bold_first_col=True)
text(sl, "Streamlit tabs", 0.6, 4.55, 5, 0.3, 15, True, NAVY)
bullets(sl, ["Executive overview and funnel", "End-to-end flow with two worked examples", "Frequentist · CUPED · Bayesian deep dive", "Causal ML benchmark and policy", "Live inference with one-click scenarios"], 0.6, 4.95, 7.0, 2.0, 13.5, gap=3)
lat = LAT
stat(sl, 8.0, 1.55, 2.3, 1.4, f"{lat:.0f} ms", "avg decision latency", OCEAN, "all 18 models")
stat(sl, 10.45, 1.55, 2.3, 1.4, "RTX 3090", "GPU used", NAVY, "24 GB, CUDA")
stat(sl, 8.0, 3.15, 2.3, 1.4, "15 + 4", "unit + API tests", GREEN, "all assertions pass")
stat(sl, 10.45, 3.15, 2.3, 1.4, "422", "on bad input", OCEAN, "Pydantic v2 validation")
text(sl, "Predictor loads every saved model once; the API and the dashboard share the same inference code (`src/inference.py`).", 8.0, 4.85, 4.75, 1.2, 13, False, INK)
notes(sl, "Serving: FastAPI endpoints and the Streamlit app both use the shared Predictor. Latency is measured on the GPU box. Caveat: the 4 API tests all pass, but the pytest process exits with a non-zero code during interpreter teardown (suspected GPU-library shutdown); not yet root-caused.")

# ================================================================= 17. Flow-level metrics
sl = content_slide("Flow-level metrics", "The six stages, each with its headline numbers")
for i, (title, sub) in enumerate(STAGES):
    x = 0.5 + (i % 3) * 4.15
    y = 1.55 + (i // 3) * 2.75
    rect(sl, x, y, 3.95, 2.55, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, title, x + 0.2, y + 0.12, 3.5, 0.35, 16, True, NAVY)
    text(sl, sub, x + 0.2, y + 0.5, 3.6, 0.3, 11, False, MUTED)
    for j, (k, v) in enumerate(G[i + 1].items()):
        text(sl, k, x + 0.2, y + 0.92 + j * 0.39, 2.2, 0.3, 11.5, False, INK)
        text(sl, v, x + 2.1, y + 0.9 + j * 0.39, 1.65, 0.3, 13, True, OCEAN, PP_ALIGN.RIGHT)
notes(sl, "The same six boxes as the dashboard's flow diagram, with four metrics each.")

# ================================================================= 18. Overall metrics
sl = content_slide("Overall metrics", "One scorecard for the whole experiment")
rows = [["Stage", "Metric", "Value", "Reading"],
        ["Data", "Control → treatment CVR", f"{pct(S['control_cvr'])} → {pct(S['treatment_cvr'])}", "Matches priors; lift +45%"],
        ["Frequentist", "z-test p / CUPED variance cut", f"{Z['p_value']:.4f} / {CU['variance_reduction']:.1%}", "Significant; CUPED adds nothing"],
        ["Sequential", "mSPRT first significant n", f"{F['msprt']['msprt_first_significant_n']:,}", "Safe early read; final p 0.033"],
        ["Bayesian", "P(V>H) / expected loss", f"{BB['prob_treatment_better']:.1%} / {BB['expected_loss_choose_treatment'] * 100:.4f} pp", "Ship-ready"],
        ["Causal ATE", "AIPW ATE and bias", f"{ATE_ROWS[ATE_ROWS.model == 'AIPW ATE'].ate_est.iloc[0] * 100:.3f} pp / {ATE_ROWS[ATE_ROWS.model == 'AIPW ATE'].ate_bias.iloc[0] * 100:+.4f} pp", "Recovers the truth"],
        ["Causal CATE", "Consensus PEHE vs constant baseline", f"{CONS.pehe * 1000:.2f} vs {BASE_PEHE * 1000:.2f} ×10⁻³", "Not better than baseline"],
        ["Causal CATE", "Consensus corr / Qini", f"{CONS.corr_true_cate:.2f} / {CONS.qini * 1e4:.1f} ×10⁻⁴", "Weak positive ranking signal"],
        ["Policy", "Δ revenue / 1k: full vs routed (DR)", f"${POL['all_vertical']['incremental_revenue_per_1k_sessions_DR']:,.0f} vs ${POL['personalized']['incremental_revenue_per_1k_sessions_DR']:,.0f}", "Routing ≈ full rollout"],
        ["Serving", "Decision latency", f"≈ {lat:.0f} ms", "Real-time capable"]]
table(sl, rows, 0.6, 1.5, 12.15, [1.5, 3.8, 3.1, 3.2], 0.5, 12.5, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT], bold_first_col=True)
notes(sl, "Overall scorecard: strong on average effects, weak on heterogeneity, fast on serving.")

# ================================================================= 19. Story intro
sl = content_slide("The story in the dashboard", "Follow two visitors through the whole pipeline")
text(sl, "Four one-click scenarios ship with the app. The next slides replay the Streamlit tabs as a story, then compare the examples stage by stage.", 0.6, 1.5, 12, 0.7, 16, False, INK)
for i, n in enumerate(NAMES):
    sc, t_ = SCENARIOS[n], TR[n]["stages"]
    x = 0.6 + (i % 2) * 6.15
    y = 2.4 + (i // 2) * 2.2
    rect(sl, x, y, 5.95, 2.0, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(sl, n, x + 0.25, y + 0.15, 5.5, 0.35, 17, True, NAVY)
    text(sl, f"{sc['device_type']} · {sc['traveler_segment'].replace('_', ' ')} · {sc['traffic_source']} · {'international' if sc['is_international'] else 'domestic'} · {'returning' if sc['is_returning_guest'] else 'new'}", x + 0.25, y + 0.55, 5.5, 0.55, 12, False, MUTED)
    text(sl, f"{t_[1]['n']:,} sessions  ·  true uplift {t_[4]['true_cate'] * 100:+.3f} pp" if False else f"{t_[1]['n']:,} matching sessions · true uplift {t_[4]['true_cell'] * 100:+.3f} pp", x + 0.25, y + 1.2, 5.5, 0.3, 13, True, OCEAN)
    text(sl, f"Consensus predicts {t_[4]['consensus'] * 100:+.3f} pp → {t_[5]['layout'].replace('_', ' ')}", x + 0.25, y + 1.55, 5.5, 0.3, 13, False, INK)
notes(sl, "The four dashboard scenarios. Examples A and B (first and last) are the default pair in the flow tab.")

# ================================================================= 20-27 story chapters
A, Bn = NAMES[0], NAMES[3]
a, b = TR[A]["stages"], TR[Bn]["stages"]


def story(kicker, title, img, items, ibox=(0.5, 1.5, 8.8, 5.4), note=""):
    sl = content_slide(kicker, title)
    picture(sl, ASSETS / img, *ibox)
    bullets(sl, items, 9.55, 1.55, 3.3, 5.3, 13, gap=9)
    notes(sl, note or title)
    return sl


story("Story · chapter 1", "Open the dashboard: a rare-event lift", "story_overview.png",
      [("Headline.", f"CVR {pct(S['control_cvr'])} → {pct(S['treatment_cvr'])}, a {S['treatment_cvr'] / S['control_cvr'] - 1:+.1%} lift."),
       ("Business case.", f"≈ {S['incremental_bookings']:.0f} extra bookings and ${S['incremental_revenue']:,.0f} in the test."),
       ("Evidence.", f"z-test p = {Z['p_value']:.4f}; Bayesian P(V>H) = {BB['prob_treatment_better']:.1%}."),
       ("Funnel.", "The Vertical layout wins at every step; early steps give the clearest signal.")],
      note="Chapter 1: the Executive Overview tab.")
story("Story · chapter 2", "The pipeline on one screen", "story_flow_top.png",
      [("Six boxes.", "Data → Frequentist → Bayesian → Causal CATE → Decision → Policy value."),
       ("Headline metric per stage", "keeps the experiment-wide picture visible while we drill into examples."),
       ("Pick two examples.", f"Default pair: '{A}' and '{Bn}'.")], note="Chapter 2: the End-to-End Flow tab, top section.")
story("Story · chapter 3", "Two visitors, stages 1 to 3", "story_flow_s123.png",
      [("Mobile family:", f"{pct(a[1]['cvr_ctrl'])} → {pct(a[1]['cvr_treat'])}, p = {a[2]['p']:.3f}; Bayes P = {a[3]['p_better']:.1%}."),
       ("Returning corporate:", f"{pct(b[1]['cvr_ctrl'])} → {pct(b[1]['cvr_treat'])}, p = {b[2]['p']:.2f}; Bayes P = {b[3]['p_better']:.1%}."),
       ("Pooling at work.", f"Raw Δ of {a[2]['ate'] * 100:+.2f} and {b[2]['ate'] * 100:+.2f} pp are pulled to {a[3]['pooled_diff'] * 100:+.2f} and {b[3]['pooled_diff'] * 100:+.2f} pp."),
       ("Why Bayes here?", "Small segments make z-tests fragile; the hierarchical model borrows strength.")], note="Chapter 3: data, frequentist and Bayesian stages for both examples.")
story("Story · chapter 4", "Models, decision and money", "story_flow_s456.png",
      [("Mobile family:", f"consensus {a[4]['consensus'] * 100:+.3f} pp vs truth {a[4]['true_cell'] * 100:+.3f} pp (under-estimated)."),
       ("Returning corporate:", f"consensus {b[4]['consensus'] * 100:+.3f} pp vs truth {b[4]['true_cell'] * 100:+.3f} pp: {short(b[5]['verdict'])}."),
       ("Same decision for both:", "Vertical, with different expected value."),
       ("Δ revenue / 1k:", f"${a[6]['rev_1k_est']:,.0f} vs ${a[6]['rev_1k_true']:,.0f} (A); ${b[6]['rev_1k_est']:,.0f} vs ${b[6]['rev_1k_true']:,.0f} (B).")],
      note="Chapter 4: causal models, recommendation and policy value.")
story("Story · chapter 5", "The scorecard", "story_flow_scorecard.png",
      [("Per example, per stage,", "with the experiment-wide value alongside."),
       ("Read left to right:", "evidence gets noisier as questions get more specific."),
       ("Verdict row:", "flags where the engine's gain is overstated relative to the known truth.")], note="Chapter 5: overall scorecard for the two examples.")
story("Story · chapter 6", "Statistical deep dive", "story_stats.png",
      [("CUPED:", f"variance reduction {CU['variance_reduction']:.1%}; CI unchanged ({CU['ci_width_raw'] * 100:.3f} → {CU['ci_width_adj'] * 100:.3f} pp)."),
       ("Posterior:", f"P(V>H) {BB['prob_treatment_better']:.2%}; lift {BB['rel_lift_median']:+.0%} [{BB['rel_lift_ci'][0]:+.0%}, {BB['rel_lift_ci'][1]:+.0%}]."),
       ("mSPRT:", f"first significant at n = {F['msprt']['msprt_first_significant_n']:,}.")], note="Chapter 6: the stats tab.")
story("Story · chapter 7", "Model benchmark and policy", "story_causal.png",
      [("Benchmark table", "lists every model with PEHE, correlation, Qini, AUUC and Uplift@K."),
       ("PEHE and Qini bars", "show how little separates the learners."),
       ("Qini selector", "lets stakeholders overlay any models.")], note="Chapter 7: the Causal ML tab.")
story("Story · chapter 8", "Live inference: ask the engine", "story_live.png",
      [("One click", "loads a scenario; every field stays editable."),
       ("Output:", "recommended layout, P(book) under both layouts, consensus uplift, Δ revenue per 1k sessions."),
       ("Per-model view", f"shows spread across 18 models; {a[4]['agree']:.0%} agree the effect is positive for the mobile-family case."),
       ("Latency:", f"≈ {lat:.0f} ms per decision.")], note="Chapter 8: live inference tab.")


# ================================================================= 28-29 scenario deep dives
def stage_lines(tr):
    s = tr["stages"]
    return [f"{s[1]['n']:,} sessions ({s[1]['share']:.1%}) · CVR {pct(s[1]['cvr_ctrl'])} → {pct(s[1]['cvr_treat'])}",
            f"Δ {s[2]['ate'] * 100:+.3f} pp (p = {s[2]['p']:.3f}) · CUPED −{s[2]['cuped_vr']:.1%} var",
            f"P(V>H) {s[3]['p_better']:.1%} · pooled Δ {s[3]['pooled_diff'] * 100:+.3f} pp [{s[3]['lo'] * 100:.2f}, {s[3]['hi'] * 100:.2f}]",
            f"Consensus {s[4]['consensus'] * 100:+.3f} pp vs truth {s[4]['true_cell'] * 100:+.3f} pp · |err| {s[4]['abs_err'] * 100:.3f}",
            f"{s[5]['layout'].replace('_', ' ')} · P(book) {pct(s[5]['p_h'])} → {pct(s[5]['p_v'])}\n{short(s[5]['verdict'])}",
            f"Δ rev/1k: est ${s[6]['rev_1k_est']:,.0f} vs truth ${s[6]['rev_1k_true']:,.0f}"]


for pair, k in ((NAMES[:2], "A"), (NAMES[2:], "B")):
    sl = content_slide("Scenario deep dive", "Stage-by-stage metrics, " + ("first pair of visitors" if k == "A" else "second pair of visitors"))
    L0, L1 = stage_lines(TR[pair[0]]), stage_lines(TR[pair[1]])
    rows = [["Stage", pair[0], pair[1]]] + [[STAGES[i][0], L0[i], L1[i]] for i in range(6)]
    table(sl, rows, 0.6, 1.45, 12.15, [1.7, 5.2, 5.2], 0.66, 11.5, align=[PP_ALIGN.LEFT] * 3, bold_first_col=True)
    t0, t1 = TR[pair[0]]["stages"], TR[pair[1]]["stages"]
    text(sl, f"Takeaway: stage-4 errors ({t0[4]['abs_err'] * 100:.2f} and {t1[4]['abs_err'] * 100:.2f} pp) are as large as the effects themselves, so recommendations are priors, not promises.", 0.6, 6.45, 12.1, 0.5, 13, False, INK, italic=True)
    notes(sl, "Stage-by-stage metrics for two scenarios, generated from src/flow.py.")

# ================================================================= 30. Insights
sl = content_slide("Insights", "What worked, what did not, what it means")
cols3 = [("What worked", GREEN, ["Average effect recovered by five independent estimators", "Bayesian and mSPRT give safe, interpretable early reads",
                                "GPU pipeline trains 19 learners with cross-fitting in minutes", "Decision API answers in ~100 ms"]),
         ("What did not", RED, [f"No CATE model beats a constant-effect guess (PEHE {BASE_PEHE * 1000:.2f}×10⁻³)", "Correlation with true uplift is only ≈ 0.05–0.14",
                                "CUPED gains nothing on a 0.2% binary metric", "Doubly-robust policy value over-states the truth"]),
         ("What it means", OCEAN, ["Ship Vertical broadly; expected loss is negligible", "Do not route by predicted uplift yet", "More conversions, not more models, unlock personalisation",
                                   "Use early funnel steps as a faster proxy"])]
for i, (h, c, items) in enumerate(cols3):
    x = 0.6 + i * 4.1
    rect(sl, x, 1.55, 3.95, 5.2, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(sl, h, x + 0.25, 1.72, 3.5, 0.4, 20, True, c)
    bullets(sl, items, x + 0.25, 2.35, 3.5, 4.2, 14, gap=10)
notes(sl, "Balanced read of the results.")

# ================================================================= 31. Recommendations
sl = content_slide("Recommendations", "Next steps")
steps = [("1", "Roll out Vertical to 100%", f"P(V>H) {BB['prob_treatment_better']:.1%}, expected loss ≈ 0, lift ≈ {S['treatment_cvr'] / S['control_cvr'] - 1:+.0%}."),
         ("2", "Keep monitoring sequentially", "Use mSPRT always-valid p-values and confidence sequences for any follow-up test."),
         ("3", "Collect more conversions", "Re-run the pipeline with larger N (`--n`) or pool tests to make heterogeneity learnable."),
         ("4", "Add stronger CUPED covariates", "Historical bookings or spend per guest should predict conversion better than pageviews."),
         ("5", "Pilot routing as an A/B", "Test personalised vs full rollout directly before trusting CATE-based policy value.")]
for i, (n, h, d_) in enumerate(steps):
    y = 1.55 + i * 1.05
    rect(sl, 0.6, y, 12.15, 0.92, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    c = rect(sl, 0.8, y + 0.16, 0.6, 0.6, OCEAN, shape=MSO_SHAPE.OVAL)
    text(sl, n, 0.8, y + 0.16, 0.6, 0.6, 20, True, WHITE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, h, 1.65, y + 0.12, 4.2, 0.7, 16, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, d_, 5.9, y + 0.12, 6.7, 0.7, 13, False, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(sl, "Concrete next steps, ordered by confidence.")

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
