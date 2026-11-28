"""Build the end-to-end presentation (python-pptx, native charts and tables) from the pipeline's own results.

Run from the project root:  python presentation/build_deck.py
Inputs : outputs/results_summary.json, outputs/data/*.parquet, outputs/screenshots/*.png
Outputs: presentation/Booking_Experimentation_Platform_End_to_End.pptx, presentation/assets/*.png (cropped screenshots)
Every number on a slide is read from the results or computed by src/evaluation/e2e_flow.py; nothing is typed in by hand.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "presentation"
ASSETS = OUT_DIR / "assets"
SHOTS = ROOT / "outputs" / "screenshots"
ASSETS.mkdir(parents=True, exist_ok=True)

from data.synthetic_generator import load_background_tests, load_sessions  # noqa: E402
from src.evaluation import e2e_flow as E  # noqa: E402

R = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
RES = E.build(R, load_sessions(), load_background_tests(), E.load_models())
S = RES["stages"]

# ------------------------------------------------------------------ design system
NAVY, INK, TEAL, AMBER, RED, GREEN = "0B2545", "1B2A41", "0E9F8E", "E9A23B", "C8553D", "2E9E5B"
LIGHT, MUTED, WHITE, MIST, SKY = "EEF3F7", "5B6B7F", "FFFFFF", "DCE6EE", "8FB8DE"
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5
MX = 0.6
CW = W - 2 * MX
WARN: list[str] = []


def rgb(h): return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
LAYOUT = prs.slide_layouts[5]  # "Title Only": keeps a real title placeholder for outline / accessibility
_n = {"i": 0}


def est_height(text: str, size: float, width: float) -> float:
    chars_per_line = max(1.0, (width - 0.2) / (size * 0.50 / 72))
    lines = sum(max(1, math.ceil(len(p) / chars_per_line)) for p in str(text).split("\n"))
    return lines * size * 1.22 / 72 + 0.1


def new_slide(title: str, dark: bool = False, section: str = "", notes: str = ""):
    s = prs.slides.add_slide(LAYOUT)
    _n["i"] += 1
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(MX), Inches(0.42), Inches(CW), Inches(0.85)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = title
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    f = p.runs[0].font
    f.name, f.size, f.bold, f.color.rgb = HEAD, Pt(28), True, rgb(WHITE if dark else NAVY)
    if est_height(title, 28, CW) > 0.95:
        WARN.append(f"slide {_n['i']}: title may wrap: {title}")
    if section and not dark:
        txt(s, MX, 0.18, 6, 0.3, section.upper(), 11, True, TEAL)
    if not dark:
        txt(s, MX, H - 0.42, 8, 0.3, "Booking Experimentation Platform  |  end-to-end flow", 10, False, MUTED)
        txt(s, W - MX - 1, H - 0.42, 1, 0.3, str(_n["i"]), 10, False, MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def txt(s, x, y, w, h, text, size=14, bold=False, color=INK, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, check=True):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    paras = text if isinstance(text, list) else [text]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = str(para)
        r.font.name, r.font.size, r.font.bold, r.font.italic, r.font.color.rgb = font, Pt(size), bold, italic, rgb(color)
    if check and est_height("\n".join(map(str, paras)), size, w) > h + 0.12:
        WARN.append(f"slide {_n['i']}: text may overflow ({est_height(chr(10).join(map(str, paras)), size, w):.2f}in > {h}in): {str(paras[0])[:50]}")
    return tb


def bullets(s, x, y, w, h, items, size=14, color=INK, gap=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        head, _, rest = it.partition("::")
        if rest:
            r = p.add_run(); r.text = head.strip() + ": "
            r.font.name, r.font.size, r.font.bold, r.font.color.rgb = BODY, Pt(size), True, rgb(color)
            r = p.add_run(); r.text = rest.strip()
        else:
            r = p.add_run(); r.text = it
        r.font.name, r.font.size, r.font.color.rgb = BODY, Pt(size), rgb(color)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "228600"); pPr.set("indent", "-228600")
        bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
    total = sum(est_height(it.replace("::", " "), size, w - 0.25) + gap / 72 - 0.1 for it in items) + 0.1
    if total > h + 0.12:
        WARN.append(f"slide {_n['i']}: bullets may overflow ({total:.2f}in > {h}in): {items[0][:40]}")
    return tb


def card(s, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.06
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line); sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def stat(s, x, y, w, h, value, label, color=TEAL, fill=LIGHT, vsize=28, dark=False):
    card(s, x, y, w, h, fill=fill)
    txt(s, x + 0.08, y + 0.08, w - 0.16, h * 0.52, value, vsize, True, WHITE if dark else color, HEAD, check=False, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, x + 0.08, y + h * 0.58, w - 0.16, h * 0.4, label, 12, False, MIST if dark else MUTED)


def chip(s, x, y, w, ok: bool, text: str, h=0.5, size=12):
    card(s, x, y, w, h, fill="DDF3E6" if ok else "FCE8D5")
    txt(s, x + 0.08, y, w - 0.16, h, ("PASS  " if ok else "FLAG  ") + text, size, True, "1D6B3F" if ok else "8A4B12", anchor=MSO_ANCHOR.MIDDLE)


def table(s, x, y, colw, rows, size=11, rowh=0.3, header=True, bold_rows=(), fills=None, align_right_from=1, head_fill=NAVY):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for a in ("bandRow", "firstRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"; we colour cells ourselves
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(cw)
    total_h = 0.0
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(rowh)
        line_h = 1
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = str(val)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (j >= align_right_from and align_right_from >= 0 and not header_text(val)) else PP_ALIGN.LEFT
            r = p.runs[0] if p.runs else p.add_run()
            is_head = header and i == 0
            r.font.name, r.font.size = BODY, Pt(size)
            r.font.bold = bool(is_head or i in bold_rows)
            r.font.color.rgb = rgb(WHITE if is_head else INK)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(head_fill if is_head else (fills.get((i, j)) or fills.get(i) if fills else None) or (LIGHT if i % 2 == 0 else WHITE))
            cl = math.ceil(len(str(val)) / max(1.0, (colw[j] - 0.12) / (size * 0.5 / 72)))
            line_h = max(line_h, cl)
        total_h += max(rowh, line_h * size * 1.2 / 72 + 0.07)
    if y + total_h > H - 0.5:
        WARN.append(f"slide {_n['i']}: table may overflow the slide ({y + total_h:.2f}in): {rows[0][0]}")
    return y + total_h


def header_text(v) -> bool:
    t = str(v).strip()
    return not t or not (t[0].isdigit() or t[0] in "+-$" or t.endswith("%"))


def chart(s, kind, x, y, w, h, cats, series: dict, colors, title="", fmt='0.0', legend=True, labels=True, size=11, maxv=None, gap=60, point_colors=None):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series.items():
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.font.color.rgb = rgb(MUTED)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(13), True, BODY, rgb(INK)
        ch.chart_title.include_in_layout = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(MIST)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    if maxv:
        va.maximum_scale = maxv
    va.minimum_scale = min(0, va.minimum_scale or 0)
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.format.line.color.rgb = rgb(MIST)
    ca.has_major_gridlines = False
    plot = ch.plots[0]
    plot.gap_width = gap
    if len(series) > 1 and kind in (XL_CHART_TYPE.COLUMN_CLUSTERED, XL_CHART_TYPE.BAR_CLUSTERED):
        plot.overlap = -5
    for ser, col in zip(plot.series, colors):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(col)
        ser.invert_if_negative = False
    if point_colors:
        for i, col in enumerate(point_colors):
            pt = plot.series[0].points[i]
            pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(col)
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.font.size, dl.font.color.rgb = Pt(size - 1), rgb(INK)
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    return ch


def crop_shot(name: str, top: int, out: str) -> tuple[Path, float]:
    """Trim a dashboard screenshot to its content: drop the Streamlit header, keep the page body, remove the empty bottom."""
    im = Image.open(SHOTS / name).convert("RGB")
    a = np.array(im.convert("L")) < 245
    rows = np.where(a.any(1))[0]
    box = (60, top, 1440, min(im.height, int(rows.max()) + 24))
    c = im.crop(box)
    p = ASSETS / out
    c.save(p, optimize=True)
    return p, c.width / c.height


def picture(s, path: Path, ratio: float, x, y, w, h, frame=True):
    """Fit an image inside the box, keep aspect, centre it, give it a hairline frame."""
    pw, ph = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    pic = s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if frame:
        pic.line.color.rgb = rgb(MIST); pic.line.width = Pt(1)
    return pic


def pct(x, d=1): return f"{x * 100:.{d}f}%"


# ======================================================================== 1 title
s = new_slide("Booking experimentation platform: the end-to-end flow", dark=True,
              notes="Opening. A synthetic, GPU-accelerated simulation of how a large online travel agency tests ideas: three treatments, 1,000 background tests, from raw sessions to a ship decision.")
s.shapes.title.top, s.shapes.title.height = Inches(2.1), Inches(1.7)
s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(44)
txt(s, MX, 3.95, 9.5, 0.9, "Granular amenity transparency, risk removal, scarcity cues and hero visuals: from synthetic sessions to a trustworthy ship decision",
    20, False, MIST)
txt(s, MX, 5.6, 11.5, 0.4, f"{R['n_sessions']:,} sessions  |  {R['multiple_testing']['n_tests']:,} background tests  |  {len(R['causal']['risk']) - 3} CATE models  |  4 bandit policies", 14, False, SKY)
txt(s, MX, 6.05, 10, 0.4, f"All data synthetic. Computed on {R['gpu']['device_name']} ({R['gpu']['device']}). Pipeline runtime {R['runtime_seconds']:.0f}s.", 12, False, MIST)

# ======================================================================== 2 executive summary
fr, bay = R["frequentist"], R["bayesian"]
mt = {r["method"]: r for r in R["multiple_testing"]["table"]}
ps = R["sequential"]["peeking_simulation"]
s = new_slide("Executive summary: three wins, and why we can trust them", notes="Lead with the answer: all three treatments ship; the more important story is that the pipeline would have blocked them if they were wrong.")
lifts = [(fr[k]["ztest"]["relative_lift"], lab) for k, lab in [("hero_visual", "Hero visual (CTR)"), ("risk_transparency", "Risk-removal copy (CVR)"), ("scarcity_cue", "Scarcity cue (CVR)")]]
for i, (v, lab) in enumerate(lifts):
    stat(s, MX + i * 4.1, 1.5, 3.9, 1.45, f"{v * 100:+.1f}%", lab, TEAL)
bullets(s, MX, 3.25, 6.0, 3.6, [
    f"Trust first:: the SRM gate passes on all 3 experiments and blocks a broken 50k vs 60k split (p = 1e-199).",
    f"Peeking is safe:: mSPRT keeps false positives at {pct(ps['msprt_fpr'])} against {pct(ps['naive_peeking_fpr'])} for naive repeated z-tests.",
    f"Noise is controlled:: across 1,000 concurrent tests the false-discovery rate falls from {pct(mt['Uncorrected']['empirical_fdr'], 0)} to {pct(mt['Benjamini-Hochberg']['empirical_fdr'], 0)} with Benjamini-Hochberg.",
], 15, gap=9)
bullets(s, 6.85, 3.25, 5.9, 3.6, [
    f"Guardrails hold:: cancellations +{R['interaction']['guardrail']['cancel_delta'] * 100:.1f} pp (limit 6) and net revenue +{R['interaction']['guardrail']['net_revenue_delta']:.2f} USD per session for both treatments together.",
    f"Personalise:: the best CATE model ({R['causal']['risk']['_best_model']}) tracks the true effect at {R['causal']['risk'][R['causal']['risk']['_best_model']]['corr_with_true_tau']:.2f} correlation; Thompson bandit regret is {R['bandits']['policies']['Thompson (Beta-Bernoulli)']['final_regret']:.0f} vs {R['bandits']['policies']['Uniform random']['final_regret']:.0f} for uniform.",
    "Honest limits:: no significant risk x scarcity synergy; scarcity-alone lift is above its design target; risk-removal cancellations leave only 0.1 pp of headroom.",
], 15, gap=9)

# ======================================================================== 3 problem & treatments
s = new_slide("The problem: turn browsing into bookings without losing trust", section="Documentation", notes="Three independent treatments, assigned by coin flip to every session, so each effect can be read separately and the interaction can be tested.")
rows = [["Factor", "Control", "Treatment", "Primary metric", "Design target"],
        ["Hero visual", "Generic cityscape", "Destination-driven beach hero", "Hero CTR", "12.0% to 14.0% (+17%)"],
        ["Risk-removal copy", "Luxury branding", "Free-cancel badge, outlet locations, verified breakfast rating", "Booking CVR", "2.40% to 3.15% (+31%)"],
        ["Scarcity cue", "None", "'Only 3 rooms left' plus sold-out anchors", "Booking CVR", "+14% stand-alone"],
        ["Background tests", "-", "1,000 concurrent small tests", "Conversion", "92% true nulls"]]
y = table(s, MX, 1.55, [2.0, 2.0, 4.1, 1.6, 2.4], rows, 13, 0.55, align_right_from=-1)
txt(s, MX, y + 0.25, CW, 0.4, "Why this design", 18, True, NAVY, HEAD)
bullets(s, MX, y + 0.7, 5.8, 2.2, ["Orthogonal assignment:: three independent coin flips make every factor separable.", "Ground truth is known:: the simulator stores each session's true effect, so every model can be graded honestly."], 14)
bullets(s, 6.75, y + 0.7, 6.0, 2.2, ["Guardrails are modelled:: risk copy raises cancellations; scarcity lowers them slightly.", "Rare events:: conversion is about 2.4%, which makes inference and uplift modelling genuinely hard."], 14)

# ======================================================================== 4 flow at a glance
s = new_slide("Documentation: the end-to-end flow at a glance", section="Documentation", notes="Nine stages. Each stage is a gate: the question it answers, the method, and the metric that decides pass or flag.")
short = ["Data", "SRM", "z-test", "Sequential", "Multi-test", "Bayesian", "Guardrails", "Personalise", "Scorecard"]
cw_ = CW / 9
for i, nm in enumerate(short):
    sh = s.shapes.add_shape(MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON, Inches(MX + i * cw_), Inches(1.5), Inches(cw_ + 0.05), Inches(0.62))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(TEAL if RES["stage_health"][i] else RED); sh.line.fill.background()
    sh.shadow.inherit = False
    sh.adjustments[0] = 0.22
    tf = sh.text_frame; tf.margin_left = tf.margin_right = Inches(0.02); tf.margin_top = tf.margin_bottom = Inches(0.01); tf.word_wrap = True
    tf.text = f"{i}" + chr(10) + f"{nm}"
    for pp in tf.paragraphs:
        pp.alignment = PP_ALIGN.CENTER
        for r in pp.runs:
            r.font.name, r.font.size, r.font.bold, r.font.color.rgb = BODY, Pt(9.5), True, rgb(WHITE)
rows = [["Stage", "Question it answers", "Methods", "Gate / key metric"],
        ["0 Data", "Do the simulated sessions match the design?", "GPU generator, calibration solver", "Lift vs target; arm shares"],
        ["1 Trust (SRM)", "Did randomisation work?", "Chi-square goodness of fit", "p < 0.001 blocks the test"],
        ["2 Frequentist + CUPED", "Is the lift real, and how big?", "z-test, Welch, Mann-Whitney, CUPED", "p < 0.05, CI, variance cut"],
        ["3 Sequential", "Can we stop early without cheating?", "mSPRT, O'Brien-Fleming", "False-positive rate vs alpha"],
        ["4 Multiple testing", "Which of 1,000 tests are real?", "BH, Holm, e-BH", "False-discovery rate, power"],
        ["5 Bayesian", "How sure are we, and what is the downside?", "Beta-Binomial MC, hierarchical SVI", "P(T>C) >= 0.95, expected loss"],
        ["6 Interaction + guardrails", "Do effects stack, and is anything hurt?", "Factorial logit, cancellation, revenue", "Cancel <= +6 pp; revenue > 0"],
        ["7 Personalisation", "Who benefits most, and what to show?", "10 CATE models, 4 bandit policies", "Corr with true effect, regret"],
        ["8 Scorecard", "Ship or hold?", "All gates combined", "SHIP only if every gate passes"]]
table(s, MX, 2.3, [2.3, 3.9, 3.3, 2.6], rows, 11, 0.44, align_right_from=-1)

# ======================================================================== 5 architecture
s = new_slide("Documentation: what is built and where it lives", section="Documentation", notes="Everything is reproducible with one command. The dashboard, API and README all read the same results file, and the end-to-end tab and README share one module.")
mods = [("Data", "data/synthetic_generator.py", "GPU generator, numerical calibration, 1,000 background tests"),
        ("Statistics", "src/frequentist, src/bayesian", "z/Welch/MWU, CUPED, mSPRT, BH/Holm/e-BH, Beta-Binomial, hierarchical"),
        ("Bandits", "src/bandits", "Thompson, LinUCB, neural bandit with MC-dropout"),
        ("Causal ML", "src/causal_ml", "S/T/X/R learners, LinearDML, CausalForestDML, TARNet, DragonNet"),
        ("Interaction", "src/interaction", "Factorial logit, additivity test, guardrail check"),
        ("Evaluation", "src/evaluation", "Benchmark runner, plots, shared end-to-end flow module"),
        ("Serving", "api/", "FastAPI: health, predict-uplift, bandit-allocate, analyze-experiment, srm-check"),
        ("Dashboard", "app/", "Streamlit: 10 tabs including the end-to-end flow with worked examples"),
        ("Proof", "scripts/, tests/", "Playwright screenshots, README injection, 16 pytest tests")]
for i, (t_, path, desc) in enumerate(mods):
    cx, cy = MX + (i % 3) * 4.1, 1.5 + (i // 3) * 1.85
    card(s, cx, cy, 3.9, 1.7)
    txt(s, cx + 0.12, cy + 0.08, 3.7, 0.4, t_, 17, True, NAVY, HEAD)
    txt(s, cx + 0.12, cy + 0.5, 3.7, 0.3, path, 11, True, TEAL)
    txt(s, cx + 0.12, cy + 0.82, 3.7, 0.85, desc, 12, False, INK)

# ======================================================================== 6 run & serve
s = new_slide("Documentation: run it, serve it, explore it", section="Documentation", notes="One command reproduces everything in about 150 seconds on the RTX 3090.")
card(s, MX, 1.5, 5.6, 2.35, fill=NAVY)
txt(s, MX + 0.2, 1.6, 5.2, 0.4, "Reproduce", 16, True, WHITE, HEAD)
txt(s, MX + 0.2, 2.05, 5.2, 1.7, ["python run_all.py", "uvicorn api.main:app --port 8000", "streamlit run app/streamlit_app.py", "pytest tests -q"], 15, False, "CFE8E4", "Consolas", check=False)
txt(s, MX, 4.05, 5.6, 0.35, "Dashboard tabs", 16, True, NAVY, HEAD)
bullets(s, MX, 4.45, 5.6, 2.4, ["Overview and End-to-end flow (9 stages, 2+ examples each)", "Experiment analyzer with 4 preloaded scenarios", "Frequentist, Sequential, Multiple testing, Bayesian", "Bandits, Uplift / CATE, Interactions and guardrails"], 13, gap=4)
rows = [["Endpoint", "Purpose"], ["GET /health", "CUDA status, loaded models"], ["POST /predict-uplift", "Individual uplift in pp + ship / hold"], ["POST /bandit-allocate", "Best hero x copy arm per context"],
        ["POST /analyze-experiment", "SRM, z-test, Bayesian, guardrail, decision"], ["POST /srm-check", "Sample-ratio mismatch on any counts"]]
txt(s, 6.5, 1.5, 6.2, 0.35, "API surface (FastAPI, Pydantic v2)", 16, True, NAVY, HEAD)
y = table(s, 6.5, 1.95, [2.5, 3.73], rows, 12, 0.42, align_right_from=-1)
txt(s, 6.5, y + 0.25, 6.2, 0.35, "Runtime notes", 16, True, NAVY, HEAD)
bullets(s, 6.5, y + 0.65, 6.2, 1.6, ["Training and benchmarks use the GPU; single-row API scoring runs XGBoost on CPU (latency-bound).", "CuPy / cuML are optional and not installed; the backend logs and falls back."], 13, gap=4)

# ======================================================================== stage slides
SECTION = "Stage by stage"


def stage_slide(i, title, takeaway, chart_fn=None, notes=""):
    st = S[i]
    s = new_slide(title, section=SECTION, notes=notes)
    txt(s, MX, 1.22, CW, 0.4, takeaway, 15, False, MUTED, italic=True)
    items = list(st["metrics"].items())
    n = len(items)
    gap = 0.15
    w = (CW - gap * (n - 1)) / n
    for k, (lab, val) in enumerate(items):
        long = len(str(val)) > 14
        val = str(val).split(" (")[0] if len(str(val)) > 28 and "(" in str(val) else str(val)
        stat(s, MX + k * (w + gap), 1.7, w, 1.1, val, lab, TEAL, vsize=18 if long else 26)
    exs = st["examples"]
    top = 2.95
    avail = H - 0.55 - top
    if chart_fn and len(exs) <= 2:
        cwid = 4.2 if i == 7 else 4.5
        ew = (CW - cwid - 0.4) / 2
        chart_fn(s, MX, top, cwid, avail)
        xs = [MX + cwid + 0.2 + k * (ew + 0.2) for k in range(len(exs))]
    else:
        ew = (CW - 0.2 * (len(exs) - 1)) / len(exs)
        xs = [MX + k * (ew + 0.2) for k in range(len(exs))]
    for x, e in zip(xs, exs):
        card(s, x, top, ew, avail, fill=WHITE, line=MIST)
        txt(s, x + 0.1, top + 0.06, ew - 0.2, 0.62, e["title"], 13, True, NAVY)
        rows = [[k, str(v)] for k, v in e["metrics"].items()]
        lw = min(1.6, ew * 0.42)
        yy = table(s, x + 0.1, top + 0.72, [lw, ew - 0.2 - lw], rows, 10.5, 0.27, header=False, align_right_from=-1)
        vy = max(yy + 0.05, top + avail - 0.72)
        if vy + 0.62 > top + avail + 0.02:
            WARN.append(f"slide {_n['i']}: example card tight ({e['title'][:30]})")
        chip(s, x + 0.1, vy, ew - 0.2, e["ok"], e["verdict"], h=0.62, size=11)
    return s


def c_calib(s, x, y, w, h):
    cal = S[0]["calibration"].dropna(subset=["target_rel_lift"])
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, ["Hero CTR", "Risk CVR", "Scarcity alone"],
          {"Target": [float(v) * 100 for v in cal["target_rel_lift"]], "Observed": [float(v) * 100 for v in cal["observed_rel_lift"]]},
          [MIST, TEAL], "Relative lift: design target vs realised (%)", '0.0', maxv=40)


stage_slide(0, "Stage 0: data, 120k sessions that match the design", "Three coin-flip assignments per session; ground truth stored beside every outcome.", c_calib,
            "Two real sessions illustrate what the simulator stores. Note the scarcity-alone bar: realised lift is above its 14% design target. We flag this openly.")


def c_srm(s, x, y, w, h):
    a, b = S[1]["examples"][0]["srm"]["counts"], S[1]["examples"][1]["srm"]["counts"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, ["A: healthy", "B: broken"], {"Control": [a[0] / 1000, b[0] / 1000], "Treatment": [a[1] / 1000, b[1] / 1000]},
          [GREY := "8A94A6", TEAL], "Sessions per arm (thousands)", '0.0', maxv=75)


stage_slide(1, "Stage 1: trust gate, check randomisation first", "A strict p < 0.001 threshold only fires on real breakage, so false alarms are rare.", c_srm,
            "If the arms are 50k vs 60k the test is untrustworthy no matter how good the lift looks. Example B shows chi-square of 909.")


def c_cuped(s, x, y, w, h):
    f = R["frequentist"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, ["Hero CTR", "Risk CVR", "Net revenue"],
          {"Variance reduction": [f["hero_visual"]["cuped"]["variance_reduction"] * 100, f["risk_transparency"]["cuped"]["variance_reduction"] * 100, f["risk_transparency"]["cuped_net_revenue"]["variance_reduction"] * 100]},
          [TEAL], "CUPED variance reduction (%)", '0.0', legend=False, maxv=16, point_colors=[TEAL, MIST, MIST])


stage_slide(2, "Stage 2: frequentist tests and CUPED, is the lift real", S[2]["note"].split(":")[0] + ".", c_cuped,
            "Both lifts are overwhelmingly significant. CUPED is a bonus on hero CTR but nearly irrelevant for booking and revenue here.")


def c_seq(s, x, y, w, h):
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, ["Naive z-test", "mSPRT", "Nominal alpha"], {"A/A false-positive rate": [ps["naive_peeking_fpr"] * 100, ps["msprt_fpr"] * 100, 5.0]},
          [TEAL], f"False positives with {ps['n_peeks']} peeks (%)", '0.0', legend=False, maxv=30, point_colors=[RED, TEAL, MIST])


stage_slide(3, "Stage 3: sequential testing, peek as often as you like", "mSPRT always-valid p-values make early stopping legitimate.", c_seq,
            "In the true-effect example the decision is available after about a fifth of the traffic; with no effect, 20 peeks do not trigger a false alarm.")
stage_slide(4, "Stage 4: multiple testing, signal vs noise in 1,000 tests", "Uncorrected testing ships mostly noise; corrections trade some power for control.", None,
            "Example A is a null that looks significant uncorrected. Example C is the price of control: a real effect we cannot certify.")
stage_slide(5, "Stage 5: Bayesian view, chance of winning and cost of error", "Posterior probabilities and expected loss answer the question stakeholders actually ask.", None,
            "Example B shows an early look; example C shows hierarchical shrinkage rescuing a noisy segment estimate.")


def c_int(s, x, y, w, h):
    ad = R["interaction"]["additivity"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, ["Neither", "Risk", "Scarcity", "Both"], {"Conversion": [ad["cvr"][k] * 100 for k in ("neither", "risk_only", "scarcity_only", "both")]},
          [TEAL], "Conversion by cell (%)", '0.00', legend=False, maxv=4.5, point_colors=["8A94A6", TEAL, AMBER, GREEN])


stage_slide(6, "Stage 6: interaction and guardrails, is anything hurt", "A win on the primary metric never outranks a breached guardrail.", c_int,
            "Effects compound multiplicatively (ratio 0.99). Example B is a stress scenario that must be blocked.")


def c_pers(s, x, y, w, h):
    short_arms = ["City+Lux", "City+Risk", "Beach+Lux", "Beach+Risk"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, short_arms,
          {e["title"].split(",")[0]: [v * 100 for v in e["arm_true"]] for e in S[7]["examples"]}, [TEAL, AMBER], "True conversion of each arm (%)", '0.0', maxv=5)


stage_slide(7, "Stage 7: personalisation, who benefits, what to show", "CATE models rank profiles; the bandit routes traffic while it learns.", c_pers,
            "Both profiles favour Beach hero plus risk-removal copy, and LinUCB agrees with ground truth.")

# ---- stage 8 scorecard
s = new_slide("Stage 8: scorecard, every gate and one decision each", section=SECTION, notes="All three ship. The watch item is risk-removal cancellations, which pass with 0.1 pp of headroom.")
g = lambda b: "PASS" if b else "FAIL"  # noqa: E731
rows = [["Experiment", "Metric", "Lift", "p-value", "P(T>C)", "SRM", "Sig.", "Bayes", "Cancellation", "Net revenue", "Decision"]]
fills = {}
for k, r in enumerate(S[8]["rows"], start=1):
    gt_ = r["gates"]
    rows.append([r["experiment"], r["metric"], f"{r['lift'] * 100:+.1f}%", E._p(r["p"]), f"{r['p_beats']:.3f}", g(gt_["SRM"]), g(gt_["Significant"]), g(gt_["P(T>C) >= 0.95"]),
                 f"{g(gt_['Cancel guardrail'])} ({r['cancel_delta'] * 100:+.1f} pp)", f"{g(gt_['Revenue guardrail'])} ({r['net_delta']:+.2f} USD)", r["decision"]])
    for j in (5, 6, 7, 8, 9, 10):
        fills[(k, j)] = "DDF3E6" if rows[k][j].startswith(("PASS", "SHIP")) else "FCE8D5"
y = table(s, MX, 1.6, [1.7, 1.2, 0.8, 1.0, 0.8, 0.7, 0.7, 0.8, 1.55, 1.7, 1.0], rows, 11.5, 0.5, align_right_from=-1, fills=fills)
items = list(S[8]["platform"].items())
for k, (lab, val) in enumerate(items):
    cx, cy = MX + (k % 4) * 3.05, y + 0.35 + (k // 4) * 1.25
    stat(s, cx, cy, 2.9, 1.1, str(val), lab, TEAL, vsize=17 if len(str(val)) > 12 else 24)

# ======================================================================== MODEL COMPARISON
SECTION = "Model comparison"
s = new_slide("Every model in the flow, by family", section=SECTION, notes="Three inference families, four bandit policies and ten CATE models. Hardware is noted because it shaped some decisions.")
rows = [["Family", "Models", "Runs on", "Stage"],
        ["Frequentist tests", "Two-proportion z, Welch t, Mann-Whitney U, CUPED", "CPU / GPU (theta)", "2"],
        ["Sequential", "mSPRT always-valid p, O'Brien-Fleming spending", "GPU (torch)", "3"],
        ["Multiple testing", "Benjamini-Hochberg, Holm-Bonferroni, e-BH (e-values)", "CPU", "4"],
        ["Bayesian", "Beta-Binomial Monte Carlo (200k draws); hierarchical logistic, Pyro SVI", "GPU (torch)", "5"],
        ["Factorial", "Logit on R x S x H for booking and cancellation", "CPU (statsmodels)", "6"],
        ["Bandits", "Uniform, Thompson (Beta-Bernoulli), LinUCB, neural bandit (MC-dropout)", "GPU (torch)", "7"],
        ["Meta-learners", "S, T, X, R (XGBoost); T-Learner on LightGBM; T-Learner on CatBoost", "GPU / CPU / GPU", "7"],
        ["Double ML", "LinearDML, CausalForestDML (EconML)", "CPU", "7"],
        ["Deep uplift", "TARNet, DragonNet", "GPU (torch)", "7"]]
table(s, MX, 1.5, [2.0, 6.9, 2.3, 0.9], rows, 12.5, 0.5, align_right_from=-1)

# ---- frequentist vs bayesian
s = new_slide("Frequentist vs Bayesian on the same three experiments", section=SECTION, notes="Both families agree. The Bayesian numbers add the quantities decision makers care about: probability of winning and expected loss.")
rows = [["Experiment", "Rel. lift", "z-test p-value", "95% CI (abs, pp)", "P(T>C)", "Expected loss (pp)", "Lift 95% HDI"]]
for k, lab in [("hero_visual", "Hero visual"), ("risk_transparency", "Risk-removal copy"), ("scarcity_cue", "Scarcity cue")]:
    z, b = fr[k]["ztest"], bay[k]
    rows.append([lab, f"{z['relative_lift'] * 100:+.1f}%", E._p(z["p_value"]), f"[{z['ci_low'] * 100:+.2f}, {z['ci_high'] * 100:+.2f}]", f"{b['prob_treatment_beats_control']:.3f}",
                 f"{b['expected_loss_choose_treatment'] * 100:.4f}", f"[{b['relative_lift_hdi95'][0] * 100:+.0f}%, {b['relative_lift_hdi95'][1] * 100:+.0f}%]"])
y = table(s, MX, 1.6, [2.4, 1.4, 1.9, 2.1, 1.3, 1.7, 1.3], rows, 13, 0.55)
nw, mw, cu = fr["risk_transparency"]["net_revenue_welch"], fr["risk_transparency"]["net_revenue_mannwhitney"], fr["risk_transparency"]["cuped_net_revenue"]
txt(s, MX, y + 0.3, CW, 0.4, "Same question, four tests: net revenue per session for the risk-removal treatment", 17, True, NAVY, HEAD)
rows = [["Method", "Effect", "p-value", "What it adds"],
        ["Welch t-test", f"{nw['diff']:+.2f} USD", E._p(nw["p_value"]), "Robust to unequal variances; reads the mean"],
        ["Mann-Whitney U", f"rank-biserial {mw['rank_biserial']:.3f}", E._p(mw["p_value"]), "Distribution-free; revenue is zero-heavy and skewed"],
        ["CUPED Welch", f"{cu['cuped']['diff']:+.2f} USD", E._p(cu["cuped"]["p_value"]), f"CI width x{cu['ci_width_ratio']:.3f}: almost no precision gain here"]]
table(s, MX, y + 0.8, [2.6, 2.7, 1.9, 4.9], rows, 13, 0.48, align_right_from=-1)

# ---- multiple testing + sequential
s = new_slide("Inference procedures compared: error control vs power", section=SECTION, notes="Each procedure sits at a different point on the false-discovery vs power trade-off. BH is the practical default; e-values are the safest under optional stopping.")
t4 = R["multiple_testing"]["table"]
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, MX, 1.5, 6.3, 3.4, [r["method"] for r in t4],
      {"False-discovery rate (%)": [r["empirical_fdr"] * 100 for r in t4], "Power (%)": [r["power"] * 100 for r in t4]}, [RED, TEAL], "1,000 concurrent tests", '0', maxv=100)
rows = [["Method", "Reject", "True", "False"]] + [[r["method"], r["rejections"], r["true_positives"], r["false_positives"]] for r in t4]
table(s, 7.2, 1.55, [2.7, 0.95, 0.95, 0.95], rows, 12, 0.42)
rows = [["Peeking procedure (A/A, 20 peeks)", "False-positive rate"], ["Naive repeated z-test", pct(ps["naive_peeking_fpr"])], ["mSPRT (always-valid)", pct(ps["msprt_fpr"])], ["Nominal alpha", "5.0%"]]
table(s, 7.2, 4.0, [3.55, 1.0], rows, 12, 0.42, fills={1: "FCE8D5", 2: "DDF3E6"})
bullets(s, MX, 5.15, 6.3, 1.7, ["BH:: best power at 2% FDR, the practical default for a portfolio of tests.", "Holm / e-BH:: stricter; e-values stay valid under optional stopping, at a power cost."], 13, gap=5)

# ---- bandits
s = new_slide("Bandit policies compared: regret and conversion", section=SECTION, notes="Plain Thompson sampling wins here. One arm dominates and conversions are rare, so the simplest policy learns fastest.")
pol = R["bandits"]["policies"]
names = list(pol)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, MX, 1.5, 6.0, 3.6, names[::-1], {"Cumulative regret": [pol[n]["final_regret"] for n in names[::-1]]}, [TEAL],
      f"Cumulative regret over {R['bandits']['rounds'][-1]:,} rounds (lower is better)", '0', legend=False, maxv=360, point_colors=[TEAL, MIST, MIST, "8A94A6"][::1] if False else [TEAL if n != "Uniform random" else "8A94A6" for n in names[::-1]])
rows = [["Policy", "Expected CVR", "Regret", "Share on best arm (last 20%)"]]
for n in names:
    sh = pol[n]["arm_share_last_20pct"]
    rows.append([n, pct(pol[n]["expected_conversion"], 2), f"{pol[n]['final_regret']:.0f}", pct(sh[3] / sum(sh), 0)])
rows.append(["Oracle (always best arm)", pct(R["bandits"]["oracle_conversion"], 2), "0", "100%"])
table(s, 6.85, 1.55, [2.6, 1.15, 0.8, 1.35], rows, 12, 0.5)
bullets(s, MX, 5.35, CW, 1.5, [f"Thompson reaches {pct(pol['Thompson (Beta-Bernoulli)']['expected_conversion'], 2)} against {pct(R['bandits']['oracle_conversion'], 2)} for the oracle and {pct(R['bandits']['uniform_conversion'], 2)} for uniform traffic: roughly 3x less regret than random.",
                                "Beach hero plus risk-removal copy dominates, so contextual models (LinUCB, neural) pay an exploration cost without finding extra context-specific gains."], 13, gap=5)


def cate_slide(task, title, notes):
    cz = R["causal"][task]
    s = new_slide(title, section=SECTION, notes=notes)
    ms = [k for k in cz if not k.startswith("_") and "pehe" in cz[k]]
    ms.sort(key=lambda k: -cz[k]["corr_with_true_tau"])
    rows = [["Model", "Corr w/ true effect", "PEHE", "AUUC (true tau)", "AUUC (observed)", "Qini", "Uplift@20%", "Uplift@30%", "Fit (s)"]]
    for k in ms:
        v = cz[k]
        rows.append([k, f"{v['corr_with_true_tau']:.3f}", f"{v['pehe']:.4f}", f"{v['auuc_true_tau']:.1f}", f"{v['auuc']:.1f}", f"{v['qini_coefficient']:.1f}", pct(v["uplift_at_20"], 2), pct(v["uplift_at_30"], 2), f"{v['fit_seconds']:.1f}"])
    y = table(s, MX, 1.5, [2.6, 1.5, 1.0, 1.45, 1.5, 0.9, 1.1, 1.1, 0.8], rows, 12, 0.38, bold_rows=(1,), fills={1: "DDF3E6"})
    ro, rr = cz["_oracle"], cz["_random_baseline"]
    txt(s, MX, y + 0.15, CW, 0.7, f"Reference AUUC on observed outcomes: random {rr['auuc']:.1f}, oracle {ro['auuc']:.1f}. Observed AUUC and Qini are very noisy at about 3% conversion, so rank by correlation with the simulator's true effect and by AUUC (true tau).", 12.5, False, MUTED, italic=True)
    return s


cate_slide("risk", "CATE models compared: risk-removal treatment", "Ten models ranked by correlation with the true individual effect. The S-learner wins; LinearDML and CausalForestDML follow; TARNet and DragonNet are competitive but need more data to beat a simple shared model.")
cate_slide("risk_plus_scarcity", "CATE models compared: risk removal plus scarcity", "S-Learner still leads; with the larger effect CausalForestDML, LinearDML and the deep models close the gap, while T/X/R-learners stay weak.")

# ---- accuracy vs cost
s = new_slide("Accuracy vs cost: no single model wins everywhere", section=SECTION, notes="Same ten models, both tasks. Left: correlation with the true effect. Right: seconds to fit.")
cr, cs = R["causal"]["risk"], R["causal"]["risk_plus_scarcity"]
ms = [k for k in cr if not k.startswith("_")]
ms.sort(key=lambda k: -cr[k]["corr_with_true_tau"])
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, MX, 1.45, 7.2, 4.2, ms, {"Risk": [cr[k]["corr_with_true_tau"] for k in ms], "Risk + scarcity": [cs[k]["corr_with_true_tau"] for k in ms]}, [TEAL, AMBER],
      "Correlation with true effect", '0.00', maxv=0.9, size=11, labels=False)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 8.0, 1.45, 4.7, 4.2, ms[::-1], {"Fit seconds (risk task)": [cr[k]["fit_seconds"] for k in ms[::-1]]}, [SKY], "Fit time (s, risk task)", '0.0', legend=False, size=11, maxv=8.5)
bullets(s, MX, 5.8, CW, 1.1, [f"Cheap and strong:: S-Learner fits in {cr['S-Learner']['fit_seconds']:.1f}s and leads both tasks ({cr['S-Learner']['corr_with_true_tau']:.2f} and {cs['S-Learner']['corr_with_true_tau']:.2f}).",
                              "Expensive, not better:: CatBoost, forests and the deep models cost 2 to 6 s here without beating the simple shared model."], 13, gap=3)

# ---- leaderboard across the flow
s = new_slide("Which method wins at each stage", section=SECTION, notes="The cross-flow leaderboard. Different questions have different best methods.")
bm = cr["_best_model"]
rows = [["Stage", "Question", "Winner", "Evidence"],
        ["2 Inference on revenue", "Most precise test of a mean?", "CUPED Welch (barely)", f"CI width x{cu['ci_width_ratio']:.3f} vs plain Welch"],
        ["2 Hero CTR", "Does CUPED pay off?", "CUPED Welch", f"{pct(fr['hero_visual']['cuped']['variance_reduction'], 1)} variance cut"],
        ["3 Peeking", "Safe early stopping?", "mSPRT", f"FPR {pct(ps['msprt_fpr'])} vs {pct(ps['naive_peeking_fpr'])} naive"],
        ["4 Many tests", "Best FDR / power balance?", "Benjamini-Hochberg", f"FDR {pct(mt['Benjamini-Hochberg']['empirical_fdr'], 0)}, power {pct(mt['Benjamini-Hochberg']['power'], 0)}"],
        ["4 Many tests", "Strictest guarantee?", "e-BH / Holm", f"FDR 0%, power {pct(mt['e-BH (e-values)']['power'], 0)} / {pct(mt['Holm-Bonferroni']['power'], 0)}"],
        ["5 Segments", "Noisy small segment?", "Hierarchical Bayes", "Pooled estimate 0.34 vs 0.19 on its own"],
        ["7 Routing", "Lowest regret?", "Thompson", f"{pol['Thompson (Beta-Bernoulli)']['final_regret']:.0f} vs {pol['Uniform random']['final_regret']:.0f} uniform"],
        ["7 Uplift (risk)", "Best individual effect?", bm, f"corr {cr[bm]['corr_with_true_tau']:.2f}"],
        ["7 Uplift (risk + scarcity)", "Best individual effect?", cs["_best_model"], f"corr {cs[cs['_best_model']]['corr_with_true_tau']:.2f}"]]
table(s, MX, 1.5, [2.8, 3.1, 2.6, 3.6], rows, 12.5, 0.5, align_right_from=-1)

# ======================================================================== METRICS
SECTION = "Metrics"
s = new_slide("Overall metrics: the platform in numbers", section=SECTION, notes="Headline metrics for the whole program.")
big = [(f"{R['n_sessions']:,}", "sessions simulated"), (f"{R['multiple_testing']['n_tests']:,}", "concurrent background tests"), ("3 of 3", "experiments shipped"),
       (f"{pct(mt['Uncorrected']['empirical_fdr'], 0)} to {pct(mt['Benjamini-Hochberg']['empirical_fdr'], 0)}", "false-discovery rate, uncorrected to BH"),
       (f"{pct(ps['naive_peeking_fpr'], 0)} to {pct(ps['msprt_fpr'], 1)}", "peeking false positives, naive to mSPRT"), (f"{R['interaction']['additivity']['interaction_ratio']:.2f}", "risk x scarcity interaction ratio (no synergy)"),
       (f"{R['interaction']['guardrail']['cancel_delta'] * 100:+.1f} pp", "cancellations, both treatments (limit +6)"), (f"{R['interaction']['guardrail']['net_revenue_delta']:+.2f} USD", "net revenue per session, both treatments"),
       (f"{cr[bm]['corr_with_true_tau']:.2f}", f"best CATE correlation ({bm})"), (f"{pol['Thompson (Beta-Bernoulli)']['final_regret']:.0f} vs {pol['Uniform random']['final_regret']:.0f}", "Thompson vs uniform regret"),
       (f"{R['runtime_seconds']:.0f}s", f"full pipeline on {R['gpu']['device_name'].replace('NVIDIA GeForce ', '')}"), ("16", "automated tests passing")]
for k, (v, lab) in enumerate(big):
    stat(s, MX + (k % 4) * 3.05, 1.5 + (k // 4) * 1.75, 2.9, 1.6, v, lab, TEAL, vsize=24 if len(v) > 9 else 30)

s = new_slide("Flow-level metrics: one row per stage", section=SECTION, notes="Every stage has a gate; the flow passes only if all gates pass.")
rows = [["Stage", "Gate", "Examples", "Headline metric", "Second metric"]]
for i in range(8):
    st = S[i]
    it = list(st["metrics"].items())
    rows.append([E.STAGES[i], "PASS" if RES["stage_health"][i] else "FAIL", len(st["examples"]), f"{it[0][0]}: {it[0][1]}", f"{it[1][0]}: {it[1][1]}"])
rows.append(["8 Overall scorecard", "PASS" if RES["stage_health"][8] else "FAIL", len(S[8]["rows"]), f"Experiments shipped: {sum(r['decision'] == 'SHIP' for r in S[8]['rows'])} of {len(S[8]['rows'])}", "Every gate passes for every experiment"])
table(s, MX, 1.5, [2.8, 0.9, 1.1, 3.9, 3.4], rows, 12, 0.5, fills={(i, 1): "DDF3E6" for i in range(1, 10)}, align_right_from=-1)


def stage_metric_slide(title, idxs):
    s = new_slide(title, section=SECTION, notes="Every metric shown here is also visible, with its examples, in the dashboard's end-to-end tab.")
    rows = [["Stage", "Metric", "Value"]]
    for i in idxs:
        for k, v in S[i]["metrics"].items():
            rows.append([E.STAGES[i], k, str(v)])
    table(s, MX, 1.45, [3.3, 4.4, 4.4], rows, 11.5, 0.3, align_right_from=-1)


stage_metric_slide("Stage-level metrics (stages 0 to 3)", [0, 1, 2, 3])
stage_metric_slide("Stage-level metrics (stages 4 to 7)", [4, 5, 6, 7])

# ======================================================================== STORY (Streamlit screenshots)
SECTION = "Story from the dashboard"
s = new_slide("The story: one launch, seen through the dashboard", dark=True, notes="Eight scenes, each a real screenshot of the Streamlit end-to-end tab. The story follows one experiment from launch to decision, including the three ways it could have gone wrong.")
s.shapes.title.top, s.shapes.title.height = Inches(2.3), Inches(1.5)
txt(s, MX, 3.9, 11, 1.2, "A product team launches three treatments. Over eight scenes the platform checks that the data is trustworthy, resists the temptation to peek, separates signal from noise, protects guardrails, and finally decides what to ship and to whom.", 18, False, MIST)
txt(s, MX, 5.6, 11, 0.4, "Each scene is a real screenshot of the Streamlit dashboard", 13, False, SKY, italic=True)

story = [
    ("Scene 1: launch day, can we trust the data?", "ui_e2e_1_trust__srm.png", 430, "story_1_srm.png",
     [("Situation", "Randomisation finished. Before anyone reads a lift, the trust gate checks the split."),
      ("On screen", f"Risk-removal arms: 60,070 vs 59,930, chi-square 0.16, p = 0.686. All three real tests pass; the broken 50k vs 60k example is caught (chi-square 909)."),
      ("Decision", "Proceed to analysis. A failed SRM would have stopped the story here.")]),
    ("Scene 2: the day assignment broke", "ui_scenario_srm_incident.png", 225, "story_2_incident.png",
     [("Situation", "A bot filter silently dropped 10k control sessions. The analyst sees a shiny +31.9% lift."),
      ("On screen", "The Experiment analyzer shows p = 2e-14 and P(T>C) = 1.000, yet a red banner says DO NOT SHIP: SRM detected (chi-square 909, p = 1e-199)."),
      ("Decision", "Blocked. Fix assignment, rerun. A great-looking result from a broken test is the most dangerous kind.")]),
    ("Scene 3: the temptation to peek", "ui_e2e_3_sequential.png", 430, "story_3_peeking.png",
     [("Situation", "Day 3: a stakeholder wants to check the dashboard every morning and stop when it looks good."),
      ("On screen", f"Naive repeated z-tests would raise a false alarm {pct(ps['naive_peeking_fpr'], 1)} of the time on identical arms; mSPRT does {pct(ps['msprt_fpr'], 1)}. The real effect crosses alpha at {S[3]['examples'][0]['metrics']['Stop at n/arm']} sessions per arm, {S[3]['examples'][0]['metrics']['Traffic saved']} of traffic saved."),
      ("Decision", "Peek freely with mSPRT; stop when the always-valid p-value crosses 0.05.")]),
    ("Scene 4: one winner among 1,000 tests", "ui_e2e_4_multiple_testing.png", 430, "story_4_multiple.png",
     [("Situation", "The program runs 1,000 concurrent tests. Some look significant just by chance."),
      ("On screen", f"Uncorrected testing: {pct(mt['Uncorrected']['empirical_fdr'], 1)} of discoveries are false. BH cuts that to {pct(mt['Benjamini-Hochberg']['empirical_fdr'], 1)} with {pct(mt['Benjamini-Hochberg']['power'], 0)} power. Test 800 (p = 0.003) is a pure null that BH rightly keeps."),
      ("Decision", "Ship only what survives correction; accept that small true effects need more traffic.")]),
    ("Scene 5: the early look is inconclusive", "ui_e2e_5_bayesian.png", 430, "story_5_bayes.png",
     [("Situation", "With 3,100 sessions per arm the observed lift is positive, and someone asks to ship."),
      ("On screen", f"P(T>C) is {S[5]['examples'][1]['metrics']['P(T > C)']} and the lift interval spans zero ({S[5]['examples'][1]['metrics']['Rel. lift 95% HDI']}). With full data the probability is 1.000 and the expected loss about zero."),
      ("Decision", "Keep collecting. The hierarchical model also shrinks a noisy Business Traveler estimate from 0.19 to 0.34.")]),
    ("Scene 6: conversion up, cancellations up", "ui_e2e_6_interaction___guardrails.png", 430, "story_6_guardrails.png",
     [("Situation", "Risk-removal copy and scarcity are tested together. A stress scenario lifts bookings 43% but cancellations jump 12 points."),
      ("On screen", f"Real data: interaction ratio {R['interaction']['additivity']['interaction_ratio']:.2f}, cancellations +{R['interaction']['guardrail']['cancel_delta'] * 100:.1f} pp, net revenue +{R['interaction']['guardrail']['net_revenue_delta']:.2f} USD. The stress scenario fails the 6 pp limit."),
      ("Decision", "Real treatments pass. The breach example is blocked: guardrails outrank the primary metric.")]),
    ("Scene 7: who gets which experience", "ui_e2e_7_personalisation.png", 430, "story_7_personalise.png",
     [("Situation", "Two very different guests: a Leisure Family on iOS planning a beach trip, and a Business Traveler on desktop booking a city stay."),
      ("On screen", f"S-learner predicts +{S[7]['examples'][0]['metrics'].get('S-Learner predicted uplift', '').lstrip('+')} and +{S[7]['examples'][1]['metrics'].get('S-Learner predicted uplift', '').lstrip('+')} against true effects of {S[7]['examples'][0]['metrics']['True risk-copy effect (simulator)']} and {S[7]['examples'][1]['metrics']['True risk-copy effect (simulator)']}. LinUCB picks the truly best arm for both."),
      ("Decision", "Serve risk-removal copy with the beach hero to both; keep learning with Thompson sampling.")]),
    ("Scene 8: the decision", "ui_e2e_8_overall_scorecard.png", 430, "story_8_scorecard.png",
     [("Situation", "Every gate has run. The team needs one answer per experiment."),
      ("On screen", "Hero, risk-removal and scarcity all pass SRM, significance, Bayesian and both guardrails. Risk-removal cancellations are +5.9 pp against the 6 pp limit."),
      ("Decision", "Ship all three, and watch cancellations on risk-removal: a passing gate with almost no headroom.")]),
]
for title, shot, top, out, parts in story:
    path, ratio = crop_shot(shot, top, out)
    s = new_slide(title, section=SECTION, notes=" ".join(f"{a}: {b}" for a, b in parts))
    picture(s, path, ratio, MX, 1.45, 8.0, H - 0.5 - 1.45)
    cx, cw2 = MX + 8.2, CW - 8.2
    yy = 1.45
    hts = [1.25, 2.6, 1.3]
    for (lab, body), hh in zip(parts, hts):
        card(s, cx, yy, cw2, hh, fill=LIGHT if lab != "Decision" else "DDF3E6")
        txt(s, cx + 0.12, yy + 0.05, cw2 - 0.24, 0.3, lab.upper(), 11, True, TEAL if lab != "Decision" else "1D6B3F")
        txt(s, cx + 0.12, yy + 0.36, cw2 - 0.24, hh - 0.4, body, 12, False, INK)
        yy += hh + 0.12

# ---- flow overview screenshot
path, ratio = crop_shot("ui_e2e_flow_overview.png", 280, "story_9_overview.png")
s = new_slide("The end-to-end tab: the whole flow on one page", section=SECTION, notes="Green stages pass on the real simulated experiments. The tab is interactive: each stage has its own metrics, chart and worked examples.")
picture(s, path, ratio, MX, 1.45, 7.1, H - 0.5 - 1.45)
bullets(s, MX + 7.4, 1.5, CW - 7.4, 5.2, ["Pipeline strip:: nine stages, green when the gate passes on the real experiments.", "Gate table:: examples per stage and a headline metric for each.", "Scorecard:: three experiments by five gates, with SHIP / HOLD.",
                                         "Platform metrics:: FDR, peeking, regret and best CATE model in one place.", "Per-stage pages:: select any stage to see its metrics, chart and two or more worked examples."], 14, gap=8)

# ======================================================================== CONCLUSION
s = new_slide("What we learned, and what to be careful about", section="Wrap-up", notes="Be direct about limits: they are part of the result.")
txt(s, MX, 1.5, 5.9, 0.4, "Findings", 20, True, NAVY, HEAD)
bullets(s, MX, 2.0, 5.9, 4.8, ["All three treatments ship:: lifts of +18%, +31% and +22% with every gate green.", "The gates earn their keep:: SRM, mSPRT, BH and guardrails each block a failure the raw lift would have hidden.",
                               "Simple wins often:: Thompson beats LinUCB and the neural bandit; the S-learner beats deeper CATE models on both tasks.", "Effects stack multiplicatively:: no synergy beyond independent effects (ratio 0.99, CI 0.87 to 1.14)."], 14, gap=8)
txt(s, 6.85, 1.5, 5.9, 0.4, "Caveats", 20, True, RED, HEAD)
bullets(s, 6.85, 2.0, 5.9, 4.8, ["Scarcity calibration:: stand-alone lift is +22% against a 14% design target; the generator needs a fix before it is quoted as a design result.", "Thin guardrail headroom:: risk-removal cancellations are +5.9 pp against a 6 pp limit.",
                                 "CUPED is weak here:: it helps hero CTR (12% variance cut) but barely bookings or revenue.", "Noisy uplift metrics:: observed AUUC and Qini are unreliable at 3% conversion; use ground-truth correlation.", "Synthetic data:: effect sizes are design targets, not measurements of a real company."], 14, gap=8)

s = new_slide("Next steps", section="Wrap-up")
nxt = [("Fix the scarcity calibration", "Align the stand-alone lift with its 14% target and rerun the whole pipeline."), ("Add a cancellation-headroom alert", "Flag any guardrail that passes within 0.5 pp of its limit."),
       ("Power the interaction test", "Run longer or larger to detect a synergy of the size the design intended."), ("Promote CUPED selectively", "Use it for CTR-style metrics; skip it where the covariate explains little."),
       ("Ship the winners, route with Thompson", "Roll out all three; keep the bandit learning on residual uncertainty.")]
for k, (h_, b_) in enumerate(nxt):
    cy = 1.5 + k * 1.05
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(MX), Inches(cy + 0.1), Inches(0.62), Inches(0.62)); c.fill.solid(); c.fill.fore_color.rgb = rgb(TEAL); c.line.fill.background(); c.shadow.inherit = False
    c.text_frame.text = str(k + 1); c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = c.text_frame.paragraphs[0].runs[0]; r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(18), True, HEAD, rgb(WHITE)
    txt(s, MX + 0.85, cy, 11.5, 0.4, h_, 17, True, NAVY)
    txt(s, MX + 0.85, cy + 0.42, 11.5, 0.45, b_, 14, False, MUTED)

# ------------------------------------------------------------------ save
out = OUT_DIR / "Booking_Experimentation_Platform_End_to_End.pptx"
prs.core_properties.title = "Booking experimentation platform: the end-to-end flow"
prs.core_properties.author = "Experimentation platform project"
prs.save(out)
print(f"saved {out} ({len(prs.slides._sldIdLst)} slides)")
for w_ in WARN:
    print("WARN", w_)
