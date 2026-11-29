"""Slide-building helpers (python-pptx): design system, text, tables, native charts, flow diagrams, story layouts.

Colour roles follow the dashboard and the plots: intent-aligned STO = BLUE, the uniform Thursday-10:00 batch = ORANGE; the three email streams take
TEAL (Leisure), PURPLE (F&B / Spa) and AMBER (booking-recovery trigger); NAVY / TEAL / AMBER also form the deck chrome.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

NAVY, TEAL, AMBER = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x0F, 0x8B, 0x8D), RGBColor(0xF5, 0x9E, 0x0B)
BLUE, ORANGE = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xF4, 0x72, 0x30)
PURPLE = RGBColor(0x7C, 0x3A, 0xED)
# creative cells (match outputs/plots): C0 lifestyle+vague, C1 lifestyle+descriptive, C2 room+vague, C3 room+descriptive
CELL_RGB = {0: RGBColor(0x8C, 0x8C, 0x8C), 1: RGBColor(0xE6, 0x9F, 0x00), 2: RGBColor(0x00, 0x72, 0xB2), 3: RGBColor(0x00, 0x9E, 0x73)}
CELL_COLORS = [CELL_RGB[k] for k in range(4)]
PAPANDAYAN_RGB, WOODSTOCK_RGB = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x8A, 0x5A, 0x2B)
INK, MUTED, LINE = RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0xCB, 0xD5, 0xE1)
CARD, WHITE = RGBColor(0xF1, 0xF5, 0xF9), RGBColor(0xFF, 0xFF, 0xFF)
GREEN, RED, GREY = RGBColor(0x16, 0xA3, 0x4A), RGBColor(0xDC, 0x26, 0x26), RGBColor(0x8A, 0x94, 0xA6)
PALE, DEEP = RGBColor(0xD7, 0xF0, 0xEF), RGBColor(0x0B, 0x5C, 0x5E)
FONT = "Calibri"
FOOT = "The Papandayan & Hotel Woodstock  ·  Visual Subject Framing & Descriptive Copy Experiment  ·  simulated data"
L_, CTR, R_ = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT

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


def text(sl, t, x, y, w, h, size=14, bold=False, color=INK, align=L_, anchor=MSO_ANCHOR.TOP, italic=False):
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


def content_slide(kicker, title):
    sl = prs.slides.add_slide(BLANK)
    _page[0] += 1
    text(sl, kicker.upper(), 0.6, 0.32, 10, 0.28, 12, True, TEAL)
    text(sl, title, 0.6, 0.6, 12.1, 0.75, 26 if len(title) <= 62 else 22, True, NAVY)
    text(sl, FOOT, 0.6, 7.08, 10, 0.25, 10, False, MUTED)
    text(sl, str(_page[0] + 1), 12.2, 7.08, 0.5, 0.25, 10, False, MUTED, R_)
    return sl


def divider(section: str, sub: str, kicker="SECTION"):
    sl = prs.slides.add_slide(BLANK)
    _page[0] += 1
    SECTIONS[section] = _page[0] + 1
    rect(sl, 0, 0, 13.333, 7.5, NAVY)
    text(sl, kicker, 0.9, 2.5, 10, 0.4, 14, True, AMBER)
    text(sl, section, 0.9, 2.95, 11.5, 1.0, 40, True, WHITE)
    text(sl, sub, 0.9, 4.1, 11, 1.0, 18, False, PALE)
    return sl


def stat(sl, x, y, w, h, value, label, color=TEAL, sub=None, fill=CARD):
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
                p.alignment = align[j] if align else (L_ if j == 0 else CTR)
                run = p.add_run()
                run.text = ln if ln != "" else " "          # an empty run lets PowerPoint size the row from its 18 pt default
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
    if vals and min(vals) >= 0:
        ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, max(vals) * 1.22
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


def colbar(sl, cats, series, x, y, w, h, colors, fmt="0.0", size=11, legend=True, labels=True):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style(ch, size, legend and len(series) > 1)
    pl = ch.plots[0]
    pl.gap_width, pl.overlap = 60, -5
    pl.has_data_labels = labels
    if labels:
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


def hbar_multi(sl, cats, series, x, y, w, h, colors, fmt="0.00", size=10, legend=True):
    """Clustered horizontal bars with several series (e.g. one per tier)."""
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style(ch, size, legend)
    pl = ch.plots[0]
    pl.gap_width, pl.overlap = 40, -5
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
    mx = max(max(v) for _, v in series)
    mn = min(min(v) for _, v in series)
    if mn >= 0:
        ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, mx * 1.2
    for s, c in zip(pl.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
        s.invert_if_negative = False
    return ch


def callout(sl, msg, x, y, w, h, fill=PALE, color=NAVY, size=14):
    rect(sl, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(sl, msg, x + 0.2, y + 0.1, w - 0.4, h - 0.2, size, True, color, anchor=MSO_ANCHOR.MIDDLE)


def flow_row(sl, boxes, x, y, w, h, gap=0.28, size=11, fills=None, title_size=None):
    """Row of rounded boxes joined by arrows. boxes = [(title, body)]; returns list of box x positions."""
    n = len(boxes)
    bw = (w - gap * (n - 1)) / n
    xs = []
    for i, (t, b) in enumerate(boxes):
        bx = x + i * (bw + gap)
        xs.append(bx)
        rect(sl, bx, y, bw, h, (fills[i] if fills else CARD), line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.07)
        text(sl, t, bx + 0.1, y + 0.08, bw - 0.2, 0.5, title_size or size + 1, True, NAVY)
        text(sl, b, bx + 0.1, y + 0.62, bw - 0.2, h - 0.65, size, False, INK)
        if i < n - 1:
            a = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + bw + 0.03), Inches(y + h / 2 - 0.13), Inches(gap - 0.06), Inches(0.26))
            a.fill.solid()
            a.fill.fore_color.rgb = TEAL
            a.line.fill.background()
    return xs


# ------------------------------------------------------------------------------------------------------ slide layouts
def img_slide(kicker, title, img, caption=None, h=4.55, notes_txt=None):
    sl = content_slide(kicker, title)
    ch = h if caption else 5.4
    picture(sl, img, 0.6, 1.45, 12.1, ch)
    if caption:
        callout(sl, caption, 0.6, 1.45 + ch + 0.12, 12.1, 0.75, size=12.5)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def story_slide(kicker, title, img, points, img_w=8.3, size=13.5, notes_txt=None, takeaway=None):
    """Screenshot panel on the left, 'what you are looking at' bullets on the right, optional takeaway bar."""
    sl = content_slide(kicker, title)
    ah = 4.95 if takeaway else 5.45
    px, py, pw, ph = picture(sl, img, 0.6, 1.45, img_w, ah)
    x2 = 0.6 + img_w + 0.3
    bullets(sl, points, x2, 1.5, 13.333 - x2 - 0.6, ah, size=size, gap=8)
    if takeaway:
        callout(sl, takeaway, 0.6, 6.5, 12.1, 0.5, size=12)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def table_slide(kicker, title, rows, col_w, size=11, row_h=None, caption=None, align=None, highlight=None, y=1.5, bold_first=True):
    sl = content_slide(kicker, title)
    avail = (5.3 if not caption else 4.55) - (y - 1.5)
    rh = min(row_h or 0.42, avail / len(rows))
    table(sl, rows, 0.6, y, 12.1, col_w, row_h=rh, size=size, align=align, highlight=highlight, bold_first_col=bold_first)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    return sl


def bullet_slide(kicker, title, items, size=16, notes_txt=None, callout_txt=None):
    sl = content_slide(kicker, title)
    bullets(sl, items, 0.7, 1.55, 11.9, 4.6 if callout_txt else 5.3, size=size)
    if callout_txt:
        callout(sl, callout_txt, 0.6, 6.15, 12.1, 0.75, size=13)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def glossary_slides(kicker, title, rows, per=8):
    n = (len(rows) + per - 1) // per
    for i in range(0, len(rows), per):
        sl = content_slide(kicker, f"{title} ({i // per + 1}/{n})")
        table(sl, [["Term", "Abbr.", "Meaning", "High-level definition"]] + [list(r) for r in rows[i:i + per]], 0.6, 1.45, 12.1,
              [2.3, 0.8, 2.7, 6.3], row_h=0.58, size=10, align=[L_, CTR, L_, L_], bold_first_col=True)


def pct(v, nd=2):
    return f"{v * 100:.{nd}f}%"
