"""Build the end-to-end deck (python-pptx, native charts and tables), export a PDF copy through PowerPoint and optionally run the layout QA.

    python presentation/build_presentation.py [--no-pdf] [--png-dir DIR] [--qa]
    python presentation/build_presentation.py --only b        # build one part (a | b | c | d) into a scratch deck for checking

Reads  outputs/results_summary.json, data/email_sends.parquet, outputs/plots/*, outputs/screenshots/*, presentation/assets/*
Writes presentation/Visual_Subject_Framing_End_to_End.pptx (+ .pdf)

Part ownership:  a = front matter + sections 1-2   b = section 3   c = sections 4-5   d = sections 6-9
Each part module exposes `build()`; sec_a.build() returns the table-of-contents table so page numbers can be filled once every part exists.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from ctx import ALL_SEC  # noqa: E402
from deck_lib import SECTIONS, prs  # noqa: E402

NAME = "Visual_Subject_Framing_End_to_End"
OUT = HERE / f"{NAME}.pptx"


def build(only: str | None = None) -> None:
    toc = None
    for key in ("a", "b", "c", "d"):
        if only in (None, key):
            mod = __import__(f"sec_{key}")
            r = mod.build()
            if key == "a":
                toc = r
    if only is None and toc is not None:
        for i, n in enumerate(ALL_SEC, 1):
            toc.cell(i, 2).text_frame.paragraphs[0].runs[0].text = str(SECTIONS[n])


def export(pptx: Path, png_dir: str | None = None) -> None:
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "export_pdf.ps1"), "-Pptx", str(pptx), "-Pdf", str(pptx.with_suffix(".pdf"))]
    if png_dir:
        cmd += ["-PngDir", png_dir]
    subprocess.run(cmd, check=True)


def qa(pptx: Path) -> int:
    """Layout QA through PowerPoint COM: real rendered table heights and text-bound heights, overflow past the footer and table overlaps."""
    csv = pptx.with_suffix(".qa.csv")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "qa_layout.ps1"), "-Pptx", str(pptx), "-Out", str(csv)], check=True)
    rows = [ln.split("|", 3) for ln in csv.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    for r in rows:
        print(f"  slide {r[0]:>3}  {r[1]:<16} {r[2]:<28} {r[3]}")
    print(f"layout QA: {len(rows)} issue(s) in {pptx.name}")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--png-dir", default=None)
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--only", choices=["a", "b", "c", "d"], default=None)
    a = ap.parse_args()
    out = OUT if a.only is None else HERE / f"_scratch_{a.only}.pptx"
    t0 = time.time()
    build(a.only)
    prs.save(out)
    print(f"{len(prs.slides)} slides -> {out.name} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    if a.qa:
        qa(out)
    if not a.no_pdf and a.only is None:
        export(out, a.png_dir)
        print("pdf:", out.with_suffix(".pdf").name, f"{out.with_suffix('.pdf').stat().st_size / 1e6:.1f} MB")
