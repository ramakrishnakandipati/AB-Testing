"""Build the end-to-end deck (python-pptx, native charts and tables), export a PDF copy through PowerPoint and optionally run the layout QA.

    python presentation/capture_panels.py     # dashboard panels (needs the benchmark outputs)
    python presentation/make_crops.py         # story crops from outputs/screenshots
    python presentation/build_presentation.py [--no-pdf] [--png-dir DIR] [--qa]
    python presentation/build_presentation.py --only b        # build one part (a | b | c | d) into a scratch deck for checking

Reads  outputs/results_summary.json, data/email_sends.parquet, outputs/plots/*, outputs/screenshots/*, presentation/assets/*
Writes presentation/HMA_Intent_Aligned_STO_End_to_End.pptx (+ .pdf)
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

NAME = "HMA_Intent_Aligned_STO_End_to_End"
OUT = HERE / f"{NAME}.pptx"


def build(only: str | None = None) -> None:
    if only in (None, "a"):
        import sec_a
        toc = sec_a.build_front()
        sec_a.build_s1()
        sec_a.build_s2()
        sec_a.build_s3()
        sec_a.build_s4()
        sec_a.build_s5()
    if only in (None, "b"):
        import sec_b
        sec_b.divider6()
        sec_b.stage1()
        sec_b.stage2()
        sec_b.stage3()
        sec_b.stage4()
        sec_b.stage5()
        sec_b.stage6()
    if only in (None, "c"):
        import sec_c
        sec_c.build_s7()
        sec_c.build_s8()
    if only in (None, "d"):
        import sec_d
        sec_d.build_s9()
        sec_d.build_s10()
        sec_d.build_s11()
    if only is None:
        for i, n in enumerate(ALL_SEC, 1):
            toc.cell(i, 2).text_frame.paragraphs[0].runs[0].text = str(SECTIONS[n])


def export(pptx: Path, png_dir: str | None = None) -> None:
    ps = HERE / "export_pdf.ps1"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), "-Pptx", str(pptx), "-Pdf", str(pptx.with_suffix(".pdf"))]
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
