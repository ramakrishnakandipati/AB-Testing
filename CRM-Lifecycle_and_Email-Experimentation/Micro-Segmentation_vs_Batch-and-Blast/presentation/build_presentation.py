"""Build the end-to-end deck (python-pptx, native charts and tables) and export a PDF copy through PowerPoint.

    python presentation/capture_panels.py     # dashboard panels (needs the benchmark outputs)
    python presentation/make_crops.py         # story crops from outputs/screenshots
    python presentation/build_presentation.py [--no-pdf] [--png-dir DIR]

Reads  outputs/results_summary.json, data/crm_sends.parquet, outputs/plots/*, presentation/assets/*
Writes presentation/CRM_Micro_Segmentation_vs_Batch_and_Blast_End_to_End.pptx (+ .pdf)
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
import sec_a, sec_b, sec_c, sec_d  # noqa: E402,E401

NAME = "CRM_Micro_Segmentation_vs_Batch_and_Blast_End_to_End"
OUT = HERE / f"{NAME}.pptx"


def build() -> None:
    toc = sec_a.build_front()
    sec_a.build_s1()
    sec_a.build_s2()
    sec_a.build_s3()
    sec_a.build_s4()
    sec_a.build_s5()
    sec_b.divider6()
    sec_b.stage1()
    sec_b.stage2()
    sec_b.stage3()
    sec_b.stage4()
    sec_b.stage5()
    sec_b.stage6()
    sec_c.build_s7()
    sec_c.build_s8()
    sec_d.build_s9()
    sec_d.build_s10()
    sec_d.build_s11()
    for i, n in enumerate(ALL_SEC, 1):
        toc.cell(i, 2).text_frame.paragraphs[0].runs[0].text = str(SECTIONS[n])
    prs.save(OUT)


def export(png_dir: str | None = None) -> None:
    ps = HERE / "export_pdf.ps1"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), "-Pptx", str(OUT), "-Pdf", str(OUT.with_suffix(".pdf"))]
    if png_dir:
        cmd += ["-PngDir", png_dir]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--png-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    build()
    print(f"{len(prs.slides)} slides -> {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    if not a.no_pdf:
        export(a.png_dir)
        print("pdf:", OUT.with_suffix(".pdf").name, f"{OUT.with_suffix('.pdf').stat().st_size / 1e6:.1f} MB")
