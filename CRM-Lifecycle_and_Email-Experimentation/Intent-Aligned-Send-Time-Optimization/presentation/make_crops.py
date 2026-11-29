"""Crop the Streamlit / Swagger screenshots into slide-sized story panels (presentation/assets/).

    python presentation/make_crops.py

The End-to-End Flow tab (outputs/screenshots/08a-08g) is cut into one panel per email journey and per scenario pipeline, plus the overview,
the scorecard and the Swagger responses; the other dashboard tabs are captured at element boundaries by capture_panels.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, OUT = ROOT / "outputs" / "screenshots", HERE / "assets"
OUT.mkdir(exist_ok=True)
BORDER_X = 80                                   # x of the bordered containers' left edge in the 1440 px captures


def cards(img: Image.Image, x: int = BORDER_X, min_h: int = 200) -> list[tuple[int, int]]:
    """Vertical extents of bordered containers (rows where the left border column is non-white)."""
    a = np.array(img.convert("RGB")).astype(int)
    ys = np.where(np.abs(a[:, x, :] - 255).sum(1) > 20)[0]
    segs, s, p = [], ys[0], ys[0]
    for y in ys[1:]:
        if y != p + 1:
            segs.append((int(s), int(p)))
            s = y
        p = y
    segs.append((int(s), int(p)))
    return [g for g in segs if g[1] - g[0] > min_h]


def save(name: str, im: Image.Image, box: tuple[int, int, int, int]) -> None:
    box = (box[0], max(0, box[1]), box[2], min(box[3], im.height))
    im.crop(box).convert("RGB").save(OUT / f"{name}.png")


def main() -> None:
    # ---- Flow A: six email journeys (two per stream, one capture per stream) -------------------------------------------------
    n_j = 0
    for f in ("08b_streamlit_flow_a_leisure", "08c_streamlit_flow_a_fnb", "08d_streamlit_flow_a_trigger"):
        im = Image.open(SRC / f"{f}.png")
        for a, b in cards(im, min_h=400):
            n_j += 1
            save(f"story_journey_{n_j}", im, (70, a - 4, 1370, b + 4))                      # the whole container
            save(f"story_journey_{n_j}_strip", im, (70, a - 4, 1370, a + 272))              # title + the two-row flow diagram
            save(f"story_journey_{n_j}_table", im, (70, a + 282, 1370, b + 4))              # the step-by-step table
    # ---- Flow B: six scenario pipelines ---------------------------------------------------------------------------------------
    n_s = 0
    for f in ("08e_streamlit_flow_b_leisure", "08f_streamlit_flow_b_fnb", "08g_streamlit_flow_b_trigger_scorecard"):
        im = Image.open(SRC / f"{f}.png")
        cs = cards(im, min_h=1500)
        for a, b in cs:
            n_s += 1
            save(f"story_scenario_{n_s}", im, (70, a - 4, 1370, b + 4))
            save(f"story_scenario_{n_s}_strip", im, (70, a - 4, 1370, a + 448))             # title + the 13-stage flow diagram
        if f.startswith("08g"):
            save("story_scorecard", im, (70, cs[-1][1] + 20, 1370, im.height - 14))
    # ---- overview: overall metrics and the per-stage table ---------------------------------------------------------------------
    O = Image.open(SRC / "08a_streamlit_flow_overview.png")
    c = cards(O, min_h=300)
    save("story_flow_overview", O, (60, 0, 1380, O.height))
    save("story_flow_overall_metrics", O, (60, 0, 1380, c[0][1] + 20))
    save("story_flow_stage_metrics", O, (60, c[0][1] + 20, 1380, O.height))
    # ---- Swagger -----------------------------------------------------------------------------------------------------------------
    for src, name in [("01_fastapi_swagger_overview", "swagger"), ("01b_swagger_analyze_schedule", "swagger_analyze"), ("01c_swagger_optimize_send_time", "swagger_optimize"),
                      ("01d_swagger_predict_uplift", "swagger_uplift")]:
        im = Image.open(SRC / f"{src}.png")
        save(name, im, (0, 0, im.width, min(im.height, 1700)))
    print("crops:", n_j, "journeys,", n_s, "scenarios;", len(list(OUT.glob('story_*.png'))), "story files and", len(list(OUT.glob('swagger*.png'))), "swagger files in", OUT)


if __name__ == "__main__":
    main()
