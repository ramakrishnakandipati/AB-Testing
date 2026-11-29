"""Crop the Streamlit / Swagger screenshots into slide-sized story panels (presentation/assets/).

    python presentation/make_crops.py

The end-to-end flow tab is cut into one panel per journey / cohort pipeline, plus the Swagger responses; the other dashboard tabs are captured
at element boundaries by capture_panels.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, OUT = ROOT / "outputs" / "screenshots", HERE / "assets"
OUT.mkdir(exist_ok=True)


def cards(img: Image.Image, x: int = 80, min_h: int = 200) -> list[tuple[int, int]]:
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
    n = 0
    # ---- end-to-end flow tab ------------------------------------------------------------------------------------
    A = Image.open(SRC / "08b_streamlit_flow_a_journeys.png")
    for i, (a, b) in enumerate(cards(A, min_h=100), 1):
        save(f"story_journey_{i}", A, (70, a - 4, 1370, b + 4))
        save(f"story_journey_{i}_strip", A, (70, a - 4, 1370, a + 266))               # title + the two-row flow diagram
        save(f"story_journey_{i}_table", A, (70, a + 285, 1370, b + 4))
        n += 3
    scen = []
    for f in ("08c_streamlit_flow_b_hotel_wailea", "08d_streamlit_flow_b_revinate_scorecard"):
        im = Image.open(SRC / f"{f}.png")
        cs = [c for c in cards(im, min_h=600)]
        for a, b in cs:
            scen.append((im, a, b))
        if f.startswith("08d"):
            sc = [c for c in cards(im, min_h=100) if c[1] - c[0] < 600][-1]
            save("story_scorecard", im, (70, sc[0] - 70, 1370, im.height))
    for i, (im, a, b) in enumerate(scen, 1):
        save(f"story_scenario_{i}", im, (70, a - 4, 1370, b + 4))
        save(f"story_scenario_{i}_strip", im, (70, a - 4, 1370, a + 286))
        n += 2
    O = Image.open(SRC / "08a_streamlit_flow_overview.png")
    save("story_flow_overview", O, (60, 0, 1380, O.height))
    c = cards(O, min_h=100)
    save("story_flow_overall_metrics", O, (60, 0, 1380, c[0][1] + 20))
    save("story_flow_stage_metrics", O, (60, c[0][1] + 20, 1380, O.height))
    for src, name in [("01_fastapi_swagger_overview", "swagger"), ("01b_swagger_analyze_campaign", "swagger_analyze"), ("01c_swagger_assign_microsegment", "swagger_assign"),
                      ("01d_swagger_predict_uplift", "swagger_uplift")]:
        im = Image.open(SRC / f"{src}.png")
        save(name, im, (0, 0, im.width, min(im.height, 1700)))
    print("crops written:", len(list(OUT.glob("*.png"))), "files in", OUT)


if __name__ == "__main__":
    main()
