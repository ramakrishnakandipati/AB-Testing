"""Crop the Streamlit screenshots into slide-sized story panels (presentation/assets/).

Cards in the flow screenshots are located by scanning the card's left border, so the crops follow the
dashboard if it is re-captured.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "outputs" / "screenshots", Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)


def cards(img: Image.Image, x: int = 80, min_h: int = 200) -> list[tuple[int, int]]:
    """Vertical extents of bordered containers (rows where the left border column is non-white)."""
    a = np.array(img.convert("RGB")).astype(int)
    ys = np.where(np.abs(a[:, x, :] - 255).sum(1) > 20)[0]
    segs, s, p = [], ys[0], ys[0]
    for y in ys[1:]:
        if y != p + 1:
            segs.append((int(s), int(p))); s = y
        p = y
    segs.append((int(s), int(p)))
    return [g for g in segs if g[1] - g[0] > min_h]


def save(name: str, im: Image.Image, box: tuple[int, int, int, int]) -> None:
    box = (box[0], max(0, box[1]), box[2], min(box[3], im.height))
    im.crop(box).convert("RGB").save(OUT / f"{name}.png")
    print(name, box)


if __name__ == "__main__":
    A = Image.open(SRC / "streamlit_flow_a_journeys.png")
    for i, (a, b) in enumerate(cards(A), 1):
        save(f"story_journey_{i}", A, (70, a - 4, 1370, b + 4))
    B = Image.open(SRC / "streamlit_flow_b_pipeline.png")
    cb = cards(B, min_h=600)
    for i, (a, b) in enumerate(cb, 1):
        save(f"story_scenario_{i}", B, (70, a - 4, 1370, a + 168))      # header + 7-stage flow strip
    save("story_scorecard", B, (70, cb[-1][1] + 20, 1370, B.height - 100))
    save("story_flow_overview", Image.open(SRC / "streamlit_flow_overview.png"), (60, 20, 1380, 888))
    for name, src, box in [("story_overview", "streamlit_overview", (60, 90, 1380, 1107)),
                           ("story_frequentist", "streamlit_frequentist", (60, 90, 1380, 1000)),
                           ("story_bayesian", "streamlit_bayesian", (60, 90, 1380, 1160)),
                           ("story_sequential", "streamlit_sequential", (60, 90, 1380, 923)),
                           ("story_bandits", "streamlit_bandits", (60, 90, 1380, 1180)),
                           ("story_causal", "streamlit_causal", (60, 90, 1380, 1070)),
                           ("story_live_rain", "streamlit_live", (60, 90, 1380, 913)),
                           ("story_live_sun", "streamlit_live_sunny", (60, 90, 1380, 913))]:
        save(name, Image.open(SRC / f"{src}.png"), box)
    for name, src in [("story_api_rain", "api_recommend_rain"), ("story_api_sun", "api_recommend_sun")]:
        save(name, Image.open(SRC / f"{src}.png"), (0, 0, 1010, 1180))
