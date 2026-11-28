"""Crop the Streamlit screenshots into slide-sized story panels (presentation/assets/)."""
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
    print(name, box, flush=True)


if __name__ == "__main__":
    A = Image.open(SRC / "streamlit_flow_a_journeys.png")
    for i, (a, b) in enumerate(cards(A), 1):
        save(f"story_journey_{i}", A, (70, a - 4, 1370, b + 4))
    B = Image.open(SRC / "streamlit_flow_b_pipeline.png")
    cb = cards(B, min_h=600)
    for i, (a, b) in enumerate(cb, 1):
        save(f"story_scenario_{i}", B, (70, a - 4, 1370, a + 150))      # header + 9-stage flow strip
    last = cb[-1][1]
    save("story_scorecard", B, (70, last + 20, 1370, B.height))
    save("story_flow_overview", Image.open(SRC / "streamlit_flow_overview.png"), (60, 0, 1380, Image.open(SRC / "streamlit_flow_overview.png").height))
    for name in ("overview", "funnel", "frequentist", "variance", "sequential", "bayesian", "audience", "bandits", "causal", "simulator",
                 "simulator_member", "simulator_abandoner", "simulator_surething"):
        im = Image.open(SRC / f"streamlit_{name}.png")
        save(f"story_{name}", im, (60, 90, 1380, im.height))
    for name in ("simulator", "simulator_member", "simulator_abandoner", "simulator_surething"):
        im = Image.open(SRC / f"streamlit_{name}.png")
        save(f"story_simpanel_{name}", im, (60, 760, 1380, im.height))
    for name in ("funnel", "frequentist", "bayesian", "causal"):
        im = Image.open(SRC / f"streamlit_{name}.png")
        save(f"story_tour_{name}", im, (60, 90, 1380, 90 + 600))
    for name in ("trigger_browser", "trigger_gold_member", "trigger_abandoner", "predict_uplift", "analyze_experiment", "health"):
        im = Image.open(SRC / f"api_{name}.png")
        save(f"story_api_{name}", im, (0, 0, im.width, im.height))
