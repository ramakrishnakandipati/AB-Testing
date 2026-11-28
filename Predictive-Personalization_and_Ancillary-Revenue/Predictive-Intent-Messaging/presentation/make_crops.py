"""Crop the Streamlit / Swagger screenshots into slide-sized story panels (presentation/assets/)."""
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
            segs.append((int(s), int(p)))
            s = y
        p = y
    segs.append((int(s), int(p)))
    return [g for g in segs if g[1] - g[0] > min_h]


def save(name: str, im: Image.Image, box: tuple[int, int, int, int]) -> None:
    box = (box[0], max(0, box[1]), box[2], min(box[3], im.height))
    im.crop(box).convert("RGB").save(OUT / f"{name}.png")
    print(name, box, flush=True)


if __name__ == "__main__":
    A = Image.open(SRC / "07b_streamlit_flow_a_journeys.png")
    for i, (a, b) in enumerate(cards(A), 1):
        save(f"story_journey_{i}", A, (70, a - 4, 1370, b + 4))
        save(f"story_journey_{i}_strip", A, (70, a - 4, 1370, a + 150))      # header + 9-stage flow strip
    B = Image.open(SRC / "07c_streamlit_flow_b_pipeline.png")
    cb = cards(B, min_h=600)
    for i, (a, b) in enumerate(cb, 1):
        save(f"story_scenario_{i}", B, (70, a - 4, 1370, a + 150))
        save(f"story_scenario_{i}_table", B, (70, a + 150, 1370, b + 4))
    save("story_scorecard", B, (70, cb[-1][1] + 20, 1370, B.height))
    O = Image.open(SRC / "07a_streamlit_flow_overview.png")
    save("story_flow_overview", O, (60, 0, 1380, O.height))
    for src, name in [("02_streamlit_dual_brand_executive_readout", "exec"), ("03_streamlit_predictive_intent_simulator", "sim1"),
                      ("03b_simulator_preset_2", "sim2"), ("03c_simulator_preset_3", "sim3"), ("03d_simulator_preset_4", "sim4"),
                      ("04_streamlit_propensity_calibration_adr", "calib"), ("05_streamlit_causal_qini_bandit_benchmarks", "causal"),
                      ("06_streamlit_statistics_deep_dive", "stats")]:
        im = Image.open(SRC / f"{src}.png")
        save(f"story_{name}", im, (60, 90, 1380, im.height))
    sw = Image.open(SRC / "01_fastapi_swagger_docs.png")
    save("story_swagger", sw, (0, 0, sw.width, 1800))
