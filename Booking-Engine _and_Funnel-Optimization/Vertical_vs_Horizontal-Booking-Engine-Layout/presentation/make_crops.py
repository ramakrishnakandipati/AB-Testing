"""Crop the tall Streamlit screenshots into slide-sized story panels (presentation/assets/)."""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "output" / "screenshots", Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)

# name -> (screenshot, (left, top, right, bottom)) in original pixels
CROPS = {
    "story_overview": ("streamlit_overview", (60, 230, 1380, 1000)),
    "story_flow_top": ("streamlit_flow", (60, 330, 1380, 960)),
    "story_flow_s123": ("streamlit_flow", (60, 960, 1380, 1740)),
    "story_flow_s456": ("streamlit_flow", (60, 1740, 1380, 2655)),
    "story_flow_scorecard": ("streamlit_flow", (60, 2660, 1380, 3220)),
    "story_stats": ("streamlit_stats", (60, 230, 1380, 1500)),
    "story_causal": ("streamlit_causal", (60, 230, 1380, 1500)),
    "story_live": ("streamlit_live", (60, 230, 1380, 1250)),
}

if __name__ == "__main__":
    for name, (src, box) in CROPS.items():
        im = Image.open(SRC / f"{src}.png").convert("RGB")
        box = (box[0], box[1], box[2], min(box[3], im.height))
        im.crop(box).save(OUT / f"{name}.png")
        print(name, box)
