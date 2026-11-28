"""Crop the tall Streamlit screenshots into slide-sized story panels (presentation/assets/)."""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "outputs" / "screenshots", Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)

# name -> (screenshot, (left, top, right, bottom)) in original pixels
CROPS = {
    "story_overview": ("streamlit_overview", (60, 230, 1380, 1500)),
    "story_flow_metrics": ("streamlit_flow", (60, 290, 1380, 790)),
    "story_journey_1": ("streamlit_flow", (70, 860, 1370, 1325)),
    "story_journey_2": ("streamlit_flow", (70, 1335, 1370, 1800)),
    "story_journey_3": ("streamlit_flow", (70, 1811, 1370, 2275)),
    "story_journey_4": ("streamlit_flow", (70, 2286, 1370, 2750)),
    "story_scenario_1": ("streamlit_flow", (70, 2823, 1370, 3307)),
    "story_scenario_2": ("streamlit_flow", (70, 3318, 1370, 3802)),
    "story_scenario_3": ("streamlit_flow", (70, 3813, 1370, 4297)),
    "story_scorecard": ("streamlit_flow", (70, 4330, 1370, 4614)),
    "story_frequentist": ("streamlit_frequentist", (60, 230, 1380, 1500)),
    "story_bayes_survival": ("streamlit_bayes_survival", (60, 230, 1380, 1500)),
    "story_causal": ("streamlit_causal", (60, 230, 1380, 1650)),
    "story_bandit": ("streamlit_bandit", (60, 230, 1380, 1270)),
    "story_live": ("streamlit_live", (60, 230, 1380, 1298)),
}

if __name__ == "__main__":
    for name, (src, box) in CROPS.items():
        im = Image.open(SRC / f"{src}.png").convert("RGB")
        box = (box[0], box[1], box[2], min(box[3], im.height))
        im.crop(box).save(OUT / f"{name}.png")
        print(name, box)
