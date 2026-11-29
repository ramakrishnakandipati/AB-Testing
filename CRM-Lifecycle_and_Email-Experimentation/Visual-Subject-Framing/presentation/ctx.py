"""Shared context for every deck section: paths, the benchmark results, the dataset, the config and the flow traces.

Every number quoted in the deck must come from here (results_summary.json = S, the parquet = DF, the flow module = traces(), the config = CFG),
never typed in.  Section modules do `from ctx import *`.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from src import domain as D  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.gpu_backend import load_config  # noqa: E402

PLOTS = ROOT / "outputs" / "plots"
SHOTS = ROOT / "outputs" / "screenshots"
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)

CFG = load_config()
S: dict = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
OV = S["overview"]
CELLS = {r["cell"]: r for r in OV["cell_table"]}                      # per-cell funnel metrics (pooled)
DF = pd.read_parquet(ROOT / "data" / "email_sends.parquet")

# section titles in deck order (the dividers must use exactly these strings; sec_a builds the table of contents from them)
ALL_SEC = [
    "1  Programme & Documentation Overview",
    "2  Data, Design & Calibration",
    "3  The Six-Stage Pipeline, Stage by Stage",
    "4  Model Comparison Across the Flow",
    "5  Metrics: Overall, Flow-level and Stage-level",
    "6  Scenario Story: Streamlit Walk-through",
    "7  Decision, Risks & Next Steps",
    "8  Appendix",
    "9  Glossary & Abbreviations",
]


@lru_cache(maxsize=1)
def traces() -> dict:
    """Flow traces from src/flow.py (CPU only): journeys A (8), scenarios B (8), global and stage metric tables."""
    from src import flow as FL
    return {"journeys": [{"label": lab, "steps": FL.journey_steps(FL._df(), row, S)} for lab, row in FL.pick_journeys(FL._df())],
            "scenarios": FL.all_scenarios(), "global": FL.global_metrics(S), "stages": FL.stage_metrics(S)}


def pc(x, d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def usd(x, d: int = 2) -> str:
    return "n/a" if x is None else (f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}")


def pp(x, d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:+.{d}f} pp"
