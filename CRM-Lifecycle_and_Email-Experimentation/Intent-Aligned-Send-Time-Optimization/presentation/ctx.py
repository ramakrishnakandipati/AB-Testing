"""Shared inputs for the deck builder: results, data, flow traces and small formatting helpers.

Every number in the deck is read from `outputs/results_summary.json` (S), the dataset (DF) or the flow module's traces (TR, JOURNEYS) -
never typed in - so the deck always agrees with the README, the dashboard and the tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from src import domain as D  # noqa: E402
from src import flow as FL  # noqa: E402
from src.utils import metrics as M  # noqa: E402

PLOTS, ASSETS, SHOTS = ROOT / "outputs" / "plots", HERE / "assets", ROOT / "outputs" / "screenshots"
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
CFG_YAML = (ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8")
DF = pd.read_parquet(ROOT / "data" / "email_sends.parquet")
PANELS = json.loads((ASSETS / "panels.json").read_text(encoding="utf-8")) if (ASSETS / "panels.json").exists() else {}
TR = [FL.trace_scenario(n, c, DF, S) for n, c in FL.SCENARIOS.items()]                       # Flow B: 6 scenarios (2 per stream), 13 stages each
JOURNEYS = [(lbl, row, FL.journey_steps(DF, row, S)) for lbl, row in FL.pick_journeys(DF, S)]  # Flow A: 6 emails (2 per stream), 12 steps each

L, F, T = D.LEISURE, D.FNB, D.TRIGGER
STREAMS = [L, F, T]
SN = D.STREAM_SHORT                                   # {"Leisure_Stay_Offer": "Leisure Stay Offers", "FnB_Spa_Local_Offer": "F&B and Spa", "Booking_Recovery_Trigger": "Booking-Recovery Trigger"}
PEAK_LABEL = {L: "Wednesday window", F: "Tuesday + Wednesday window", T: "trigger within 1 hour (15 + 60 min)"}
PEAK_SHORT = {L: "Wednesday", F: "Tue + Wed", T: "Trigger <= 1h"}
ARMS = S["arms"]                                      # per stream: control / peak / treated_all cell stats, lift, multiplier, unsub reductions, srm
CAL = S["calibration"]
CLAIMS = S["claims_check"]
INC = S["incremental_value"]
TIMINGS = S["timings_s"]
CFG = S["config"]
TOTAL_INC = sum(v["total_incremental_revenue_usd"] for v in INC.values())

# stage results (see README for the shape of each)
TC, SW = S["temporal_clusters"], S["send_window_scorer"]
FQ, VR, SQ, MT = S["frequentist_tests"], S["variance_reduction"], S["sequential"], S["multiple_testing"]
BZ, HB = S["bayesian"], S["bayesian_hierarchical"]
BD, SV = S["bandits"], S["survival"]
ML, DM, DU, FP, SERV = S["meta_learners"], S["dml_forests"], S["deep_uplift"], S["fatigue_policy"], S["serving"]

ALL_SEC = ["Executive summary & business context", "High-level end-to-end documentation", "Data & simulation design", "Overall experiment metrics",
           "Flow-level metrics: the stage scoreboard", "Stage-level metrics & models", "Model comparison across the flow",
           "Scenario story: the Streamlit walk-through", "Decision, risks & next steps", "Appendix", "Glossary & abbreviations"]

# deck-wide colour roles beyond deck_lib's: one colour per email stream
from deck_lib import AMBER, BLUE, ORANGE, PURPLE, TEAL  # noqa: E402

STREAM_COLOR = {L: TEAL, F: PURPLE, T: AMBER}
ALIGNED, BATCH = BLUE, ORANGE

# every uplift model: label, family
UPLIFT_LABEL = {"linear_s": "Ridge S-learner", "s_xgb": "S-learner (XGBoost GPU)", "t_xgb": "T-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)",
                "r_xgb": "R-learner (XGBoost GPU)", "t_cat": "T-learner (CatBoost GPU)", "t_lgbm": "T-learner (LightGBM)", "x_lgbm": "X-learner (LightGBM)",
                "dml_linear": "LinearDML (EconML)", "dml_forest": "CausalForestDML (EconML)", "tarnet": "TARNet (PyTorch CUDA)", "dragonnet": "DragonNet (PyTorch CUDA)"}
UPLIFT_FAMILY = {k: ("Baseline" if k == "linear_s" else "Meta-learner" if k[:2] in ("s_", "t_", "x_", "r_") else "DML" if k.startswith("dml") else "Deep uplift") for k in UPLIFT_LABEL}
BANDIT_LABEL = {"random_eligible": "Random eligible", "thursday_batch": "Thursday 10:00 batch", "wednesday_for_all": "Best fixed window (hindsight)", "linucb": "LinUCB",
                "linear_ts": "Linear Thompson", "linucb_shared": "LinUCB (shared)", "linear_ts_shared": "Linear Thompson (shared)", "neural_ts": "Neural bandit (MC-dropout)", "oracle": "Oracle"}


def uplift_blocks() -> dict:
    """{model: {'pooled': metrics, stream: metrics}} for every CATE model (meta-learners, DML, deep nets)."""
    out = {k: {"pooled": v["pooled"], **v["streams"]} for k, v in ML["learners"].items()}
    for grp in (DM, DU):
        for k, v in grp["models"].items():
            out[k] = {"pooled": v["pooled"], **v["streams"]}
    return out


def pc(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def usd(x, d=2):
    return "n/a" if x is None else (f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}")


def pval(x):
    return "<1e-100" if (x == 0 or x < 1e-100) else f"{x:.0e}"


def x2(a):
    return f"{a:.2f}x"


def short(s, n):
    return s if len(s) <= n else s[:n - 1] + "…"
