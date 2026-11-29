"""Shared inputs for the deck builder: results, data, flow traces and small formatting helpers."""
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

PLOTS, ASSETS, SHOTS = ROOT / "outputs" / "plots", HERE / "assets", ROOT / "outputs" / "screenshots"
S = json.loads((ROOT / "outputs" / "results_summary.json").read_text(encoding="utf-8"))
DF = pd.read_parquet(ROOT / "data" / "crm_sends.parquet")
PANELS = json.loads((ASSETS / "panels.json").read_text(encoding="utf-8"))
TR = [FL.trace_scenario(n, c, DF, S) for n, c in FL.SCENARIOS.items()]
JOURNEYS = [(lbl, row, FL.journey_steps(DF, row, S)) for lbl, row in FL.pick_journeys(DF, S)]

W, R = D.WAILEA, D.REVINATE
BL = D.TIER_SHORT
TIERS = (R, W)                                   # Revinate first, as in the README
CFG = S["config"]
CAP = S["cap"]
ARMS = S["arms"]
F, V, SQ, MT = (S["frequentist_tests"]["tiers"], S["variance_reduction"]["tiers"], S["sequential"]["tiers"], S["multiple_testing"]["tiers"])
BAY, HIER, BD, SG = S["bayesian"]["tiers"], S["bayesian_hierarchical"]["tiers"], S["bandits"]["tiers"], S["segmentation"]["tiers"]
ML, DM, DU, FP = S["meta_learners"]["tiers"], S["dml_forests"]["tiers"], S["deep_uplift"]["tiers"], S["fatigue_policy"]["tiers"]
SV, TM = S["survival"], S["timings_s"]
PK = {W: "repeat_rate", R: "conversion_rate"}     # primary-metric key inside frequentist_tests
PRIM_NAME = {W: "Repeat-guest rate", R: "Email conversion"}

ALL_SEC = ["Executive summary & business context", "High-level end-to-end documentation", "Data & simulation design", "Overall experiment metrics",
           "Flow-level metrics: the stage scoreboard", "Stage-level metrics & models", "Model comparison across the flow",
           "Scenario story: the Streamlit walk-through", "Decision, risks & next steps", "Appendix", "Glossary & abbreviations"]

# one record per uplift model per tier: (label, family, metrics dict)
UPLIFT_LABEL = {"s_xgb": "S-learner (XGBoost GPU)", "t_xgb": "T-learner (XGBoost GPU)", "x_xgb": "X-learner (XGBoost GPU)", "r_xgb": "R-learner (XGBoost GPU)",
                "t_cat": "T-learner (CatBoost GPU)", "t_lgbm": "T-learner (LightGBM)", "x_lgbm": "X-learner (LightGBM)",
                "dml_linear": "LinearDML (EconML)", "dml_forest": "CausalForestDML (EconML)", "tarnet": "TARNet (PyTorch CUDA)", "dragonnet": "DragonNet (PyTorch CUDA)"}
UPLIFT_FAMILY = {k: ("Meta-learner" if k[:2] in ("s_", "t_", "x_", "r_") else ("DML" if k.startswith("dml") else "Deep uplift")) for k in UPLIFT_LABEL}


def uplift_models(t: str) -> dict:
    m = dict(ML[t]["learners"])
    m.update({k: v for k, v in DM[t].items() if k in ("dml_linear", "dml_forest")})
    m.update(DU[t])
    return m


def pc(x, d=2):
    return f"{100 * x:.{d}f}%"


def pval(x):
    return "<1e-100" if (x == 0 or x < 1e-100) else f"{x:.0e}"


def x2(a):
    return f"{a:.2f}x"


def short(s, n):
    return s if len(s) <= n else s[:n - 1] + "…"
