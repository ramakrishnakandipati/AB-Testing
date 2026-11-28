"""Shared inference layer used by the FastAPI service and the Streamlit app."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.generator import DEVICES, SEGMENTS, SOURCES, encode_features
from src.utils.logger import ROOT

DEFAULTS = dict(device_type="mobile", traffic_source="organic", traveler_segment="couple", lead_time_days=45,
                length_of_stay=3, is_returning_guest=0, is_international=0, page_load_ms=1800,
                pre_session_pageviews=3, seasonality_index=1.0, browser_viewport_width=390)

# one-click scenarios shared by Streamlit & docs
SCENARIOS = {
    "Mobile family, peak season": dict(device_type="mobile", traffic_source="metasearch", traveler_segment="family_multi_room",
                                       lead_time_days=75, length_of_stay=7, is_returning_guest=0, is_international=1,
                                       page_load_ms=2600, pre_session_pageviews=2, seasonality_index=1.45, browser_viewport_width=390),
    "International group on tablet": dict(device_type="tablet", traffic_source="paid_search", traveler_segment="group",
                                          lead_time_days=120, length_of_stay=5, is_returning_guest=0, is_international=1,
                                          page_load_ms=2100, pre_session_pageviews=4, seasonality_index=1.3, browser_viewport_width=820),
    "Couple weekend, organic desktop": dict(device_type="desktop", traffic_source="organic", traveler_segment="couple",
                                            lead_time_days=21, length_of_stay=2, is_returning_guest=0, is_international=0,
                                            page_load_ms=1200, pre_session_pageviews=3, seasonality_index=1.0, browser_viewport_width=1500),
    "Returning desktop corporate booker": dict(device_type="desktop", traffic_source="direct", traveler_segment="solo_business",
                                               lead_time_days=7, length_of_stay=1, is_returning_guest=1, is_international=0,
                                               page_load_ms=900, pre_session_pageviews=6, seasonality_index=0.8, browser_viewport_width=1680),
}


def to_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{**DEFAULTS, **r} for r in records])
    bad = {"device_type": set(df.device_type) - set(DEVICES), "traffic_source": set(df.traffic_source) - set(SOURCES),
           "traveler_segment": set(df.traveler_segment) - set(SEGMENTS)}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise ValueError(f"unknown categorical values: {bad}")
    return df


class Predictor:
    def __init__(self, model_dir: str | Path | None = None, metrics_dir: str | Path | None = None):
        self.model_dir = Path(model_dir or ROOT / "output" / "models")
        self.metrics_dir = Path(metrics_dir or ROOT / "output" / "metrics")
        self.models: dict = {}
        self.family: dict = {}
        self.outcome = None
        self.manifest = None
        self.summary = None
        self.load()

    @property
    def ready(self) -> bool:
        return bool(self.models)

    def load(self):
        mf = self.model_dir / "manifest.json"
        if not mf.exists():
            return
        self.manifest = json.loads(mf.read_text())
        from src.models.deep_uplift import DeepUplift
        for name, meta in self.manifest["models"].items():
            p = self.model_dir / meta["file"]
            self.models[name] = DeepUplift.load(p) if meta["kind"] == "torch" else joblib.load(p)
            self.family[name] = meta["family"]
        self.outcome = joblib.load(self.model_dir / self.manifest["outcome_models"])
        sp = self.metrics_dir / "evaluation_summary.json"
        if sp.exists():
            self.summary = json.loads(sp.read_text())

    def cate(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = encode_features(df).values.astype(np.float32)
        return {n: np.asarray(m.predict(X), float) for n, m in self.models.items()}

    def predict_uplift(self, records: list[dict]) -> list[dict]:
        df = to_frame(records)
        per = self.cate(df)
        mat = np.vstack(list(per.values()))
        out = []
        for i in range(len(df)):
            out.append(dict(
                cate_by_model={n: float(v[i]) for n, v in per.items()},
                consensus_cate_mean=float(mat[:, i].mean()), consensus_cate_median=float(np.median(mat[:, i])),
                model_agreement_positive=float((mat[:, i] > 0).mean())))
        return out

    def recommend(self, records: list[dict], threshold: float = 0.0) -> list[dict]:
        t0 = time.perf_counter()
        df = to_frame(records)
        X = encode_features(df).values.astype(np.float32)
        per = {n: np.asarray(m.predict(X), float) for n, m in self.models.items()}
        cons = np.mean(list(per.values()), axis=0)
        mu0 = self.outcome["mu0"].predict(X)
        dragon = self.models.get("DragonNet")
        base = np.mean([mu0] + ([dragon.predict_outcomes(X)[0]] if dragon is not None else []), axis=0)
        p_h = np.clip(base, 1e-5, 0.5)
        p_v = np.clip(p_h + cons, 1e-5, 0.5)
        value = np.maximum(self.outcome["value"].predict(X), 0.0)
        latency = (time.perf_counter() - t0) * 1000
        out = []
        for i in range(len(df)):
            out.append(dict(
                recommended_layout="vertical_step_by_step" if cons[i] > threshold else "horizontal_bar",
                p_conversion_horizontal=float(p_h[i]), p_conversion_vertical=float(p_v[i]),
                consensus_cate=float(cons[i]), expected_booking_value_usd=float(value[i]),
                incremental_revenue_per_1k_sessions_usd=float(1000 * cons[i] * value[i]),
                latency_ms=latency / len(df)))
        return out
