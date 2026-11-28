"""Checkout add-on simulation environment shared by the bandits and the ranker.

Re-uses the generator's calibrated response surface (attach logit, spend, refund) so that policies can be
evaluated by their *expected* net revenue per checkout:  E[r] = P(att) * (spend * (1 - P(ref)) - lambda * P(ref)).
The engine sees only the systematic fit (weather x segment x property affinity); idiosyncratic taste is hidden.
"""
from __future__ import annotations

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import domain as D
from src.utils.gpu_backend import get_device, load_config

ROOT = Path(__file__).resolve().parents[1]
CAL_PATH = ROOT / "data" / "calibration.json"
BUNDLES = np.array(list(itertools.combinations(range(D.N_ITEMS), 3)), dtype=np.int64)     # 56 candidate slates
N_BUNDLES = len(BUNDLES)
MULTIHOT = np.zeros((N_BUNDLES, D.N_ITEMS), dtype=np.float32)
for _i, _b in enumerate(BUNDLES):
    MULTIHOT[_i, _b] = 1.0
STATIC_BUNDLE_IDX = int(np.where((BUNDLES == np.sort(D.STATIC_MENU)).all(1))[0][0])
CTX_DIM = 24


@lru_cache(maxsize=1)
def calibration() -> dict:
    return json.loads(CAL_PATH.read_text())


def context_features(df: pd.DataFrame) -> np.ndarray:
    """[n, 24] fixed-scale encoding: weather(5) + property(5) + segment(5) + 8 numeric + bias."""
    cal = calibration()
    cols = [(df.forecast_condition == c).to_numpy(np.float32) for c in D.CONDITIONS]
    cols += [(df.property_type == c).to_numpy(np.float32) for c in D.PROPERTIES]
    cols += [(df.guest_segment == c).to_numpy(np.float32) for c in D.SEGMENTS]
    hz = (np.log1p(df.historical_ancillary_spend_usd.to_numpy()) - cal["hist_log_mean"]) / cal["hist_log_std"]
    cols += [(df.length_of_stay_nights.to_numpy() - 1) / 9.0, (np.log(df.base_room_cart_usd.to_numpy()) - 5.5) / 0.3,
             df.lead_time_days.to_numpy() / 45.0, hz, df.pre_checkout_browse_score.to_numpy() * 2 - 1,
             df.precipitation_prob.to_numpy(), (df.temp_high_f.to_numpy() - 60) / 30.0, df.uv_index.to_numpy() / 11 - 0.5]
    cols.append(np.ones(len(df), dtype=np.float32))
    return np.column_stack(cols).astype(np.float32)


class CheckoutEnv:
    """Replays logged session contexts and returns calibrated expected / sampled rewards for any 3-item slate."""

    def __init__(self, df: pd.DataFrame, seed: int = 0):
        cfg, cal = load_config(), calibration()
        self.dev = get_device()
        self.cal, self.lam = cal, float(cfg["ranking"]["refund_penalty_usd"])
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), device=self.dev, dtype=dt)   # noqa: E731
        self.df = df.reset_index(drop=True)
        cond = t(self.df.forecast_condition.map({c: i for i, c in enumerate(D.CONDITIONS)}), torch.long)
        prop = t(self.df.property_type.map({c: i for i, c in enumerate(D.PROPERTIES)}), torch.long)
        seg = t(self.df.guest_segment.map({c: i for i, c in enumerate(D.SEGMENTS)}), torch.long)
        lead = t(self.df.lead_time_days, torch.float32)
        self.cond, self.nights = cond, 1.0 + 0.03 * (t(self.df.length_of_stay_nights) - 1)
        self.sysfit = D.systematic_fit(cond, prop, seg, lead)
        hz = (torch.log1p(t(self.df.historical_ancillary_spend_usd)) - cal["hist_log_mean"]) / cal["hist_log_std"]
        self.cov = 0.8 * (t(self.df.pre_checkout_browse_score) - 0.5) * 2 + 0.25 * hz
        self.X = t(context_features(self.df))
        self.bundles = t(BUNDLES, torch.long)
        self.price, self.W = t(D.PRICES), t(D.W_AFF)
        self.s_avg = 0.5 * (cal["spend_scalar"]["control"] + cal["spend_scalar"]["treatment"])
        self.r_ref = 0.5 * (cal["refund_intercept"]["control"] + cal["refund_intercept"]["treatment"])
        self.g = torch.Generator(device=self.dev).manual_seed(seed)

    def _components(self, idx: torch.Tensor, slate: torch.Tensor):
        """slate: [n, k, 3] item ids for contexts idx [n]. returns p_att, spend, p_ref each [n, k]."""
        cal = self.cal
        sf = self.sysfit[idx][:, None, :].expand(-1, slate.shape[1], -1).gather(2, slate)       # [n,k,3]
        fm = sf.mean(2)
        p_att = torch.sigmoid(cal["a_attach"] + cal["beta"] * fm + self.cov[idx][:, None])
        w = torch.softmax(2.0 * sf, 2)
        q = torch.sigmoid(cal["q_slope"] * (fm - cal["q_mid"]))
        spend = cal["rho"] * (w * self.price[slate]).sum(2) * self.nights[idx][:, None] * (1 + 2 * q) * self.s_avg
        unsuit = torch.relu(0.8 - self.W[self.cond[idx]][:, None, :].expand(-1, slate.shape[1], -1).gather(2, slate))
        p_ref = torch.sigmoid(self.r_ref + cal["refund_gamma"] * (w * unsuit).sum(2))
        return p_att, spend, p_ref

    def expected_all(self, idx: torch.Tensor) -> torch.Tensor:
        """Expected reward of every candidate bundle: [n, 56]."""
        slate = self.bundles[None].expand(len(idx), -1, -1)
        p, s, r = self._components(idx, slate)
        return p * (s * (1 - r) - self.lam * r)

    def expected(self, idx: torch.Tensor, bundle_idx: torch.Tensor) -> torch.Tensor:
        return self.expected_all(idx).gather(1, bundle_idx[:, None]).squeeze(1)

    def sample(self, idx: torch.Tensor, bundle_idx: torch.Tensor) -> torch.Tensor:
        """Stochastic realised reward for a chosen bundle."""
        p, s, r = self._components(idx, self.bundles[bundle_idx][:, None, :])
        u = lambda: torch.rand(len(idx), device=self.dev, generator=self.g)           # noqa: E731
        att, ref = (u() < p.squeeze(1)).float(), (u() < r.squeeze(1)).float()
        spend = s.squeeze(1) * torch.exp(0.3 * torch.randn(len(idx), device=self.dev, generator=self.g) - 0.045)
        return att * (spend * (1 - ref) - self.lam * ref)
