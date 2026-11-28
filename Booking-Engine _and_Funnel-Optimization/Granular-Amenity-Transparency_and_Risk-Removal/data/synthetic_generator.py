"""GPU-accelerated synthetic OTA session generator with a 2x2x2 factorial design.

All random draws use torch on CUDA (CPU fallback). Effect sizes are *solved* numerically so the
expected marginal rates match the targets in config/experiment_config.yaml:

    hero CTR        12.00% -> 14.04%   (+17.0%)
    risk CVR         2.40% ->  3.15%   (+31.25%)
    scarcity CVR     +14% stand-alone, plus a positive risk x scarcity synergy on top
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import fsolve
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.gpu_backend import get_device, load_config, log_acceleration  # noqa: E402

log = logging.getLogger("synthetic_generator")

SEGMENTS = ["Leisure Family", "Business Traveler", "Solo Backpacker", "Last-Minute Mobile Booker", "Luxury Seeker"]
DEVICES = ["iOS App", "Android App", "Mobile Web", "Desktop"]
PURPOSES = ["Leisure", "Business", "Weekend Getaway"]
DESTS = ["Beach/Resort", "Urban/Cityscape", "Mountain/Nature"]

SEG_P = [0.28, 0.17, 0.15, 0.25, 0.15]
DEV_P = [0.25, 0.25, 0.20, 0.30]
DEST_P = [0.35, 0.45, 0.20]

# Heterogeneity multipliers (normalised later so the *average* effect hits the target).
HERO_SEG = np.array([1.6, 0.4, 1.0, 0.9, 0.8])
HERO_DEST = np.array([1.5, 0.6, 1.1])
RISK_SEG = np.array([1.3, 0.7, 0.9, 1.2, 1.0])
SCAR_SEG = np.array([0.9, 0.8, 0.8, 1.7, 0.9])
SEG_BASE_CTR = np.array([0.15, -0.20, 0.0, 0.05, 0.10])
SEG_BASE_CVR = np.array([0.10, 0.15, -0.20, 0.25, 0.10])
SEG_PRICE = np.array([0.10, 0.0, -0.35, -0.15, 0.80])
SEG_CANCEL = np.array([0.02, -0.04, 0.0, -0.03, 0.03])
HERO_BOOK_SHARE = 0.5  # share of the click lift that carries over to booking probability
SYNERGY_DEFAULT = 0.08


class _Rng:
    """Thin torch-on-device RNG wrapper returning numpy arrays."""

    def __init__(self, seed: int):
        self.dev = get_device()
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(seed)
        torch.manual_seed(seed)  # Binomial.sample() uses the global generator; seed once, never per call

    def normal(self, n: int) -> np.ndarray:
        return torch.randn(n, generator=self.g, device=self.dev).cpu().numpy().astype(np.float64)

    def uniform(self, n: int) -> np.ndarray:
        return torch.rand(n, generator=self.g, device=self.dev).cpu().numpy().astype(np.float64)

    def bernoulli(self, p: np.ndarray) -> np.ndarray:
        pt = torch.as_tensor(p, device=self.dev, dtype=torch.float32)
        return torch.bernoulli(pt, generator=self.g).cpu().numpy().astype(np.int8)

    def categorical(self, probs: list[float], n: int) -> np.ndarray:
        pr = torch.as_tensor(probs, device=self.dev, dtype=torch.float32)
        return torch.multinomial(pr, n, replacement=True, generator=self.g).cpu().numpy()

    def poisson(self, lam: np.ndarray) -> np.ndarray:
        lt = torch.as_tensor(lam, device=self.dev, dtype=torch.float32)
        return torch.poisson(lt, generator=self.g).cpu().numpy().astype(np.int32)

    def binomial(self, n: np.ndarray, p: np.ndarray) -> np.ndarray:
        d = torch.distributions.Binomial(torch.as_tensor(n, device=self.dev, dtype=torch.float32),
                                         torch.as_tensor(p, device=self.dev, dtype=torch.float32))
        return d.sample().cpu().numpy().astype(np.int64)


def _normalise_mult(m: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return m / np.average(m, weights=weight)


def _book_cells(w, a_i, b_i, h_i, g):
    """Expected booking prob for each (risk, scarcity, hero) cell. w is the control-arm base."""
    out = {}
    for r in (0, 1):
        for s in (0, 1):
            for h in (0, 1):
                p = w * (1 + h * h_i) * (1 + r * a_i) * (1 + s * b_i) * (1 + g * r * s)
                out[(r, s, h)] = np.clip(p, 1e-5, 0.9)
    return out


def generate_sessions(n: int | None = None, seed: int | None = None, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    n = n or cfg["data"]["n_sessions"]
    seed = cfg["seed"] if seed is None else seed
    log_acceleration("synthetic_generator")
    rng = _Rng(seed)
    ex = cfg["experiments"]

    # ---------- context features ----------
    seg = rng.categorical(SEG_P, n)
    dev = rng.categorical(DEV_P, n)
    dest = rng.categorical(DEST_P, n)
    u = rng.normal(n)  # latent engagement; drives CUPED covariates
    purpose = np.where(seg == 1, 1, np.where(rng.uniform(n) < 0.35, 2, 0))
    window_scale = np.array([35.0, 25.0, 45.0, 3.0, 40.0])[seg]
    window = np.clip(np.round(-np.log(rng.uniform(n) + 1e-9) * window_scale), 0, 180).astype(int)

    # ---------- orthogonal assignment ----------
    hero = rng.bernoulli(np.full(n, 0.5))
    risk = rng.bernoulli(np.full(n, 0.5))
    scar = rng.bernoulli(np.full(n, 0.5))

    # ---------- hero click model (probability space; lift solved to hit +17%) ----------
    base_click = np.exp(0.8 * u + SEG_BASE_CTR[seg] + np.array([0.05, 0.0, -0.05, 0.1])[dev])
    base_click *= ex["hero_visual"]["control_ctr"] / base_click.mean()
    m_hero = HERO_SEG[seg] * HERO_DEST[dest]
    lift_click = m_hero * ex["hero_visual"]["relative_lift"] / np.average(m_hero, weights=base_click)
    p_click0 = np.clip(base_click, 1e-4, 0.95)
    p_click1 = np.clip(base_click * (1 + lift_click), 1e-4, 0.95)
    p_click = np.where(hero == 1, p_click1, p_click0)
    clicked = rng.bernoulli(p_click)

    # ---------- booking model: solve (scale, a, b) for exact marginals ----------
    raw = np.exp(0.5 * u + SEG_BASE_CVR[seg] + np.array([0.1, 0.0, -0.1, 0.15])[dev] - 0.004 * window)
    h_i = HERO_BOOK_SHARE * lift_click
    m_r, m_s = RISK_SEG[seg], SCAR_SEG[seg]
    g = ex["scarcity_cue"].get("synergy_with_risk", SYNERGY_DEFAULT)
    tgt_c = ex["risk_transparency"]["control_cvr"]
    tgt_r = ex["risk_transparency"]["treated_cvr"] / tgt_c - 1
    tgt_s = ex["scarcity_cue"]["relative_lift"]
    m_r = _normalise_mult(m_r, raw)
    m_s = _normalise_mult(m_s, raw)

    def _marginals(theta):
        scale, a = theta
        cells = _book_cells(scale * raw, a * m_r, tgt_s * m_s, h_i, g)
        mean = {k: v.mean() for k, v in cells.items()}
        # control CVR (risk off; averaged over scarcity & hero) and the marginal risk lift
        c0 = np.mean([mean[(0, s, h)] for s in (0, 1) for h in (0, 1)])
        c1 = np.mean([mean[(1, s, h)] for s in (0, 1) for h in (0, 1)])
        return [c0 - tgt_c, c1 / c0 - 1 - tgt_r]

    # Scarcity's *stand-alone* lift is fixed at +14%; the risk x scarcity synergy `g` is on top of it, so the
    # marginal scarcity lift (averaged over risk) ends up above 14% by construction.
    scale, a = fsolve(_marginals, [tgt_c, tgt_r], xtol=1e-9)
    b = tgt_s
    log.info("solved booking params: scale=%.5f risk_lift=%.4f scarcity_alone_lift=%.4f synergy=%.2f", scale, a, b, g)
    cells = _book_cells(scale * raw, a * m_r, b * m_s, h_i, g)
    p_book = np.select([(risk == r) & (scar == s) & (hero == h) for (r, s, h) in cells],
                       [cells[k] for k in cells])
    booked = rng.bernoulli(p_book)

    # ---------- downstream funnel & guardrails ----------
    q_room = np.clip(0.04 + 0.12 * clicked + 0.01 * risk + 0.01 * scar, 0, 0.9)
    room_selected = np.maximum(rng.bernoulli(q_room), booked)
    cc = ex["cancellation"]
    p_cancel = np.clip(cc["base_rate"] + cc["risk_transparency_delta"] * risk
                       + cc["scarcity_delta"] * scar + SEG_CANCEL[seg], 0.01, 0.9)
    cancelled = booked * rng.bernoulli(p_cancel)
    gbv = booked * np.exp(np.log(380.0) + SEG_PRICE[seg] + 0.5 * rng.normal(n))
    net = gbv * (1 - cancelled)

    # ---------- CUPED covariates (pre-experiment, independent of treatment) ----------
    hist_ctr = np.clip(base_click * np.exp(0.10 * rng.normal(n)), 0.001, 0.9)
    hist_cvr = np.clip(scale * raw * np.exp(0.35 * rng.normal(n)), 0.0001, 0.5)
    pre_search = rng.poisson(np.exp(1.0 + 0.5 * u + 0.1 * (seg == 3)))

    # ---------- ground truth (for evaluating CATE models & bandits) ----------
    p_arm = {}
    for h in (0, 1):
        for r in (0, 1):
            p_arm[f"p_arm_h{h}r{r}"] = np.where(scar == 1, cells[(r, 1, h)], cells[(r, 0, h)])
    tau_risk = np.zeros(n)
    for h in (0, 1):
        for sc in (0, 1):
            m = (hero == h) & (scar == sc)
            tau_risk[m] = (cells[(1, sc, h)] - cells[(0, sc, h)])[m]
    tau_combo = np.where(hero == 1, cells[(1, 1, 1)] - cells[(0, 0, 1)], cells[(1, 1, 0)] - cells[(0, 0, 0)])

    df = pd.DataFrame({
        "session_id": np.arange(n),
        "user_segment": pd.Categorical.from_codes(seg, SEGMENTS),
        "device_type": pd.Categorical.from_codes(dev, DEVICES),
        "booking_window_days": window,
        "trip_purpose": pd.Categorical.from_codes(purpose, PURPOSES),
        "destination_type": pd.Categorical.from_codes(dest, DESTS),
        "historical_ctr": hist_ctr, "historical_cvr": hist_cvr, "pre_experiment_searches": pre_search,
        "exp_hero_visual": hero, "exp_risk_transparency": risk, "exp_scarcity_cue": scar,
        "hero_clicked": clicked, "room_selected": room_selected, "booked": booked,
        "cancelled_later": cancelled,
        "gross_booking_value_usd": gbv.round(2), "net_revenue_usd": net.round(2),
        "true_p_click": p_click, "true_tau_click_hero": p_click1 - p_click0,
        "true_p_book": p_book, "true_tau_book_risk": tau_risk, "true_tau_book_risk_scarcity": tau_combo,
        **{k: v for k, v in p_arm.items()},
    })
    return df


def generate_background_tests(cfg: dict | None = None, seed: int | None = None) -> pd.DataFrame:
    """1,000 concurrent background micro-experiments (92% true nulls, 8% small true effects)."""
    cfg = cfg or load_config()
    seed = (cfg["seed"] if seed is None else seed) + 1
    k = cfg["data"]["n_background_tests"]
    n_arm = cfg["data"]["background_n_per_arm"]
    rng = _Rng(seed)
    base = 0.02 + 0.10 * rng.uniform(k)
    is_null = rng.uniform(k) < cfg["data"]["background_null_share"]
    rel = np.where(is_null, 0.0, (0.06 + 0.10 * rng.uniform(k)) * np.where(rng.uniform(k) < 0.8, 1, -1))
    nn = np.full(k, n_arm)
    xc = rng.binomial(nn, base)
    xt = rng.binomial(nn, np.clip(base * (1 + rel), 0, 1))
    return pd.DataFrame({"test_id": np.arange(k), "n_control": nn, "n_treatment": nn,
                         "conv_control": xc, "conv_treatment": xt,
                         "true_relative_effect": rel, "is_true_null": is_null})


def calibration_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    c = df[df.exp_hero_visual == 0].hero_clicked.mean(); t = df[df.exp_hero_visual == 1].hero_clicked.mean()
    rows.append(("Hero CTR", 0.12, c, 0.1404, t, t / c - 1, 0.17))
    c = df[df.exp_risk_transparency == 0].booked.mean(); t = df[df.exp_risk_transparency == 1].booked.mean()
    rows.append(("Risk CVR", 0.024, c, 0.0315, t, t / c - 1, 0.3125))
    c = df[df.exp_scarcity_cue == 0].booked.mean(); t = df[df.exp_scarcity_cue == 1].booked.mean()
    rows.append(("Scarcity CVR (marginal, incl. synergy)", np.nan, c, np.nan, t, t / c - 1, np.nan))
    d0 = df[df.exp_risk_transparency == 0]
    c, t = d0[d0.exp_scarcity_cue == 0].booked.mean(), d0[d0.exp_scarcity_cue == 1].booked.mean()
    rows.append(("Scarcity CVR (alone, risk off)", np.nan, c, np.nan, t, t / c - 1, 0.14))
    return pd.DataFrame(rows, columns=["metric", "target_ctrl", "observed_ctrl", "target_trt",
                                       "observed_trt", "observed_rel_lift", "target_rel_lift"])


def save(df: pd.DataFrame, bg: pd.DataFrame, out: Path | None = None) -> Path:
    out = out or ROOT / "outputs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "sessions.parquet", index=False)
    bg.to_parquet(out / "background_tests.parquet", index=False)
    return out


def load_sessions() -> pd.DataFrame:
    p = ROOT / "outputs" / "data" / "sessions.parquet"
    if not p.exists():
        df = generate_sessions()
        save(df, generate_background_tests())
        return df
    return pd.read_parquet(p)


def load_background_tests() -> pd.DataFrame:
    p = ROOT / "outputs" / "data" / "background_tests.parquet"
    if not p.exists():
        save(generate_sessions(), generate_background_tests())
    return pd.read_parquet(p)


if __name__ == "__main__":
    sessions = generate_sessions()
    bg = generate_background_tests()
    print(save(sessions, bg))
    pd.set_option("display.width", 200)
    print(calibration_table(sessions).round(4).to_string(index=False))
    print("cancel rate | risk=0: %.3f risk=1: %.3f" % tuple(
        sessions[sessions.booked == 1].groupby("exp_risk_transparency").cancelled_later.mean()))
    print("net revenue/session:", sessions.groupby("exp_risk_transparency").net_revenue_usd.mean().round(3).to_dict())
    print("background true effects:", int((~bg.is_true_null).sum()), "of", len(bg))
