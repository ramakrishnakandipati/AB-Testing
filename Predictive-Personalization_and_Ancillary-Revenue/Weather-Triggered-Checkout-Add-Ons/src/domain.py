"""Domain constants shared by the generator, ranker, bandits and API: catalog, affinity matrices, fit scores."""
from __future__ import annotations

import numpy as np

from src.utils.gpu_backend import load_config

CFG = load_config()
CONDITIONS: list[str] = CFG["weather_conditions"]
PROPERTIES: list[str] = CFG["property_types"]
SEGMENTS: list[str] = CFG["guest_segments"]
CATALOG: list[dict] = CFG["catalog"]
ITEM_NAMES = [c["name"] for c in CATALOG]
PRICES = np.array([c["price"] for c in CATALOG], dtype=np.float32)
OUTDOOR = np.array([c["kind"] == "outdoor" for c in CATALOG])
MARGIN = np.array(CFG["margin_rate"], dtype=np.float32)
STATIC_MENU: list[int] = CFG["static_menu"]
N_ITEMS = len(CATALOG)

# rows = weather condition, cols = item (Excursion, Cabana, E-Bike/Water, Rooftop, Spa, Dining, Sauna, LateCO)
W_AFF = np.array([
    [1.3, 1.2, 1.2, 1.1, -0.1, 0.0, -0.3, -0.2],      # Sunny_Clear
    [-1.6, -1.8, -1.6, -1.2, 1.3, 1.3, 1.2, 0.9],     # Rain_Thunderstorms
    [-0.3, -1.9, -1.5, -1.1, 1.2, 1.1, 1.3, 0.8],     # Snow_Cold
    [0.2, 0.1, 0.2, 0.3, 0.2, 0.2, 0.1, 0.1],         # Overcast_Mild
    [-0.9, 1.3, 1.1, 0.3, 0.5, 0.3, -1.0, 0.2],       # Extreme_Heat
], dtype=np.float32)

S_AFF = np.array([   # rows = guest segment
    [0.3, 0.2, -0.1, 0.5, 0.3, 0.5, 0.0, 0.0],        # Leisure Couple
    [0.3, 0.6, 0.5, -0.4, -0.5, 0.0, -0.3, 0.2],      # Family with Kids
    [-0.6, -0.5, -0.3, 0.0, 0.0, 0.4, -0.1, 0.7],     # Solo Business Traveler
    [0.0, 0.0, 0.0, -0.2, 0.7, 0.2, 0.7, 0.0],        # Wellness Seeker
    [0.2, 0.2, 0.3, 0.4, 0.1, 0.1, 0.0, 0.3],         # Weekend Getaway
], dtype=np.float32)

P_AFF = np.array([   # rows = property type
    [0.2, 0.5, 0.5, 0.2, 0.0, 0.0, -0.2, 0.0],        # Beach Resort
    [0.6, -0.3, 0.1, 0.0, 0.2, 0.2, 0.3, 0.0],        # Mountain Lodge
    [-0.4, -0.5, -0.2, 0.5, 0.0, 0.3, -0.2, 0.4],     # Urban Luxury Hotel
    [0.0, 0.3, 0.2, -0.3, -0.3, 0.0, -0.2, 0.2],      # Family Theme-Park Resort
    [-0.1, -0.2, -0.2, 0.0, 0.7, 0.4, 0.6, 0.0],      # Boutique Spa Hotel
], dtype=np.float32)

# P(weather | property); columns follow CONDITIONS
WEATHER_BY_PROPERTY = np.array([
    [0.45, 0.15, 0.00, 0.20, 0.20],
    [0.25, 0.20, 0.30, 0.25, 0.00],
    [0.30, 0.25, 0.10, 0.30, 0.05],
    [0.40, 0.20, 0.00, 0.20, 0.20],
    [0.30, 0.25, 0.15, 0.25, 0.05],
], dtype=np.float32)
PROPERTY_PROBS = np.array([0.24, 0.16, 0.24, 0.18, 0.18])
SEGMENT_BY_PROPERTY = np.array([
    [0.30, 0.22, 0.08, 0.15, 0.25],
    [0.25, 0.20, 0.07, 0.18, 0.30],
    [0.22, 0.06, 0.38, 0.12, 0.22],
    [0.12, 0.55, 0.03, 0.05, 0.25],
    [0.28, 0.07, 0.10, 0.45, 0.10],
])


def forecast_certainty(lead_time_days):
    """Short lead time -> reliable forecast (works on numpy or torch)."""
    import torch
    if isinstance(lead_time_days, torch.Tensor):
        return 0.35 + 0.65 * torch.exp(-lead_time_days / 25.0)
    return 0.35 + 0.65 * np.exp(-np.asarray(lead_time_days, dtype=np.float64) / 25.0)


def systematic_fit(cond, prop, seg, lead):
    """Engine-visible fit score [n, 8] = certainty * weather affinity + segment + property affinity (torch tensors)."""
    import torch
    dev = cond.device
    W, S, P = (torch.as_tensor(m, device=dev) for m in (W_AFF, S_AFF, P_AFF))
    cert = forecast_certainty(lead)[:, None]
    return cert * W[cond] + S[seg] + P[prop]
