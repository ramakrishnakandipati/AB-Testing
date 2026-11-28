"""Hardware detection and per-library GPU settings (CUDA when available, CPU fallback)."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("gpu_backend")
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(ROOT / "config" / "experiment_config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:  # noqa: BLE001 - optional dependency
        return None


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    if not load_config()["gpu"]["enabled"]:
        return False
    torch = _try_import("torch")
    return bool(torch is not None and torch.cuda.is_available())


def get_device():
    """Return the torch device used by every GPU-accelerated module."""
    import torch

    return torch.device("cuda" if cuda_available() else "cpu")


def xgb_params() -> dict[str, Any]:
    dev = load_config()["gpu"]["xgboost_device"] if cuda_available() else "cpu"
    return {"tree_method": "hist", "device": dev}


def lgbm_params() -> dict[str, Any]:
    # LightGBM's CUDA build is rarely installed; keep CPU (multi-threaded) unless explicitly available.
    return {"device_type": "cpu", "verbose": -1}


def catboost_params() -> dict[str, Any]:
    if cuda_available():
        return {"task_type": load_config()["gpu"]["catboost_task_type"], "devices": "0"}
    return {"task_type": "CPU"}


def gpu_report() -> dict[str, Any]:
    torch = _try_import("torch")
    report: dict[str, Any] = {
        "cuda_available": cuda_available(),
        "device": "cpu",
        "device_name": None,
        "torch": getattr(torch, "__version__", None),
        "cupy": getattr(_try_import("cupy"), "__version__", None),
        "cuml": getattr(_try_import("cuml"), "__version__", None),
        "xgboost_params": xgb_params(),
        "catboost_params": catboost_params(),
        "lightgbm_params": lgbm_params(),
    }
    if cuda_available():
        report["device"] = "cuda"
        report["device_name"] = torch.cuda.get_device_name(0)
        report["total_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return report


def log_acceleration(module: str) -> None:
    r = gpu_report()
    log.info("[%s] device=%s (%s) | xgboost=%s | catboost=%s | cupy=%s cuml=%s",
             module, r["device"], r["device_name"], r["xgboost_params"]["device"],
             r["catboost_params"]["task_type"], r["cupy"], r["cuml"])
