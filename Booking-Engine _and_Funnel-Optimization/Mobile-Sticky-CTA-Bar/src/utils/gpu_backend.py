"""Automatic CUDA detection and per-library GPU parameter helpers."""
from __future__ import annotations

import importlib
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "experiment_config.yaml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _has(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    if os.environ.get("FORCE_CPU") == "1":
        return False
    try:
        import torch
        return bool(torch.cuda.is_available()) and bool(load_config()["gpu"]["use_gpu"])
    except Exception:
        return False


def get_device():
    import torch
    return torch.device("cuda" if cuda_available() else "cpu")


def xgb_params() -> dict[str, Any]:
    """XGBoost params: tree_method=hist with device=cuda when available."""
    return {"tree_method": "hist", "device": "cuda" if cuda_available() else "cpu"}


def catboost_params() -> dict[str, Any]:
    return {"task_type": "GPU" if cuda_available() else "CPU"}


def lightgbm_params() -> dict[str, Any]:
    dev = load_config()["gpu"].get("lightgbm_device", "cpu")
    return {"device_type": dev if cuda_available() else "cpu", "verbose": -1}


def acceleration_status() -> dict[str, Any]:
    status: dict[str, Any] = {"cuda": cuda_available()}
    try:
        import torch
        status["torch"] = torch.__version__
        if cuda_available():
            status["gpu_name"] = torch.cuda.get_device_name(0)
            status["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:
        status["torch"] = None
    for pkg in ("cupy", "cuml", "xgboost", "lightgbm", "catboost"):
        status[pkg] = _has(pkg)
    return status


_logged: set[str] = set()


def log_acceleration_status(module: str) -> None:
    """Log hardware acceleration status once per module."""
    if module in _logged:
        return
    _logged.add(module)
    s = acceleration_status()
    log = get_logger(module)
    if s["cuda"]:
        log.info("GPU acceleration ON: %s (%s GB), torch %s | cupy=%s cuml=%s xgb=%s lgbm=%s catboost=%s",
                 s.get("gpu_name"), s.get("gpu_mem_gb"), s["torch"], s["cupy"], s["cuml"],
                 s["xgboost"], s["lightgbm"], s["catboost"])
    else:
        log.info("GPU acceleration OFF - running on CPU fallback (torch %s)", s.get("torch"))
