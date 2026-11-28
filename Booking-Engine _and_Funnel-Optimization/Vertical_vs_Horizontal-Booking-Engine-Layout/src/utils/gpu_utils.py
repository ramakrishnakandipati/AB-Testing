"""CUDA detection, device placement, memory logging and GPU-aware model params."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

log = logging.getLogger("gpu")

try:  # optional RAPIDS stack
    import cudf as _cudf  # type: ignore
    import cuml as _cuml  # type: ignore

    HAS_RAPIDS = True
except Exception:  # pragma: no cover
    _cudf = _cuml = None
    HAS_RAPIDS = False

try:
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    HAS_TORCH = False

_FORCE_CPU = False


def force_cpu(flag: bool = True) -> None:
    global _FORCE_CPU
    _FORCE_CPU = flag
    get_device.cache_clear()


def cuda_available() -> bool:
    return bool(HAS_TORCH and torch.cuda.is_available() and not _FORCE_CPU)


@lru_cache(maxsize=1)
def get_device():
    """torch.device('cuda') when available, else CPU."""
    if cuda_available():
        return torch.device("cuda")
    return torch.device("cpu") if HAS_TORCH else "cpu"


def gpu_info() -> dict:
    info = {"cuda": cuda_available(), "rapids": HAS_RAPIDS, "device": str(get_device())}
    if cuda_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            device_name=p.name,
            vram_total_gb=round(p.total_memory / 1024**3, 2),
            vram_allocated_mb=round(torch.cuda.memory_allocated() / 1024**2, 1),
            torch_cuda=torch.version.cuda,
        )
    return info


def log_mem(tag: str = "") -> None:
    if cuda_available():
        log.info("[gpu-mem] %s allocated=%.1fMB reserved=%.1fMB", tag,
                 torch.cuda.memory_allocated() / 1024**2, torch.cuda.memory_reserved() / 1024**2)


def to_device(x, dtype=None):
    t = torch.as_tensor(np.asarray(x), dtype=dtype or torch.float32)
    return t.to(get_device())


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ---- GBM param factories (GPU when possible) -------------------------------------------
def xgb_params(**kw) -> dict:
    p = dict(tree_method="hist", device="cuda" if cuda_available() else "cpu", verbosity=0)
    p.update(kw)
    return p


def catboost_params(**kw) -> dict:
    p = dict(task_type="GPU" if cuda_available() else "CPU", verbose=0, allow_writing_files=False)
    p.update(kw)
    return p


def lgbm_params(**kw) -> dict:
    p = dict(verbose=-1, n_jobs=-1)
    p.update(kw)
    return p


def dataframe_lib():
    """Return cudf when RAPIDS is present else pandas (shim used by the data generator I/O)."""
    if HAS_RAPIDS and cuda_available():
        return _cudf
    import pandas as pd
    return pd
