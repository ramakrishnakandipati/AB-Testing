"""Structured logging: human-readable console + JSONL file."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class JsonlHandler(logging.Handler):
    def __init__(self, path: Path):
        super().__init__()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
               "logger": record.name, "msg": record.getMessage()}
        extra = getattr(record, "extra", None)
        if extra:
            rec.update(extra)
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()


def setup_logging(name: str = "pipeline", log_dir: str | Path | None = None, level=logging.INFO) -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, "_ab", False) for h in root.handlers):
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        ch._ab = True  # type: ignore[attr-defined]
        root.addHandler(ch)
        jh = JsonlHandler(Path(log_dir or ROOT / "output" / "logs") / f"{name}.jsonl")
        jh._ab = True  # type: ignore[attr-defined]
        root.addHandler(jh)
    return logging.getLogger(name)


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "experiment_config.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg_path: str) -> Path:
    p = Path(cfg_path)
    return p if p.is_absolute() else ROOT / p
