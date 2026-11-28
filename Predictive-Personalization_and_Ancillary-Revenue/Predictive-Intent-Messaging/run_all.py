"""Master orchestrator: generate data -> benchmark (all algorithms + plots) -> tests -> screenshots -> README.

    python run_all.py [--n 20000] [--skip-tests] [--skip-screenshots]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def sh(*args: str) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="override session count (smoke runs; skips parquet write)")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-screenshots", action="store_true")
    a = ap.parse_args()
    if a.n is None:
        sh("data/synthetic_generator.py")
    from src.evaluation.benchmark_runner import run_all
    run_all(a.n)
    if not a.skip_tests:
        sh("-m", "pytest", "tests", "-q")
    if not a.skip_screenshots:
        sh("scripts/capture_screenshots.py")
    sh("scripts/update_readme.py")


if __name__ == "__main__":
    main()
