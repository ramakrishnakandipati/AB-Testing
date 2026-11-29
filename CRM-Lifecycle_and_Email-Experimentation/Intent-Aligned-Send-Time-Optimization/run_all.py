"""Master orchestrator: generate data -> run all six stages -> tests -> screenshots -> README.

    python run_all.py [--n 20000] [--skip-tests] [--skip-screenshots]

`--n` runs the benchmark on a reduced in-memory sample (the tests assert the full 120,000 rows, so use it with --skip-tests). It OVERWRITES
outputs/results_summary.json, the plots and the serving models with the sample's results: rerun without --n to restore them.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sh(*args: str) -> None:
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-screenshots", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.n is None:
        sh("data/synthetic_generator.py")                                         # 120,000 records + calibration report
        sh("-m", "src.evaluation.benchmark_runner")
    else:
        sh("-m", "src.evaluation.benchmark_runner", "--n", str(a.n))
    if not a.skip_tests:
        sh("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider")
    if not a.skip_screenshots:
        sh("scripts/capture_screenshots.py")
    sh("scripts/update_readme.py")
    print(f"\nall done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
