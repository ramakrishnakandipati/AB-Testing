"""Master orchestrator: data -> benchmark -> tests -> screenshots -> README."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def step(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-screenshots", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if not a.skip_benchmark:
        step("1/4 generate data + run benchmark")
        from src.evaluation.benchmark_runner import run_all
        run_all()
    if not a.skip_tests:
        step("2/4 pytest")
        code = subprocess.call([sys.executable, "-W", "ignore", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], cwd=ROOT)
        if code != 0:
            print("tests failed - stopping before screenshots/README", file=sys.stderr)
            return code
    if not a.skip_screenshots:
        step("3/4 Playwright screenshots")
        from scripts.capture_screenshots import main as shots
        shots()
    step("4/4 update README")
    from scripts.update_readme import main as readme
    readme()
    print(f"\nall done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
