"""Run Phase 2 from any directory with the current Python interpreter."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def step(*args, log=None):
    print("+ python", *args, flush=True)
    run = subprocess.run([sys.executable, *args], cwd=ROOT,
                         env={**os.environ, "PYTHONUTF8": "1"},
                         stdout=subprocess.PIPE if log else None, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8")
    if log:
        log.write_text(run.stdout, encoding="utf-8")
        print(run.stdout, flush=True)
    run.check_returncode()


def main():
    RESULTS.mkdir(exist_ok=True)
    step("-m", "pytest", "-q", "-rA", "--tb=short", log=RESULTS / "tests.txt")
    step("scripts/run_experiments.py")
    step("scripts/run_experiments.py", "--output", "tmp/repeat")
    step("scripts/summarize.py")
    step("scripts/validate.py", "--repeat", "tmp/repeat")
    step("scripts/write_results.py")


if __name__ == "__main__":
    main()
