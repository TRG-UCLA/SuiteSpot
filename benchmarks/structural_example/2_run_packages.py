"""Step 2. Run every package made by step 1 (each needs only Python and OpenSeesPy).

    python 2_run_packages.py [--runs runs] [--jobs 3] [--force]

Each package is run as `python run.py` in its own process and writes its `results.json`. Packages that already
have results are skipped unless --force is given.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kitlib as kl


def run(folder: Path) -> tuple[str, int, float]:
    t0 = time.time()
    with open(folder / "run.log", "w") as log:
        code = subprocess.call([sys.executable, "run.py"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    return folder.name, code, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=kl.HERE / "runs", type=Path)
    ap.add_argument("--jobs", type=int, default=3, help="packages run at the same time")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    todo = [d for d in sorted(a.runs.iterdir()) if (d / "manifest.json").exists() and (a.force or not (d / "results.json").exists())]
    if not todo:
        print("Nothing to run.")
        return 0
    print(f"Running {len(todo)} package(s), {a.jobs} at a time; progress is in each package's run.log.")
    worst = 0
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for name, code, seconds in pool.map(run, todo):
            # run.py returns 1 when some motions did not converge; their results are still written
            print(f"{name}: finished in {seconds / 60:.1f} min" + ("" if code == 0 else " (some motions failed or the run stopped; see run.log)"))
            worst = max(worst, code)
    return worst


if __name__ == "__main__":
    sys.exit(main())
