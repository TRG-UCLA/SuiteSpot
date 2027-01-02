"""Time of SuiteSpot on the CPU against the number of cores: cases A to C, 40 records.

Why annealed Gibbs sampling takes longer in case B than in case C on the 16 cores of the benchmark machine: see
"CPU times and the number of cores" in the README.  Each call of this script appends the times of one setting of the cores to
OUT.csv (repeated calls, seeds 1 to 3, twice each; cpu_seconds is the processor time of all threads).  One setting
at a time, on an idle machine:

    for c in 0 0-1 0-3 0-7 0-15 0-31; do
        JAX_PLATFORMS=cpu taskset -c $c python scripts/12_cpu_cores.py inputs/input1_v2.3.0.json $c out/cpu_cores/times.csv
    done
"""
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_lib as tl  # noqa: E402
from suitespot import optimize  # noqa: E402

inp, label, out = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], Path(sys.argv[3])
METHODS = {"ss-anneal-64": dict(method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20),
           "ss-coordinate": dict(method="coordinate", init="sample-optimal")}
out.parent.mkdir(parents=True, exist_ok=True)
if not out.exists():
    out.write_text("setting,logical_cpus,case,candidates,method,seed,repeat,seconds,cpu_seconds\n")

for case, im_star in (("A", 0.7), ("B", 0.3), ("C", 0.1)):
    d = copy.deepcopy(inp)
    d["context_limits"] = {}
    d["im-star"]["value"] = im_star
    dp = tl.extract_problem(tl.djura_objects(d, num_records=40, seed=1), 40, {})
    prob = tl.suitespot_problem(dp, 40, "n")
    for name, spec in METHODS.items():
        optimize(prob, seed=1, **spec)      # compiles the program
        for seed in (1, 2, 3):
            for rep in (1, 2):
                c, t = time.process_time(), time.perf_counter()
                optimize(prob, seed=seed, **spec)
                wall, cpu = time.perf_counter() - t, time.process_time() - c
                with open(out, "a", newline="") as f:
                    csv.writer(f).writerow([label, len(os.sched_getaffinity(0)), case, int(dp.usable.sum()), name, seed, rep,
                                            f"{wall:.4f}", f"{cpu:.4f}"])
