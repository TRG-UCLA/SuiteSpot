"""Does a second process return the same suites?  Runs the three methods on the H+V problem for ten seeds
and writes the objectives to results/repeat__<tag>.csv; run it twice (two processes, two tags) on each device
and compare the files (paper_numbers.py, section "Repeated runs").

Usage: python benchmarks/repeat_runs.py <tag> [n ...]      (default n: 30 100)
       JAX_PLATFORMS=cpu python benchmarks/repeat_runs.py <tag> ...   (on the CPU: about 15 minutes, most of it
       annealing at 100 records)"""
import os
import sys

os.environ["SUITESPOT_CHUNK"] = sys.argv[1]
import jax  # noqa: E402

import run_experiments as rx  # noqa: E402
from suitespot import build_pool, optimize, problem_from_database  # noqa: E402

backend = jax.default_backend()
sizes = [int(a) for a in sys.argv[2:]] or [30, 100]
methods = ["greedy", "coordinate", "anneal"]
_, _, _, db, ts = rx.legacy_setup()
w = rx.Writer("repeat")
for n in sizes:
    prob = problem_from_database(db, ts, n_select=n)
    pool = build_pool(prob)
    for m in methods:
        for seed in range(10):
            r = optimize(prob, m, seed=seed, pool=pool)
            e = rx.evaluate(prob, r.records, r.log_scales)
            w.write(dict(backend=backend, run=sys.argv[1], n=n, method=m, seed=seed, objective=e["objective"],
                         records=" ".join(str(int(v)) for v in sorted(r.records))))
        rx.log("repeat", backend, n, m)
