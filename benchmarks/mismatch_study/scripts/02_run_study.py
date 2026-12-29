"""Suites at increasing search effort, and what each says about the building's drift.

Usage: python 02_run_study.py FOLDER OUT full  N [levels] [seeds] [anneal_seeds]
       python 02_run_study.py FOLDER OUT split N [levels] [splits] [anneal_splits]

full : all 361 analyzed candidates; one suite per seed and effort level.
split: the candidates are split at random into two halves of 180 with no record in common, and a suite
       is selected from each half.  The two suites are independent estimates of the same response, so
       their difference measures the error of the estimate, not only its repeatability.
Rows are appended to OUT/full.csv or OUT/split.csv (finished rows are skipped) and suites to *.jsonl.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_lib as sl  # noqa: E402

folder, out, mode, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
levels = [v for v in (sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else list(sl.LEVELS) + ["greedy1"])]
count = int(sys.argv[6]) if len(sys.argv) > 6 else (1000 if mode == "full" else 300)
count_anneal = int(sys.argv[7]) if len(sys.argv) > 7 else (200 if mode == "full" else 100)
out.mkdir(parents=True, exist_ok=True)
d = sl.load(folder)
N = len(d.rsn)

from suitespot import build_pool, optimize  # noqa: E402


def select(prob, pool, level, seed, rng):
    if level == "matched_opt":   # simulated spectra with exact moments, assigned to records at least total distance, no search
        from suitespot.optimizers import match_samples, simulate_target_samples
        z = simulate_target_samples(prob, prob.n_select, seed, exact_moments=True)
        sel, _ = match_samples(prob, pool, z, "optimal")
        return np.asarray(pool.records)[np.asarray(sel)]
    if level == "greedy1":   # the classical start and one greedy pass
        return np.asarray(optimize(prob, "greedy", seed=seed, init="sample-sequential", n_passes=1, pool=pool).records)
    return sl.select(prob, pool, level, seed, rng)


FIELDS = ["mode", "level", "n", "seed", "half", "mismatch", "mismatch_mean", "mismatch_std",
          "lnmed_R2", "lnmed_R4", "lnmed_R8", "disp_R2", "disp_R4", "disp_R8", "seconds"]
res_path, suites_path = out / f"{mode}.csv", out / f"{mode}_suites.jsonl"
done = set()
if res_path.exists():
    with open(res_path) as f:
        for r in csv.DictReader(f):
            done.add((r["level"], int(r["n"]), int(r["seed"]), r["half"]))


def write(level, seed, half, rows, seconds):
    rows = np.sort(np.asarray(rows))
    assert len(set(rows.tolist())) == n
    fm, fs = sl.mismatch_parts(d, rows)
    med, disp = sl.response(d, rows)
    new = not res_path.exists()
    with open(res_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(mode=mode, level=level, n=n, seed=seed, half=half, mismatch=fm + fs, mismatch_mean=fm, mismatch_std=fs,
                        lnmed_R2=med[0], lnmed_R4=med[1], lnmed_R8=med[2], disp_R2=disp[0], disp_R4=disp[1], disp_R8=disp[2],
                        seconds=seconds))
    with open(suites_path, "a") as f:
        f.write(json.dumps(dict(level=level, n=n, seed=seed, half=half, rows=[int(v) for v in rows])) + "\n")


t_all = time.perf_counter()
if mode == "full":
    rows_all = np.arange(N)
    prob = sl.problem(d, rows_all, n)
    pool = build_pool(prob)
    for level in levels:
        k = 2 * count if level == "random" else (count_anneal if level == "anneal" else count)
        t0 = time.perf_counter()
        for seed in range(1, k + 1):
            if (level, n, seed, "") in done:
                continue
            rng = np.random.default_rng([n, seed, 7])
            t = time.perf_counter()
            local = select(prob, pool, level, seed, rng)
            write(level, seed, "", rows_all[local], time.perf_counter() - t)
        print(f"full n {n} {level}: {k} suites in {time.perf_counter() - t0:.0f} s", flush=True)
else:
    for level in levels:
        k = count_anneal if level == "anneal" else count
        t0 = time.perf_counter()
        for split in range(1, k + 1):
            perm = np.random.default_rng([split, 11]).permutation(N)
            halves = {"A": np.sort(perm[:180]), "B": np.sort(perm[180:360])}
            for half, rows_h in halves.items():
                if (level, n, split, half) in done:
                    continue
                prob = sl.problem(d, rows_h, n)
                pool = build_pool(prob)
                rng = np.random.default_rng([n, split, 13, ord(half)])
                t = time.perf_counter()
                local = select(prob, pool, level, split, rng)
                write(level, split, half, rows_h[local], time.perf_counter() - t)
        print(f"split n {n} {level}: {k} splits in {time.perf_counter() - t0:.0f} s", flush=True)
print(f"finished {mode} n {n} in {time.perf_counter() - t_all:.0f} s", flush=True)
