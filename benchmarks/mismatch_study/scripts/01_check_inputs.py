"""Check the loader against the stored suite statistics, and time one search of each kind."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_lib as sl  # noqa: E402

folder = Path(sys.argv[1])
d = sl.load(folder)
print("candidates in the problem:", d.n_pool, "| with responses:", len(d.rsn), "| periods:", len(d.periods),
      "| T* index (sigma = 0):", int(np.flatnonzero(d.sigma < 1e-3)[0]), "| scale factors %.2f to %.2f" % (np.exp(d.log_scale.min()), np.exp(d.log_scale.max())))
print("ln drift, mean and sd over the candidates, R = 2, 4, 8:", np.round(d.ln_drift.mean(0), 3), np.round(d.ln_drift.std(0), 3))

# stored suites: reproduce suite_stats.csv and compare the mismatch of the two codes
row_of = {int(q): i for i, q in enumerate(d.rsn)}
suites = [s for s in json.loads((folder / "data" / "suites.json").read_text()) if float(s["t_star"]) == 1.0]
stats = {}
with open(folder / "out" / "suite_stats.csv") as f:
    for r in csv.DictReader(f):
        if r["case"] == "1" and r["response"] == "drift":
            stats[(float(r["R"]), int(r["n"]), r["method"], int(r["seed"]))] = (float(r["median"]), float(r["dispersion"]))
worst, f_by = 0.0, {}
for s in suites:
    rows = [row_of[q] for q in s["rsn"] if q in row_of]
    med, disp = sl.response(d, rows)
    for j, R in enumerate(sl.STRENGTHS):
        a = stats[(R, s["n"], s["method"], s["seed"])]
        worst = max(worst, abs(np.exp(med[j]) / a[0] - 1), abs(disp[j] - a[1]))
    if len(rows) == s["n"]:
        f_by.setdefault((s["method"], s["n"]), []).append(sl.mismatch(d, rows))
print("stored suites at T* = 1 s:", len(suites), "| largest difference from suite_stats.csv: %.1e" % worst)
for n in (10, 20, 30, 40):
    print(f"  n = {n}: median mismatch (Eq. 1) " + ", ".join(f"{m} {np.median(f_by[(m, n)]):.4f}" for m in ("cs_selection", "anneal", "coordinate_divn") if (m, n) in f_by))

import suitespot  # noqa: E402
from suitespot import build_pool, evaluate  # noqa: E402

all_rows = np.arange(len(d.rsn))
rng = np.random.default_rng(0)
for n in (20,):
    prob = sl.problem(d, all_rows, n)
    pool = build_pool(prob)
    print("pool:", len(pool.records), "| max feasible suite:", prob.max_feasible_suite_size())
    for level in sl.LEVELS:
        t = time.perf_counter(); rows = sl.select(prob, pool, level, 1, rng); cold = time.perf_counter() - t
        t = time.perf_counter(); rows = sl.select(prob, pool, level, 2, rng); warm = time.perf_counter() - t
        e = evaluate(prob, rows, d.log_scale[rows])
        med, disp = sl.response(d, rows)
        print(f"  {level:11s} first {cold:6.2f} s, next {warm:6.3f} s | mismatch {sl.mismatch(d, rows):.4f} (package {e['objective']:.4f}) | "
              f"median drift R=4 {100 * np.exp(med[1]):.2f}% | dispersion {disp[1]:.2f} | distinct {len(set(rows.tolist())) == n}")
# does a different candidate set of the same size compile again?
half = np.sort(rng.permutation(len(d.rsn))[:180])
prob = sl.problem(d, half, 20); pool = build_pool(prob)
for level in ("coordinate", "anneal"):
    t = time.perf_counter(); sl.select(prob, pool, level, 1); a = time.perf_counter() - t
    half2 = np.sort(rng.permutation(len(d.rsn))[:180]); prob2 = sl.problem(d, half2, 20); pool2 = build_pool(prob2)
    t = time.perf_counter(); sl.select(prob2, pool2, level, 1); b = time.perf_counter() - t
    print(f"  half pools, {level}: first set {a:.2f} s, another set of the same size {b:.3f} s")
