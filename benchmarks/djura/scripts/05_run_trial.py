"""Trial comparison of Djura 2.3.0 and SuiteSpot 1.0.0 on targets built by Djura.

Usage: python 05_run_trial.py input1.json OUT_DIR CASE [sizes] [seeds]
       CASE is A, B, C (conditional, Sa(1 s) = 0.7, 0.3, 0.1 g) or U (unconditional spectrum, screened)
       sizes and seeds are comma-separated (default 10,20,30,40 and 1..10)

For each case the target and the candidate table come from Djura.  Djura selects with three settings;
SuiteSpot selects from the same candidates with the same scale rule and bounds, minimizing the quantity
Djura's greedy search reduces.  Every suite is scored by trial_lib.score.  Rows are appended to
OUT_DIR/results.csv and suites to OUT_DIR/suites.jsonl; finished (case, n, seed, method) rows are skipped.
"""
from __future__ import annotations

import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_lib as tl  # noqa: E402

inp = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(sys.argv[2])
case = sys.argv[3]
sizes = [int(v) for v in (sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else "10,20,30,40".split(","))]
seeds = [int(v) for v in (sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else map(str, range(1, 11)))]
out_dir.mkdir(parents=True, exist_ok=True)

CASES = {
    "A": dict(kind="conditional", im_star=0.7, limits={}),
    "B": dict(kind="conditional", im_star=0.3, limits={}),
    "C": dict(kind="conditional", im_star=0.1, limits={}),
    "U": dict(kind="unconditional", limits={"magnitude": [5.3, 7.3], "Rjb": [0, 50]}),
}
DJURA = {
    "djura-default": dict(over={}, tolerance_off=False),                                   # 1 greedy pass, 1 replicate
    "djura-10x10": dict(over={"greedy-loops": 10, "nreplicate": 10}, tolerance_off=False),  # documented inputs only
    "djura-50-passes": dict(over={"greedy-loops": 50}, tolerance_off=True),                 # 10% tolerance check disabled
    "djura-100-passes": dict(over={"greedy-loops": 100}, tolerance_off=True),
}
SUITESPOT = {
    "conditional": {
        "ss-greedy": dict(method="greedy", init="sample-optimal"),
        "ss-coordinate": dict(method="coordinate", init="sample-optimal"),
        "ss-anneal-64": dict(method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20),
    },
    "unconditional": {   # 8 chains: 64 take about 50 s a call on the two cores of this machine
        "ss-greedy": dict(method="greedy", init="sample-optimal"),
        "ss-coordinate": dict(method="coordinate", init="sample-optimal"),
        "ss-anneal-64": dict(method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20),
    },
}


def case_input(c: dict) -> dict:
    d = copy.deepcopy(inp)
    d["context_limits"] = c["limits"]
    if c["kind"] == "conditional":
        d["im-star"]["value"] = c["im_star"]
        return d
    d.pop("im-star")
    d["gmms"] = [{"SA": {"names": ["BooreEtAl2020"], "weights": [1.0]}}]
    d["ruptures"] = [dict(d["ruptures"][0], weight=1.0)]
    d["imi"] = [s for s in d["imi"] if s.startswith("SA")]   # 2.3.0 gives period-independent IMs sigma = 1 in unconditional targets
    return d


cfg = CASES[case]
base = case_input(cfg)
res_path, suites_path = out_dir / "results.csv", out_dir / "suites.jsonl"
done = set()
if res_path.exists():
    with open(res_path) as f:
        for r in csv.DictReader(f):
            done.add((r["case"], int(r["n"]), int(r["seed"]), r["method"]))
FIELDS = ["case", "n", "seed", "method", "seconds", "cold_seconds", "usable", "objective_divn", "objective_eq1",
          "median_error_pct", "std_error_pct", "ks_rejections", "ks_max", "correlation_rmse", "unique",
          "scale_in_bounds", "scale_as_conditioned", "max_per_event", "n_events", "n_recordings", "scale_min", "scale_max",
          "djura_median_error", "djura_std_error", "repeat_identical", "error"]


def write(row: dict, rows, log_scales) -> None:
    new = not res_path.exists()
    with open(res_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
    with open(suites_path, "a") as f:
        f.write(json.dumps(dict(case=row["case"], n=row["n"], seed=row["seed"], method=row["method"],
                                rows=[int(v) for v in rows], log_scales=[float(v) for v in log_scales])) + "\n")


import suitespot  # noqa: E402
from suitespot import evaluate, optimize  # noqa: E402

g0 = tl.djura_objects(base, num_records=max(sizes), seed=1)
dp = tl.extract_problem(g0, max(sizes), cfg["limits"])
usable = int(dp.usable.sum())
print(f"case {case}: {dp.x.shape[0]} candidates, {usable} usable, {len(dp.mu)} coordinates", flush=True)
g0.select()   # compiles Djura's greedy step before anything is timed

for n in sizes:
    prob = tl.suitespot_problem(dp, n, "n")
    ss_cold = {}
    for seed in seeds:
        # ---------------- Djura
        for name, v in DJURA.items():
            if (case, n, seed, name) in done:
                continue
            g = tl.djura_objects(base, num_records=n, seed=seed, **v["over"])
            if v["tolerance_off"]:
                g._parent.TOLERANCE = -1.0      # the 10% check after each pass can then never stop the search
            t = time.perf_counter()
            try:
                rec = g.select()
            except ValueError as ex:      # Djura stops when a slot has no record within the scale bounds
                with open(res_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(
                        {**{k: "" for k in FIELDS}, "case": case, "n": n, "seed": seed, "method": name,
                         "usable": usable, "error": " ".join(str(ex).split())[:160]})
                print(f"   {name} n {n} seed {seed}: Djura raised {type(ex).__name__}", flush=True)
                continue
            first = time.perf_counter() - t
            rows, ls = tl.djura_suite_rows(dp, rec["selected_scaled_best"])
            t = time.perf_counter()
            rec2 = g.select()
            second = time.perf_counter() - t
            rows2, ls2 = tl.djura_suite_rows(dp, rec2["selected_scaled_best"])
            same = bool(np.array_equal(rows, rows2) and np.allclose(ls, ls2, rtol=0, atol=1e-12))
            theirs = np.log(np.asarray(rec["selected_scaled_best"]["Scaled_IMs"], dtype=np.float64))
            assert np.max(np.abs(tl.scaled(dp, rows, ls) - theirs)) < 1e-9, "candidate table differs from Djura's"
            s = tl.score(dp, rows, ls)
            b = rec["selected_scaled_best"]
            assert abs(s["median_error_pct"] - float(b["median_error"])) < 1e-6 * max(1.0, s["median_error_pct"]), (s["median_error_pct"], b["median_error"])
            assert abs(s["std_error_pct"] - float(b["std_error"])) < 1e-6 * max(1.0, s["std_error_pct"]), (s["std_error_pct"], b["std_error"])
            e = evaluate(prob, rows, ls)
            assert abs(e["objective"] - s["objective_divn"]) <= 1e-9 * max(1.0, s["objective_divn"]), (e["objective"], s["objective_divn"])
            write(dict(case=case, n=n, seed=seed, method=name, seconds=min(first, second), cold_seconds=first, usable=usable,
                       scale_min=float(np.exp(ls.min())), scale_max=float(np.exp(ls.max())),
                       djura_median_error=float(b["median_error"]), djura_std_error=float(b["std_error"]),
                       repeat_identical=same, **s), rows, ls)
        # ---------------- SuiteSpot
        for name, spec in SUITESPOT[cfg["kind"]].items():
            if (case, n, seed, name) in done:
                continue
            t = time.perf_counter()
            r = optimize(prob, seed=seed, **spec)
            first = time.perf_counter() - t
            if name not in ss_cold:
                ss_cold[name] = first
            t = time.perf_counter()
            r2 = optimize(prob, seed=seed, **spec)
            second = time.perf_counter() - t
            same = bool(np.array_equal(r.records, r2.records) and np.allclose(r.log_scales, r2.log_scales, rtol=0, atol=1e-12))
            rows, ls = np.asarray(r2.records), np.asarray(r2.log_scales, dtype=np.float64)
            s = tl.score(dp, rows, ls)
            if cfg["kind"] == "conditional":   # the returned scale factors carry single-precision rounding
                s["scale_as_conditioned"] = bool(np.max(np.abs(ls - dp.log_sf[rows])) < 1e-6)
            e = evaluate(prob, rows, ls)
            assert e["feasible"], (case, n, seed, name)
            assert abs(e["objective"] - s["objective_divn"]) <= 1e-9 * max(1.0, s["objective_divn"]), (e["objective"], s["objective_divn"])
            write(dict(case=case, n=n, seed=seed, method=name, seconds=second, cold_seconds=ss_cold[name], usable=usable,
                       scale_min=float(np.exp(ls.min())), scale_max=float(np.exp(ls.max())), repeat_identical=same, **s), rows, ls)
        print(f"case {case} n {n} seed {seed} done", flush=True)
print("finished", case, sizes, flush=True)
