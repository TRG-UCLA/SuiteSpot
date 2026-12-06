"""Score every suite returned by the original OpenCL notebook of Shokrabadi et al. (2022) (original mode) with the same
double-precision objective, constraint check and diagnostics as the other methods.
Every feasible suite is also continued with coordinate descent, as the strict-mode suites are in
run_experiments.exp_hv_strict: on their scale grid and objective ("opencl+CD-grid") and with
continuous scales ("opencl+CD").
Writes benchmarks/results/hv_opencl.csv (seed index = notebook seedValue - 1, as in hv_strict)."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_experiments as rx  # noqa: E402
from suitespot import build_pool, optimize, problem_from_database  # noqa: E402
from run_experiments import evaluate  # noqa: E402  (adds the objective of Shokrabadi et al., squared weights)

cfg, tl, db_old, db, ts = rx.legacy_setup()
out = ROOT / "benchmarks" / "results" / "opencl"
rows, seen = [], set()
for r in json.loads((out / "opencl_runs.json").read_text()):
    if r.get("status") != "ok" or "fallback" in r["device"]:
        continue
    n, seed = int(r["n_gm"]), int(r.get("seed", 1))
    if (n, seed) in seen:          # repeated runs of the same case gave the same suite
        continue
    seen.add((n, seed))
    name = f"legacy_opencl_original{'' if seed == 1 else f'_seed{seed}'}_nGM_{n}.npz"
    d = np.load(out / name, allow_pickle=True)
    prob = problem_from_database(db, ts, n_select=n)
    pool = build_pool(prob)
    rec, ls = d["records"].astype(int), np.log(d["scale_factors_h"].astype(float))
    e = evaluate(prob, rec, ls)
    rows.append(dict(n=n, method="opencl", seed=seed - 1, seconds=r["seconds"], cold_seconds=np.nan,
                     pool=len(pool.records), max_feasible=pool.max_suite, **e))
    if e["feasible"]:
        prob_l = dataclasses.replace(prob, weight_mean=cfg.weight_mean**2, weight_std=cfg.weight_std**2)
        for tag, grid, pr in (("opencl+CD-grid", cfg.scales, prob_l), ("opencl+CD", None, prob)):
            p2 = optimize(pr, "coordinate", pool=pool, scale_grid=grid, initial=(rec, ls))
            e2 = evaluate(prob, p2.records, p2.log_scales)
            rows.append(dict(n=n, method=tag, seed=seed - 1, seconds=p2.seconds, cold_seconds=np.nan,
                             pool=len(pool.records), max_feasible=pool.max_suite, **e2))
df = pd.DataFrame(rows).sort_values(["n", "seed"])
df.to_csv(ROOT / "benchmarks" / "results" / "hv_opencl.csv", index=False)
print(df[["n", "method", "seed", "seconds", "objective", "legacy_objective", "feasible", "band_violating_records"]].to_string(index=False))
