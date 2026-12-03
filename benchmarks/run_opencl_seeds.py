"""Run the unmodified OpenCL notebook of Shokrabadi et al. (2022) for chosen (suite size, seed) pairs, in its original
OpenCL mode (patched only to set nGM and seedValue and to dump results), and append the runs to
benchmarks/results/opencl/opencl_runs.json.  A pair that already has a finished run there is skipped.
Usage: python benchmarks/run_opencl_seeds.py 10:2 20:2 30:1"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "legacy/reports/legacy_opencl_vs_jax")
import benchmark_legacy_vs_jax as b  # noqa: E402

out = Path("benchmarks/results/opencl")
out.mkdir(parents=True, exist_ok=True)
runs = out / "opencl_runs.json"
rows = json.loads(runs.read_text()) if runs.exists() else []
for spec in sys.argv[1:]:
    n, seed = (int(v) for v in spec.split(":"))
    if any(r.get("n_gm") == n and r.get("seed") == seed and r.get("status") == "ok" for r in rows):
        print("skip", n, seed, "(done)", flush=True)
        continue
    t = time.perf_counter()
    try:
        p = b.run_legacy_opencl(n, out, force=True, triple_matrix_mode="original", seed=seed)
        rows.append({"n_gm": n, "seed": seed, "rep": 0, "seconds": p["seconds"], "wall": time.perf_counter() - t,
                     "device": p["device"], "rsn": list(map(str, p["rsn"])),
                     "scale_h": [float(v) for v in p["scale_factors_h"]], "status": "ok"})
    except Exception as exc:  # record failures
        rows.append({"n_gm": n, "seed": seed, "rep": 0, "status": "failed", "message": str(exc)[:300],
                     "wall": time.perf_counter() - t})
    print(rows[-1].get("status"), n, seed, round(rows[-1].get("seconds", float("nan")), 1), flush=True)
    runs.write_text(json.dumps(rows, indent=1))
