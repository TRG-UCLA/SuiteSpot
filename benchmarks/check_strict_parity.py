"""Does strict mode return the suites of the OpenCL notebook of Shokrabadi et al. (2022)?  Compares every OpenCL run in
benchmarks/results/opencl/ (records and horizontal scale factors) with the strict-mode suite for
the same suite size and seed (benchmarks/results/hv_strict_suites__*.json).
Writes benchmarks/results/strict_parity.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
strict = {}
for f in sorted(RES.glob("hv_strict_suites__*.json")):
    strict.update(json.loads(f.read_text()))

rows = []
for r in json.loads((RES / "opencl" / "opencl_runs.json").read_text()):
    if r.get("status") != "ok":
        continue
    n, seed = int(r["n_gm"]), int(r.get("seed", 1))
    scale = r.get("scale_h")
    if scale is None:   # runs logged before scale factors were stored: read the result file
        name = f"legacy_opencl_original_nGM_{n}.npz" if "fallback" not in r["device"] else f"legacy_opencl_nGM_{n}.npz"
        scale = np.load(RES / "opencl" / name, allow_pickle=True)["scale_factors_h"].astype(float).tolist()
    s = strict.get(f"{n}:{seed}")
    row = dict(n=n, seed=seed, rep=r.get("rep", 0), device=r["device"], opencl_seconds=r["seconds"])
    if s is None:
        row.update(compared=False)
    else:
        row.update(compared=True, same_records=list(map(str, r["rsn"])) == s["rsn"],
                   max_scale_diff=float(np.max(np.abs(np.asarray(scale) - np.asarray(s["scale_h"])))))
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(RES / "strict_parity.csv", index=False)
print(df.to_string(index=False))
