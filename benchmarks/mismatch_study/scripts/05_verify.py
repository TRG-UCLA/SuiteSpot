"""Independent recomputation of the headline numbers from the stored suites (plain numpy, no pandas, no SuiteSpot)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
p = json.loads((folder / "data" / "cs_problem.json").read_text())["1"]
rsn_all = np.array(p["pool_rsn"]); mu = np.array(p["mean_ln_sa"]); sd = np.array(p["stdev_ln_sa"])
y_all = np.array(p["pool_ln_sa_unscaled"]) + np.log(np.array(p["pool_scale"]))[:, None]
logs = {}
for r in csv.DictReader(open(folder / "out" / "response_table.csv")):
    if r["t_star_s"] == "1" and r["status"] == "completed":
        logs.setdefault((int(r["RSN"]), float(r["R"])), []).append(np.log(float(r["peak_story_drift_ratio"])))
keep = [i for i, q in enumerate(rsn_all) if all(len(logs.get((int(q), R), [])) == 2 for R in (2.0, 4.0, 8.0))]
y = y_all[keep]
drift4 = np.array([np.mean(logs[(int(rsn_all[i]), 4.0)]) for i in keep])
print("candidates with responses:", len(keep))

# split suites: disjoint halves, suites inside their halves, error of the median at R = 4
pairs = {}
bad = 0
for line in open(out / "split_suites.jsonl"):
    s = json.loads(line)
    perm = np.random.default_rng([s["seed"], 11]).permutation(len(keep))
    half = set(perm[:180].tolist()) if s["half"] == "A" else set(perm[180:360].tolist())
    rows = s["rows"]
    bad += int(not set(rows) <= half) + int(len(set(rows)) != s["n"])
    yy = y[rows]
    f = float(np.sum((yy.mean(0) - mu) ** 2) + 2 * np.sum((yy.std(0, ddof=1) - sd) ** 2))
    pairs.setdefault((s["level"], s["n"], s["seed"]), {})[s["half"]] = (float(drift4[rows].mean()), f)
print("split suites outside their half or with a repeated record:", bad)
rng = np.random.default_rng(1)
for n in (10, 20, 30, 40):
    line = []
    for level in ("random", "matched", "greedy1", "coordinate", "anneal"):
        d = np.array([v["A"][0] - v["B"][0] for (lv, nn, _), v in pairs.items() if lv == level and nn == n and len(v) == 2])
        err = np.sqrt(np.mean(d ** 2) / 2)
        boot = [np.sqrt(np.mean(rng.choice(d, len(d)) ** 2) / 2) for _ in range(2000)]
        lo, hi = np.percentile(boot, [5, 95])
        line.append(f"{level} {err:.3f} [{lo:.3f}, {hi:.3f}] ({len(d)})")
    print(f"n = {n}, R = 4, error of ln median with 90% bootstrap interval: " + "; ".join(line))
# largest stored-against-recomputed difference in mismatch for the split table
worst = 0.0
stored = {(r["level"], int(r["n"]), int(r["seed"]), r["half"]): float(r["mismatch"]) for r in csv.DictReader(open(out / "split.csv"))}
for (lv, nn, sd_), v in pairs.items():
    for h, (_, f) in v.items():
        worst = max(worst, abs(f / stored[(lv, nn, sd_, h)] - 1))
print("largest relative difference in mismatch, recomputed against stored: %.1e" % worst)
# is the difference between searched levels within noise?  paired test on d^2 for the splits both levels share, n = 20 and 40
for n in (20, 40):
    for a, b in (("greedy1", "anneal"), ("greedy1", "coordinate"), ("matched", "greedy1")):
        common = [k[2] for k in pairs if k[0] == a and k[1] == n and (b, n, k[2]) in pairs]
        da = np.array([pairs[(a, n, s)]["A"][0] - pairs[(a, n, s)]["B"][0] for s in common])
        db = np.array([pairs[(b, n, s)]["A"][0] - pairs[(b, n, s)]["B"][0] for s in common])
        diff = da ** 2 - db ** 2
        boot = [np.mean(rng.choice(diff, len(diff))) for _ in range(4000)]
        print(f"n = {n}: mean squared difference, {a} minus {b}: {diff.mean():+.2e}, 90% interval [{np.percentile(boot, 5):+.2e}, {np.percentile(boot, 95):+.2e}] ({len(common)} splits)")
