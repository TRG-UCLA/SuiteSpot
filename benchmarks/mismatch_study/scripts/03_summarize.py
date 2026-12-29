"""Tables of the response-against-mismatch study (OUT/full.csv, OUT/split.csv)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
out = Path(sys.argv[1])
ORDER = ["random", "matched", "matched_opt", "greedy1", "greedy", "coordinate", "anneal"]
full = pd.read_csv(out / "full.csv")
split = pd.read_csv(out / "split.csv")

# mean share of records that two suites of an ensemble have in common
counts = {}
for line in open(out / "full_suites.jsonl"):
    s = json.loads(line)
    c = counts.setdefault((s["level"], s["n"]), {"k": 0, "rec": {}, "suites": set()})
    c["k"] += 1
    c["suites"].add(tuple(s["rows"]))
    for r in s["rows"]:
        c["rec"][r] = c["rec"].get(r, 0) + 1
overlap = {key: (sum(v * (v - 1) for v in c["rec"].values()) / (c["k"] * (c["k"] - 1) * key[1]), len(c["suites"]), len(c["rec"]))
           for key, c in counts.items()}

rows = []
for (n, level), g in full.groupby(["n", "level"]):
    r = dict(n=n, level=level, suites=len(g), mismatch_median=g.mismatch.median(), mismatch_q10=g.mismatch.quantile(0.1), mismatch_q90=g.mismatch.quantile(0.9),
             share_from_means=float((g.mismatch_mean / g.mismatch).median()),
             overlap=overlap[(level, n)][0], distinct=overlap[(level, n)][1], records_used=overlap[(level, n)][2])
    for R in (2, 4, 8):
        r[f"median_R{R}_pct"] = 100 * np.exp(g[f"lnmed_R{R}"].mean())
        r[f"sd_lnmed_R{R}"] = g[f"lnmed_R{R}"].std(ddof=1)
        r[f"disp_R{R}"] = g[f"disp_R{R}"].mean()
        r[f"sd_disp_R{R}"] = g[f"disp_R{R}"].std(ddof=1)
    rows.append(r)
F = pd.DataFrame(rows)
F["level"] = pd.Categorical(F.level, ORDER, ordered=True)
F = F.sort_values(["n", "level"]).reset_index(drop=True)
ref = F[F.level == "anneal"].set_index("n")
for R in (2, 4, 8):
    F[f"shift_R{R}_pct"] = 100 * (F[f"median_R{R}_pct"].values / ref.loc[F.n.values, f"median_R{R}_pct"].values - 1)
F.to_csv(out / "summary_full.csv", index=False)

rows = []
for (n, level), g in split.groupby(["n", "level"]):
    a = g[g.half == "A"].set_index("seed"); b = g[g.half == "B"].set_index("seed")
    j = a.merge(b, left_index=True, right_index=True, how="inner", suffixes=("_a", "_b"))
    r = dict(n=n, level=level, pairs=len(j), mismatch_median=g.mismatch.median())
    for R in (2, 4, 8):
        dm = j[f"lnmed_R{R}_a"] - j[f"lnmed_R{R}_b"]
        dd = j[f"disp_R{R}_a"] - j[f"disp_R{R}_b"]
        r[f"err_lnmed_R{R}"] = float(np.sqrt(np.mean(dm ** 2) / 2))
        r[f"err_disp_R{R}"] = float(np.sqrt(np.mean(dd ** 2) / 2))
        r[f"median_R{R}_pct"] = 100 * np.exp(g[f"lnmed_R{R}"].mean())
        r[f"disp_R{R}"] = g[f"disp_R{R}"].mean()
    rows.append(r)
S = pd.DataFrame(rows)
S["level"] = pd.Categorical(S.level, ORDER, ordered=True)
S = S.sort_values(["n", "level"]).reset_index(drop=True)
S.to_csv(out / "summary_split.csv", index=False)

show = int(sys.argv[2]) if len(sys.argv) > 2 else 20
print(f"ALL CANDIDATES, n = {show}: mismatch; typical median drift (%) and its seed-to-seed sd (log); dispersion and its sd; overlap")
cols = ["level", "suites", "mismatch_median", "share_from_means", "median_R2_pct", "sd_lnmed_R2", "median_R4_pct", "sd_lnmed_R4", "median_R8_pct", "sd_lnmed_R8",
        "disp_R4", "sd_disp_R4", "overlap", "distinct", "records_used"]
print(F[F.n == show][cols].round(4).to_string(index=False))
print("\nALL CANDIDATES, R = 4, by suite size: mismatch | shift of the typical median from the annealed level (%) | seed-to-seed sd of ln median")
for q, name in (("mismatch_median", "mismatch"), ("shift_R4_pct", "shift %"), ("sd_lnmed_R4", "sd ln median"), ("disp_R4", "dispersion"), ("overlap", "overlap")):
    print(name); print(F.pivot(index="n", columns="level", values=q).round(4).to_string())
print("\nINDEPENDENT HALVES: error of the estimate = rms difference between halves / sqrt(2)")
for q, name in (("mismatch_median", "mismatch (median over both halves)"), ("err_lnmed_R2", "error of ln median, R = 2"), ("err_lnmed_R4", "error of ln median, R = 4"),
                ("err_lnmed_R8", "error of ln median, R = 8"), ("err_disp_R4", "error of dispersion, R = 4"), ("disp_R4", "mean dispersion, R = 4"), ("median_R4_pct", "typical median drift %, R = 4")):
    print(name); print(S.pivot(index="n", columns="level", values=q).round(4).to_string())
