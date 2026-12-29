"""Summary tables of the trial (out/run1/results.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
out_dir = Path(sys.argv[1])
df = pd.read_csv(out_dir / "results.csv")
df["failed"] = df["error"].notna() & (df["error"].astype(str).str.len() > 0)
ok = df[~df["failed"]].copy()
print("rows:", len(df), "| failed:", int(df["failed"].sum()))
print(df[df["failed"]][["case", "n", "seed", "method", "error"]].to_string(index=False))

# ---- integrity
for col in ("unique", "scale_in_bounds", "scale_as_conditioned"):
    v = ok[col].astype(str)
    print(f"{col}: all True = {bool((v == 'True').all())}", "" if (v == "True").all() else ok[v != "True"][["case", "n", "seed", "method", col]].head().to_string())
rep = ok.groupby("method")["repeat_identical"].apply(lambda s: float((s.astype(str) == "True").mean()))
print("share of runs whose repeat gave the identical suite:\n", rep.round(3).to_string())

ORDER = ["djura-default", "djura-10x10", "djura-50-passes", "djura-100-passes", "ss-greedy", "ss-coordinate", "ss-anneal-64", "ss-anneal-8"]

# ---- convergence of Djura's greedy: 50 against 100 passes
a = ok[ok.method == "djura-50-passes"].set_index(["case", "n", "seed"])["objective_divn"]
b = ok[ok.method == "djura-100-passes"].set_index(["case", "n", "seed"])["objective_divn"]
j = pd.concat([a, b], axis=1, keys=["p50", "p100"]).dropna()
print("\nDjura, 50 against 100 passes: identical objective in %d of %d runs; largest relative difference %.2e" % (
    int((np.abs(j.p50 - j.p100) <= 1e-12 * j.p100).sum()), len(j), float(np.max(np.abs(j.p50 / j.p100 - 1)))))

# ---- medians over seeds
print("\nMedian over seeds of the objective Djura's search reduces (weights 1 and 2, divisor n)")
t = ok.pivot_table(index=["case", "n"], columns="method", values="objective_divn", aggfunc="median")
t = t[[c for c in ORDER if c in t.columns]]
print(t.round(5).to_string())

print("\nPaired by seed: objective relative to Djura's default (median of ratios; share of seeds lower)")
base = ok[ok.method == "djura-default"].set_index(["case", "n", "seed"])["objective_divn"]
rows = []
for m in ORDER[1:]:
    cur = ok[ok.method == m].set_index(["case", "n", "seed"])["objective_divn"]
    jj = pd.concat([base, cur], axis=1, keys=["base", "cur"]).dropna()
    if jj.empty:
        continue
    jj["ratio"] = jj.cur / jj.base
    g = jj.groupby(level=["case", "n"])
    r = pd.DataFrame({"median_ratio": g["ratio"].median(), "lower": g.apply(lambda d: int((d.cur < d.base * (1 - 1e-9)).sum())),
                      "pairs": g.size()})
    r["method"] = m
    rows.append(r.reset_index())
rr = pd.concat(rows)
print(rr.pivot_table(index=["case", "n"], columns="method", values="median_ratio")[[c for c in ORDER[1:] if c in rr.method.unique()]].round(3).to_string())
print("\nseeds (of the pairs available) in which the method is lower than Djura's default")
low = rr.assign(txt=rr.lower.astype(str) + "/" + rr.pairs.astype(str)).pivot_table(index=["case", "n"], columns="method", values="txt", aggfunc="first")
print(low[[c for c in ORDER[1:] if c in low.columns]].to_string())

print("\nPaired by seed: SuiteSpot against Djura run to convergence (100 passes, tolerance off): median ratio; seeds lower")
base = ok[ok.method == "djura-100-passes"].set_index(["case", "n", "seed"])["objective_divn"]
for m in ("ss-greedy", "ss-coordinate", "ss-anneal-64", "ss-anneal-8"):
    cur = ok[ok.method == m].set_index(["case", "n", "seed"])["objective_divn"]
    jj = pd.concat([base, cur], axis=1, keys=["base", "cur"]).dropna()
    if jj.empty:
        continue
    jj["ratio"] = jj.cur / jj.base
    g = jj.groupby(level=["case", "n"])
    print(m, {k: f"{v:.3f} ({int((d.cur < d.base * (1 - 1e-9)).sum())}/{len(d)})" for (k, d), v in zip(g, g["ratio"].median())})

print("\nBy case, all sizes and seeds pooled: median ratio to Djura's default, and to Djura at 100 passes")
for ref in ("djura-default", "djura-100-passes"):
    base = ok[ok.method == ref].set_index(["case", "n", "seed"])["objective_divn"]
    line = {}
    for m in ORDER:
        if m == ref:
            continue
        cur = ok[ok.method == m].set_index(["case", "n", "seed"])["objective_divn"]
        jj = pd.concat([base, cur], axis=1, keys=["base", "cur"]).dropna()
        if jj.empty:
            continue
        r = (jj.cur / jj.base).groupby(level="case").agg(["median", "min", "max", "size"])
        line[m] = r
    print("reference:", ref)
    print(pd.concat(line, axis=1).round(3).to_string())

print("\nDjura's own error measures, median over seeds: largest error of the median (%), of the standard deviation (%)")
for col in ("median_error_pct", "std_error_pct"):
    t = ok.pivot_table(index=["case", "n"], columns="method", values=col, aggfunc="median")
    print(col)
    print(t[[c for c in ORDER if c in t.columns]].round(2).to_string())

print("\nKolmogorov-Smirnov rejections per suite (mean over seeds, of the IMs with a spread)")
t = ok.pivot_table(index=["case", "n"], columns="method", values="ks_rejections", aggfunc="mean")
print(t[[c for c in ORDER if c in t.columns]].round(2).to_string())

print("\nSeconds per selection on this machine (median over seeds; second call)")
t = ok.pivot_table(index=["case", "n"], columns="method", values="seconds", aggfunc="median")
print(t[[c for c in ORDER if c in t.columns]].round(3).to_string())
print("first call of a new array size (SuiteSpot, includes compilation), median:")
t = ok[ok.method.str.startswith("ss-")].pivot_table(index=["case"], columns="method", values="cold_seconds", aggfunc="median")
print(t.round(2).to_string())

print("\nRecords from one earthquake: largest count in a suite (median over seeds), and distinct recordings")
t = ok.pivot_table(index=["case", "n"], columns="method", values="max_per_event", aggfunc="median")
print(t[[c for c in ORDER if c in t.columns]].to_string())
print("usable candidates by case:", ok.groupby("case")["usable"].first().to_dict())
