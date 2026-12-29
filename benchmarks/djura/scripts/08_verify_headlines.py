"""Recompute the headline numbers of the trial from the stored suites, without the summary script and
without the objective functions of either package: scaled log IMs are rebuilt from Djura's candidate
table, and the objective is written out again here."""
import copy
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_lib as tl  # noqa: E402  (only to rebuild Djura's candidate table)

inp = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(sys.argv[2])


def case_problem(case):
    d = copy.deepcopy(inp)
    limits = {}
    if case == "U":
        limits = {"magnitude": [5.3, 7.3], "Rjb": [0, 50]}
        d.pop("im-star")
        d["gmms"] = [{"SA": {"names": ["BooreEtAl2020"], "weights": [1.0]}}]
        d["ruptures"] = [dict(d["ruptures"][0], weight=1.0)]
        d["imi"] = [s for s in d["imi"] if s.startswith("SA")]
    else:
        d["im-star"]["value"] = {"A": 0.7, "B": 0.3, "C": 0.1}[case]
    d["context_limits"] = limits
    g = tl.djura_objects(d, num_records=40, seed=1)
    return tl.extract_problem(g, 40, limits)


obj = {}
viol = 0
for case in "ABCU":
    dp = case_problem(case)
    lim = np.log(dp.max_sf) + 1e-9
    for line in open(out_dir / "suites.jsonl"):
        s = json.loads(line)
        if s["case"] != case:
            continue
        rows, c = np.array(s["rows"]), np.array(s["log_scales"])
        y = dp.x[rows] + c[:, None] * dp.alpha[None, :]
        n = len(rows)
        m = y.sum(0) / n
        sd = np.sqrt(((y - m) ** 2).sum(0) / n)
        obj[(case, s["n"], s["seed"], s["method"])] = float(((m - dp.mu) ** 2).sum() + 2 * ((sd - dp.sigma) ** 2).sum())
        viol += int(len(set(rows.tolist())) != n) + int(np.any(np.abs(c) > lim)) + int(n != s["n"])
print("suites:", len(obj), "| suites with a repeated record, a scale factor out of bounds or a wrong size:", viol)

# agreement with the values stored during the runs
worst = 0.0
with open(out_dir / "results.csv") as f:
    for r in csv.DictReader(f):
        if r["error"]:
            continue
        k = (r["case"], int(r["n"]), int(r["seed"]), r["method"])
        worst = max(worst, abs(obj[k] / float(r["objective_divn"]) - 1))
print("largest relative difference from the objective stored during the runs: %.1e" % worst)


def ratios(case, num, den):
    out = []
    for (c, n, s, m), v in obj.items():
        if c == case and m == num and (c, n, s, den) in obj:
            out.append(v / obj[(c, n, s, den)])
    return np.array(out)


for num, den in (("ss-anneal-64", "djura-default"), ("ss-anneal-64", "djura-100-passes"), ("ss-coordinate", "djura-default"),
                 ("ss-coordinate", "djura-100-passes"), ("djura-default", "djura-100-passes"),
                 ("ss-anneal-8", "djura-default"), ("ss-anneal-8", "djura-100-passes"), ("ss-greedy", "djura-default")):
    parts = []
    for case in "ABCU":
        r = ratios(case, num, den)
        if len(r):
            parts.append(f"{case}: median {np.median(r):.3f}, lower in {int((r < 1 - 1e-9).sum())}/{len(r)}")
    print(f"{num} / {den} ->", " | ".join(parts))

cond = np.concatenate([ratios(c, "ss-anneal-64", "djura-default") for c in "ABC"])
print("conditional cases pooled, annealing / Djura default: lower in %d of %d, median %.3f, range %.3f to %.3f" % (
    int((cond < 1).sum()), len(cond), np.median(cond), cond.min(), cond.max()))
by_n = defaultdict(list)
for (c, n, s, m), v in obj.items():
    if c == "U" and m == "ss-coordinate" and (c, n, s, "djura-default") in obj:
        by_n[n].append(obj[(c, n, s, "djura-default")] / v)
print("unconditional, Djura default / SuiteSpot coordinate descent (times lower), median by suite size:",
      {n: round(float(np.median(v)), 1) for n, v in sorted(by_n.items())})
