"""Numbers and table of the Djura example in the paper (Section 5.8, Table 5).

Reads results.csv, suites.jsonl, local_optimum_check.csv, event_cap_runs.csv and event_cap_feasibility.csv of the two
sessions on the benchmark machine (SuiteSpot on the GPU and on the CPU; Djura runs on the CPU in both) and, if present,
the run on the second machine.  Prints every number the section quotes and writes the body of Table 5.
Needs only numpy.

    python scripts/10_paper_numbers.py [out/gpu out/cpu [out/second_machine]] > out/paper_numbers.txt
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
G = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out" / "gpu"
C = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "out" / "cpu"
S = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "out" / "second_machine"
CASES = "ABCU"
OBJ = "objective_divn"      # the quantity Djura's greedy search reduces: weights 1 and 2, divisor n
ANNEAL, CD = "ss-anneal-64", "ss-coordinate"
DEFAULT, TEN, CONVERGED = "djura-default", "djura-10x10", "djura-100-passes"


def load(path):
    rows, errors = {}, []
    with open(path / "results.csv") as f:
        for r in csv.DictReader(f):
            key = (r["case"], int(r["n"]), int(r["seed"]), r["method"])
            assert key not in rows, key
            (errors.append(key) if r["error"] else rows.__setitem__(key, r))
    return rows, errors


def suites(path):
    out = {}
    with open(path / "suites.jsonl") as f:
        for line in f:
            s = json.loads(line)
            out[(s["case"], s["n"], s["seed"], s["method"])] = sorted(s["rows"])
    return out


def med(v):
    return float(np.median(np.asarray(v, float)))


def ratios(rows, num, den):
    """Per case: the ratios of the objectives of the pairs (same suite size and seed)."""
    out = {}
    for case in CASES:
        out[case] = np.array([float(r[OBJ]) / float(rows[(k[0], k[1], k[2], den)][OBJ]) for k, r in rows.items()
                              if k[0] == case and k[3] == num and (k[0], k[1], k[2], den) in rows])
    return out


def seconds40(rows, method, case):
    return [float(r["seconds"]) for k, r in rows.items() if k[0] == case and k[1] == 40 and k[3] == method]


def sec(x):
    """Seconds with two significant digits (three decimals below 0.1 s)."""
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


def rat(x):
    return f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


(g, g_err), (c, c_err) = load(G), load(C)
print(f"GPU session: {len(g)} completed runs; CPU session: {len(c)}.")
print("Runs that ended with an error (the same in both sessions):", sorted(set(g_err)))
assert sorted(g_err) == sorted(c_err)
usable = {case: {int(r["usable"]) for k, r in g.items() if k[0] == case}.pop() for case in CASES}
print("Candidates:", usable)

print("\n1. Ratios of objectives, SuiteSpot / Djura, paired by suite size and seed (median; pairs in which SuiteSpot is lower)")
R = {}
for key, num, den in (("annealed / default", ANNEAL, DEFAULT), ("annealed / 10 passes and 10 sets", ANNEAL, TEN),
                      ("annealed / run to convergence", ANNEAL, CONVERGED), ("CD / run to convergence", CD, CONVERGED)):
    rg, rc = ratios(g, num, den), ratios(c, num, den)
    for case in CASES:      # the two sessions give the same table entries
        assert rat(med(rg[case])) == rat(med(rc[case])) and int((rg[case] < 1).sum()) == int((rc[case] < 1).sum()), (key, case)
    R[key] = rg
    allv = np.concatenate([rg[x] for x in CASES])
    print(f"   {key}: " + " | ".join(f"{x} {rat(med(rg[x]))} ({int((rg[x] < 1).sum())}/{len(rg[x])}), lower by {100 * (1 - med(rg[x])):.0f}%"
                                     for x in CASES) + f" || lower in {int((allv < 1).sum())} of {len(allv)} pairs")
exc = sorted(float(v) for x in CASES for v in R["annealed / run to convergence"][x] if v >= 1)
print("   annealed above Djura run to convergence:", [f"{100 * (v - 1):.0f}% higher" for v in exc],
      "in case(s)", sorted({x for x in CASES if (R['annealed / run to convergence'][x] >= 1).any()}))

print("\n2. Djura's suites that no single replacement improves (cases A to C, 40 suites each), and the median gain still available")
loc = defaultdict(list)
with open(G / "local_optimum_check.csv") as f:
    for r in csv.DictReader(f):
        loc[(r["case"], r["method"])].append(float(r["gain"]))
for m in (DEFAULT, TEN, CONVERGED, CD, ANNEAL):
    print(f"   {m}: " + " | ".join(f"{x} {sum(1 for v in loc[(x, m)] if v <= 1e-9)}/{len(loc[(x, m)])}, median gain {100 * med(loc[(x, m)]):.0f}%" for x in "ABC"))

print("\n3. Djura's error measures for 40 records, median over seeds: largest error of the medians / of the standard deviations, %")
for case in "AB":
    print(f"   case {case}: " + " | ".join(
        m + " " + "/".join(f"{med([float(r[f]) for k, r in g.items() if k[0] == case and k[1] == 40 and k[3] == m]):.1f}"
                           for f in ("median_error_pct", "std_error_pct")) for m in (DEFAULT, ANNEAL)))

print("\n4. Event cap of 3 (annealed Gibbs sampling, 20 and 40 records)")
with open(G / "event_cap_feasibility.csv") as f:
    print("   largest feasible suite:", {r["case"]: int(r["max_suite_cap3"]) for r in csv.DictReader(f)})
cap = defaultdict(dict)
with open(G / "event_cap_runs.csv") as f:
    for r in csv.DictReader(f):
        cap[(r["case"], int(r["n"]))][int(r["seed"])] = float(r[OBJ])
for (case, n), d in sorted(cap.items()):
    a = med([d[s] / float(g[(case, n, s, ANNEAL)][OBJ]) for s in d])
    b = med([d[s] / float(g[(case, n, s, DEFAULT)][OBJ]) for s in d])
    print(f"   case {case}, {n} records: {100 * (a - 1):+.0f}% against no cap; {100 * (b - 1):+.0f}% against Djura's default without a cap")

print("\n5. Seconds for 40 records, repeated call, median over the 10 seeds (Djura: both sessions, 20 runs)")
T = {}
for m in (DEFAULT, TEN, CONVERGED):
    T[m] = {x: med(seconds40(g, m, x) + seconds40(c, m, x)) for x in CASES}
    assert all(abs(med(seconds40(g, m, x)) / med(seconds40(c, m, x)) - 1) < 0.04 for x in CASES), m
T["annealed, GPU"] = {x: med(seconds40(g, ANNEAL, x)) for x in CASES}
T["annealed, CPU"] = {x: med(seconds40(c, ANNEAL, x)) for x in CASES}
T["CD, GPU"] = {x: med(seconds40(g, CD, x)) for x in CASES}
T["CD, CPU"] = {x: med(seconds40(c, CD, x)) for x in CASES}
for k, v in T.items():
    print(f"   {k}: " + " | ".join(f"{x} {sec(v[x])}" for x in CASES))
cold = [float(r["cold_seconds"]) for k, r in g.items() if k[3] == ANNEAL]
print(f"   first call of annealed Gibbs sampling on the GPU, with compilation: {min(cold):.1f} to {max(cold):.1f} s")

print("\n6. GPU session against CPU session: suites with the same records")
sg, sc = suites(G), suites(C)
for m in (ANNEAL, CD):
    print(f"   {m}: " + " | ".join(f"{x} {sum(1 for k in sg if k[0] == x and k[3] == m and sg[k] == sc[k])}/{sum(1 for k in sg if k[0] == x and k[3] == m)}" for x in CASES))

if (S / "results.csv").exists():
    print("\n7. Second machine (Djura's suites for a seed depend on the signs of two eigenvectors; see the README)")
    s, _ = load(S)
    ss = suites(S)
    for m in (DEFAULT, TEN, CONVERGED):
        keys = [k for k in sg if k[0] == "A" and k[3] == m and k in ss]
        print(f"   case A, {m}: Djura's suite differs in {sum(1 for k in keys if ss[k] != sg[k])} of {len(keys)} problems;"
              + " cases B and C: " + str(sum(1 for k in sg if k[0] in "BC" and k[3] == m and k in ss and ss[k] != sg[k])))
    for m in (ANNEAL, CD):
        keys = [k for k in sg if k[0] in "ABC" and k[3] == m and k in ss]
        print(f"   cases A to C, {m}: SuiteSpot's suite has the same records in {sum(1 for k in keys if ss[k] == sg[k])} of {len(keys)} problems")
    r2 = ratios(s, ANNEAL, DEFAULT)["A"]
    print(f"   case A, annealed / Djura's default: median {rat(med(r2))} on the second machine, {rat(med(R['annealed / default']['A']))} on the benchmark machine")

body = ["Candidates & " + " & ".join(f"\\num{{{usable[x]}}}" for x in CASES) + r" \\", r"\addlinespace",
        r"\multicolumn{5}{@{}l}{\emph{Ratio of objectives, annealed Gibbs sampling to Djura}} \\"]
cell = lambda key, x: f"{rat(med(R[key][x]))} ({int((R[key][x] < 1).sum())}/{len(R[key][x])})"
for label, key in (("Djura, default", "annealed / default"), ("Djura, 10 passes and 10 sets", "annealed / 10 passes and 10 sets"),
                   ("Djura, run to convergence", "annealed / run to convergence")):
    body.append(f"{label} & " + " & ".join(cell(key, x) for x in CASES) + r" \\")
body += [r"\addlinespace", r"\multicolumn{5}{@{}l}{\emph{Ratio of objectives, CD to Djura}} \\",
         "Djura, run to convergence & " + " & ".join(cell("CD / run to convergence", x) for x in CASES) + r" \\",
         r"\addlinespace", r"\multicolumn{5}{@{}l}{\emph{Time for 40 records, s}} \\"]
for label, key in (("Djura, default", DEFAULT), ("Djura, 10 passes and 10 sets", TEN), ("Djura, run to convergence", CONVERGED),
                   ("Annealed Gibbs sampling, GPU", "annealed, GPU"), ("Annealed Gibbs sampling, CPU", "annealed, CPU"),
                   ("CD, GPU", "CD, GPU"), ("CD, CPU", "CD, CPU")):
    body.append(f"{label} & " + " & ".join(sec(T[key][x]) for x in CASES) + r" \\")
(G.parent / "table_djura.tex").write_text("\n".join(body) + "\n")
print(f"\nBody of Table 5 written to {(G.parent / 'table_djura.tex').name}")
