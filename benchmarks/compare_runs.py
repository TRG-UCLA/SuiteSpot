"""Compare the result files of two runs of ``run_all.sh``, row by row.

    python benchmarks/compare_runs.py OLD_RESULTS NEW_RESULTS [--tol 1e-6] [--rows 20] [--only hv_quality]

Files with the same name in both folders are joined on their key columns (suite size, method, seed, ...).
For every file and method it prints how many objectives agree within ``tol`` (relative), the largest
difference, how many rows got better or worse, changes of the pool size and of feasibility, and the
ratio of the run times (new / old, median).  Rows found in one folder only are counted.

Differences that are expected from the code, not errors (printed as notes next to the rows they explain):
  * greedy on conditionally scaled problems (cs_quality): the benchmark used to pass a scale grid, which
    replaced the fixed scale factors; it no longer does;
  * runs without a band (scaling, memory): records with a missing or non-positive value are now left out
    of the pool, where they used to be clipped (20,936 records of 21,539 are valid in the H+V database);
  * annealing chains recompute their objective once per sweep, which can change an acceptance.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

KEYS = ("backend", "case", "problem", "t_star", "band", "band_sigma", "cap", "factor", "S", "n", "method", "budget",
        "joint_scales", "max_sweeps", "weight_corr", "score_chunk", "seed", "rep", "device")
OBJECTIVES = ("objective", "mean_objective")
COUNTS = ("pool", "max_feasible", "max_suite", "feasible_records", "feasible")
TIMES = ("seconds", "second_seconds", "first_seconds")


def read(path: Path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    keys = [k for k in KEYS if rows and k in rows[0]]
    out, seen = {}, defaultdict(int)
    for r in rows:
        key = tuple(_norm(r[k]) for k in keys)
        seen[key] += 1
        out[key + (seen[key],)] = r           # the occurrence number keeps repeated keys apart
    return keys, out


def _norm(v: str):
    try:
        f = float(v)
        return int(f) if f == int(f) else round(f, 9)
    except (ValueError, OverflowError):
        return v


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return {"True": 1.0, "False": 0.0}.get(v, math.nan)


def note(name: str, method: str) -> str:
    if name.startswith("cs_quality") and method == "greedy":
        return "expected: the scale grid no longer replaces the fixed scale factors"
    if name.startswith(("scaling", "memory")):
        return "expected: invalid records left out of the pool without a band"
    # Free scale factors: the golden section with one evaluation per step ends on slightly different scale
    # factors, so searches can take another path (measured in the control: these rows change between the
    # copies 'before' and 'speed' and not afterwards).  With fixed scale factors nothing changes.
    if not name.startswith(("cs_", "corr_cs", "pareto__pareto_cs", "methods_gpu__methods_cs", "methods_cpu__methods_cs",
                            "batch", "stripes")) and any(t in method for t in ("anneal", "multistart", "reference", "greedy-default", "coordinate", "+CD")):
        return "free scales: one-evaluation golden section, other search path possible"
    return ""


def compare(name: str, old: Path, new: Path, tol: float, n_rows: int) -> tuple[int, int]:
    keys, a = read(old)
    keys_b, b = read(new)
    if keys != keys_b:
        print(f"\n{name}: key columns differ ({keys} against {keys_b}); skipped")
        return 0, 0
    both = [k for k in a if k in b]
    print(f"\n{name}  keys={','.join(keys)}  rows: {len(both)} matched, {len(a) - len(both)} only old, {len(b) - len(both)} only new")
    if not both:
        return 0, 0
    cols = list(a[both[0]].keys())
    obj = next((c for c in OBJECTIVES if c in cols), None)
    mi = keys.index("method") if "method" in keys else None
    groups = defaultdict(list)
    for k in both:
        groups[k[mi] if mi is not None else "-"].append(k)
    differing, total = [], 0
    for method, ks in sorted(groups.items(), key=lambda kv: str(kv[0])):
        line, flagged = f"  {str(method):<22} {len(ks):>4} rows", False
        if obj:
            rel = []
            for k in ks:
                x, y = _num(a[k][obj]), _num(b[k][obj])
                if math.isnan(x) and math.isnan(y):
                    continue
                rel.append(((y - x) / abs(x) if x else y - x, k))
            same = sum(abs(r) <= tol for r, _ in rel)
            better = sum(r < -tol for r, _ in rel)
            worse = sum(r > tol for r, _ in rel)
            big = max((abs(r) for r, _ in rel), default=0.0)
            mean = sum(r for r, _ in rel) / len(rel) if rel else 0.0
            line += f"  {obj}: {same}/{len(rel)} equal, {better} lower, {worse} higher, max |rel| {big:.2e}, mean rel {mean:+.2e}"
            differing += [(abs(r), r, k) for r, k in rel if abs(r) > tol]
            total += len(rel)
            flagged = better + worse > 0
        for c in COUNTS:
            if c in cols:
                changed = [(k, a[k][c], b[k][c]) for k in ks if _num(a[k][c]) != _num(b[k][c]) and not (math.isnan(_num(a[k][c])) and math.isnan(_num(b[k][c])))]
                if changed:
                    k, x, y = changed[0]
                    line += f"  {c}: {len(changed)} changed (e.g. {x} -> {y})"
                    flagged = True
        for c in TIMES:
            if c in cols:
                ratios = sorted(_num(b[k][c]) / _num(a[k][c]) for k in ks if _num(a[k][c]) > 0 and not math.isnan(_num(b[k][c])))
                if ratios:
                    line += f"  {c} x{ratios[len(ratios) // 2]:.2f}"
        n = note(name, str(method))
        print(line + (f"   [{n}]" if n and flagged else ""))
    for _, r, k in sorted(differing, reverse=True)[:n_rows]:
        desc = ", ".join(f"{name_}={v}" for name_, v in zip(keys, k))
        print(f"      {r:+.3e}  {desc}  {a[k][obj]} -> {b[k][obj]}")
    return len(differing), total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--tol", type=float, default=1e-6, help="relative tolerance on the objective")
    ap.add_argument("--rows", type=int, default=10, help="differing rows listed per file")
    ap.add_argument("--only", default="", help="only files whose name starts with this")
    args = ap.parse_args()
    names = sorted(p.name for p in args.new.glob("*.csv") if p.name.startswith(args.only))
    missing = [n for n in names if not (args.old / n).exists()]
    print(f"old: {args.old}\nnew: {args.new}\ntolerance (relative, objective): {args.tol:g}")
    n_diff = n_all = 0
    for n in names:
        if n not in missing:
            d, t = compare(n, args.old / n, args.new / n, args.tol, args.rows)
            n_diff, n_all = n_diff + d, n_all + t
    only_old = sorted(p.name for p in args.old.glob("*.csv") if p.name.startswith(args.only) and not (args.new / p.name).exists())
    print(f"\nTOTAL: {n_diff} of {n_all} objectives differ by more than the tolerance")
    if missing:
        print(f"only in new ({len(missing)}): {' '.join(missing)}")
    if only_old:
        print(f"only in old ({len(only_old)}): {' '.join(only_old)}")


if __name__ == "__main__":
    main()
