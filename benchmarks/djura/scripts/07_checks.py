"""Two follow-up checks on the conditional cases of the trial.

1. Is each returned suite a local optimum of the objective, in double precision?  For every slot, every
   usable candidate outside the suite is tried in its place (scale factors are fixed by the conditioning
   IM, so a replacement is fully defined) and the largest reduction of the objective is recorded.
2. Records per earthquake: the largest suite that a cap admits (SuiteSpot's feasibility check), and
   SuiteSpot's annealed search with a cap of 3, against the same search without a cap.

Usage: python 07_checks.py input1.json OUT_DIR
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_lib as tl  # noqa: E402

inp = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(sys.argv[2])
IM_STAR = {"A": 0.7, "B": 0.3, "C": 0.1}

suites = [json.loads(line) for line in open(out_dir / "suites.jsonl")]


def best_single_replacement(dp, rows, usable_rows):
    """Largest reduction of the divisor-n objective by replacing one record of the suite, as a fraction
    of the objective (0 when no replacement reduces it)."""
    ls = dp.log_sf
    y_all = dp.x + ls[:, None] * dp.alpha[None, :]
    y = y_all[rows]
    n = len(rows)
    s1, s2 = y.sum(0), (y ** 2).sum(0)
    cur = float(np.sum((y.mean(0) - dp.mu) ** 2) + 2.0 * np.sum((y.std(0) - dp.sigma) ** 2))
    cand = np.setdiff1d(usable_rows, rows)
    yc = y_all[cand]
    best = cur
    for i in range(n):
        m = (s1 - y[i] + yc) / n
        v = np.clip((s2 - y[i] ** 2 + yc ** 2) / n - m ** 2, 0.0, None)
        obj = np.sum((m - dp.mu) ** 2, axis=1) + 2.0 * np.sum((np.sqrt(v) - dp.sigma) ** 2, axis=1)
        best = min(best, float(obj.min()))
    return cur, (cur - best) / cur


rows_out, cap_rows = [], []
for case, val in IM_STAR.items():
    d = copy.deepcopy(inp)
    d["im-star"]["value"] = val
    g = tl.djura_objects(d, num_records=40, seed=1)
    dp = tl.extract_problem(g, 40)
    usable_rows = np.flatnonzero(dp.usable)
    for s in suites:
        if s["case"] != case:
            continue
        r = np.asarray(s["rows"])
        cur, gain = best_single_replacement(dp, r, usable_rows)
        rows_out.append(dict(case=case, n=s["n"], seed=s["seed"], method=s["method"], objective=cur, gain=gain))
    # ---- caps on records per earthquake
    _, counts = np.unique(dp.eqid[usable_rows], return_counts=True)
    prob = tl.suitespot_problem(dp, 40, "n")
    line = dict(case=case, usable=len(usable_rows), events=len(counts), largest_event=int(counts.max()))
    for cap in (1, 2, 3, 5):
        line[f"max_suite_cap{cap}"] = replace(prob, max_per_event=cap).max_feasible_suite_size()
        assert line[f"max_suite_cap{cap}"] == int(np.minimum(counts, cap).sum())
    cap_rows.append(line)

lo = pd.DataFrame(rows_out)
lo.to_csv(out_dir / "local_optimum_check.csv", index=False)
pd.set_option("display.width", 220)
print("Share of suites that no single replacement improves by more than 1e-9 of the objective, and the median\n"
      "and largest improvement still available (fraction of the objective), conditional cases:")
g = lo.groupby(["case", "method"])["gain"]
tab = pd.DataFrame({"local_optimum": g.apply(lambda v: float((v <= 1e-9).mean())), "median_gain": g.median(), "max_gain": g.max(), "suites": g.size()})
print(tab.round(4).to_string())
print("\nRecords per earthquake (a 'record' is one horizontal component here, as in Djura's example):")
print(pd.DataFrame(cap_rows).to_string(index=False))
pd.DataFrame(cap_rows).to_csv(out_dir / "event_cap_feasibility.csv", index=False)

# ---- annealed search with a cap of 3 records per earthquake, against no cap
import suitespot  # noqa: E402
from suitespot import evaluate, optimize  # noqa: E402

res = pd.read_csv(out_dir / "results.csv")
capped = []
for case, val in IM_STAR.items():
    d = copy.deepcopy(inp)
    d["im-star"]["value"] = val
    g = tl.djura_objects(d, num_records=40, seed=1)
    dp = tl.extract_problem(g, 40)
    for n in (20, 40):
        prob = tl.suitespot_problem(dp, n, "n", max_per_event=3)
        feas = prob.max_feasible_suite_size()
        for seed in range(1, 11):
            if feas < n:
                capped.append(dict(case=case, n=n, seed=seed, max_feasible=feas, objective_divn=np.nan))
                continue
            r = optimize(prob, seed=seed, method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20)
            e = evaluate(prob, r.records, r.log_scales)
            sc = tl.score(dp, r.records, np.asarray(r.log_scales, dtype=np.float64))
            assert e["feasible"] and sc["max_per_event"] <= 3 and sc["unique"]
            capped.append(dict(case=case, n=n, seed=seed, max_feasible=feas, objective_divn=sc["objective_divn"],
                               max_per_event=sc["max_per_event"], n_events=sc["n_events"]))
        print(f"cap 3: case {case} n {n} done", flush=True)
cp = pd.DataFrame(capped)
cp.to_csv(out_dir / "event_cap_runs.csv", index=False)
free = res[res.method == "ss-anneal-64"].set_index(["case", "n", "seed"])["objective_divn"]
dj = res[res.method == "djura-default"].set_index(["case", "n", "seed"])[["objective_divn", "max_per_event"]]
cc = cp.set_index(["case", "n", "seed"]).join(free.rename("free")).join(dj.rename(columns={"objective_divn": "djura_default", "max_per_event": "djura_max_per_event"}))
cc["cap_over_free"] = cc.objective_divn / cc.free
cc["cap_over_djura"] = cc.objective_divn / cc.djura_default
print("\nSuiteSpot annealed search with at most 3 records per earthquake (median over 10 seeds):")
print(cc.groupby(level=["case", "n"]).agg(max_feasible=("max_feasible", "first"), objective=("objective_divn", "median"),
                                           no_cap=("free", "median"), cap_over_no_cap=("cap_over_free", "median"),
                                           cap_over_djura_default=("cap_over_djura", "median"),
                                           lower_than_djura=("cap_over_djura", lambda v: int((v < 1).sum())),
                                           djura_default_max_per_event=("djura_max_per_event", "median")).round(4).to_string())
