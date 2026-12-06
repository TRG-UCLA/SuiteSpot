"""Rescore benchmarks/results/cs_matlab.csv with the current diagnostics.

The CS_Selection suites are read back from its .mat files.  The SuiteSpot suites of the original run
were not stored, so they are selected again with the same seeds and settings (one call each, not
timed), stored in cs_matlab_suites.json, and checked against the stored objective: a suite is
accepted only if its objective matches the earlier run.  Timing columns are kept as they were.

Usage: python benchmarks/rescore_cs_matlab.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from suitespot import evaluate, optimize  # noqa: E402
from compare_cs_matlab import METHODS, problem_from_matlab  # noqa: E402
from run_experiments import REFERENCE  # noqa: E402

RES = ROOT / "benchmarks" / "results"
KEEP = {"t_star", "n", "seed", "method", "seconds", "cold_seconds", "pool"}


def main() -> None:
    old = pd.read_csv(RES / "cs_matlab.csv")
    new = old.copy()
    suites, mismatches = [], []

    def put(t_star, n, seed, method, e, records=None, log_scales=None):
        i = old.index[(np.isclose(old.t_star, t_star)) & (old.n == n) & (old.seed == seed) & (old.method == method)]
        assert len(i) == 1, (t_star, n, seed, method)
        i = i[0]
        if not np.isclose(e["objective"], old.at[i, "objective"], rtol=1e-5, atol=1e-9):
            mismatches.append((t_star, n, seed, method, old.at[i, "objective"], e["objective"]))
        for kk, v in e.items():
            if kk not in KEEP and kk in new.columns:
                new.at[i, kk] = v
        if records is not None:
            suites.append(dict(t_star=t_star, n=n, seed=int(seed), method=method,
                               records=[int(r) for r in records], log_scales=[float(c) for c in log_scales]))

    for f in sorted((RES / "matlab").glob("cs_matlab_T*_n*.mat")):
        m = loadmat(f, squeeze_me=True)
        prob, _ = problem_from_matlab(m)
        t_star, n = float(m["t_star"]), int(m["n"])
        seeds = np.atleast_1d(m["seeds"]).astype(int)
        rec = np.atleast_2d(m["rec_id"]).reshape(n, -1) - 1
        sc = np.atleast_2d(m["scale_fac"]).reshape(n, -1)
        for j, s in enumerate(seeds):
            put(t_star, n, s, "cs-selection-matlab", evaluate(prob, rec[:, j], np.log(sc[:, j])))
        for name, spec in METHODS.items():
            spec2 = {kk: v for kk, v in spec.items() if kk != "grid"}
            for s in seeds:
                r = optimize(prob, seed=int(s), **spec2)
                put(t_star, n, s, name, evaluate(prob, r.records, r.log_scales), r.records, r.log_scales)
        r = optimize(prob, seed=0, **REFERENCE)
        put(t_star, n, 0, "reference", evaluate(prob, r.records, r.log_scales), r.records, r.log_scales)
        print(f"T* = {t_star:g} s, n = {n}: rescored", flush=True)

    (RES / "cs_matlab_suites.json").write_text(json.dumps(suites))
    print(f"{len(mismatches)} objective mismatches")
    for mm in mismatches:
        print("  ", mm)
    if mismatches:
        raise SystemExit("objectives differ from the stored run; cs_matlab.csv left unchanged")
    new.to_csv(RES / "cs_matlab.csv", index=False)
    cols = ["correlation_rmse", "covariance_rmse", "mean_ks_distance", "mean_abs_skewness"]
    print("median before:\n", old.groupby("method")[cols].median().round(3))
    print("median after:\n", new.groupby("method")[cols].median().round(3))


if __name__ == "__main__":
    main()
