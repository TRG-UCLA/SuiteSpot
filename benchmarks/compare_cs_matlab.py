"""Conditional-spectrum comparison with the original CS_Selection code (MATLAB).

Reads the files written by benchmarks/matlab/run_cs_selection.m, builds the identical problem in
SuiteSpot (the candidate spectra and target computed by CS_Selection itself), runs SuiteSpot on it
with the same seeds, and scores every suite with the same double-precision objective and
diagnostics.  Writes benchmarks/results/cs_matlab.csv.

Usage: python benchmarks/compare_cs_matlab.py [results/matlab folder]
       python benchmarks/compare_cs_matlab.py --divisor-n [folder]   (SuiteSpot on the objective of CS_Selection;
       writes cs_matlab_divn.csv to $SUITESPOT_RESULTS, default benchmarks/results)"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import suitespot  # noqa: E402
from suitespot import Component, GroundMotionDatabase, TargetSet, evaluate, optimize, problem_from_database  # noqa: E402
from suitespot.targets import with_conditional_scaling  # noqa: E402
from run_experiments import NEW_METHODS, REFERENCE, timed  # noqa: E402

METHODS = {name: NEW_METHODS[name] for name in ("anneal-64", "coordinate", "greedy", "greedy-default")}


def problem_from_matlab(m: dict, divisor: str = "n-1") -> tuple[suitespot.SelectionProblem, int]:
    """The CS_Selection problem in SuiteSpot: its candidates, target and constraints
    (conditional scaling at T*, scale factor at most 5, no band, no event cap).

    ``divisor="n-1"``: the objective of Eq. (1) (sample standard deviation with divisor n - 1).
    ``divisor="n"``: the objective that CS_Selection minimizes (compute_spectrum_error.m: weights 1 and 2,
    standard deviation with divisor n).  Since s_n = s_{n-1} sqrt((n-1)/n),
    (s_n - sigma)^2 = ((n-1)/n) (s_{n-1} - sigma sqrt(n/(n-1)))^2, so it is Eq. (1) with the target standard
    deviations multiplied by sqrt(n/(n-1)) and the weight of the standard-deviation term by (n-1)/n, exactly."""
    x = np.asarray(m["sample_big"], dtype=np.float64)          # log Sa of the screened records
    periods = np.asarray(m["periods"], dtype=np.float64).ravel()
    k = int(np.asarray(m["ind_tcond"]).ravel()[0]) - 1          # MATLAB index -> 0-based
    mean = np.asarray(m["mean_req"], dtype=np.float64).ravel()
    cov = np.asarray(m["cov_req"], dtype=np.float64)
    sd = np.asarray(m["stdevs"], dtype=np.float64).ravel()
    n_sel = int(np.asarray(m["n"]).ravel()[0])
    safe = np.where(sd > 1e-12, sd, 1.0)
    corr = cov / np.outer(safe, safe)
    corr[k, :] = 0.0
    corr[:, k] = 0.0
    np.fill_diagonal(corr, 1.0)
    if divisor == "n-1":
        sd_target, weight_std = sd, 2.0
    elif divisor == "n":
        sd_target, weight_std = sd * np.sqrt(n_sel / (n_sel - 1)), 2.0 * (n_sel - 1) / n_sel
    else:
        raise ValueError(divisor)
    ts = TargetSet((Component("H", periods, mean, sd_target),), corr)
    n_rec = x.shape[0]
    db = GroundMotionDatabase.from_arrays(periods, {"H": np.exp(x)}, eqid=np.arange(n_rec),
                                          record_ids=np.asarray(m["allowed_index"]).ravel())
    prob = problem_from_database(db, ts, n_select=n_sel, band_sigma=None, weight_std=weight_std,
                                 max_per_event=n_rec, scale_min=1e-3, scale_max=5.0, require_vs30=False)
    return with_conditional_scaling(prob, "H", k), k


def cs_selection_error(m: dict, records, scales) -> float:
    """compute_spectrum_error.m of CS_Selection (optType 0, penalty 0), in double precision."""
    y = np.asarray(m["sample_big"], dtype=np.float64)[np.asarray(records)] + np.log(np.asarray(scales))[:, None]
    mu = np.asarray(m["mean_req"], dtype=np.float64).ravel()
    sd = np.asarray(m["stdevs"], dtype=np.float64).ravel()
    return float(np.sum((y.mean(0) - mu) ** 2) + 2.0 * np.sum((y.std(0, ddof=0) - sd) ** 2))


def main_divisor_n(folder: Path, out_dir: Path) -> None:
    """SuiteSpot on CS_Selection's own objective (divisor n), against CS_Selection; every suite scored with
    both objectives.  Writes cs_matlab_divn.csv and the suites to cs_matlab_divn_suites.json (records are rows
    of sample_big, as in the files of run_cs_selection.m minus one)."""
    rows, suites = [], []
    for f in sorted(folder.glob("cs_matlab_T*_n*.mat")):
        m = loadmat(f, squeeze_me=True)
        prob_n, _ = problem_from_matlab(m, "n")
        prob_1, _ = problem_from_matlab(m, "n-1")
        t_star, n = float(m["t_star"]), int(m["n"])
        seeds = np.atleast_1d(m["seeds"]).astype(int)
        rec = np.atleast_2d(m["rec_id"]).reshape(n, -1) - 1
        sc = np.atleast_2d(m["scale_fac"]).reshape(n, -1)
        secs = np.atleast_1d(m["seconds"])

        def score(records, log_scales):
            e_n = evaluate(prob_n, records, log_scales)
            e_1 = evaluate(prob_1, records, log_scales)
            return dict(objective_divn=e_n["objective"], objective=e_1["objective"], feasible=e_n["feasible"],
                        correlation_rmse=e_1["correlation_rmse"])

        for j, s in enumerate(seeds):
            sv = score(rec[:, j], np.log(sc[:, j]))
            own = cs_selection_error(m, rec[:, j], sc[:, j])
            assert abs(own - sv["objective_divn"]) <= 1e-9 * max(1.0, own), (f, s, own, sv["objective_divn"])
            rows.append(dict(t_star=t_star, n=n, seed=int(s), method="cs-selection-matlab", seconds=float(secs[j]), **sv))
        for name, spec in METHODS.items():
            for s in seeds:
                spec2 = {kk: v for kk, v in spec.items() if kk != "grid"}
                r, cold, warm = timed(lambda: optimize(prob_n, seed=int(s), **spec2))
                rows.append(dict(t_star=t_star, n=n, seed=int(s), method=name, seconds=warm, cold_seconds=cold,
                                 **score(r.records, r.log_scales)))
                suites.append(dict(t_star=t_star, n=n, seed=int(s), method=name, records=[int(v) for v in r.records],
                                   log_scales=[float(v) for v in r.log_scales]))
        r = optimize(prob_n, seed=0, **REFERENCE)
        rows.append(dict(t_star=t_star, n=n, seed=0, method="reference", seconds=r.seconds, **score(r.records, r.log_scales)))
        print(f"T* = {t_star:g} s, n = {n}: done (divisor n)", flush=True)
    df = pd.DataFrame(rows)
    out = out_dir / "cs_matlab_divn.csv"
    df.to_csv(out, index=False)
    (out_dir / "cs_matlab_divn_suites.json").write_text(json.dumps(suites))
    print(df.groupby("method")[["objective_divn", "objective", "seconds"]].median().round(4))
    print("wrote", out)


def main(folder: Path) -> None:
    rows = []
    for f in sorted(folder.glob("cs_matlab_T*_n*.mat")):
        m = loadmat(f, squeeze_me=True)
        prob, k = problem_from_matlab(m)
        t_star, n = float(m["t_star"]), int(m["n"])
        seeds = np.atleast_1d(m["seeds"]).astype(int)
        rec = np.atleast_2d(m["rec_id"]).reshape(n, -1) - 1
        sc = np.atleast_2d(m["scale_fac"]).reshape(n, -1)
        secs = np.atleast_1d(m["seconds"])
        for j, s in enumerate(seeds):
            e = evaluate(prob, rec[:, j], np.log(sc[:, j]))
            rows.append(dict(t_star=t_star, n=n, seed=int(s), method="cs-selection-matlab", seconds=float(secs[j]),
                             pool=prob.x.shape[0], **e))
        for name, spec in METHODS.items():
            for s in seeds:
                spec2 = {kk: v for kk, v in spec.items() if kk != "grid"}
                r, cold, warm = timed(lambda: optimize(prob, seed=int(s), **spec2))
                e = evaluate(prob, r.records, r.log_scales)
                rows.append(dict(t_star=t_star, n=n, seed=int(s), method=name, seconds=warm, cold_seconds=cold,
                                 pool=prob.x.shape[0], **e))
        r = optimize(prob, seed=0, **REFERENCE)          # best known suite: 512 chains, 60 sweeps
        e = evaluate(prob, r.records, r.log_scales)
        rows.append(dict(t_star=t_star, n=n, seed=0, method="reference", seconds=r.seconds, pool=prob.x.shape[0], **e))
        print(f"T* = {t_star:g} s, n = {n}: {len(seeds)} seeds, MATLAB median {np.median(secs):.2f} s", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "benchmarks" / "results" / "cs_matlab.csv"
    df.to_csv(out, index=False)
    print(df.groupby("method")[["objective", "seconds", "correlation_rmse"]].median().round(4))
    print("wrote", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--divisor-n"]
    folder = Path(args[0]) if args else ROOT / "benchmarks" / "results" / "matlab"
    if "--divisor-n" in sys.argv:
        out_dir = Path(os.environ.get("SUITESPOT_RESULTS", ROOT / "benchmarks" / "results"))
        main_divisor_n(folder, out_dir)
    else:
        main(folder)
