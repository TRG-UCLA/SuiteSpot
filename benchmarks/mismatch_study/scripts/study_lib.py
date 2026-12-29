"""Response against mismatch, from the stored results of the building example (no new structural analyses).

Data: benchmarks/structural_example of the SuiteSpot repository (branch benchmarks, commit 793e9d6):
  data/cs_problem.json      the conditional-spectrum problem at T* = 1 s: target, the 368 candidates, their scale factors
  out/response_table.csv    response-history results of the 8-story building for 361 of them, three strengths
Definitions are those of 3_summarize.py: response of a record = geometric mean of its two horizontal
components; median of a suite = exp(mean of log responses); dispersion = their standard deviation (n - 1).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STRENGTHS = (2.0, 4.0, 8.0)


@dataclass
class Data:
    periods: np.ndarray
    mu: np.ndarray        # (D,) target mean of ln Sa
    sigma: np.ndarray     # (D,) target standard deviation of ln Sa
    corr: np.ndarray      # (D, D) target correlation (row and column of T* set to zero, diagonal one)
    rsn: np.ndarray       # (N,) candidates with a response at every strength
    x: np.ndarray         # (N, D) ln Sa, unscaled
    log_scale: np.ndarray  # (N,) log of the scale factor fixed by Sa(T*)
    ln_drift: np.ndarray  # (N, 3) log peak story drift ratio at R = 2, 4, 8
    n_pool: int           # candidates in the selection problem (with or without a response)

    @property
    def y(self) -> np.ndarray:
        return self.x + self.log_scale[:, None]


def load(folder: Path, case: str = "1") -> Data:
    p = json.loads((folder / "data" / "cs_problem.json").read_text())[case]
    rsn_all = np.array(p["pool_rsn"], dtype=int)
    logs: dict = {}
    with open(folder / "out" / "response_table.csv") as f:
        for r in csv.DictReader(f):
            if float(r["t_star_s"]) != float(case) or r["status"] != "completed":
                continue
            logs.setdefault((int(r["RSN"]), float(r["R"])), []).append(np.log(float(r["peak_story_drift_ratio"])))
    keep, drift = [], []
    for i, q in enumerate(rsn_all):
        v = [logs.get((int(q), R), []) for R in STRENGTHS]
        if all(len(a) == 2 for a in v):
            keep.append(i)
            drift.append([float(np.mean(a)) for a in v])
    keep = np.array(keep)
    mu, sd = np.array(p["mean_ln_sa"]), np.array(p["stdev_ln_sa"])
    cov = np.array(p["cov_ln_sa"])
    live = sd > 1e-3   # the stored value at T* is of the order of 1e-5, not exactly zero
    corr = np.zeros_like(cov)
    corr[np.ix_(live, live)] = cov[np.ix_(live, live)] / np.outer(sd[live], sd[live])
    np.fill_diagonal(corr, 1.0)
    return Data(periods=np.array(p["periods"]), mu=mu, sigma=sd, corr=corr, rsn=rsn_all[keep],
                x=np.array(p["pool_ln_sa_unscaled"])[keep], log_scale=np.log(np.array(p["pool_scale"]))[keep],
                ln_drift=np.array(drift), n_pool=len(rsn_all))


def mismatch(d: Data, rows) -> float:
    """Eq. (1) of the paper: squared errors of the suite means plus twice those of its standard deviations (n - 1)."""
    y = d.y[np.asarray(rows)]
    return float(np.sum((y.mean(0) - d.mu) ** 2) + 2.0 * np.sum((y.std(0, ddof=1) - d.sigma) ** 2))


def mismatch_parts(d: Data, rows) -> tuple[float, float]:
    y = d.y[np.asarray(rows)]
    return float(np.sum((y.mean(0) - d.mu) ** 2)), float(2.0 * np.sum((y.std(0, ddof=1) - d.sigma) ** 2))


def response(d: Data, rows) -> tuple[np.ndarray, np.ndarray]:
    """Log of the suite median and the dispersion, at the three strengths."""
    v = d.ln_drift[np.asarray(rows)]
    return v.mean(0), v.std(0, ddof=1)


def problem(d: Data, rows, n: int):
    """The conditional-spectrum problem restricted to the candidates ``rows``, as a suitespot.SelectionProblem:
    scale factors fixed by Sa(T*), no band, no cap on records per earthquake, Eq. (1) with weights 1 and 2."""
    from suitespot import Component, SelectionProblem, TargetSet

    rows = np.asarray(rows)
    ts = TargetSet((Component("Sa", d.periods, d.mu, d.sigma, 1.0, 1.0),), d.corr)
    m = len(rows)
    return SelectionProblem(targets=ts, x=d.x[rows], valid=np.ones(m, dtype=bool), eqid=np.arange(m, dtype=np.int64),
                            n_select=int(n), max_per_event=m, scale_min=1e-3, scale_max=1e3, band_sigma=None,
                            weight_mean=1.0, weight_std=2.0, weight_corr=0.0, is_scaled=True,
                            record_ids=np.arange(m), fixed_log_scale=d.log_scale[rows])


LEVELS = ("random", "matched", "greedy", "coordinate", "anneal")
LABELS = {"random": "Random suite", "matched": "Simulated spectra matched, no search",
          "greedy": "Greedy, two passes", "coordinate": "Coordinate descent", "anneal": "Annealed Gibbs sampling"}


def select(prob, pool, level: str, seed: int, rng=None) -> np.ndarray:
    """One suite (local rows of ``prob``) at an effort level."""
    from suitespot import optimize
    from suitespot.optimizers import match_samples, simulate_target_samples

    n = prob.n_select
    if level == "random":
        return np.sort(rng.choice(prob.x.shape[0], n, replace=False))
    if level == "matched":            # the classical start: simulate n spectra, match one record to each
        z = simulate_target_samples(prob, n, seed, exact_moments=False)
        sel, _ = match_samples(prob, pool, z, "sequential")
        return np.asarray(pool.records)[np.asarray(sel)]
    if level == "greedy":             # that start, then two greedy passes (the scheme of the earlier tools)
        r = optimize(prob, "greedy", seed=seed, init="sample-sequential", n_passes=2, pool=pool)
    elif level == "coordinate":       # package default for this method
        r = optimize(prob, "coordinate", seed=seed, init="sample-optimal", pool=pool)
    elif level == "anneal":           # package default: 64 chains, 20 sweeps
        r = optimize(prob, "anneal", seed=seed, init="sample-optimal", n_chains=64, anneal_sweeps=20, pool=pool)
    else:
        raise ValueError(level)
    return np.asarray(r.records)
