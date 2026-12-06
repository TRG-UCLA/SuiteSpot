"""Experiments for the paper.  Each experiment appends rows to a CSV in
``benchmarks/results/`` and can be re-run independently:

    python benchmarks/run_experiments.py env hv cs pareto scaling batch feasibility

Timing protocol: every configuration is run once to compile (reported as
``cold_seconds``) and then timed on fresh calls (``seconds``, end to end from
problem arrays to selected records, including host-side initialisation).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "legacy"))

import jax  # noqa: E402

import gmsm2022  # noqa: E402  (frozen 2022 reference, baseline only)
from suitespot import GroundMotionDatabase  # noqa: E402
from suitespot.objective import evaluate as _evaluate, objective_terms  # noqa: E402


def evaluate(prob, records, log_scales):
    """suitespot.evaluate plus the objective with squared weights, which is what the
    code of Shokrabadi et al. (2022) minimizes (it applies each weight twice)."""
    out = _evaluate(prob, records, log_scales)
    out["legacy_objective"] = objective_terms(prob, records, log_scales, weights=(prob.weight_mean**2, prob.weight_std**2))["objective"]
    return out
from suitespot.optimizers import build_pool, optimize, optimize_batch  # noqa: E402
from suitespot.problem import TargetSet, problem_from_database  # noqa: E402
from suitespot.targets import bssa14_conditional_spectrum, with_conditional_scaling  # noqa: E402

RESULTS = Path(os.environ.get("SUITESPOT_RESULTS", ROOT / "benchmarks" / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(10))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


CHUNK = os.environ.get("SUITESPOT_CHUNK", "")


class Writer:
    """Appends rows to results/<name>[__<chunk>].csv.  A chunk file is
    rewritten from scratch when its chunk starts, so a retried chunk never
    duplicates rows."""

    def __init__(self, name: str):
        self.path = RESULTS / (f"{name}__{CHUNK}.csv" if CHUNK else f"{name}.csv")
        if CHUNK and self.path.exists():
            self.path.unlink()
        self.fields = None

    def write(self, row: dict):
        row = {k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in row.items()}
        new = not self.path.exists()
        if self.fields is None:
            self.fields = list(row.keys()) if new else next(csv.reader(open(self.path)))
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


# ----------------------------------------------------------------------------
# Shared set-up
# ----------------------------------------------------------------------------

_CACHE: dict = {}


def legacy_setup():
    """Returns (config, targets and database in the layout of Shokrabadi et al. (2022), SuiteSpot database,
    SuiteSpot targets)."""
    if "legacy" not in _CACHE:
        cfg = gmsm2022.SelectionConfig.from_user_inputs(ROOT / "Example" / "User Inputs - HV.txt")
        tl = gmsm2022.TargetSpectra.from_files(cfg.target_horizontal_path, cfg.target_vertical_path)
        db_old = gmsm2022.GroundMotionDatabase.from_folder(cfg.database_path)
        db = GroundMotionDatabase.from_folder(cfg.database_path)
        ts = TargetSet.from_files(cfg.target_horizontal_path, cfg.target_vertical_path, weight_v=cfg.ver_mismatch_penalty)
        _CACHE["legacy"] = (cfg, tl, db_old, db, ts)
    return _CACHE["legacy"]


def timed(fn, repeats=3):
    """Cold time (first call, includes compilation) and the median of `repeats` warm calls."""
    t = time.perf_counter()
    out = fn()
    cold = time.perf_counter() - t
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, cold, float(np.median(times))


NEW_METHODS = {
    # "greedy": the classical rule as published (sequential start, their grid of 50 scale factors);
    # "greedy-default": the same fixed-pass rule with the package defaults (assigned start, continuous scales).
    "greedy": dict(method="greedy", init="sample-sequential", grid=True),
    "greedy-default": dict(method="greedy", init="sample-optimal"),
    "coordinate": dict(method="coordinate", init="sample-optimal"),
    # multi-start coordinate descent: the chains of "anneal" without annealing sweeps
    "multistart-64": dict(method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=0),
    "anneal-64": dict(method="anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20),
}
REFERENCE = dict(method="anneal", init="sample-optimal", n_chains=512, chain_batch=16, anneal_sweeps=60)


def run_new(prob, pool, spec, seed, scales=None):
    spec = dict(spec)
    free = prob.fixed_log_scale is None and prob.is_scaled   # a scale grid has no meaning when scales are fixed
    grid = scales if (spec.pop("grid", False) and free) else None
    method = spec.pop("method")
    return optimize(prob, method, seed=seed, pool=pool, scale_grid=grid, **spec)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------


def exp_env():
    info = {
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "devices": [str(d) for d in jax.devices()],
        "default_backend": jax.default_backend(),
    }
    try:
        import scipy

        info["scipy"] = scipy.__version__
        import jaxlib

        info["jaxlib"] = jaxlib.__version__
    except Exception:
        pass
    q = lambda cmd: subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")     # the pinned device only, when one is pinned
    info["gpu"] = q(f"nvidia-smi {'-i ' + dev if dev else ''} --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    info["cuda_runtime"] = q("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'")
    info["cpu"] = q("lscpu | grep 'Model name' | sed 's/Model name:\\s*//'")
    info["cpu_cores"] = os.cpu_count()
    info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    info["git_commit"] = os.environ.get("SUITESPOT_COMMIT") or q(f"git -C {ROOT} rev-parse --short HEAD")
    info["hostname"] = platform.node()
    import suitespot

    info["suitespot_path"] = str(Path(suitespot.__file__).resolve().parent)   # the copy the runs import
    if Path(suitespot.__file__).resolve().parent != ROOT / "suitespot":
        raise RuntimeError(f"suitespot was imported from {info['suitespot_path']}, not from this checkout ({ROOT}).")
    (RESULTS / "environment.json").write_text(json.dumps(info, indent=2))
    log(info)


def exp_hv(ns=(5, 10, 20, 30, 50, 75, 100, 150), seeds=SEEDS):
    """H+V problem of Shokrabadi et al. (2022): their code in its JAX port (legacy/) vs new optimisers."""
    cfg, tl, db_old, db, ts = legacy_setup()
    w = Writer("hv_quality")
    for n in ns:
        prob = problem_from_database(db, ts, n_select=n)
        pool = build_pool(prob)
        # Legacy strict (published parity) for its timing, seed 1 only.
        if n <= 100:
            c = dataclasses.replace(cfg, n_gm=n, seed_value=1)
            sel = gmsm2022.RecordSelector(c, device="gpu", selection_mode="strict")
            r, cold, warm = timed(lambda: sel.select(db_old, tl))
            e = evaluate(prob, r.records, np.log(r.scale_factors_h))
            w.write(dict(n=n, method="legacy-strict", seed=1, seconds=warm, cold_seconds=cold, pool=len(pool.records), max_feasible=pool.max_suite, **e))
            log("hv", n, "legacy-strict", round(warm, 3), round(e["objective"], 4))
        for s in seeds:
            c = dataclasses.replace(cfg, n_gm=n, seed_value=s + 1)
            sel = gmsm2022.RecordSelector(c, device="gpu", selection_mode="accelerated")
            r, cold, warm = timed(lambda: sel.select(db_old, tl))
            e = evaluate(prob, r.records, np.log(r.scale_factors_h))
            w.write(dict(n=n, method="legacy-accelerated", seed=s, seconds=warm, cold_seconds=cold, pool=len(pool.records), max_feasible=pool.max_suite, **e))
            # Is the result of Shokrabadi et al. a local optimum?  Continue it with
            # converged coordinate descent on their scale grid (same objective family).
            # "legacy+CD-grid" descends on their *effective* objective
            # (squared weights) with their scale grid, so any drop shows their
            # result was not a local optimum of its own objective.
            if e["feasible"]:
                prob_l = dataclasses.replace(prob, weight_mean=cfg.weight_mean**2, weight_std=cfg.weight_std**2)
                for tag, grid, pr in (("legacy+CD-grid", cfg.scales, prob_l), ("legacy+CD", None, prob)):
                    p2 = optimize(pr, "coordinate", pool=pool, scale_grid=grid, initial=(r.records, np.log(r.scale_factors_h)))
                    e2 = evaluate(prob, p2.records, p2.log_scales)
                    w.write(dict(n=n, method=tag, seed=s, seconds=p2.seconds, cold_seconds=np.nan, pool=len(pool.records), max_feasible=pool.max_suite, **e2))
        for name, spec in NEW_METHODS.items():
            for s in seeds:
                r, cold, warm = timed(lambda: run_new(prob, pool, spec, s, cfg.scales))
                e = evaluate(prob, r.records, r.log_scales)
                w.write(dict(n=n, method=name, seed=s, seconds=warm, cold_seconds=cold, pool=len(pool.records), max_feasible=pool.max_suite, **e))
            log("hv", n, name, "done")
        t = time.perf_counter()
        r = optimize(prob, pool=pool, seed=0, **REFERENCE)
        e = evaluate(prob, r.records, r.log_scales)
        w.write(dict(n=n, method="reference", seed=0, seconds=time.perf_counter() - t, cold_seconds=np.nan, pool=len(pool.records), max_feasible=pool.max_suite, **e))
        log("hv", n, "reference", round(e["objective"], 4))


def cs_problem(db, t_star, n, eps=2.0, mag=7.0, rjb=10.0, vs30=400.0, cap=10_000):
    mag_, rjb_ = db.metadata["magnitude"], db.metadata["rjb"]
    screen = (mag_ >= 6) & (mag_ <= 8.2) & (rjb_ <= 50)
    per = np.logspace(np.log10(0.1), np.log10(10), 30)
    # A grid period that falls on the database period of T* would read the same column as T* and add a
    # constant to the objective (T* = 0.3, 1.5 and 2 s); drop it.  No other grid period is affected.
    col = db.matched_period_indices(per)
    per = per[col != db.matched_period_indices([t_star])[0]]
    ts = bssa14_conditional_spectrum(per, t_star, eps, mag=mag, dist_jb=rjb, v_s30=vs30)
    k = int(np.argmin(np.abs(ts.components[0].periods - t_star)))
    with warnings.catch_warnings():   # the logarithmic grid is matched to the nearest database periods on purpose
        warnings.filterwarnings("ignore", message=".*not on the database grid.*")
        base = problem_from_database(db, ts, n_select=n, band_sigma=None, max_per_event=cap, scale_min=1e-3, scale_max=5.0, record_mask=screen)
    return with_conditional_scaling(base, "H", k), k


def exp_cs(t_stars=(0.2, 1.0, 3.0), ns=(10, 20, 30, 40), seeds=SEEDS):
    """Conditional spectra (K = 1): Baker & Lee (2018) port vs new optimisers."""
    import baker_lee_port as bl

    _, _, _, db, _ = legacy_setup()
    w = Writer("cs_quality")
    for t_star in t_stars:
        for n in ns:
            prob, k = cs_problem(db, t_star, n)
            pool = build_pool(prob)
            rows = np.flatnonzero(prob.valid)
            xb = prob.x[rows]
            for s in seeds:
                t = time.perf_counter()
                rec, sc, dt, skipped = bl.select(xb, prob.targets.mean, prob.targets.covariance, k, n, seed=s + 1)
                e = evaluate(prob, rows[rec], np.log(sc))
                w.write(dict(t_star=t_star, n=n, method="baker-lee-2018", seed=s, seconds=dt, cold_seconds=np.nan, pool=len(pool.records), skipped=skipped, **e))
            for name, spec in NEW_METHODS.items():
                for s in seeds:
                    r, cold, warm = timed(lambda: run_new(prob, pool, spec, s, np.arange(0.1, 5.0001, 0.1)))
                    e = evaluate(prob, r.records, r.log_scales)
                    w.write(dict(t_star=t_star, n=n, method=name, seed=s, seconds=warm, cold_seconds=cold, pool=len(pool.records), skipped=False, **e))
            t = time.perf_counter()
            r = optimize(prob, pool=pool, seed=0, **REFERENCE)
            e = evaluate(prob, r.records, r.log_scales)
            w.write(dict(t_star=t_star, n=n, method="reference", seed=0, seconds=time.perf_counter() - t, cold_seconds=np.nan, pool=len(pool.records), skipped=False, **e))
            log("cs", t_star, n, "done")


def exp_pareto(seeds=range(5), cases=("hv", "cs"), families=("coordinate", "multistart", "anneal")):
    """Quality versus time for different search budgets."""
    cfg, tl, db_old, db, ts = legacy_setup()
    w = Writer("pareto")
    built = []
    if "hv" in cases:
        built.append(("hv", 50, problem_from_database(db, ts, n_select=50)))
    if "cs" in cases:
        prob_cs, _ = cs_problem(db, 1.0, 30)
        built.append(("cs-T1.0", 30, prob_cs))
    if "cs-matlab" in cases:   # the problem built by the original CS_Selection code, T* = 1 s, n = 30
        from scipy.io import loadmat

        from compare_cs_matlab import problem_from_matlab
        prob_m, _ = problem_from_matlab(loadmat(RESULTS / "matlab" / "cs_matlab_T1_n30.mat", squeeze_me=True))
        built.append(("cs-matlab-T1.0", 30, prob_m))
    cases = built
    budgets = []
    if "coordinate" in families:
        budgets.append(("coordinate", dict(method="coordinate", init="sample-optimal")))
    if "multistart" in families:
        for b in (8, 32, 128, 512):
            budgets.append((f"multistart-{b}", dict(method="anneal", init="sample-optimal", n_chains=b, chain_batch=min(b, 16), anneal_sweeps=0)))
    if "anneal" in families:
        for b in (8, 32, 128, 512):
            for sw in (5, 20, 60):
                budgets.append((f"anneal-{b}x{sw}", dict(method="anneal", init="sample-optimal", n_chains=b, chain_batch=min(b, 16), anneal_sweeps=sw)))
    for case, n, prob in cases:
        pool = build_pool(prob)
        for name, spec in budgets:
            for s in seeds:
                spec2 = dict(spec)
                method = spec2.pop("method")
                r, cold, warm = timed(lambda: optimize(prob, method, seed=s, pool=pool, **spec2))
                e = evaluate(prob, r.records, r.log_scales)
                w.write(dict(case=case, n=n, budget=name, seed=s, seconds=warm, cold_seconds=cold, objective=e["objective"], feasible=e["feasible"]))
            log("pareto", case, name)


def replicated_database(db, db_old, factor: int, seed: int = 0):
    """Database enlarged by ``factor``: copies of every record with small
    random spectral perturbations (5 % in log units) and new event ids.
    Returns the SuiteSpot database and the same records in the layout of Shokrabadi et al. (2022)."""
    if factor == 1:
        return db, db_old
    rng = np.random.default_rng(seed)
    hs, vs, eqs = [], [], []
    _, compact = np.unique(db.eqid, return_inverse=True)   # 0..E-1, keeps -999 as one event
    for f in range(factor):
        nh = np.exp(rng.normal(0, 0.05, db.spectra["H"].shape)) if f else 1.0
        nv = np.exp(rng.normal(0, 0.05, db.spectra["V"].shape)) if f else 1.0
        hs.append(db.spectra["H"] * nh)
        vs.append(db.spectra["V"] * nv)
        eqs.append(compact + f * (compact.max() + 1))
    H, V, E = np.concatenate(hs), np.concatenate(vs), np.concatenate(eqs)
    new = GroundMotionDatabase.from_arrays(
        db.periods, {"H": H, "V": V}, E, record_ids=np.tile(db.record_ids, factor), vs30=np.tile(db.vs30, factor),
        metadata={k: np.tile(v, factor) for k, v in db.metadata.items() if np.issubdtype(np.asarray(v).dtype, np.number)},
    )
    old = dataclasses.replace(
        db_old, rot_d50=H.astype(np.float32), psa_v=V.astype(np.float32), eqid=E.astype(np.int32),
        soil_vs30=np.tile(db_old.soil_vs30, factor), rsn=np.tile(db_old.rsn, factor),
        magnitude=None, rjb=None, eq_name=None, eq_year=None, station_name=None,
    )
    return new, old


def exp_scaling(factors=(1, 2, 4, 8), ns=(10, 30, 100), seeds=range(3), names=None):
    """Run time versus database size and suite size, band constraint off so the
    whole database is the candidate pool.  Device is whatever JAX defaults to;
    run once with JAX_PLATFORMS=cpu for the CPU column.  names: only these methods
    (default: "coordinate", "greedy" and the accelerated mode of legacy/gmsm2022)."""
    cfg, tl, db_old0, db0, ts = legacy_setup()
    backend = jax.default_backend()
    w = Writer(f"scaling_{backend}")
    for f in factors:
        db, db_old = replicated_database(db0, db_old0, f)
        for n in ns:
            prob = problem_from_database(db, ts, n_select=n, band_sigma=None)
            pool = build_pool(prob, max_pool=10**7)
            for name in names or ("coordinate", "greedy"):
                spec = NEW_METHODS[name]
                for s in seeds:
                    r, cold, warm = timed(lambda: run_new(prob, pool, spec, s, cfg.scales))
                    e = evaluate(prob, r.records, r.log_scales)
                    w.write(dict(backend=backend, factor=f, n_records=db.n_records, n=n, method=name, seed=s, seconds=warm, cold_seconds=cold, pool=len(pool.records), objective=e["objective"]))
                log("scaling", backend, f, n, name)
            if backend == "gpu" and f <= 4 and not names:
                c = dataclasses.replace(cfg, n_gm=n)
                sel = gmsm2022.RecordSelector(c, device="gpu", selection_mode="accelerated")
                try:
                    r, cold, warm = timed(lambda: sel.select(db_old, tl))
                    e = evaluate(prob, r.records, np.log(r.scale_factors_h))
                    w.write(dict(backend=backend, factor=f, n_records=db.n_records, n=n, method="legacy-accelerated", seed=0, seconds=warm, cold_seconds=cold, pool=db.n_records, objective=e["objective"]))
                except Exception as exc:  # pragma: no cover - memory limits
                    log("legacy failed", f, n, exc)


def exp_batch(sizes=(1, 4, 16, 64, 256), n=30):
    """Many conditional-spectrum targets at once."""
    import baker_lee_port as bl

    _, _, _, db, _ = legacy_setup()
    w = Writer("batch")
    rng = np.random.default_rng(0)
    t_grid = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    specs = [(float(rng.choice(t_grid)), float(rng.uniform(0.5, 2.5)), float(rng.uniform(6.0, 7.8)), float(rng.uniform(5, 40))) for _ in range(max(sizes))]
    probs = []
    for t_star, eps, mag, rjb in specs:
        p, k = cs_problem(db, t_star, n, eps=eps, mag=mag, rjb=rjb)
        probs.append((p, k))
    for s in sizes:
        batch = [p for p, _ in probs[:s]]
        res, cold, warm = timed(lambda: optimize_batch(batch, seed=0))
        objs = [evaluate(p, r.records, r.log_scales)["objective"] for p, r in zip(batch, res)]
        w.write(dict(S=s, method="batched-coordinate", seconds=warm, cold_seconds=cold, mean_objective=float(np.mean(objs))))
        # Same work as a Python loop over single calls.  Each target set has its
        # own pool size, so the loop is run once to compile every shape and the
        # second (warm) loop is timed.
        for p in batch:
            optimize(p, "coordinate", seed=0)
        t = time.perf_counter()
        objs = []
        for p in batch:
            r = optimize(p, "coordinate", seed=0)
            objs.append(evaluate(p, r.records, r.log_scales)["objective"])
        w.write(dict(S=s, method="loop-coordinate", seconds=time.perf_counter() - t, cold_seconds=np.nan, mean_objective=float(np.mean(objs))))
        t = time.perf_counter()
        objs = []
        for p, k in probs[:s]:
            rows = np.flatnonzero(p.valid)
            rec, sc, dt, _ = bl.select(p.x[rows], p.targets.mean, p.targets.covariance, k, n, seed=1)
            objs.append(evaluate(p, rows[rec], np.log(sc))["objective"])
        w.write(dict(S=s, method="loop-baker-lee-2018", seconds=time.perf_counter() - t, cold_seconds=np.nan, mean_objective=float(np.mean(objs))))
        log("batch", s)


def exp_feasibility():
    """Largest feasible suite versus band width and event cap (H+V targets of Shokrabadi et al.)."""
    _, _, _, db, ts = legacy_setup()
    w = Writer("feasibility")
    for band in np.round(np.arange(1.0, 3.01, 0.1), 2):
        for cap in (1, 2, 3, 5, 10, 10_000):
            p = problem_from_database(db, ts, n_select=10, band_sigma=float(band), max_per_event=cap)
            w.write(dict(band_sigma=band, cap=cap, feasible_records=int(p.band_feasible_records().sum()), max_suite=p.max_feasible_suite_size()))
    log("feasibility done")


def exp_ablation(ns=(30, 50, 100), seeds=range(10), max_sweeps=1000):
    """Joint scale step on and off (H+V example), and the objective of
    coordinate descent against the number of sweeps it is allowed.  The sweep
    limit is raised above the default of 200 so that every descent without the
    joint step converges (with 200, 4 of 30 CD runs stopped at the limit)."""
    cfg, tl, db_old, db, ts = legacy_setup()
    w = Writer("ablation")
    for n in ns:
        prob = problem_from_database(db, ts, n_select=n)
        pool = build_pool(prob)
        for name in ("coordinate", "multistart-64", "anneal-64"):
            for joint in (True, False):
                spec = dict(NEW_METHODS[name], joint_scales=joint, max_sweeps=max_sweeps)
                for s in seeds:
                    r, cold, warm = timed(lambda: run_new(prob, pool, spec, s))
                    e = evaluate(prob, r.records, r.log_scales)
                    w.write(dict(n=n, method=name, joint_scales=joint, seed=s, seconds=warm, iterations=r.iterations,
                                 max_sweeps=max_sweeps, objective=e["objective"], feasible=e["feasible"]))
            log("ablation", n, name)
    t = Writer("cd_trace")
    for band in (None, 1.9):
        prob = problem_from_database(db, ts, n_select=30, band_sigma=band)
        pool = build_pool(prob, max_pool=10**7)
        for joint in (True, False):
            for ms in (1, 2, 3, 5, 10, 20, 50, 100, 200):
                r = optimize(prob, "coordinate", seed=0, pool=pool, max_sweeps=ms, joint_scales=joint)
                e = evaluate(prob, r.records, r.log_scales)
                t.write(dict(band="none" if band is None else band, n=30, joint_scales=joint, max_sweeps=ms, sweeps=r.iterations, objective=e["objective"], feasible=e["feasible"]))
        log("cd_trace", band)


def exp_hv_strict(ns=(5, 10, 20, 30, 50, 75, 100, 150), seeds=SEEDS):
    """The suites of Shokrabadi et al. (2022) for the H+V problem: strict mode, which reproduces their
    OpenCL code record for record (checked by benchmarks/check_strict_parity.py), for every seed.  Seed
    index s is the notebook's seedValue s + 1.  Each of their suites is also continued with CD, on
    their scale grid and objective (squared weights) and with continuous scales."""
    cfg, tl, db_old, db, ts = legacy_setup()
    w = Writer("hv_strict")
    suites = {}
    for n in ns:
        prob = problem_from_database(db, ts, n_select=n)
        pool = build_pool(prob)
        prob_l = dataclasses.replace(prob, weight_mean=cfg.weight_mean**2, weight_std=cfg.weight_std**2)
        for s in seeds:
            c = dataclasses.replace(cfg, n_gm=n, seed_value=s + 1)
            sel = gmsm2022.RecordSelector(c, device="gpu", selection_mode="strict")
            t = time.perf_counter()
            r = sel.select(db_old, tl)
            dt = time.perf_counter() - t
            e = evaluate(prob, r.records, np.log(r.scale_factors_h))
            w.write(dict(n=n, method="legacy-strict", seed=s, seconds=dt, cold_seconds=np.nan, pool=len(pool.records), max_feasible=pool.max_suite, **e))
            suites[f"{n}:{s + 1}"] = dict(rsn=[str(v).strip("'[] ") for v in np.asarray(r.rsn).reshape(-1)],
                                          scale_h=[float(v) for v in np.asarray(r.scale_factors_h).reshape(-1)])
            if e["feasible"]:
                for tag, grid, pr in (("strict+CD-grid", cfg.scales, prob_l), ("strict+CD", None, prob)):
                    p2 = optimize(pr, "coordinate", pool=pool, scale_grid=grid, initial=(r.records, np.log(r.scale_factors_h)))
                    e2 = evaluate(prob, p2.records, p2.log_scales)
                    w.write(dict(n=n, method=tag, seed=s, seconds=p2.seconds, cold_seconds=np.nan, pool=len(pool.records), max_feasible=pool.max_suite, **e2))
        log("hv-strict", n, "done")
        chunk = os.environ.get("SUITESPOT_CHUNK", "all")
        (RESULTS / f"hv_strict_suites__{chunk}.json").write_text(json.dumps(suites, indent=0))


def exp_corr(case="cs", weights=(0.0, 0.3, 1.0, 3.0), ns=None, t_stars=(0.2, 1.0, 3.0), n_seeds=None):
    """Correlation term (``weight_corr``) with the default search (annealed Gibbs sampling, 64 chains,
    20 sweeps).  ``case="cs"``: the CS_Selection problems with its seeds, the pool built inside the
    timed call as in the paired CS comparison; ``case="hv"``: the H+V problem of Shokrabadi et al., seeds 0-9, the
    pool built beforehand.  Each (problem, weight) is compiled by a first call, then every seed is
    timed once.  ``objective`` is eq. (1) without the term; ``corr_mismatch`` is the unweighted term
    (close to the mean squared correlation error).  Suites go to corr_suites__<chunk>.json."""
    import json

    import pandas as pd
    from suitespot.objective import pair_spread_mismatch, scaled_suite

    spec = dict(NEW_METHODS["anneal-64"])
    w = Writer(f"corr_{case}")
    problems = []
    if case == "cs":
        from scipy.io import loadmat
        from compare_cs_matlab import problem_from_matlab

        for t_star in t_stars:
            for n in ns or (10, 20, 30, 40):
                m = loadmat(RESULTS / "matlab" / f"cs_matlab_T{t_star:g}_n{n}.mat", squeeze_me=True)
                prob, _ = problem_from_matlab(m)
                seeds = [int(x) for x in np.atleast_1d(m["seeds"])]
                problems.append((t_star, n, prob, None, seeds[:n_seeds] if n_seeds else seeds))
    elif case == "hv":
        cfg, tl, db_old, db, ts = legacy_setup()
        for n in ns or (5, 10, 20, 30, 50):
            prob = problem_from_database(db, ts, n_select=n)
            problems.append((np.nan, n, prob, build_pool(prob), SEEDS[:n_seeds] if n_seeds else SEEDS))
    else:
        raise ValueError(case)
    suites = []
    for t_star, n, prob, pool, seeds in problems:
        for wc in weights:
            pw = dataclasses.replace(prob, weight_corr=float(wc))
            extra = {"pool": pool} if pool is not None else {}
            name = f"anneal-64-corr{wc:g}"

            def run(s):
                return optimize(pw, seed=s, **spec, **extra)

            t = time.perf_counter()
            run(seeds[0])
            cold = time.perf_counter() - t
            for s in seeds:
                t = time.perf_counter()
                r = run(s)
                sec = time.perf_counter() - t
                e = evaluate(prob, r.records, r.log_scales)  # weight-0 problem: objective is eq. (1)
                cm = pair_spread_mismatch(prob, scaled_suite(prob, r.records, r.log_scales))
                stats = jax.devices()[0].memory_stats() or {}
                w.write(dict(case=case, t_star=t_star, n=n, seed=s, method=name, weight_corr=wc,
                             seconds=sec, cold_seconds=cold, peak_mib=stats.get("peak_bytes_in_use", 0) / 2**20,
                             corr_mismatch=cm, pool=len(pool.records) if pool is not None else r.pool_size, **e))
                suites.append(dict(case=case, t_star=None if np.isnan(t_star) else t_star, n=n, seed=s, method=name,
                                   records=[int(x) for x in r.records], log_scales=[float(x) for x in r.log_scales]))
            sub = pd.read_csv(w.path)
            sub = sub[(sub.n == n) & (sub.method == name) & ((sub.t_star == t_star) | np.isnan(t_star))]
            log(case, t_star, n, name, "median s", round(sub.seconds.median(), 3), "f", round(sub.objective.median(), 4),
                "corr", round(sub.correlation_rmse.median(), 3), "peak MiB", round(sub.peak_mib.max()))
    (RESULTS / f"corr_suites__{CHUNK or case}.json").write_text(json.dumps(suites))


def _method_problems(cases, n):
    """(label, problem, pool or None): H+V from the candidate pool; the CS_Selection problem (T* = 1 s) with
    the pool built inside the timed call, as in compare_cs_matlab."""
    out = []
    if "hv" in cases:
        cfg, tl, db_old, db, ts = legacy_setup()
        prob = problem_from_database(db, ts, n_select=n)
        out.append(("hv", prob, build_pool(prob), cfg.scales))
    if "cs" in cases:
        from scipy.io import loadmat

        from compare_cs_matlab import problem_from_matlab
        prob, _ = problem_from_matlab(loadmat(RESULTS / "matlab" / f"cs_matlab_T1_n{n}.mat", squeeze_me=True))
        out.append(("cs-matlab-T1.0", prob, None, None))
    return out


def _run_method(prob, pool, spec, seed, scales):
    spec = dict(spec)
    grid = scales if (spec.pop("grid", False) and scales is not None) else None
    method = spec.pop("method")
    extra = {"pool": pool} if pool is not None else {}
    return optimize(prob, method, seed=seed, scale_grid=grid, **extra, **spec)


METHOD_NAMES = ("greedy", "greedy-default", "coordinate", "anneal-64")


def exp_methods(cases=("hv", "cs"), n=30, seeds=range(3), names=METHOD_NAMES):
    """The package's methods side by side on whatever device JAX defaults to (run once with
    JAX_PLATFORMS=cpu for the CPU column): H+V and the CS_Selection problem at T* = 1 s."""
    backend = jax.default_backend()
    w = Writer(f"methods_{backend}")
    for case, prob, pool, scales in _method_problems(cases, n):
        for name in names:
            for s in seeds:
                r, cold, warm = timed(lambda: _run_method(prob, pool, NEW_METHODS[name], s, scales))
                e = evaluate(prob, r.records, r.log_scales)
                w.write(dict(backend=backend, case=case, n=n, method=name, seed=s, seconds=warm, cold_seconds=cold,
                             pool=r.pool_size, objective=e["objective"], feasible=e["feasible"]))
            log("methods", backend, case, name)


def exp_coldstart(name="anneal-64", cases=("hv", "cs"), n=30):
    """First call of a method in a fresh process with no compile cache (compilation included), and the
    second call.  Run one process per method, with JAX_COMPILATION_CACHE_DIR unset."""
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    w = Writer("coldstart")
    for case, prob, pool, scales in _method_problems(cases, n):
        times = []
        for _ in range(2):
            t = time.perf_counter()
            r = _run_method(prob, pool, NEW_METHODS[name], 0, scales)
            times.append(time.perf_counter() - t)
        w.write(dict(backend=jax.default_backend(), case=case, n=n, method=name, first_seconds=times[0],
                     second_seconds=times[1], compile_cache=bool(cache)))
        log("coldstart", case, name, "first", round(times[0], 2), "second", round(times[1], 3), "cache", bool(cache))


def _peak_gpu_bytes():
    """Peak device memory of this process as JAX's allocator reports it (None on the CPU)."""
    try:
        stats = jax.local_devices()[0].memory_stats()
    except Exception:
        return None
    return None if not stats else stats.get("peak_bytes_in_use")


def exp_stripes(sizes=(16, 64, 128, 256), n=30):
    """A grid of conditional spectra, as a multi-stripe analysis for several sites asks for: 4 conditioning
    periods x 8 intensity levels (epsilon 0 to 2.8) x 4 site classes (V_S30) x 2 magnitudes = 256 target
    sets of n records, in one batched call and as one call per target set.  The scenarios are a grid, not
    the disaggregation of a hazard curve."""
    _, _, _, db, _ = legacy_setup()
    w = Writer("stripes")
    backend = jax.default_backend()   # a column since the CPU run; files without it are GPU runs
    grid = [(t, e, v, m) for m in (7.0, 6.5) for v in (400.0, 260.0, 560.0, 760.0)
            for t in (0.2, 0.5, 1.0, 2.0) for e in np.linspace(0.0, 2.8, 8)]
    probs = [cs_problem(db, t, n, eps=float(e), mag=m, vs30=v)[0] for t, e, v, m in grid[:max(sizes)]]
    for s in sizes:
        batch = probs[:s]
        res, cold, warm = timed(lambda: optimize_batch(batch, seed=0))
        objs = [evaluate(p, r.records, r.log_scales)["objective"] for p, r in zip(batch, res)]
        w.write(dict(backend=backend, S=s, n=n, method="batched-coordinate", seconds=warm, cold_seconds=cold,
                     mean_objective=float(np.mean(objs)), max_objective=float(np.max(objs)), peak_bytes=_peak_gpu_bytes()))
        for p in batch:                      # compile every pool shape, then time the loop
            optimize(p, "coordinate", seed=0)
        t0 = time.perf_counter()
        single = [optimize(p, "coordinate", seed=0) for p in batch]
        loop = time.perf_counter() - t0
        objs = [evaluate(p, r.records, r.log_scales)["objective"] for p, r in zip(batch, single)]
        w.write(dict(backend=backend, S=s, n=n, method="loop-coordinate", seconds=loop, cold_seconds=np.nan,
                     mean_objective=float(np.mean(objs)), max_objective=float(np.max(objs)), peak_bytes=_peak_gpu_bytes()))
        log("stripes", s, "batched", round(warm, 2), "loop", round(loop, 2))
    # every target set of the grid (suites of the last batched call): candidate pool, objective, scale factors
    wt = Writer("stripes_targets")
    for (t, e, v, m), p, r in zip(grid, probs, res):
        ev = evaluate(p, r.records, r.log_scales)
        wt.write(dict(backend=backend, t_star=t, eps=float(e), vs30=v, mag=m, n=n, pool=len(build_pool(p).records), objective=ev["objective"],
                      mean_term=ev["mean_term"], std_term=ev["std_term"], feasible=ev["feasible"],
                      scale_factor_median=ev["scale_factor_median"], scale_factor_max=ev["scale_factor_max"]))


def exp_memory(factor=1, method="coordinate", weight_corr=0.0, n=30, score_chunk=None):
    """Peak device memory and run time on the whole database (no band), replicated ``factor`` times, with
    and without the correlation term.  One process per configuration, so the peak belongs to it.
    ``score_chunk=0`` turns block scoring off (it may then run out of memory; the failure is recorded)."""
    cfg, tl, db_old0, db0, ts = legacy_setup()
    db, _ = replicated_database(db0, db_old0, factor)
    prob = problem_from_database(db, ts, n_select=n, band_sigma=None, weight_corr=weight_corr)
    pool = build_pool(prob)
    w = Writer("memory")
    row = dict(backend=jax.default_backend(), factor=factor, n_records=db.n_records, pool=len(pool.records), n=n,
               method=method, weight_corr=weight_corr, score_chunk=-1 if score_chunk is None else score_chunk)
    try:
        r, cold, warm = timed(lambda: optimize(prob, method, seed=0, pool=pool, score_chunk=score_chunk), repeats=1)
        e = evaluate(prob, r.records, r.log_scales)
        w.write(dict(**row, status="ok", seconds=warm, cold_seconds=cold, objective=e["objective"], peak_bytes=_peak_gpu_bytes()))
    except Exception as exc:  # out of memory with block scoring off
        w.write(dict(**row, status=f"failed: {type(exc).__name__}", seconds=np.nan, cold_seconds=np.nan,
                     objective=np.nan, peak_bytes=_peak_gpu_bytes()))
    log("memory", factor, method, weight_corr, score_chunk)


EXPERIMENTS = {
    "stripes": exp_stripes,
    "env": exp_env,
    "hv": exp_hv,
    "hv-strict": exp_hv_strict,
    "cs": exp_cs,
    "pareto": exp_pareto,
    "scaling": exp_scaling,
    "batch": exp_batch,
    "feasibility": exp_feasibility,
    "ablation": exp_ablation,
    "corr": exp_corr,
    "methods": exp_methods,
    "coldstart": exp_coldstart,
}

def _parse(spec: str):
    """'hv:20' -> exp_hv(ns=(20,)); 'cs:1.0:30' -> exp_cs((1.0,), (30,));
    'pareto:hv' / 'pareto:cs:anneal' (one family); 'scaling:2' -> one database factor; 'batch'."""
    name, *args = spec.split(":")
    if name == "memory" and args:         # memory:<factor>:<method>:<weight_corr>[:chunk=<records>]
        chunk = [int(a.split("=")[1]) for a in args[3:] if a.startswith("chunk=")]
        return lambda: exp_memory(int(args[0]), args[1], float(args[2]), score_chunk=chunk[0] if chunk else None)
    if name == "hv" and args:
        return lambda: exp_hv(ns=tuple(int(a) for a in args))
    if name == "hv-strict" and args:
        return lambda: exp_hv_strict(ns=tuple(int(x) for x in args))
    if name == "cs" and args:
        return lambda: exp_cs(t_stars=(float(args[0]),), ns=tuple(int(a) for a in args[1:]) or (10, 20, 30, 40))
    if name == "pareto" and args:
        fam = tuple(args[1:]) or ("coordinate", "multistart", "anneal")
        return lambda: exp_pareto(cases=(args[0],), families=fam)
    if name == "corr":
        # corr:<case>[:w=0,0.3][:n=30][:t=1.0][:s=3]
        kw = {"case": args[0]}
        for a in args[1:]:
            key, val = a.split("=")
            if key == "w":
                kw["weights"] = tuple(float(v) for v in val.split(","))
            elif key == "n":
                kw["ns"] = tuple(int(v) for v in val.split(","))
            elif key == "t":
                kw["t_stars"] = tuple(float(v) for v in val.split(","))
            elif key == "s":
                kw["n_seeds"] = int(val)
        return lambda: exp_corr(**kw)
    if name == "scaling" and args:        # scaling:<factor>[:m=<method name>]
        only = tuple(a.split("=")[1] for a in args if a.startswith("m="))
        return lambda: exp_scaling(factors=tuple(int(a) for a in args if not a.startswith("m=")), names=only or None)
    if name == "methods" and args:        # methods:<case>[:n=<suite size>]
        size = [int(a.split("=")[1]) for a in args[1:] if a.startswith("n=")]
        return lambda: exp_methods(cases=(args[0],), **({"n": size[0]} if size else {}))
    if name == "coldstart" and args:      # coldstart:<method name>[:<case>][:n=<suite size>]
        size = [int(a.split("=")[1]) for a in args[1:] if a.startswith("n=")]
        cases = tuple(a for a in args[1:] if not a.startswith("n=")) or ("hv", "cs")
        return lambda: exp_coldstart(name=args[0], cases=cases, **({"n": size[0]} if size else {}))
    return EXPERIMENTS[name]


if __name__ == "__main__":
    import faulthandler

    faulthandler.enable()
    for name in sys.argv[1:]:
        log("start", name)
        _parse(name)()
        log("end", name)
