"""Correlation and covariance error of ideal suites: n spectra drawn at random from the target
distribution itself, scored with the same formulas as suitespot.objective.quality_metrics.
Gives the error that sampling alone produces at each suite size.  The conditional-spectrum targets
are those computed by CS_Selection (benchmarks/results/matlab).  Coordinates without target spread
(the conditioning period) are left out, as in quality_metrics.  CPU only, a few seconds.

Writes benchmarks/results/correlation_yardstick.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_experiments as rx  # noqa: E402
from compare_cs_matlab import problem_from_matlab  # noqa: E402
from suitespot.objective import MIN_TARGET_STD  # noqa: E402
from scipy.io import loadmat  # noqa: E402


def ideal_errors(t, n, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    live = t.std > MIN_TARGET_STD
    corr_t = t.correlation[np.ix_(live, live)]
    cov = corr_t * np.outer(t.std[live], t.std[live])
    mean = t.mean[live]
    w, v = np.linalg.eigh(cov)
    root = v * np.sqrt(np.clip(w, 0, None))
    iu = np.triu_indices(corr_t.shape[0], 1)
    out = []
    for _ in range(reps):
        y = mean + rng.standard_normal((n, len(mean))) @ root.T
        cov_s = np.cov(y.T)
        sd_s = np.sqrt(np.clip(np.diag(cov_s), 1e-300, None))
        corr_s = cov_s / np.outer(sd_s, sd_s)
        out.append((np.sqrt(np.mean((cov_s - cov) ** 2)), np.sqrt(np.mean((corr_s[iu] - corr_t[iu]) ** 2))))
    return np.median(np.array(out), axis=0)


rows = []
_, _, _, db, ts = rx.legacy_setup()
p = rx.problem_from_database(db, ts, n_select=30)
for n in (5, 10, 20, 30, 50, 75, 100, 150):
    c, r = ideal_errors(p.targets, n)
    rows.append(dict(problem="hv", t_star=np.nan, n=n, covariance_rmse=c, correlation_rmse=r))
for f in sorted((ROOT / "benchmarks" / "results" / "matlab").glob("cs_matlab_T*_n*.mat")):
    m = loadmat(f, squeeze_me=True)
    prob, _ = problem_from_matlab(m)
    t_star, n = float(m["t_star"]), int(m["n"])
    c, r = ideal_errors(prob.targets, n)
    rows.append(dict(problem="cs", t_star=t_star, n=n, covariance_rmse=c, correlation_rmse=r))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "benchmarks" / "results" / "correlation_yardstick.csv", index=False)
print(df.round(3).to_string(index=False))
