"""Response of a single-degree-of-freedom (SDOF) oscillator to the selected suites, by lookup.

No response-history analysis is run.  The NGA-West2 inelastic-response database of Mazzoni, Bozorgnia and
Bahrampouri (2023; GIRS report 2023-07, doi:10.34948/N3B88W) gives the peak ductility demand mu of every
record (unscaled, RotD50, 5% damping, strain hardening 2%) for 21 periods and 11 yield-strength coefficients
Cy = Fy / W (0.01 to 3 g), for a bilinear and a Takeda (BilinearTakeda) model.  For an SDOF oscillator the
response to a record scaled by s with strength Cy is s times the response to the unscaled record with strength
Cy / s, so its ductility is mu(record, Cy / s): suites are looked up by interpolating ln mu linearly in ln Cy.

Oscillator: period T on the database grid (T* for the conditional spectra; 0.5 and 1 s for H+V) and strength
Cy0 = (target median Sa(T)) / R, R = 2, 4 and 8.

Reference: the ductility distribution that the target implies.  ln mu is regressed (least squares) on the log
spectrum at the target periods nearest T/2, T, 1.5 T, 2 T and 3 T over the candidate records scaled to the
target (H+V: to five amplitudes, -1.5 to 1.5 target sigmas at T), then evaluated on 200,000 spectra drawn from
the target distribution, with the regression residual added.  A suite that matches the target distribution
should reproduce its median and its dispersion (beta = standard deviation of ln mu).

Inputs (not in the repository):
  benchmarks/external/inelastic/InelasticIMSpectraDb_Flatfile_MU_{Bilinear,BilinearTakeda}_0.05DampingRatio_0.02Bsh_RotD50.csv
    (https://nhr3-public.s3.us-east-2.amazonaws.com/inelastic-spectra-database/constantstrength-mu/, files of
    2024-08-19; checksums in benchmarks/external/inelastic/SHA256SUMS)
  benchmarks/external/CS_Selection/Databases/NGA_W2_meta_data.mat (record numbers of CS_Selection's rows)
  $SUITESPOT_RESULTS (default benchmarks/results): matlab/cs_matlab_T*_n*.mat, corr_suites__*.json,
    opencl/opencl_runs.json; $SDOF_DIVN (default: the results folder): cs_matlab_divn_suites.json
Writes sdof__cs.csv, sdof__hv.csv and sdof_target.csv to $SDOF_OUT (default $SUITESPOT_RESULTS).

Usage: JAX_PLATFORMS=cpu python benchmarks/sdof_lookup.py
"""
from __future__ import annotations

import glob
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
RES = Path(os.environ.get("SUITESPOT_RESULTS", ROOT / "benchmarks" / "results"))
DIVN = Path(os.environ.get("SDOF_DIVN", RES))
OUT = Path(os.environ.get("SDOF_OUT", RES))
INEL = ROOT / "benchmarks" / "external" / "inelastic"
MODELS = ("Bilinear", "BilinearTakeda")
RS = (2.0, 4.0, 8.0)
N_DRAWS = 200_000


class Ductility:
    """mu(record, Cy, T) of one hysteretic model; lookup at any Cy by log-log interpolation."""

    def __init__(self, model: str):
        d = pd.read_csv(INEL / f"InelasticIMSpectraDb_Flatfile_MU_{model}_0.05DampingRatio_0.02Bsh_RotD50.csv")
        d = d[(d.CyModel == "Unity") & (d.IntensityMeasure == "MU")]
        first = list(d.columns).index("Component") + 1
        self.periods = np.array([float(c) for c in d.columns[first:]])
        self.cy = np.sort(d.CyValue.unique())
        rsn = np.sort(d.RSN.unique())
        self.row = {int(r): i for i, r in enumerate(rsn)}
        arr = np.full((len(rsn), len(self.cy), len(self.periods)), np.nan)
        ri = np.array([self.row[int(r)] for r in d.RSN])
        ci = np.searchsorted(self.cy, d.CyValue.to_numpy())
        arr[ri, ci, :] = d.iloc[:, first:].to_numpy(dtype=float)
        self.lnmu = np.log(np.maximum(arr, 1e-3))
        self.lncy = np.log(self.cy)

    def __call__(self, rsn, scale, t: float, cy0: float):
        """ln mu of each record (scaled by `scale`) for strength cy0, nan for records missing from the database,
        and the number of strengths Cy0 / s outside the Cy grid (clipped to it)."""
        j = int(np.argmin(np.abs(self.periods - t)))
        if abs(self.periods[j] - t) > 1e-6 * t:
            raise ValueError(f"T = {t} s is not on the period grid of the inelastic database")
        x = np.log(cy0 / np.asarray(scale, dtype=float))
        out = np.full(len(x), np.nan)
        clipped = 0
        for i, (r, xi) in enumerate(zip(rsn, x)):
            k = self.row.get(int(r))
            if k is None or not np.all(np.isfinite(self.lnmu[k, :, j])):
                continue
            clipped += int(xi < self.lncy[0] or xi > self.lncy[-1])
            out[i] = np.interp(np.clip(xi, self.lncy[0], self.lncy[-1]), self.lncy, self.lnmu[k, :, j])
        return out, clipped


def feature_columns(periods, t):
    """Indices of the target periods nearest to T/2, T, 1.5T, 2T and 3T (unique, within the target's range)."""
    idx = []
    for w in (0.5 * t, t, 1.5 * t, 2.0 * t, 3.0 * t):
        if periods.min() * 0.9 <= w <= periods.max() * 1.1:
            i = int(np.argmin(np.abs(np.log(periods / w))))
            if i not in idx:
                idx.append(i)
    return np.array(idx)


def mvn_draws(mean, cov, n, rng):
    """Draws from N(mean, cov); a covariance that is not positive semidefinite is repaired by clipping
    its eigenvalues at zero (the H+V target matrix is slightly indefinite)."""
    w, v = np.linalg.eigh(0.5 * (cov + cov.T))
    return mean + (rng.standard_normal((n, len(mean))) * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def target_reference(duct, x_log, rsn, periods, mean, cov, k, cy0, rng, eps=(0.0,)):
    """Median and beta of mu implied by the target: regression of ln mu on the scaled log spectrum at the
    feature periods over the candidate records, evaluated on draws from the target distribution."""
    t = periods[k]
    f = feature_columns(periods, t)
    sd_k = np.sqrt(max(cov[k, k], 0.0))
    xs, ys = [], []
    for e in eps:
        c = mean[k] + e * sd_k - x_log[:, k]
        y, _ = duct(rsn, np.exp(c), t, cy0)
        ok = np.isfinite(y)
        xs.append(x_log[ok][:, f] + c[ok, None])
        ys.append(y[ok])
    X, y = np.vstack(xs), np.concatenate(ys)
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s_res = float(np.std(res, ddof=A.shape[1]))
    r2 = float(1 - res.var() / y.var())
    z = mvn_draws(mean[f], cov[np.ix_(f, f)], N_DRAWS, rng)
    lnmu = np.column_stack([np.ones(N_DRAWS), z]) @ coef + rng.standard_normal(N_DRAWS) * s_res
    return dict(target_median=float(np.exp(np.median(lnmu))), target_beta=float(np.std(lnmu)), r2=r2,
                s_res=s_res, n_train=int(len(y)), features=" ".join(f"{periods[i]:g}" for i in f))


def summarize(lnmu, clipped):
    v = lnmu[np.isfinite(lnmu)]
    return dict(median_mu=float(np.exp(np.mean(v))), beta=float(np.std(v, ddof=1)), n_used=int(v.size),
                clipped=int(clipped))


def load_suites(pattern):
    out = []
    for f in sorted(glob.glob(str(RES / pattern))):
        out += json.load(open(f))
    return out


def run_cs(ducts, rng):
    nga = loadmat(ROOT / "benchmarks" / "external" / "CS_Selection" / "Databases" / "NGA_W2_meta_data.mat",
                  variable_names=["NGA_num"])["NGA_num"].ravel().astype(int)
    corr = load_suites("corr_suites__corr_cs_*.json")
    divn = json.load(open(DIVN / "cs_matlab_divn_suites.json"))
    rows, targets = [], []
    for f in sorted((RES / "matlab").glob("cs_matlab_T*_n*.mat")):
        m = loadmat(f, squeeze_me=True)
        t_star, n = float(m["t_star"]), int(m["n"])
        periods = np.asarray(m["periods"], float).ravel()
        k = int(np.asarray(m["ind_tcond"]).ravel()[0]) - 1
        mean = np.asarray(m["mean_req"], float).ravel()
        cov = np.asarray(m["cov_req"], float)
        x = np.asarray(m["sample_big"], float)
        rsn = nga[np.asarray(m["allowed_index"]).ravel().astype(int) - 1]
        seeds = np.atleast_1d(m["seeds"]).astype(int)
        rec = np.atleast_2d(m["rec_id"]).reshape(n, -1) - 1
        sc = np.atleast_2d(m["scale_fac"]).reshape(n, -1)
        suites = [("cs-selection-matlab", int(s), rec[:, j], sc[:, j]) for j, s in enumerate(seeds)]
        for e in corr:
            if e["n"] == n and abs(e["t_star"] - t_star) < 1e-9 and e["method"] in ("anneal-64-corr0", "anneal-64-corr1"):
                suites.append((e["method"], int(e["seed"]), np.asarray(e["records"]), np.exp(e["log_scales"])))
        for e in divn:
            if e["n"] == n and abs(e["t_star"] - t_star) < 1e-9 and e["method"] in ("anneal-64", "coordinate"):
                suites.append((e["method"] + "-divn", int(e["seed"]), np.asarray(e["records"]), np.exp(e["log_scales"])))
        for model, duct in ducts.items():
            for R in RS:
                cy0 = float(np.exp(mean[k])) / R
                ref = target_reference(duct, x, rsn, periods, mean, cov, k, cy0, rng)
                targets.append(dict(case="cs", t_star=t_star, n=n, T=periods[k], model=model, R=R, cy0=cy0, **ref))
                for method, seed, rows_, scale in suites:
                    lnmu, clipped = duct(rsn[rows_], scale, periods[k], cy0)
                    rows.append(dict(case="cs", t_star=t_star, n=n, T=periods[k], method=method, seed=seed,
                                     model=model, R=R, **summarize(lnmu, clipped), **ref))
        print(f"CS T* = {t_star:g} s, n = {n}: {len(suites)} suites", flush=True)
    return pd.DataFrame(rows), targets


def run_hv(ducts, rng):
    import run_experiments as rx
    from suitespot import build_pool, problem_from_database

    _, _, _, db, ts = rx.legacy_setup()
    comp = ts.components[0]
    assert comp.name == "H"
    nh = comp.size
    periods, mean = np.asarray(comp.periods, float), np.asarray(comp.mean_log, float)
    sd = np.asarray(comp.std_log, float)
    cov = np.outer(sd, sd) * np.asarray(ts.correlation, float)[:nh, :nh]
    prob = problem_from_database(db, ts, n_select=30)
    pool = build_pool(prob).records
    rsn_db = np.array([int(r) for r in db.record_ids])
    x = prob.x[:, :nh]
    opencl = [r for r in json.load(open(RES / "opencl" / "opencl_runs.json")) if r.get("status", "ok") == "ok"]
    corr = load_suites("corr_suites__corr_hv_*.json")
    rows, targets = [], []
    for t in (0.5, 1.0):
        k = int(np.argmin(np.abs(periods - t)))
        assert abs(periods[k] - t) < 1e-9, periods
        for model, duct in ducts.items():
            for R in RS:
                cy0 = float(np.exp(mean[k])) / R
                ref = target_reference(duct, x[pool], rsn_db[pool], periods, mean, cov, k, cy0, rng,
                                       eps=(-1.5, -0.75, 0.0, 0.75, 1.5))
                targets.append(dict(case="hv", t_star=np.nan, n=np.nan, T=t, model=model, R=R, cy0=cy0, **ref))
                for r in opencl:
                    if int(r["n_gm"]) > 50:
                        continue
                    lnmu, clipped = duct(np.asarray(r["rsn"], int), np.asarray(r["scale_h"], float), t, cy0)
                    rows.append(dict(case="hv", n=int(r["n_gm"]), T=t, method="opencl", seed=int(r["seed"]),
                                     model=model, R=R, **summarize(lnmu, clipped), **ref))
                for e in corr:
                    if e["method"] in ("anneal-64-corr0", "anneal-64-corr10"):
                        lnmu, clipped = duct(rsn_db[np.asarray(e["records"])], np.exp(e["log_scales"]), t, cy0)
                        rows.append(dict(case="hv", n=int(e["n"]), T=t, method=e["method"], seed=int(e["seed"]),
                                         model=model, R=R, **summarize(lnmu, clipped), **ref))
        print(f"H+V T = {t:g} s done", flush=True)
    return pd.DataFrame(rows), targets


def report(df, name):
    df = df.assign(err_median=np.abs(np.log(df.median_mu / df.target_median)), err_beta=df.beta - df.target_beta,
                   coverage=df.n_used / df.n)
    g = df[df.R == 4.0].groupby(["model", "method"])
    print(f"\n{name}, R = 4: median over cases and seeds")
    print(g[["err_median", "err_beta", "coverage", "clipped"]].median().round(3).to_string())
    print(df[df.R == 4.0].groupby(["model", "method"]).err_beta.apply(lambda s: np.median(np.abs(s))).round(3).to_string())


def main():
    rng = np.random.default_rng(20261202)
    ducts = {m: Ductility(m) for m in MODELS}
    cs, tcs = run_cs(ducts, rng)
    hv, thv = run_hv(ducts, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    cs.to_csv(OUT / "sdof__cs.csv", index=False)
    hv.to_csv(OUT / "sdof__hv.csv", index=False)
    pd.DataFrame(tcs + thv).to_csv(OUT / "sdof_target.csv", index=False)
    print(pd.DataFrame(tcs + thv).groupby(["case", "model", "R"])[["r2", "s_res", "n_train"]].median().round(3).to_string())
    report(cs, "CS")
    report(hv, "H+V")


if __name__ == "__main__":
    main()
