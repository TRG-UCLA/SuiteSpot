"""Every number quoted in the results section, computed from the result files (benchmarks/results/*.csv).

Usage: python benchmarks/paper/paper_numbers.py > benchmarks/paper/paper_numbers.md
Every input is on this branch. Two sections on the CS problems need the .mat files that
benchmarks/matlab/run_cs_selection.m writes to benchmarks/results/matlab, which carry spectra of database records and
are not on the branch; what they give is stored in results/cs_matlab_sizes.csv and results/cs_matlab_own_objective.csv,
which are written again when the .mat files are there. The numbers of the building example (Section 5.6) are read from
benchmarks/structural_example/out; those of its last paragraph and Table 4 are printed by
benchmarks/mismatch_study/scripts/06_paper_numbers.py."""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
RES = Path(os.environ.get("SUITESPOT_RESULTS", ROOT / "benchmarks" / "results"))   # another folder by the variable
pd.set_option("display.width", 200)


def load(name):
    files = sorted(RES.glob(f"{name}.csv")) + sorted(RES.glob(f"{name}__*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def paired(df, keys, base_method, method, col="objective"):
    b = df[df.method == base_method].set_index(keys)[col]
    d = df[df.method == method].set_index(keys)[col]
    return (d / b.reindex(d.index)).dropna()


def section(title):
    print(f"\n## {title}\n")


from make_figures import BASE, hv_with_original  # noqa: E402  (same baseline as the figures)

# H+V: the suites of Shokrabadi et al., every one from a run of their OpenCL notebook (ten seeds for
# n = 5 to 30, five at n = 50, one at n = 150).
hv = hv_with_original()
FEAS = hv.n <= 50          # their suites are feasible up to n = 50; at n = 150 the original breaks the band
section("H+V: objective relative to Shokrabadi et al. (their OpenCL runs, n <= 50), paired by n and seed")
rows = []
for m, col in [("greedy", "objective"), ("greedy-default", "objective"), ("coordinate", "objective"), ("multistart-64", "objective"),
               ("anneal-64", "objective"), ("opencl+CD", "objective"), ("opencl+CD-grid", "legacy_objective"),
               ("greedy", "legacy_objective"), ("coordinate", "legacy_objective"), ("anneal-64", "legacy_objective"),
               ("multistart-64", "legacy_objective")]:
    r = paired(hv[FEAS], ["n", "seed"], BASE, m, col)
    red = 100 * (1 - r)
    med_by_n = red.groupby(level=0).median()
    rows.append(dict(method=m, scored_on=col, median_red_min=med_by_n.min(), median_red_max=med_by_n.max(),
                     share_better=(r < 1).mean(), worst_pair_red=red.min(), best_pair_red=red.max(), pairs=len(r)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print()
print("Median reduction (%) by n (pairs at n = 50: five):")
tab = {}
for m in ["greedy", "greedy-default", "coordinate", "multistart-64", "anneal-64", "opencl+CD"]:
    tab[m] = (100 * (1 - paired(hv[FEAS], ["n", "seed"], BASE, m))).groupby(level=0).median()
tab["opencl+CD-grid (their obj.)"] = (100 * (1 - paired(hv[FEAS], ["n", "seed"], BASE, "opencl+CD-grid", "legacy_objective"))).groupby(level=0).median()
tab["pairs"] = paired(hv[FEAS], ["n", "seed"], BASE, "coordinate").groupby(level=0).size()
print(pd.DataFrame(tab).round(1).to_string())
r = paired(hv[FEAS], ["n", "seed"], BASE, "opencl+CD-grid", "legacy_objective")
print("\nCD on their grid from their suites, their objective: lower (by more than 1e-6 of it) in %d of %d suites, unchanged in %d; "
      "reduction up to %.1f%%" % ((r < 1 - 1e-6).sum(), len(r), ((r - 1).abs() <= 1e-6).sum(), 100 * (1 - r.min())))
for m in ["greedy", "coordinate", "anneal-64"]:
    r = paired(hv[FEAS], ["n", "seed"], BASE, m)
    print(f"{m}: lower f than their suite in {(r < 1).sum()} of {len(r)} pairs")
print("\nn = 150 (one run of the original code):")
print(hv[(hv.n == 150) & (hv.method == BASE)][["seed", "objective", "legacy_objective", "feasible", "band_violating_records", "seconds"]].to_string(index=False))
print(hv[(hv.n == 150)].groupby("method").agg(f_median=("objective", "median"), f_min=("objective", "min"), f_max=("objective", "max"),
                                              feasible=("feasible", "mean"), band_viol_max=("band_violating_records", "max")).round(4).to_string())

section("H+V: median objective by n")
print(hv.pivot_table(index="n", columns="method", values="objective", aggfunc="median").round(4).to_string())
ref = hv[hv.method == "reference"].set_index("n").objective
gap = {m: (hv[hv.method == m].groupby("n").objective.median() / ref - 1) * 100
       for m in ["greedy", "greedy-default", "coordinate", "multistart-64", "anneal-64", BASE]}
print("\nMedian objective above the best known (%):")
print(pd.DataFrame(gap).round(1).to_string())
print("\nShokrabadi et al., range over seeds above the best known (%):")
b = hv[hv.method == BASE].set_index(["n", "seed"]).objective
print(((b / ref.reindex(b.index.get_level_values(0)).values - 1) * 100).groupby(level=0).agg(["min", "max", "size"]).round(0).to_string())

section("H+V: feasibility")
print(hv.groupby("method").agg(runs=("feasible", "size"), infeasible=("feasible", lambda x: int((~x.astype(bool)).sum())),
                               max_band_viol=("band_violating_records", "max"), max_per_event=("max_records_per_event", "max")).to_string())
print("\npool size and largest feasible suite:", hv[["n", "pool", "max_feasible"]].drop_duplicates().dropna().to_dict("records"))

section("H+V: held-out metrics (median over seeds) at n = 30 and 50")
cols = ["covariance_rmse", "correlation_rmse", "mean_ks_distance", "mean_abs_skewness", "scale_factor_median", "scale_factor_max", "n_events", "mean_rmse_H", "std_rmse_H", "mean_rmse_V", "std_rmse_V"]
for n in (30, 50):
    d = hv[(hv.n == n) & hv.method.isin([BASE, "coordinate", "anneal-64", "reference"])]
    print(f"\nn = {n}")
    print(d.groupby("method")[cols].median().round(3).to_string())

hm = hv[FEAS & hv.method.isin([BASE, "coordinate", "anneal-64"])].pivot_table(
    index="n", columns="method", values=["covariance_rmse", "correlation_rmse", "mean_ks_distance", "mean_abs_skewness"], aggfunc="median")
print("\nMedians by n, n <= 50:")
print(hm.round(3).to_string())
for m in ["coordinate", "anneal-64"]:
    print(f"{m} against their suites, by n: covariance error differs by at most %.3f, correlation error by at most %.3f; "
          "KS distance lower at %d of %d sizes, skewness lower at %d of %d"
          % ((hm["covariance_rmse"][m] - hm["covariance_rmse"][BASE]).abs().max(), (hm["correlation_rmse"][m] - hm["correlation_rmse"][BASE]).abs().max(),
             (hm["mean_ks_distance"][m] < hm["mean_ks_distance"][BASE]).sum(), len(hm),
             (hm["mean_abs_skewness"][m] < hm["mean_abs_skewness"][BASE]).sum(), len(hm)))

section("H+V: wall-clock time (median of seeds; each SuiteSpot run the median of three warm calls)")
gm = hv[~hv.method.str.startswith("opencl")]
t = gm.pivot_table(index="n", columns="method", values="seconds", aggfunc="median")
print(t.round(4).to_string())
print("\nIQR / median of time, per method (max over n):")
q = gm.groupby(["method", "n"]).seconds.quantile([0.25, 0.75]).unstack()
print(((q[0.75] - q[0.25]) / gm.groupby(["method", "n"]).seconds.median()).groupby(level=0).max().round(2).to_string())
print("\nFirst call in the process (compiled kernels read from the cache on disk; for a first call that compiles, see Methods), median over seeds:")
print(gm.pivot_table(index="n", columns="method", values="cold_seconds", aggfunc="median").round(3).to_string())

ocl = pd.DataFrame([r for r in json.loads((RES / "opencl" / "opencl_runs.json").read_text()) if r.get("status") == "ok"])
orig = ocl[~ocl.device.str.contains("fallback")]
o = orig.groupby("n_gm").seconds.median()
print("\nOpenCL (original code) runs:", orig.groupby("n_gm").size().to_dict())
print("OpenCL median seconds:", o.round(1).to_dict(), " per record:", (o / o.index).round(2).to_dict())
print("OpenCL range by n:", orig.groupby("n_gm").seconds.agg(["min", "max"]).round(1).to_dict("index"))
slope, icept = np.polyfit(orig.n_gm, orig.seconds, 1)
print(f"straight-line fit {slope:.2f} s per record + {icept:.2f} s; "
      f"max |residual| {np.max(np.abs(orig.seconds - (icept + slope * orig.n_gm))):.1f} s")
print("Speed-up over the OpenCL code at measured n (OpenCL median / SuiteSpot median):")
print(pd.DataFrame({m: o / t[m].reindex(o.index) for m in ["greedy", "greedy-default", "coordinate", "multistart-64", "anneal-64"]}).round(0).to_string())

section("Methods: greedy (settings of Shokrabadi et al.: classical start, their grid of scale factors) against their OpenCL notebook")
cold = load("coldstart")
first = cold[(cold.case == "hv") & (cold.backend == "gpu")].pivot_table(index="n", columns="method", values="first_seconds")
gr = pd.DataFrame({"opencl_s": o, "greedy_repeated_s": t["greedy"].reindex(o.index), "greedy_first_s": first["greedy"].reindex(o.index)})
gr["ratio_repeated"] = gr.opencl_s / gr.greedy_repeated_s
gr["ratio_first"] = gr.opencl_s / gr.greedy_first_s
r = paired(hv[FEAS], ["n", "seed"], BASE, "greedy")
gr["f_ratio_median"] = r.groupby(level=0).median()
gr["f_lower_share"] = (r < 1).groupby(level=0).mean()
print("Times in s (OpenCL: median of its runs; greedy repeated: median of seeds, each the median of three calls from the pool;")
print("greedy first: one call in a new process with no compile cache, compilation included); f ratio: greedy / their suite, paired.")
print(gr.round(4).to_string())
print("pairs with lower f than their suite: %d of %d; f ratio over all pairs: median %.3f, min %.3f, max %.3f"
      % ((r < 1).sum(), len(r), r.median(), r.min(), r.max()))

section("Methods: the three methods side by side (H+V, banded pool; package defaults except 'greedy' = settings of Shokrabadi et al.)")
M4 = ["greedy", "greedy-default", "coordinate", "anneal-64"]
print("Median objective above the best known (%), by n:")
print(pd.DataFrame({m: gap[m] for m in M4}).round(0).to_string())
print("\nRange of that over n:", {m: (round(float(gap[m].min())), round(float(gap[m].max()))) for m in M4})
print("\nGPU, repeated call from the pool (s), median over ten seeds:")
print(t[M4].round(4).to_string())
print("\nGPU, first call in a new process with no compile cache (s):")
print(first[M4].round(2).to_string())
mc = load("methods_cpu")
cpu = mc[mc.case == "hv"].pivot_table(index="n", columns="method", values="seconds", aggfunc="median")
print("\nCPU, repeated call from the pool (s), median over three seeds:")
print(cpu[M4].round(3).to_string())
print("\nCPU / GPU time ratio:")
print((cpu[M4] / t[M4].reindex(cpu.index)).round(1).to_string())
for lab, tab in [("GPU", t), ("CPU", cpu)]:
    r = tab["coordinate"] / tab["greedy-default"]
    print(f"coordinate / greedy-default time, {lab}, by n: {r.round(1).to_dict()}  range {r.min():.1f} to {r.max():.1f}")
    r = tab["anneal-64"] / tab["coordinate"]
    print(f"anneal-64 / coordinate time, {lab}, by n: {r.round(0).to_dict()}")
print("\nCPU, annealed Gibbs sampling, seconds by seed (three seeds):")
print(mc[(mc.case == "hv") & (mc.method == "anneal-64")].pivot_table(index="seed", columns="n", values="seconds").round(1).to_string())
print("CPU, objective by seed against the GPU run of the same seed (annealed Gibbs sampling), max |relative difference|:",
      f"{float((mc[(mc.case == 'hv') & (mc.method == 'anneal-64')].set_index(['n', 'seed']).objective / hv[hv.method == 'anneal-64'].set_index(['n', 'seed']).objective - 1).abs().max()):.2e}")
pr = hv[hv.method.isin(M4)].pivot_table(index=["n", "seed"], columns="method", values="objective")
for a_, b_ in [("coordinate", "greedy"), ("coordinate", "greedy-default"), ("anneal-64", "coordinate"), ("anneal-64", "greedy-default"), ("anneal-64", "greedy"), ("greedy-default", "greedy")]:
    print(f"{a_} lower f than {b_}: {(pr[a_] < pr[b_]).sum()} of {len(pr)} runs; median ratio {(pr[a_] / pr[b_]).median():.3f}")
mall = pd.concat([load("methods_gpu"), mc], ignore_index=True)
CSM = mall.case.str.startswith("cs")
if CSM.any():
    print("\nCS_Selection problem (T* = 1 s, n = 30), three seeds: median seconds and objective")
    print(mall[CSM].pivot_table(index="method", columns="backend", values=["seconds", "objective"], aggfunc="median").reindex(M4).round(4).to_string())
    cc = cold[cold.case.str.startswith("cs")].set_index("method").first_seconds
    print("first call, no compile cache (s):", cc.reindex(M4).round(2).to_dict())
print("\nSame runs as the hv rows above at n = 30 (methods files; GPU and CPU):")
print(mall[(mall.case == "hv") & (mall.n == 30)].pivot_table(index="method", columns="backend", values=["seconds", "objective"], aggfunc="median").reindex(M4).round(4).to_string())

section("CS: SuiteSpot against the original CS_Selection (MATLAB), paired by T*, n, seed")
cs = pd.read_csv(RES / "cs_matlab.csv")
CSB = "cs-selection-matlab"
rows = []
for m in ["coordinate", "anneal-64"]:
    r = paired(cs, ["t_star", "n", "seed"], CSB, m)
    red = 100 * (1 - r)
    tr = paired(cs, ["t_star", "n", "seed"], CSB, m, "seconds")
    cell = tr.groupby(level=[0, 1]).median()
    rows.append(dict(method=m, median_red=red.median(), q25=red.quantile(0.25), q75=red.quantile(0.75), share_better=(r < 1).mean(),
                     worst_pair_red=red.min(), best_pair_red=red.max(), pairs=len(r),
                     time_ratio_median=tr.median(), time_ratio_cell_min=cell.min(), time_ratio_cell_max=cell.max()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nMedian reduction (%) by (T*, n):")
print(pd.DataFrame({m: (100 * (1 - paired(cs, ["t_star", "n", "seed"], CSB, m))).groupby(level=[0, 1]).median() for m in ["coordinate", "anneal-64"]}).round(1).to_string())
bm = cs[cs.method == CSB].groupby(["t_star", "n"]).objective.median()
rf = cs[cs.method == "reference"].set_index(["t_star", "n"]).objective
print("\nBest known relative to the CS_Selection median: min %.3f max %.3f" % ((rf / bm).min(), (rf / bm).max()))
print("\nMedian objective by method:", cs.groupby("method").objective.median().round(4).to_dict())
print("\nWall-clock time (s), median over T*, n and seeds; and range of medians by (T*, n):")
g = cs.groupby(["method", "t_star", "n"]).seconds.median()
print(pd.DataFrame(dict(median=cs.groupby("method").seconds.median(), min_med=g.groupby(level=0).min(), max_med=g.groupby(level=0).max())).round(3).to_string())
runs_ = json.load(open(RES / "cs_selection_runs.json"))
nw = {(e["t_star"], e["n"]): e for e in runs_.get("matlab_nowaitbar", [])}
if nw:   # CS_Selection timed again with a no-op progress bar (same suites, checked here)
    rows = []
    for e in runs_["matlab"]:
        b = nw[(e["t_star"], e["n"])]
        assert e["rec_id"] == b["rec_id"], e["file"]
        rows.append(dict(t_star=float(b["t_star"]), n=int(b["n"]), nowaitbar=float(np.median(b["seconds"]))))
    nwt = pd.DataFrame(rows).set_index(["t_star", "n"]).nowaitbar
    print("\nCS_Selection without its progress bar (same suites): median by (T*, n) %.3f to %.3f s" % (nwt.min(), nwt.max()))
    for m in ["coordinate", "anneal-64"]:
        r = g.loc[m] / nwt
        print(f"  {m} / CS_Selection without progress bar, by (T*, n): {r.min():.2f} to {r.max():.2f}")
c1 = cs[(cs.t_star == 1.0) & (cs.n == 30) & (cs.method == CSB)]
print("\nCS_Selection at T* = 1 s, n = 30: median f %.4f, median time %.3f s%s" % (
    c1.objective.median(), c1.seconds.median(), (", without progress bar %.3f s" % nwt.loc[(1.0, 30)]) if nw else ""))
if CSM.any():   # the same problem with SuiteSpot on the CPU, the device CS_Selection runs on
    cpu_cs = mall[CSM & (mall.backend == "cpu")].groupby("method").seconds.median()
    for m in ["greedy-default", "coordinate", "anneal-64"]:
        print("  %s on the CPU: %.4f s; CS_Selection / that: %.1f as distributed%s" % (
            m, cpu_cs[m], c1.seconds.median() / cpu_cs[m], (", %.1f without progress bar" % (nwt.loc[(1.0, 30)] / cpu_cs[m])) if nw else ""))
print("\nfeasible:", cs.groupby("method").feasible.mean().round(3).to_dict())
print("\nHeld-out metrics (median over T*, n, seeds):")
print(cs.groupby("method")[["covariance_rmse", "correlation_rmse", "mean_ks_distance", "mean_abs_skewness", "scale_factor_max", "n_events"]].median().round(3).to_string())
print("\nCorrelation RMSE by T* (median):")
print(cs.pivot_table(index="t_star", columns="method", values="correlation_rmse", aggfunc="median").round(3).to_string())
yard = RES / "correlation_yardstick.csv"
if yard.exists():
    print("\nCorrelation yardstick (ideal random samples from the target):")
    yd = pd.read_csv(yard)
    print(yd.round(3).to_string(index=False))
    print("range of the correlation error of random samples by problem:", yd.groupby("problem").correlation_rmse.agg(["min", "max", "size"]).round(3).to_dict("index"))

section("Quality against time (median over seeds)")
pa = load("pareto")
pa = pa[pa.case.isin(["hv", "cs-matlab-T1.0"])]
print(pa.groupby(["case", "budget"]).agg(seconds=("seconds", "median"), objective=("objective", "median"), feasible=("feasible", "mean")).round(4).to_string())

section("Batch of conditional spectra (n = 30)")
print(load("batch").round(4).to_string(index=False))

section("Grid of conditional spectra (4 periods x 8 epsilons x 4 site classes x 2 magnitudes, n = 30)")
from make_figures import by_backend  # noqa: E402

st_ = by_backend("stripes")
print(st_.pivot_table(index="S", columns=["backend", "method"], values="seconds").round(3).to_string())
print("\nlooped / batched time:")
pv = st_.pivot_table(index="S", columns=["backend", "method"], values="seconds")
for b in pv.columns.get_level_values(0).unique():
    print(f"  {b}:", (pv[(b, "loop-coordinate")] / pv[(b, "batched-coordinate")]).round(2).to_dict())
if "cpu" in pv.columns.get_level_values(0):
    print("CPU / GPU time, batched:", (pv[("cpu", "batched-coordinate")] / pv[("gpu", "batched-coordinate")]).round(2).to_dict())
    print("CPU / GPU time, looped:", (pv[("cpu", "loop-coordinate")] / pv[("gpu", "loop-coordinate")]).round(2).to_dict())
    print("GPU batched against CPU looped:", (pv[("cpu", "loop-coordinate")] / pv[("gpu", "batched-coordinate")]).round(2).to_dict())
print("first call of the batched program (s), compilation included:")
print(st_[st_.method == "batched-coordinate"].pivot_table(index="S", columns="backend", values="cold_seconds").round(2).to_string())
print("peak device memory of the process (GiB), GPU:", (st_[(st_.backend == "gpu") & (st_.method == "batched-coordinate")].set_index("S").peak_bytes / 2**30).round(2).to_dict())
tg_ = by_backend("stripes_targets")
for b, t in tg_.groupby("backend"):
    print(f"\n{b}: {len(t)} target sets; objective mean {t.objective.mean():.4f}, median {t.objective.median():.4f}, max {t.objective.max():.3f}; "
          f"feasible {int(t.feasible.sum())}; pool {int(t.pool.min())} to {int(t.pool.max())} (median {int(t.pool.median())})")
    hi = t[t.objective > 0.2]
    print(f"  above 0.2: {len(hi)}; their epsilon {hi.eps.min():.1f} to {hi.eps.max():.1f}, pool {int(hi.pool.min())} to {int(hi.pool.max())}; by V_S30: {hi.vs30.value_counts().to_dict()}")
    print(f"  the others: pool {int(t[t.objective <= 0.2].pool.min())} to {int(t[t.objective <= 0.2].pool.max())}; median objective by epsilon:")
    print("  ", t.groupby(t.eps.round(1)).objective.median().round(3).to_dict())
    print("   worst:", t.sort_values("objective").iloc[-1][["t_star", "eps", "vs30", "mag", "pool", "objective"]].to_dict())
if tg_.backend.nunique() == 2:
    k_ = ["t_star", "eps", "vs30", "mag"]
    a_, b_ = (tg_[tg_.backend == x].set_index(k_).objective for x in ("gpu", "cpu"))
    print("CPU against GPU objective by target set: max |relative difference| %.2e" % ((b_ / a_.reindex(b_.index) - 1).abs().max()))

section("Whole database as the pool (band off), n = 30: time and peak device memory")
me = load("memory")
me["peak_GiB"] = me.peak_bytes / 2**30
me["blocks"] = me.score_chunk.map(lambda v: "auto" if v < 0 else ("off" if v == 0 else str(int(v))))
print(me.sort_values(["backend", "method", "factor", "weight_corr", "blocks"])[["backend", "method", "factor", "n_records", "pool", "weight_corr", "blocks", "status", "seconds", "cold_seconds", "objective", "peak_GiB"]].round(3).to_string(index=False))
mp = me[me.blocks == "auto"].pivot_table(index=["method", "factor", "weight_corr"], columns="backend", values="seconds")
if "cpu" in mp:
    print("\nCPU / GPU time:")
    print((mp.cpu / mp.gpu).dropna().round(1).to_string())

if list(RES.glob("repeat__*.csv")):
    section("Repeated runs: the same searches in two processes on each device (H+V, 10 seeds)")
    rp = load("repeat")
    for b, g in rp.groupby("backend"):
        runs = sorted(g.run.unique())   # runs named *_nc_* compiled their own programs (no compile cache)
        a_ = g[g.run == runs[0]].set_index(["n", "method", "seed"])
        for other_run in runs[1:]:
            b_ = g[g.run == other_run].set_index(["n", "method", "seed"]).reindex(a_.index)
            rel = (b_.objective / a_.objective - 1).abs()
            other = a_.records != b_.records
            tab = pd.DataFrame(dict(seeds=rel.groupby(level=[0, 1]).size(), other_suite=other.groupby(level=[0, 1]).sum(),
                                    max_rel_diff=rel.groupby(level=[0, 1]).max()))
            print(f"{b}: run {other_run} against run {runs[0]}")
            print(tab.to_string(float_format=lambda v: f"{v:.2e}"))
            print()

section("Database size (replicated NGA-West2, band off)")
sc = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / "scaling_*.csv")))], ignore_index=True)
print(sc.pivot_table(index=["backend", "method", "n"], columns="n_records", values="seconds", aggfunc="median").round(3).to_string())
sm = sc.pivot_table(index=["method", "n", "n_records"], columns="backend", values="seconds", aggfunc="median")
if "cpu" in sm:
    print("\nCPU / GPU time (medians), by method, n and database size:")
    print((sm.cpu / sm.gpu).dropna().round(1).unstack().to_string())
print("\nMedian objective (whole database as the pool):")
print(sc.pivot_table(index=["backend", "method", "n"], columns="n_records", values="objective", aggfunc="median").round(4).to_string())
so = sc.pivot_table(index=["backend", "n", "n_records", "seed"], columns="method", values=["objective", "seconds"])
for g_ in [m for m in ["greedy", "greedy-default"] if m in sc.method.unique()]:
    fr, tr = (so[("objective", g_)] / so[("objective", "coordinate")]).dropna(), (so[("seconds", "coordinate")] / so[("seconds", g_)]).dropna()
    print("\n%s / coordinate objective, paired by run: min %.2f, median %.2f, max %.2f, %s lower in %d of %d"
          % (g_, fr.min(), fr.median(), fr.max(), g_, (fr < 1).sum(), len(fr)))
    print(f"coordinate / {g_} time, median by backend, n and database size:")
    print(tr.groupby(level=[0, 1, 2]).median().unstack().round(1).to_string())

section("Joint scale step on and off (10 seeds)")
ab = load("ablation")
a = ab.pivot_table(index=["method", "n"], columns="joint_scales", values=["objective", "seconds", "iterations"], aggfunc="median")
a[("objective", "change_%")] = 100 * (a[("objective", True)] / a[("objective", False)] - 1)
a[("seconds", "speedup")] = a[("seconds", False)] / a[("seconds", True)]
print(a.round(4).to_string())
a2 = a.loc[["coordinate", "anneal-64"]]
print("\nCD and annealed Gibbs sampling: median objective change with the step %.1f%% to %.1f%%; time without / with the step %.1f to %.1f"
      % (a2[("objective", "change_%")].min(), a2[("objective", "change_%")].max(), a2[("seconds", "speedup")].min(), a2[("seconds", "speedup")].max()))
pr = ab.pivot_table(index=["method", "n", "seed"], columns="joint_scales", values="objective")
r = pr[True] / pr[False]
print("\npaired objective ratio on/off: median %.4f, min %.4f, max %.4f, share lower with the step %.2f" % (r.median(), r.min(), r.max(), (r < 1).mean()))
print("\nCD sweep trace:")
print(pd.read_csv(RES / "cd_trace__ablation.csv").round(4).to_string(index=False))

section("Correlation term: annealed Gibbs sampling (default settings) with weight w_rho, paired with the original codes")
from make_figures import corr_sweep  # noqa: E402

cw = corr_sweep()
keys = ["t_star", "n", "seed"]
for case in ["cs", "hv"]:
    d = cw[cw.case == case]
    base = d[d.weight_corr.isna()].set_index(keys)
    w0 = d[d.weight_corr == 0].set_index(keys)
    print(f"\n### {case}: original code: median correlation error {base.correlation_rmse.median():.3f}, "
          f"relative to random samples {base.corr_rel.median():.2f}; pairs {len(base)}")
    rows = []
    for wv, g in d[d.weight_corr.notna()].groupby("weight_corr"):
        g = g.set_index(keys)
        bc = base.correlation_rmse.reindex(g.index)
        red = 100 * (1 - g.f_ratio)
        t_rel = g.seconds / w0.seconds.reindex(g.index)
        rows.append(dict(w=wv, pairs=len(g), f_red_median=red.median(), f_red_q25=red.quantile(0.25),
                         f_red_q75=red.quantile(0.75), f_red_min=red.min(), f_lower=int((g.f_ratio < 1).sum()),
                         corr_median=g.correlation_rmse.median(), corr_rel_median=g.corr_rel.median(),
                         corr_lower=int((g.correlation_rmse < bc).sum()),
                         both_lower=int(((g.f_ratio < 1) & (g.correlation_rmse < bc)).sum()),
                         below_random=int((g.corr_rel < 1).sum()), seconds_median=g.seconds.median(),
                         time_vs_w0_median=t_rel.median(), feasible=g.feasible.mean()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nMedian f reduction (%) and correlation error by", "(T*, n)" if case == "cs" else "n")
    by = ["t_star", "n"] if case == "cs" else ["n"]
    runs = d[d.weight_corr.notna()]
    print(runs.assign(red=100 * (1 - runs.f_ratio)).pivot_table(index=by, columns="weight_corr", values=["red", "correlation_rmse"],
                                                              aggfunc="median").round(3).to_string())
    print("\nMedian seconds by", by, "and weight:")
    tab = runs.pivot_table(index=by, columns="weight_corr", values="seconds", aggfunc="median")
    print(tab.round(3).to_string())
    if case == "cs" and nw:
        print("\nTime / CS_Selection without its progress bar, range over (T*, n):")
        for wv in tab.columns:
            r = tab[wv] / nwt.reindex(tab.index)
            print(f"  w = {wv:g}: {r.min():.2f} to {r.max():.2f} (median seconds {tab[wv].min():.3f} to {tab[wv].max():.3f})")

print("\n### hv: the cases at n <= 50 again, read directly from hv_opencl.csv (cross-check of the pairing above)")
oc12 = pd.read_csv(RES / "hv_opencl.csv")
oc12 = oc12[(oc12.method == "opencl") & (oc12.n <= 50)].set_index(["n", "seed"])
hvw = cw[(cw.case == "hv") & cw.weight_corr.notna()]
for wv, g in hvw.groupby("weight_corr"):
    g = g.set_index(["n", "seed"]).reindex(oc12.index).dropna(subset=["objective"])
    fl = g.objective < oc12.objective.reindex(g.index)
    cl = g.correlation_rmse < oc12.correlation_rmse.reindex(g.index)
    print(f"w = {wv:g}: cases {len(g)}, f lower {int(fl.sum())}, correlation lower {int(cl.sum())}, both {int((fl & cl).sum())}, "
          f"median f reduction {100 * (1 - g.objective / oc12.objective.reindex(g.index)).median():.1f}%, "
          f"median correlation {g.correlation_rmse.median():.3f} (OpenCL {oc12.correlation_rmse.median():.3f})")
print("\nH+V median correlation error by n: suites of Shokrabadi et al., and by weight")
hb = cw[(cw.case == "hv") & cw.weight_corr.isna()].groupby("n").correlation_rmse.median().rename("Shokrabadi et al.")
print(pd.concat([hb, hvw.pivot_table(index="n", columns="weight_corr", values="correlation_rmse", aggfunc="median")], axis=1).round(3).to_string())


# ---------------------------------------------------------------------------- added after the review of 2026-12-02
section("CS problems: size (from the files of CS_Selection)")
MATS = {}
if (RES / "matlab").exists():
    from scipy.io import loadmat
    for f in sorted((RES / "matlab").glob("cs_matlab_T*_n*.mat")):
        m_ = loadmat(f, squeeze_me=True)
        MATS[(float(m_["t_star"]), int(m_["n"]))] = m_
if MATS:
    rows = []
    for (t_, n_), m_ in sorted(MATS.items()):
        if n_ != 10:
            continue
        k_ = int(m_["ind_tcond"]) - 1
        x_, mu_, sd_ = m_["sample_big"], np.asarray(m_["mean_req"]), np.asarray(m_["stdevs"])
        spread = int((sd_ > 1e-4).sum())
        rows.append(dict(t_star=t_, screened=x_.shape[0], coordinates=x_.shape[1],
                         candidates_scale_le_5=int((np.exp(mu_[k_] - x_[:, k_]) <= 5).sum()),
                         coordinates_with_spread=spread, pairs=spread * (spread - 1) // 2))
    pd.DataFrame(rows).to_csv(RES / "cs_matlab_sizes.csv", index=False)
print(pd.read_csv(RES / "cs_matlab_sizes.csv").to_string(index=False))

if (RES / "cs_matlab_divn.csv").exists():
    section("CS on the objective of CS_Selection (standard deviation with divisor n; SuiteSpot minimizes that objective)")
    dv = pd.read_csv(RES / "cs_matlab_divn.csv")
    base_ = dv[dv.method == CSB].set_index(["t_star", "n", "seed"])
    rows = []
    for m in ["greedy-default", "coordinate", "anneal-64"]:
        g = dv[dv.method == m].set_index(["t_star", "n", "seed"])
        r = g.objective_divn / base_.objective_divn.reindex(g.index)
        red = 100 * (1 - r)
        rows.append(dict(method=m, median_red=red.median(), q25=red.quantile(0.25), q75=red.quantile(0.75),
                         min_red=red.min(), max_red=red.max(), lower=int((r < 1).sum()), pairs=len(r),
                         median_seconds=g.seconds.median(), median_red_eq1=100 * (1 - (g.objective / base_.objective.reindex(g.index))).median()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    a64 = dv[dv.method == "anneal-64"].set_index(["t_star", "n", "seed"])
    print("\nanneal-64, median reduction (%) by (T*, n):")
    print((100 * (1 - a64.objective_divn / base_.objective_divn.reindex(a64.index))).groupby(level=[0, 1]).median().round(1).to_string())
    print("\nCS_Selection: own objective (divisor n) and Eq. (1): medians %.4f, %.4f" % (base_.objective_divn.median(), base_.objective.median()))
    # the default suites of Sec. 5.3 (optimized on Eq. (1)), scored on the objective of CS_Selection
    if MATS:
        rows = []
        for f in sorted(glob.glob(str(RES / "corr_suites__corr_cs_*.json"))):
            for e in json.load(open(f)):
                if e["method"] not in ("anneal-64-corr0", "anneal-64-corr1"):
                    continue
                m_ = MATS[(float(e["t_star"]), int(e["n"]))]
                y = m_["sample_big"][np.asarray(e["records"])] + np.asarray(e["log_scales"])[:, None]
                own = np.sum((y.mean(0) - m_["mean_req"]) ** 2) + 2 * np.sum((y.std(0, ddof=0) - m_["stdevs"]) ** 2)
                rows.append(dict(t_star=float(e["t_star"]), n=int(e["n"]), seed=int(e["seed"]), method=e["method"], objective_divn=own))
        pd.DataFrame(rows).to_csv(RES / "cs_matlab_own_objective.csv", index=False)
    own = pd.read_csv(RES / "cs_matlab_own_objective.csv")
    for meth_ in ("anneal-64-corr0", "anneal-64-corr1"):
        o_ = own[own.method == meth_].set_index(["t_star", "n", "seed"]).objective_divn
        rr = 100 * (1 - o_ / base_.objective_divn.reindex(o_.index)).to_numpy()
        print("%s suites of the Eq. (1) runs, scored on the objective of CS_Selection: median reduction %.1f%%, range %.1f to %.1f, lower in %d of %d"
              % (meth_, np.median(rr), rr.min(), rr.max(), (rr > 0).sum(), len(rr)))

section("Like-for-like time: greedy with the settings of Shokrabadi et al. over every valid record (band off), against their notebook")
scg = sc[(sc.method == "greedy") & (sc.backend == "gpu") & (sc.factor == 1)].groupby("n").seconds.median()
for n_ in scg.index:
    if n_ in o.index:
        print(f"n = {n_}: SuiteSpot greedy {scg[n_]:.4f} s (every valid record a candidate), notebook {o[n_]:.1f} s, ratio {o[n_] / scg[n_]:.0f}")

section("H+V and CS without pairing: every run of SuiteSpot against every run of the original code")
for m in ["anneal-64", "coordinate"]:
    tot = win = 0
    for n_ in sorted(hv[FEAS].n.unique()):
        a_ = hv[(hv.method == m) & (hv.n == n_)].objective.to_numpy()
        b_ = hv[(hv.method == BASE) & (hv.n == n_)].objective.to_numpy()
        tot += a_.size * b_.size
        win += int((a_[:, None] < b_[None, :]).sum())
    print(f"H+V {m}: lower in {win} of {tot} combinations")
    tot = win = 0
    for (t_, n_), g in cs.groupby(["t_star", "n"]):
        a_ = g[g.method == m].objective.to_numpy()
        b_ = g[g.method == CSB].objective.to_numpy()
        tot += a_.size * b_.size
        win += int((a_[:, None] < b_[None, :]).sum())
    print(f"CS (Eq. (1)) {m}: lower in {win} of {tot} combinations")

if list(RES.glob("repeat__cpu_*.csv")):
    section("Same seed on the CPU and on the GPU (repeat runs, H+V, 10 seeds)")
    rp = load("repeat")
    c_ = rp[rp.run == "cpu_a"].set_index(["n", "method", "seed"])
    g_ = rp[rp.run == "gpu_a"].set_index(["n", "method", "seed"]).reindex(c_.index)
    rel = (g_.objective / c_.objective - 1).abs()
    print(pd.DataFrame(dict(max_rel_diff=rel.groupby(level=[0, 1]).max(), median_rel_diff=rel.groupby(level=[0, 1]).median(),
                            other_suite=(g_.records != c_.records).groupby(level=[0, 1]).sum())).round(4).to_string())
    print("median objective by device:")
    print(rp[rp.run.isin(["cpu_a", "gpu_a"])].pivot_table(index=["n", "method"], columns="backend", values="objective", aggfunc="median").round(4).to_string())

section("Joint scale step: runs that stopped at the sweep limit")
if "max_sweeps" in ab:
    lim = ab[(ab.method == "coordinate")]
    print("coordinate: sweep limit", int(lim.max_sweeps.iloc[0]), "; runs at the limit:",
          lim.assign(at=lim.iterations >= lim.max_sweeps).groupby(["n", "joint_scales"]).at.sum().to_dict())
else:
    print("ablation file has no max_sweeps column (limit 200)")

if (RES / "sdof__cs.csv").exists():
    section("SDOF ductility by lookup (NGA-West2 inelastic-response database), against the distribution the target implies")
    for case in ("cs", "hv"):
        sd_ = pd.read_csv(RES / f"sdof__{case}.csv")
        sd_ = sd_.assign(err_median=100 * np.abs(np.log(sd_.median_mu / sd_.target_median)),
                         err_beta=np.abs(sd_.beta - sd_.target_beta), coverage=sd_.n_used / sd_.n)
        print(f"\n### {case}: median over cases and seeds; err_median = |ln(median / target median)| x 100, err_beta = |beta - target beta|")
        print(sd_.groupby(["model", "R", "method"])[["err_median", "err_beta", "beta", "target_beta", "coverage", "clipped"]].median().round(3).to_string())
        # without the reference: how much the median ductility of a suite varies from seed to seed, per case
        keys = ["t_star", "n", "T", "model", "R"] if case == "cs" else ["n", "T", "model", "R"]
        g = sd_.assign(lnmed=np.log(sd_.median_mu)).groupby(keys + ["method"])
        st = pd.DataFrame(dict(sd_ln_median=g.lnmed.std(), beta=g.beta.median(), median_mu=g.median_mu.median()))
        print(f"\n{case}: seed-to-seed standard deviation of ln(median mu), median beta and median of median mu; median over cases")
        print(st.groupby(["model", "R", "method"]).median().round(3).to_string())
        base_m = "cs-selection-matlab" if case == "cs" else "opencl"
        rel = st.median_mu.unstack("method")
        print(f"{case}: median mu of each method / that of {base_m}, per case: median and range")
        print((rel.div(rel[base_m], axis=0)).describe().loc[["50%", "min", "max"]].round(3).to_string())
    hv_s = pd.read_csv(RES / "sdof__hv.csv")
    hv_s = hv_s.assign(bias=np.log(hv_s.median_mu / hv_s.target_median), dbeta=hv_s.beta - hv_s.target_beta)
    g = hv_s.groupby(["model", "R", "method"])
    print("\nhv, signed: median log bias of the suite median against the target median, its standard deviation over sizes and seeds,"
          " and median of (dispersion - target dispersion)")
    print(pd.DataFrame(dict(bias_median=g.bias.median(), bias_sd=g.bias.std(), dbeta_median=g.dbeta.median())).round(3).to_string())
    for case in ("cs", "hv"):
        s_ = pd.read_csv(RES / f"sdof__{case}.csv")
        print(f"{case}: records outside the Cy grid (clipped), largest per suite: {int(s_.clipped.max())}; "
              f"suites with any: {int((s_.clipped > 0).sum())} of {len(s_)}; coverage {(s_.n_used / s_.n).min():.3f} to {(s_.n_used / s_.n).max():.3f}")
    tg = pd.read_csv(RES / "sdof_target.csv")
    print("residual standard deviation of the fit, range by case:", tg.groupby("case").s_res.agg(["min", "max"]).round(3).to_dict("index"))
    print("training rows by case:", tg.groupby("case").n_train.agg(["min", "max"]).to_dict("index"))
    print("\nregression behind the target distribution: R^2 and residual standard deviation, by case and model")
    print(tg.groupby(["case", "model", "R"])[["r2", "s_res", "n_train"]].median().round(3).to_string())


section("Reference suite (512 chains, 60 sweeps, seed 0) against every other run of the same case")
rows = []
for n_, g in hv[hv.n.isin(sorted(hv[hv.method == "reference"].n.unique()))].groupby("n"):
    ref_ = g[g.method == "reference"].objective.min()
    oth = g[g.method != "reference"].objective.min()
    rows.append(dict(case="hv", t_star=np.nan, n=n_, reference=ref_, best_other=oth, beaten=oth < ref_))
for (t_, n_), g in cs.groupby(["t_star", "n"]):
    ref_ = g[g.method == "reference"].objective.min()
    oth = g[g.method != "reference"].objective.min()
    rows.append(dict(case="cs", t_star=t_, n=n_, reference=ref_, best_other=oth, beaten=oth < ref_))
rt = pd.DataFrame(rows)
rt["best_other_rel"] = rt.best_other / rt.reference
print(rt.round(4).to_string(index=False))
print("cases where another run is lower: %d of %d" % (rt.beaten.sum(), len(rt)))


section("Grid of conditional spectra: does the pool size separate the poor target sets (objective above 0.2)?")
tg1 = by_backend("stripes_targets")
tg1 = tg1[tg1.backend == "gpu"]
good_min = int(tg1[tg1.objective <= 0.2].pool.min())
below = tg1[tg1.pool < good_min]
overlap = tg1[(tg1.pool >= good_min) & (tg1.pool <= tg1[tg1.objective > 0.2].pool.max())]
print(f"smallest pool of a target set at or below 0.2: {good_min}")
print(f"pools below {good_min}: {len(below)} target sets, {int((below.objective > 0.2).sum())} above 0.2")
print(f"pools {good_min} to {int(overlap.pool.max())}: {len(overlap)} target sets, {int((overlap.objective > 0.2).sum())} above 0.2, "
      f"{int((overlap.objective <= 0.2).sum())} at or below")


# ---------------------------------------------------------------------------- the building example (Section 5.6)
ST = ROOT / "benchmarks" / "structural_example"
section("Building example (Section 5.6): records")
rc = pd.read_csv(ST / "out" / "record_check_Tstar1s.csv")
got = rc[rc.files == "found"]
used_ = rc[rc.in_a_stored_suite == 1]
print(f"candidates {len(rc)}, with time series {len(got)}; in a stored suite {len(used_)}, of them with time series {int((used_.files == 'found').sum())}")
print("files:", got.files_named_by.value_counts().to_dict(), "| missing RSN:", rc[rc.files != "found"].RSN.tolist(),
      "| of them in a stored suite:", used_[used_.files != "found"].RSN.tolist())
diff_ = got.largest_difference.astype(str).str.rstrip("%").astype(float).abs()     # stored as "+1.5%"
print("largest spectral difference from the selection database at T*/3, T* and 2T*, by source, % (median, largest):",
      diff_.groupby(got.files_named_by).agg(["median", "max"]).round(2).to_dict("index"))
rt_ = pd.read_csv(ST / "out" / "response_table.csv")
print("analyses:", len(rt_), "| status:", rt_.status.value_counts().to_dict())

section("Building example (Section 5.6): Table 3 and the text, peak story drift ratio and peak roof acceleration")
sm = pd.read_csv(ST / "out" / "summary_by_method.csv")
METH = ["cs_selection", "anneal", "anneal_corr1", "anneal_divn", "coordinate_divn"]
dr = sm[sm.response == "drift"]
t3 = dr.assign(median_pct=100 * dr.median_of_suite_medians).pivot_table(index="method", columns="R", values=["median_pct", "median_dispersion"])
print(t3.reindex(METH).round(2).to_string())
ss = pd.read_csv(ST / "out" / "suite_stats.csv")
print("suites:", ss.groupby(["n", "method", "seed"]).ngroups, "| not analyzed in full:",
      ss[ss.coverage < 1][["n", "method", "seed", "used"]].drop_duplicates().to_dict("records"))
KEYS = ["R", "n", "seed"]
for resp in ("drift", "roof_acc"):
    d_ = ss[ss.response == resp]
    b_ = d_[d_.method == "cs_selection"].set_index(KEYS)
    o_ = d_[d_.method != "cs_selection"].set_index(KEYS + ["method"])
    at = pd.MultiIndex.from_arrays([o_.index.get_level_values(k) for k in KEYS])
    ratio = pd.Series(o_["median"].to_numpy() / b_["median"].reindex(at).to_numpy(), index=o_.index)
    diff = pd.Series(b_["dispersion"].reindex(at).to_numpy() - o_["dispersion"].to_numpy(), index=o_.index)
    print(f"\n### {resp}: suite of SuiteSpot against the paired suite of CS_Selection")
    print(f"ratio of the medians: {ratio.min():.3f} to {ratio.max():.3f}")
    by = ratio.groupby(level=["method", "R"]).median()
    print(f"median ratio by search and strength: {by.min():.3f} to {by.max():.3f}")
    print("by suite size, share within 10% and range:",
          {int(n): f"{100 * g.between(0.9, 1.1).mean():.1f}%, {g.min():.3f} to {g.max():.3f}" for n, g in ratio.groupby(level="n")})
    g = diff.groupby(level=["method", "R"])
    low = g.apply(lambda v: int((v > 0).sum()))
    print(f"dispersion lower than CS_Selection's by a median of {g.median().min():.3f} to {g.median().max():.3f}, "
          f"in {low.min()} to {low.max()} of {g.size().iloc[0]} pairs, by search and strength")
    sd_ = d_.assign(ln=np.log(d_["median"])).groupby(["method", "R", "n"]).ln.std().groupby(level=0).agg(["min", "max"])
    print("seed-to-seed standard deviation of the log median, by size and strength:")
    print(sd_.reindex(METH).round(3).to_string())
    md = d_.groupby(["method", "R"]).dispersion.median()
    print(f"dispersion, median by selection and strength: {md.min():.3f} to {md.max():.3f}")
    s_ = sm[sm.response == resp].groupby("R")
    print("median response by strength, median over selections:", s_.median_of_suite_medians.median().round(4).to_dict())
    print("residual of the fitted reference, by strength:", s_.reference_fit_residual.first().round(3).to_dict())
