"""Figures from the result files (benchmarks/results/*.csv), written to benchmarks/paper/figures.  Usage: python make_figures.py [names...]

Every figure is drawn at its printed width with the shared paper_style. A figure with several panels is written
as one file per panel (fig_x_a, fig_x_b, ...) and fig_x_legend, which the paper labels in LaTeX, and as fig_x whole."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as ps  # noqa: E402

ROOT = HERE.parents[1]
RES = Path(os.environ.get("SUITESPOT_RESULTS", ROOT / "benchmarks" / "results"))   # another folder by the variable
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

LABELS = {
    "opencl": "Shokrabadi et al. (2022)",
    "opencl+CD-grid": "Shokrabadi et al. (2022) + CD (their objective)",
    "cs-selection-matlab": "Baker and Lee (2018), CS_Selection",
    "greedy": "Greedy (their start and scale grid)",
    "coordinate": "Coordinate descent",
    "multistart-64": "Multi-start CD (64)",
    "anneal-64": "Annealed Gibbs sampling (default)",
    "reference": "Reference suite (512 chains)",
}


def load(name: str) -> pd.DataFrame:
    """Concatenate results/<name>.csv and every chunk file results/<name>__*.csv."""
    files = sorted(RES.glob(f"{name}.csv")) + sorted(RES.glob(f"{name}__*.csv"))
    if not files:
        raise FileNotFoundError(f"No results for {name} in {RES}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _st(i, **kw):
    st = ps.series_style(i)
    st.update(kw)
    return st


# One colour, line style and marker per method, the same in every figure.
STYLE = {
    "opencl": _st(0),          # Shokrabadi et al. (2022): the runs of their OpenCL notebook
    "opencl+CD-grid": dict(color=ps.INK, linestyle=(0, (4, 1.5)), marker="x", mew=0.9),
    "cs-selection-matlab": _st(1),
    "greedy": _st(2),
    "coordinate": _st(3),
    "multistart-64": _st(4),
    "anneal-64": _st(5),
    "reference": dict(color=ps.MUTED, linestyle=":", marker=""),
}
STYLE["multistart"] = STYLE["multistart-64"]
STYLE["anneal"] = STYLE["anneal-64"]


def style_for(method: str) -> dict:
    return dict(STYLE[method])


def line(ax, x, y, method, hollow=False, **kw):
    st = style_for(method)
    st.update(kw)
    if hollow:
        st.update(mfc="white", mew=0.8, mec=st["color"])
    return ax.plot(x, y, **st)[0]


def qband(df, x, y):
    g = df.groupby(x)[y]
    return g.median(), g.quantile(0.25), g.quantile(0.75)


PLAIN = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")   # 0.01, 1, 1000 rather than 10^x (no tiny exponents)


def plain_log(ax, which="xy"):
    for a in which:
        getattr(ax, f"{a}axis").set_major_formatter(PLAIN)
        getattr(ax, f"{a}axis").set_minor_formatter(mpl.ticker.NullFormatter())


def logn_axis(ax, ticks=(5, 10, 20, 50, 100, 150)):
    ax.set_xscale("log")
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def legend_below(fig, axes, ncol, order=None):
    """One legend for all panels, below them; entries de-duplicated by label."""
    seen = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    labs = order if order else list(seen)
    fig.legend([seen[l] for l in labs if l in seen], [l for l in labs if l in seen], loc="outside lower center",
               ncol=ncol, fontsize=ps.PAPER["small_pt"], handlelength=2.6, columnspacing=1.2)


BASE = "opencl"   # the suites of Shokrabadi et al. (2022), from the runs of their OpenCL notebook
GREEDY = "greedy"  # the greedy rule with their settings (classical start, their grid of scale factors)


def hv_with_original():
    """SuiteSpot runs plus the suites of Shokrabadi et al. (2022), every one from a run of their OpenCL
    notebook (hv_opencl.csv: ten seeds for n = 5 to 30, five at n = 50, one at n = 150), scored with
    SuiteSpot's objective; "opencl+CD-grid" is CD started from their suite, scored with their
    objective (legacy_objective)."""
    hv = load("hv_quality")
    hv = hv[~hv.method.str.startswith("legacy")]
    return pd.concat([hv, pd.read_csv(RES / "hv_opencl.csv")], ignore_index=True)


def fig_quality_hv():
    df = hv_with_original()
    ps.apply()
    fig, axes = ps.figure("full", aspect=0.54, ncols=2)
    ax = axes[0]
    for m in [BASE, GREEDY, "coordinate", "anneal-64", "reference"]:
        d = df[df.method == m]
        if m == BASE:   # n = 150: one run of the original code, which breaks the band constraint
            d150 = d[d.n == 150]
            line(ax, d150.n, d150.objective, m, hollow=True, linestyle="none")
            d = d[d.n < 150]
        med, lo, hi = qband(d, "n", "objective")
        line(ax, med.index, med.values, m, label=LABELS[m])
        if m != "reference":
            ax.fill_between(med.index, lo.values, hi.values, color=STYLE[m]["color"], alpha=0.15, lw=0)
    logn_axis(ax)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("Suite size $n$ (records)")
    ax.set_ylabel("Objective $f$")
    ax.grid(True, which="major", axis="y")
    # (b) reduction relative to Shokrabadi et al., paired by seed, where its suites are feasible
    ax = axes[1]
    d50 = df[df.n <= 50]
    for m, col in [(GREEDY, "objective"), ("coordinate", "objective"), ("anneal-64", "objective"), ("opencl+CD-grid", "legacy_objective")]:
        base = d50[d50.method == BASE].set_index(["n", "seed"])[col]
        d = d50[d50.method == m].set_index(["n", "seed"])[col]
        red = (100 * (1 - d / base.reindex(d.index))).dropna().rename("r").reset_index()
        med, lo, hi = qband(red, "n", "r")
        line(ax, med.index, med.values, m, label=LABELS[m])
        ax.fill_between(med.index, lo.values, hi.values, color=STYLE[m]["color"], alpha=0.15, lw=0)
    ax.axhline(0, color=ps.MUTED, lw=0.6)
    logn_axis(ax, ticks=(5, 10, 20, 30, 50))
    ax.set_xlabel("Suite size $n$ (records)")
    ax.set_ylabel("Reduction of $f$ from\nShokrabadi et al. (%)")
    ax.grid(True, axis="y")
    legend_below(fig, axes, ncol=2, order=[LABELS[m] for m in [BASE, GREEDY, "opencl+CD-grid", "coordinate", "reference", "anneal-64"]])
    ps.save_panels(fig, axes, OUT / "fig_quality_hv")


def fig_cs():
    df = pd.read_csv(RES / "cs_matlab.csv")   # the original CS_Selection code and SuiteSpot on its problems
    bl = "cs-selection-matlab"
    ps.apply()
    tstars = sorted(df.t_star.unique())
    fig, axes = ps.figure("full", aspect=0.46, ncols=len(tstars), sharey=True)
    for ax, ts in zip(np.atleast_1d(axes), tstars):
        d0 = df[df.t_star == ts]
        base = d0[d0.method == bl].set_index(["n", "seed"]).objective
        for m in ["coordinate", "anneal-64"]:
            d = d0[d0.method == m].set_index(["n", "seed"]).objective
            ratio = (d / base.reindex(d.index)).dropna().rename("r").reset_index()
            med, lo, hi = qband(ratio, "n", "r")
            line(ax, med.index, med.values, m, label=LABELS[m])
            ax.fill_between(med.index, lo.values, hi.values, color=STYLE[m]["color"], alpha=0.15, lw=0)
        ref = d0[d0.method == "reference"].set_index("n").objective
        bmed = base.groupby(level=0).median()
        line(ax, ref.index, (ref / bmed.reindex(ref.index)).values, "reference", label=LABELS["reference"])
        ax.axhline(1.0, color=STYLE[bl]["color"], lw=0.8, ls="--", label=LABELS[bl])
        ax.set_title(f"Conditioned at {ts:g} s", loc="center")
        ax.set_xlabel("Suite size $n$ (records)")
        ax.set_xticks([10, 20, 30, 40])
        ax.grid(True, axis="y")
    np.atleast_1d(axes)[0].set_ylabel("$f$ relative to CS_Selection")
    legend_below(fig, axes, ncol=2, order=[LABELS[m] for m in [bl, "coordinate", "anneal-64", "reference"]])
    ps.save_panels(fig, axes, OUT / "fig_cs")


def fig_pareto():
    df = load("pareto")
    oc = pd.read_csv(RES / "hv_opencl.csv")
    cm = pd.read_csv(RES / "cs_matlab.csv")
    ps.apply()
    fig, axes = ps.figure("full", aspect=0.44, ncols=2)
    cases = [("hv", "H+V, $n=50$", oc[(oc.n == 50) & (oc.method == "opencl")], "opencl"),
             ("cs-matlab-T1.0", r"CS, conditioned at 1 s, $n=30$",
              cm[(cm.n == 30) & (cm.t_star == 1.0) & (cm.method == "cs-selection-matlab")], "cs-selection-matlab")]
    fams = [("coordinate", "Coordinate descent"), ("multistart", "Multi-start CD"), ("anneal", "Annealed Gibbs sampling")]
    for ax, (case, title, base, bkey) in zip(axes, cases):
        d = df[df.case == case]
        for key, lab in fams:
            dd = d[d.budget.str.startswith(key)]
            g = dd.groupby("budget").agg(t=("seconds", "median"), f=("objective", "median")).sort_values("t")
            front = g[g.f < g.f.cummin().shift(1, fill_value=np.inf)]   # budgets no faster budget beats
            line(ax, g.t, g.f, key, linestyle="none", hollow=True)
            line(ax, front.t, front.f, key, label=lab, linestyle="none" if key == "coordinate" else STYLE[key]["linestyle"])
        st = style_for(bkey)
        ax.plot([base.seconds.median()], [base.objective.median()], marker="*", ms=8, color=st["color"], linestyle="none", label=LABELS[bkey])
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax, "x")
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 7)))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("Wall-clock time (s)")
        ax.set_title(title, loc="center")
        ax.grid(True, which="major")
    for ax in axes:
        ax.set_ylabel("Objective $f$ (median over seeds)")
    legend_below(fig, axes, ncol=3)
    ps.save_panels(fig, axes, OUT / "fig_pareto")


def fig_runtime():
    hv = load("hv_quality")
    ocl = json.loads((RES / "opencl" / "opencl_runs.json").read_text())
    ocl = pd.DataFrame([r for r in ocl if r.get("status") == "ok"])
    ps.apply()
    fig, axes = ps.figure("full", aspect=0.50, ncols=2)
    # (a) the OpenCL notebook of Shokrabadi et al. and SuiteSpot against suite size, H+V problem
    ax = axes[0]
    o = ocl[~ocl.device.str.contains("fallback")]
    g = o.groupby("n_gm").seconds.median()
    line(ax, g.index, g.values, "opencl", label=LABELS["opencl"])
    for m in [GREEDY, "coordinate", "anneal-64"]:
        g = hv[hv.method == m].groupby("n").seconds.median()
        line(ax, g.index, g.values, m, label=LABELS[m])
    logn_axis(ax)
    ax.set_yscale("log")
    plain_log(ax, "y")
    ax.set_xlabel("Suite size $n$ (records)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.grid(True, which="major", axis="y")
    # (b) SuiteSpot against database size (replicated NGA-West2, band off), n = 30
    ax = axes[1]
    sc = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("scaling_*.csv"))], ignore_index=True)
    sc = sc[(sc.n == 30) & sc.method.isin(["coordinate", "greedy"])]
    for backend in ["gpu", "cpu"]:
        for m in ["greedy", "coordinate"]:
            g = sc[(sc.backend == backend) & (sc.method == m)].groupby("n_records").seconds.median()
            line(ax, g.index, g.values, m, hollow=backend == "cpu", linestyle="-" if backend == "gpu" else "--",
                 label=LABELS[m])
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=ps.MUTED, ls="-", marker="o", ms=3.5, mew=0), Line2D([], [], color=ps.MUTED, ls="--", marker="o", ms=3.5, mfc="white", mew=0.8)],
              ["GPU", "CPU"], loc="lower right", fontsize=ps.PAPER["small_pt"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([21539, 43078, 86156, 172312])
    ax.set_xticklabels(["21.5k", "43k", "86k", "172k"])
    ax.minorticks_off()
    plain_log(ax, "y")
    ax.set_xlabel("Records in the database $N$")
    ax.set_ylabel("Wall-clock time (s), $n=30$")
    ax.grid(True, which="major", axis="y")
    legend_below(fig, axes, ncol=2, order=[LABELS[m] for m in ["opencl", "coordinate", GREEDY, "anneal-64"]])
    ps.save_panels(fig, axes, OUT / "fig_runtime")


def fig_batch():
    df = load("batch")
    ps.apply()
    fig, ax = ps.figure("single", aspect=0.75)
    names = {"batched-coordinate": "Coordinate descent, one batched call", "loop-coordinate": "Coordinate descent, one call per target set"}
    for i, (m, lab) in enumerate(names.items()):
        d = df[df.method == m].sort_values("S")
        st = ps.series_style(i)
        ax.plot(d.S, d.seconds / d.S, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of target sets $S$")
    ax.set_ylabel("Time per target set (s)")
    ax.grid(True, which="major", axis="y")
    ax.legend(loc="best", fontsize=ps.PAPER["small_pt"])
    ps.save(fig, OUT / "fig_batch")


def by_backend(name: str) -> pd.DataFrame:
    """Result files of a chunk that ran on both devices; files written before the column existed are GPU runs."""
    df = load(name)
    if "backend" not in df:
        df["backend"] = "gpu"
    df["backend"] = df.backend.fillna("gpu")
    return df


def fig_stripes():
    """Grid of 256 conditional spectra: (a) one batched call against one call per target set, GPU and CPU;
    (b) objective of every target set against the size of its candidate pool."""
    df = by_backend("stripes")
    tg = by_backend("stripes_targets")
    tg = tg[tg.backend == "gpu"]
    ps.apply()
    fig, axes = ps.figure("full", aspect=0.46, ncols=2)
    ax = axes[0]
    names = [("batched-coordinate", "One batched call"), ("loop-coordinate", "One call per target set")]
    for backend in ["gpu", "cpu"]:
        for i, (m, lab) in enumerate(names):
            d = df[(df.method == m) & (df.backend == backend)].sort_values("S")
            if d.empty:
                continue
            st = ps.series_style(i)
            ax.plot(d.S, d.seconds, color=st["color"], linestyle="-" if backend == "gpu" else "--", marker=st["marker"],
                    mfc=st["color"] if backend == "gpu" else "white", mew=0.8, label=lab if backend == "gpu" else None)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(df.S.unique()))
    ax.set_xticklabels([str(int(v)) for v in sorted(df.S.unique())])
    ax.minorticks_off()
    plain_log(ax, "y")
    ax.set_xlabel("Number of target sets $S$")
    ax.set_ylabel("Wall-clock time (s)")
    ax.grid(True, which="major", axis="y")
    ax.set_ylim(top=20)                      # room for the legend above the lines
    from matplotlib.lines import Line2D
    first = ax.legend(loc="upper left", fontsize=ps.PAPER["small_pt"])
    ax.add_artist(first)
    ax.legend([Line2D([], [], color=ps.MUTED, ls="-", marker="o", ms=3.5, mew=0),
               Line2D([], [], color=ps.MUTED, ls="--", marker="o", ms=3.5, mfc="white", mew=0.8)],
              ["GPU", "CPU"], loc="lower right", fontsize=ps.PAPER["small_pt"])
    ax = axes[1]
    for i, v in enumerate(sorted(tg.vs30.unique())):
        d = tg[tg.vs30 == v]
        st = ps.series_style(i)
        ax.plot(d.pool, d.objective, linestyle="none", marker=st["marker"], ms=3, color=st["color"], mfc="none", mew=0.7,
                label=rf"{v:g} m/s")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log(ax, "xy")
    ax.set_xlabel("Candidate pool $M$ (records)")
    ax.set_ylabel("Objective $f$")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", fontsize=ps.PAPER["small_pt"], title="Site class", ncol=2)
    ps.save_panels(fig, axes, OUT / "fig_stripes")


def fig_devices():
    """H+V problem, package defaults: time on the CPU over time on the GPU against suite size."""
    hv = load("hv_quality")
    mc = load("methods_cpu")
    mc = mc[mc.case == "hv"]
    ps.apply()
    fig, ax = ps.figure("single", aspect=0.75)
    for m, lab in [("greedy-default", "Greedy"), ("coordinate", "Coordinate descent"), ("anneal-64", "Annealed Gibbs sampling (default)")]:
        gpu = hv[hv.method == m].groupby("n").seconds.median()
        cpu = mc[mc.method == m].groupby("n").seconds.median()
        r = (cpu / gpu).dropna()
        line(ax, r.index, r.values, "greedy" if m == "greedy-default" else m, label=lab)
    ax.axhline(1.0, color=ps.MUTED, lw=0.6)
    logn_axis(ax)
    ax.set_yscale("log")
    plain_log(ax, "y")
    ax.set_xlabel("Suite size $n$ (records)")
    ax.set_ylabel("Time on the CPU / time on the GPU")
    ax.set_ylim(0.8, 80)
    ax.grid(True, which="major", axis="y")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), fontsize=ps.PAPER["small_pt"])
    ps.save(fig, OUT / "fig_devices")


CORR_BASE = {"cs": "cs-selection-matlab", "hv": BASE}


def corr_sweep():
    """Correlation-term runs (annealed Gibbs sampling, default settings, weight w_rho), each paired
    with the original code's suite for the same problem and seed (CS_Selection; the suites of
    Shokrabadi et al. from hv_with_original, n <= 50), plus the original suites themselves (weight NaN).  f_ratio: f / f
    of the original suite; corr_rel: correlation error / that of random samples from the target at the
    same problem and suite size (correlation_yardstick.csv)."""
    yard = pd.read_csv(RES / "correlation_yardstick.csv")
    yard["t_star"] = yard.t_star.fillna(-1.0)
    cm = pd.read_csv(RES / "cs_matlab.csv")
    hv = hv_with_original()
    bases = {"cs": cm[cm.method == CORR_BASE["cs"]].assign(case="cs"),
             "hv": hv[(hv.method == BASE) & (hv.n <= 50)].assign(case="hv", t_star=-1.0)}
    out = []
    for case, base in bases.items():
        runs = load(f"corr_{case}").assign(t_star=lambda d: d.t_star.fillna(-1.0))
        keys = ["t_star", "n", "seed"]
        b = base.set_index(keys)
        both = pd.concat([runs, base.assign(weight_corr=np.nan)], ignore_index=True)
        both = both.join(b[["objective"]].rename(columns={"objective": "f_base"}), on=keys, how="inner")
        y = yard[yard.problem == case].set_index(["t_star", "n"]).correlation_rmse.rename("corr_yard")
        both = both.join(y, on=["t_star", "n"])
        both["f_ratio"] = both.objective / both.f_base
        both["corr_rel"] = both.correlation_rmse / both.corr_yard
        out.append(both.assign(case=case))
    return pd.concat(out, ignore_index=True)


def fig_corr():
    df = corr_sweep()
    ps.apply()
    fig, axes = ps.figure("full", aspect=0.44, ncols=2)
    panels = [("cs", "CS, 120 cases"), ("hv", "H+V, $n=5$ to 50, 45 cases")]
    for ax, (case, title) in zip(axes, panels):
        d = df[df.case == case]
        runs = d[d.weight_corr.notna()]
        g = runs.groupby("weight_corr").agg(x=("corr_rel", "median"), y=("f_ratio", "median"))
        line(ax, g.x, g.y, "anneal-64", label="Annealed Gibbs sampling (labels: correlation weight)")
        for wv, r in g.iterrows():
            ax.annotate(f"{wv:g}", (r.x, r.y), xytext=(3, 3), textcoords="offset points",
                        fontsize=ps.PAPER["small_pt"], color=STYLE["anneal-64"]["color"])
        base = d[d.weight_corr.isna()]
        key = CORR_BASE[case]
        ax.plot([base.corr_rel.median()], [1.0], marker="*", ms=8, color=style_for(key)["color"], linestyle="none",
                label=LABELS[key])
        ax.axvline(1.0, color=ps.MUTED, lw=0.8, ls=":", label="Random samples from the target")
        ax.set_xlabel("Correlation error /\nthat of random samples")
        ax.set_ylabel("$f$ relative to the original code")
        ax.set_title(title, loc="center")
        ax.set_ylim(0, 1.1)
        ax.margins(x=0.08)
        ax.grid(True)
    legend_below(fig, axes, ncol=2, order=["Annealed Gibbs sampling (labels: correlation weight)", LABELS["cs-selection-matlab"],
                                           LABELS[BASE], "Random samples from the target"])
    ps.save_panels(fig, axes, OUT / "fig_corr")


FIGS = {"quality_hv": fig_quality_hv, "cs": fig_cs, "pareto": fig_pareto, "runtime": fig_runtime, "batch": fig_batch, "corr": fig_corr,
        "stripes": fig_stripes, "devices": fig_devices}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
        print("made", name)
