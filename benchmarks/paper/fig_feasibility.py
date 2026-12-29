"""Largest feasible suite versus band half-width and event cap (H+V targets of Shokrabadi et al.).
Data: feasibility*.csv in the results folder of make_figures.py (run_experiments.py feasibility)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import paper_style as ps

from make_figures import OUT, RES

df = pd.concat(pd.read_csv(f) for f in sorted(RES.glob("feasibility*.csv")))
ps.apply()
fig, ax = ps.figure("single", aspect=0.78)
caps = [1, 2, 3, 5, 10, 10000]
for i, cap in enumerate(caps):
    d = df[df.cap == cap].sort_values("band_sigma")
    label = r"$\kappa=\infty$" if cap == 10000 else rf"$\kappa={cap}$"
    st = ps.series_style(i)
    ax.plot(d.band_sigma, d.max_suite, color=st["color"], linestyle=st["linestyle"], label=label)
row = df[(df.cap == 5) & np.isclose(df.band_sigma, 1.9)].iloc[0]
ax.plot([1.9], [row.max_suite], "o", color=ps.INK, ms=4, zorder=5)
ax.annotate(rf"H+V example ($\beta=1.9$, $\kappa=5$): {int(row.max_suite)}", (1.9, row.max_suite), xytext=(1.05, 1250),
            fontsize=ps.PAPER["small_pt"], arrowprops=dict(arrowstyle="-", lw=0.6, color=ps.INK))
ax.set_yscale("log")
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000, 2000]))
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(12, 2500)
ax.set_xlabel(r"Band half-width $\beta$ (target standard deviations)")
ax.set_ylabel("Largest feasible suite (records)")
ax.set_xlim(1.0, 3.0)
ax.grid(True, which="major", axis="y")
ax.legend(ncol=2, loc="lower right", title="Event cap")
ps.save(fig, OUT / "fig_feasibility")
