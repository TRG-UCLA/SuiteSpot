"""Coordinates of the two schematics whose content is computed, not drawn by hand.

  shift search   (figures/fig_shift_search.tex):  the grid, the bracket and the golden-section
                 intervals of the function that the figure plots, by the rule of the package
                 (suitespot/optimizers.py, _score_block).
  initial suite  (figures/fig_initial_suite.tex): simulated spectra with the target mean and
                 standard deviations exactly, the matrix of their mismatch to every record at the
                 record's best shift, and the minimum-cost assignment (simulate_target_samples
                 and match_samples of the package, on made-up spectra).

Both are illustrations on made-up numbers: no result of the paper depends on them.
Writes schematic_coords.tex to benchmarks/paper/figures (TeX macros read by the two figure files of the paper).

    python benchmarks/paper/schematic_numbers.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent / "figures" / "schematic_coords.tex"
PHI = 0.6180339887498949


# ----------------------------------------------------------------------------- shift search
def g(t):
    """Objective against the shift, on the feasible interval mapped to [0, 1].  The same expression
    is plotted by the figure file (keep the two in step)."""
    return 0.5 + 0.9 * (t - 0.55) ** 2 - 0.16 * np.cos(2 * np.pi * 2.1 * (t - 0.684))


def shift_search(n_grid=24, n_golden=12, shown=4):
    t = np.linspace(0.0, 1.0, n_grid)
    j = int(np.argmin(g(t)))
    h = 1.0 / (n_grid - 1)
    a, b = max(t[j] - h, 0.0), min(t[j] + h, 1.0)
    a0, b0 = a, b
    c1, c2 = b - PHI * (b - a), a + PHI * (b - a)
    f1, f2 = g(c1), g(c2)
    bars = [(a, b, c1, c2, "both")]                 # interval, its two interior points, which one is new
    for _ in range(n_golden - 1):
        left = f1 < f2
        a, b = (a, c2) if left else (c1, b)
        c_new = b - PHI * (b - a) if left else a + PHI * (b - a)
        f_new = g(c_new)
        c1, c2, f1, f2 = (c_new, c1, f_new, f1) if left else (c2, c_new, f2, f_new)
        bars.append((a, b, c1, c2, "first" if left else "second"))
    left = f1 < f2
    a, b = (a, c2) if left else (c1, b)
    c = 0.5 * (a + b)
    best_c, best_g = (c, g(c)) if g(c) < g(t[j]) else (t[j], g(t[j]))
    zoom = np.linspace(a0, b0, 200)
    lines = [
        f"\\def\\ssBest{{{j}}}% index of the best of the {n_grid} grid points (from 0)",
        f"\\def\\ssA{{{a0:.5f}}}\\def\\ssB{{{b0:.5f}}}% the two cells around it",
        f"\\def\\ssC{{{best_c:.5f}}}\\def\\ssG{{{best_g:.5f}}}% shift and objective returned after {n_golden} steps",
        f"\\def\\ssGrid{{{g(t[j]):.5f}}}% objective at the best grid point",
        f"\\def\\ssZlo{{{g(zoom).min():.5f}}}\\def\\ssZhi{{{g(zoom).max():.5f}}}% range of the objective in the bracket",
        "% interval after 0, 1, 2, ... steps: a/b/first interior point/second interior point/the new one",
        "\\def\\ssBars{" + ",".join(f"{a:.5f}/{b:.5f}/{p:.5f}/{q:.5f}/{new}" for a, b, p, q, new in bars[:shown]) + "}",
    ]
    return lines


# ----------------------------------------------------------------------------- initial suite
def initial_suite(seed=5, n=5, m=10, d=25, width=34.0, height=30.0):
    """Made-up spectra on d periods (log period mapped to [0, 1]); every coordinate has scaling
    exponent 1, so a shift moves a whole spectrum up or down.  Coordinates are written in mm for a
    box of width x height."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, d)
    mean = 0.9 * np.exp(-((u - 0.3) / 0.28) ** 2) - 1.6 * u ** 2          # log spectrum of the target
    sd = 0.45 + 0.25 * u
    corr = np.exp(-((u[:, None] - u[None, :]) / 0.8) ** 2) + 1e-6 * np.eye(d)
    chol = np.linalg.cholesky(corr)
    # n simulated spectra; n <= d, so the mean and the standard deviations are made exact
    z = (chol @ rng.standard_normal((d, n))).T * sd
    z -= z.mean(0)
    z *= sd / z.std(0, ddof=1)
    assert np.allclose(z.mean(0), 0) and np.allclose(z.std(0, ddof=1), sd)
    z += mean
    # m records: wider spread and an amplitude of their own; shifts within [-lim, lim]
    x = mean + 1.1 * (chol @ rng.standard_normal((d, m))).T * sd + rng.normal(0.0, 0.8, m)[:, None]
    lim = np.log(4.0)
    c = np.clip((z[:, None, :] - x[None, :, :]).mean(-1), -lim, lim)       # best shift of record r for spectrum i
    cost = ((x[None, :, :] + c[..., None] - z[:, None, :]) ** 2).mean(-1)
    rows, cols = linear_sum_assignment(cost)
    assert np.array_equal(rows, np.arange(n))
    # the pair shown in the last panel: the largest shift among the close matches
    rms = np.sqrt(cost[rows, cols])
    i = max(range(n), key=lambda q: abs(c[q, cols[q]]) if rms[q] < 0.16 else 0.0)
    r = cols[i]
    # millimetres: one transformation for both spectrum panels
    lo = min((mean - sd).min(), z.min(), x[r].min())
    hi = max((mean + sd).max(), z.max(), x[r].max())
    k = (height - 3.0) / (hi - lo)
    X = lambda uu: width * uu
    Y = lambda v: 1.5 + k * (v - lo)
    path = lambda v: " ".join(f"({X(a):.2f},{Y(b):.2f})" for a, b in zip(u, v))
    band = path(mean + sd) + " " + " ".join(f"({X(a):.2f},{Y(b):.2f})" for a, b in zip(u[::-1], (mean - sd)[::-1]))
    at = int(0.2 * d)                                                     # where the arrow of the shift is drawn
    shade = 8 + 72 * (cost - cost.min()) / (cost.max() - cost.min())      # tint of a cell of the cost matrix, per cent
    lines = [
        f"\\def\\isW{{{width:.1f}}}\\def\\isH{{{height:.1f}}}\\def\\isN{{{n}}}\\def\\isM{{{m}}}",
        "% target: band of one standard deviation and mean",
        "\\def\\isTarget{\\fill[is band] plot coordinates {" + band + "} -- cycle;"
        " \\draw[is mean] plot[smooth] coordinates {" + path(mean) + "};}",
        "% simulated spectra (sample mean and standard deviations equal to the target)",
        "\\def\\isSims{" + " ".join("\\draw[is sim] plot[smooth] coordinates {" + path(v) + "};" for v in z) + "}",
        "% cost matrix: row (simulated spectrum)/column (record)/tint in per cent/1 if assigned",
        "\\def\\isCost{" + ",".join(f"{a}/{b}/{shade[a, b]:.0f}/{int(cols[a] == b)}" for a in range(n) for b in range(m)) + "}",
        f"% the pair of the last panel: simulated spectrum {i + 1} and record {r + 1}, shift {c[i, r]:+.2f} (scale factor {np.exp(c[i, r]):.2f})",
        f"\\def\\isPairRow{{{i}}}\\def\\isPairCol{{{r}}}",
        "\\def\\isPairSim{\\draw[is sim pair] plot[smooth] coordinates {" + path(z[i]) + "};}",
        "\\def\\isPairRec{\\draw[is rec] plot[smooth] coordinates {" + path(x[r]) + "};}",
        "\\def\\isPairScaled{\\draw[is scaled] plot[smooth] coordinates {" + path(x[r] + c[i, r]) + "};}",
        f"\\def\\isArrow{{({X(u[at]):.2f},{Y(x[r, at]):.2f}) -- ({X(u[at]):.2f},{Y(x[r, at] + c[i, r]):.2f})}}",
    ]
    return lines, f"pair {i + 1}-{r + 1}, shift {c[i, r]:+.2f}, assignment {cols.tolist()}"


def main():
    init, note = initial_suite()
    text = ["% Written by benchmarks/paper/schematic_numbers.py; do not edit.", "% --- shift search"]
    text += shift_search() + ["% --- initial suite"] + init
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(text) + "\n")
    print(f"wrote {OUT} (initial suite: {note})")


if __name__ == "__main__":
    main()
