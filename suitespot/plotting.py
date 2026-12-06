"""Plots of a selected suite against its targets (Matplotlib, optional)."""

from __future__ import annotations

import numpy as np

from .objective import scaled_suite
from .problem import SelectionProblem


def plot_suite(problem: SelectionProblem, records, log_scales, component: str | None = None, ax=None, n_sigma: float = 1.0, show_records: bool = True):
    """Scaled spectra of the suite, the suite median and +/- n_sigma, and the
    target median and +/- n_sigma, for one spectral component."""
    import matplotlib.pyplot as plt

    t = problem.targets
    comp = t.components[0] if component is None else next(c for c in t.components if c.name == component)
    sl = t.slices[comp.name]
    y = scaled_suite(problem, records, log_scales)[:, sl]
    if ax is None:
        _, ax = plt.subplots()
    T = comp.periods
    if show_records:
        for row in y:
            ax.plot(T, np.exp(row), color="0.8", lw=0.5, zorder=1)
    ax.plot(T, np.exp(comp.mean_log), "k-", lw=1.5, label="Target median", zorder=3)
    for sgn in (1, -1):
        ax.plot(T, np.exp(comp.mean_log + sgn * n_sigma * comp.std_log), "k--", lw=1.0,
                label=rf"Target $\pm{n_sigma:g}\sigma$" if sgn > 0 else None, zorder=3)
    m, s = y.mean(0), y.std(0, ddof=1)
    ax.plot(T, np.exp(m), color="C1", lw=1.5, label="Suite median", zorder=4)
    for sgn in (1, -1):
        ax.plot(T, np.exp(m + sgn * n_sigma * s), color="C1", ls="-.", lw=1.0,
                label=rf"Suite $\pm{n_sigma:g}\sigma$" if sgn > 0 else None, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel(f"{comp.name} (g)")
    ax.legend()
    return ax


def plot_moment_errors(problem: SelectionProblem, records, log_scales, ax=None):
    """Suite minus target log-mean and log-standard deviation at every coordinate."""
    import matplotlib.pyplot as plt

    t = problem.targets
    y = scaled_suite(problem, records, log_scales)
    if ax is None:
        _, ax = plt.subplots()
    d = np.arange(y.shape[1])
    ax.plot(d, y.mean(0) - t.mean, "o-", ms=3, label="mean error")
    ax.plot(d, y.std(0, ddof=1) - t.std, "s--", ms=3, label="standard deviation error")
    for i, (name, sl) in enumerate(t.slices.items()):
        ax.axvspan(sl.start - 0.5, sl.stop - 0.5, color="0.95" if i % 2 == 0 else "white", zorder=0)
        ax.text((sl.start + sl.stop - 1) / 2, ax.get_ylim()[1], name, ha="center", va="top")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Coordinate")
    ax.set_ylabel("Error (log units)")
    ax.legend()
    return ax
