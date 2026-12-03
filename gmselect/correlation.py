"""Inter-period correlation models for log spectral accelerations.

``correlation_horizontal``  Baker and Jayaram (2008), valid for 0.01-10 s.
``correlation_vertical`` and ``correlation_horizontal_vertical``: the
vertical and horizontal-vertical correlations of Baker and Cornell (2006),
Bull. Seismol. Soc. Am. 96(1), 215-227, as used by Shokrabadi et al. (2022)
for multicomponent targets (periods clipped to their range of 0.05-5 s).

All functions take a vector of periods (s) and return the full correlation
matrix in double precision.
"""

from __future__ import annotations

import numpy as np


def _period_grid(periods, lo: float, hi: float):
    t = np.clip(np.asarray(periods, dtype=np.float64).reshape(-1), lo, hi)
    t_min = np.minimum(t[:, None], t[None, :])
    t_max = np.maximum(t[:, None], t[None, :])
    return t_min, t_max


def correlation_horizontal(periods) -> np.ndarray:
    """Baker and Jayaram (2008) correlation of horizontal log spectral accelerations."""
    t_min, t_max = _period_grid(periods, 0.01, 10.0)
    c1 = 1.0 - np.cos(np.pi / 2.0 - 0.366 * np.log(t_max / np.maximum(t_min, 0.109)))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        c2 = 1.0 - 0.105 * (1.0 - 1.0 / (1.0 + np.exp(100.0 * t_max - 5.0))) * (t_max - t_min) / (t_max - 0.0099)
    c2 = np.where(t_max < 0.2, c2, 0.0)
    c3 = np.where(t_max < 0.109, c2, c1)
    c4 = c1 + 0.5 * (np.sqrt(np.clip(c3, 0.0, None)) - c3) * (1.0 + np.cos(np.pi * t_min / 0.109))
    rho = np.where(
        t_max <= 0.109,
        c2,
        np.where(t_min > 0.109, c1, np.where(t_max < 0.2, np.minimum(c2, c4), c4)),
    )
    np.fill_diagonal(rho, 1.0)
    return rho


def correlation_vertical(periods) -> np.ndarray:
    """Correlation of vertical log spectral accelerations at two periods."""
    t_min, t_max = _period_grid(periods, 0.05, 5.0)
    ln_ratio = np.log(t_max / t_min)
    rho = 1.0 - 0.77 * ln_ratio + 0.315 * ln_ratio**1.4
    np.fill_diagonal(rho, 1.0)
    return rho


def correlation_horizontal_vertical(periods) -> np.ndarray:
    """Correlation between horizontal (row period) and vertical (column period)
    log spectral accelerations."""
    t_min, t_max = _period_grid(periods, 0.05, 5.0)
    slope = 0.29 + 0.094 * (t_min < 0.189) * np.log(t_min / 0.189)
    return (0.64 + 0.021 * np.log(np.sqrt(t_max * t_min))) * (
        1.0 - np.cos(np.pi / 2.0 - np.log(t_max / t_min) * slope)
    )
