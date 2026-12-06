"""General K-component selection problem.

A *component* is any log-normally distributed intensity measure vector that the
selected suite should match: a horizontal spectrum, a vertical spectrum, a
scalar IM such as PGV or significant duration, and so on.  Each component has
its own target mean and standard deviation of the log values, a weight, and a
*scaling exponent* ``alpha``: when a record is amplitude-scaled by a factor
``s``, the log of the component changes by ``alpha * ln(s)`` (1 for spectral
accelerations, PGA and PGV; 2 for Arias intensity; 0 for durations).

All components are stacked into one coordinate axis of length ``D``, so every
optimiser works on a single ``(N, D)`` array regardless of how many target
spectra are matched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .correlation import correlation_horizontal, correlation_horizontal_vertical, correlation_vertical

# Coordinates whose target standard deviation is at most this (for example the
# conditioning period of a conditional spectrum, whose spread is zero by
# construction) take no part in the correlation term or in the
# cross-coordinate and shape diagnostics.
MIN_TARGET_STD = 1.0e-4


@dataclass(frozen=True)
class Component:
    """Target for one intensity-measure vector."""

    name: str
    periods: np.ndarray
    mean_log: np.ndarray
    std_log: np.ndarray
    weight: float = 1.0
    alpha: float = 1.0

    def __post_init__(self) -> None:
        periods = np.asarray(self.periods, dtype=np.float64).reshape(-1)
        mean_log = np.asarray(self.mean_log, dtype=np.float64).reshape(-1)
        std_log = np.asarray(self.std_log, dtype=np.float64).reshape(-1)
        if not (len(periods) == len(mean_log) == len(std_log)):
            raise ValueError(f"Component {self.name!r}: periods, mean and std differ in length.")
        if np.any(std_log < 0):
            raise ValueError(f"Component {self.name!r}: negative standard deviation.")
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "mean_log", mean_log)
        object.__setattr__(self, "std_log", std_log)

    @property
    def size(self) -> int:
        return int(self.periods.shape[0])

    @classmethod
    def from_median(
        cls,
        name: str,
        periods,
        median,
        std_log,
        weight: float = 1.0,
        alpha: float = 1.0,
    ) -> "Component":
        return cls(name, periods, np.log(np.asarray(median, dtype=np.float64)), std_log, weight, alpha)


@dataclass(frozen=True)
class TargetSet:
    """K components plus their joint correlation matrix (D x D)."""

    components: tuple[Component, ...]
    correlation: np.ndarray

    def __post_init__(self) -> None:
        corr = np.asarray(self.correlation, dtype=np.float64)
        d = sum(c.size for c in self.components)
        if corr.shape != (d, d):
            raise ValueError(f"Correlation must be {d}x{d}, got {corr.shape}.")
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "correlation", corr)

    @property
    def mean(self) -> np.ndarray:
        return np.concatenate([c.mean_log for c in self.components])

    @property
    def std(self) -> np.ndarray:
        return np.concatenate([c.std_log for c in self.components])

    @property
    def coordinate_weights(self) -> np.ndarray:
        return np.concatenate([np.full(c.size, c.weight) for c in self.components])

    @property
    def alpha(self) -> np.ndarray:
        return np.concatenate([np.full(c.size, c.alpha) for c in self.components])

    @property
    def slices(self) -> dict[str, slice]:
        out, start = {}, 0
        for c in self.components:
            out[c.name] = slice(start, start + c.size)
            start += c.size
        return out

    @property
    def covariance(self) -> np.ndarray:
        s = self.std
        return self.correlation * np.outer(s, s)

    def to_dict(self) -> dict:
        """Plain numbers and lists, for JSON or YAML."""
        return {
            "format": "suitespot.TargetSet",
            "version": 1,
            "components": [
                {
                    "name": c.name,
                    "periods": c.periods.tolist(),
                    "mean_log": c.mean_log.tolist(),
                    "std_log": c.std_log.tolist(),
                    "weight": float(c.weight),
                    "alpha": float(c.alpha),
                }
                for c in self.components
            ],
            "correlation": self.correlation.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TargetSet":
        if data.get("format") != "suitespot.TargetSet":
            raise ValueError("Not a SuiteSpot target set.")
        comps = [
            Component(c["name"], c["periods"], c["mean_log"], c["std_log"], c.get("weight", 1.0), c.get("alpha", 1.0))
            for c in data["components"]
        ]
        return cls(tuple(comps), np.asarray(data["correlation"], dtype=np.float64))

    def to_json(self, path):
        """Write the target set to a JSON file; :meth:`from_json` reads it back unchanged."""
        import json
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def from_json(cls, path) -> "TargetSet":
        import json
        from pathlib import Path

        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def independent(cls, components: Sequence[Component], cross: dict | None = None) -> "TargetSet":
        """Block correlation: identity-free blocks from ``cross`` keyed by (i, j) names.

        Diagonal blocks default to the identity; pass a dict mapping
        ``(name_a, name_b)`` to a ``(P_a, P_b)`` correlation block to fill in
        within- and cross-component correlation.
        """
        components = tuple(components)
        sizes = [c.size for c in components]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        d = int(offsets[-1])
        corr = np.eye(d)
        index = {c.name: k for k, c in enumerate(components)}
        for (a, b), block in (cross or {}).items():
            i, j = index[a], index[b]
            block = np.asarray(block, dtype=np.float64)
            corr[offsets[i]:offsets[i + 1], offsets[j]:offsets[j + 1]] = block
            corr[offsets[j]:offsets[j + 1], offsets[i]:offsets[i + 1]] = block.T
        return cls(components, corr)

    @classmethod
    def horizontal_vertical(
        cls,
        periods,
        mean_log_h,
        std_h,
        mean_log_v,
        std_v,
        *,
        weight_h: float = 1.0,
        weight_v: float = 10.0,
        inter_period_correlation: bool = True,
    ) -> "TargetSet":
        """Horizontal plus vertical spectra with the inter-period correlation models
        of :mod:`suitespot.correlation`."""
        periods = np.asarray(periods, dtype=np.float64)
        h = Component("H", periods, mean_log_h, std_h, weight_h, 1.0)
        v = Component("V", periods, mean_log_v, std_v, weight_v, 1.0)
        if not inter_period_correlation:
            return cls.independent([h, v])
        cross = {
            ("H", "H"): correlation_horizontal(periods),
            ("V", "V"): correlation_vertical(periods),
            ("H", "V"): correlation_horizontal_vertical(periods),
        }
        return cls.independent([h, v], cross)

    @classmethod
    def from_files(
        cls,
        horizontal_path,
        vertical_path=None,
        *,
        weight_h: float = 1.0,
        weight_v: float = 10.0,
        inter_period_correlation: bool = True,
    ) -> "TargetSet":
        """Targets from spectrum files with columns ``period  median_Sa(g)  sigma_lnSa``
        (the format of Shokrabadi et al., 2022).  With only a horizontal file the result has one
        component; with both, the horizontal-vertical correlation models are used."""
        from .data import read_target_file

        th, mh, sh = read_target_file(horizontal_path)
        if vertical_path is None:
            comp = Component("H", th, mh, sh, weight_h, 1.0)
            corr = correlation_horizontal(th) if inter_period_correlation else np.eye(len(th))
            return cls((comp,), corr)
        tv, mv, sv = read_target_file(vertical_path)
        if th.shape != tv.shape or not np.allclose(th, tv):
            raise ValueError("Horizontal and vertical target files must use the same periods.")
        return cls.horizontal_vertical(
            th, mh, sh, mv, sv, weight_h=weight_h, weight_v=weight_v,
            inter_period_correlation=inter_period_correlation,
        )

    def correlation_pairs(self, min_std: float = MIN_TARGET_STD):
        """Coordinate pairs of the correlation term.

        Returns ``(d, e, sign, sd)`` for every pair ``d < e`` of coordinates with
        target spread: the pair coordinate ``u_d + sign * u_e`` of the standardized
        log IMs ``u = (y - mu) / sigma`` has target standard deviation
        ``sd = sqrt(2 + 2 |rho_de|)``, and ``sign`` is the sign of ``rho_de``.
        When both standard deviations of the suite match the target, the
        suite's spread of the pair coordinate matches ``sd`` exactly when its
        correlation matches ``rho_de``."""
        live = np.flatnonzero(self.std > min_std)
        d, e = np.triu_indices(len(live), 1)
        d, e = live[d], live[e]
        rho = self.correlation[d, e]
        sign = np.where(rho < 0, -1.0, 1.0)
        return d, e, sign, np.sqrt(2.0 + 2.0 * np.abs(rho))

    def subset(self, names: Sequence[str]) -> "TargetSet":
        sl = self.slices
        idx = np.concatenate([np.arange(sl[n].start, sl[n].stop) for n in names])
        comps = tuple(c for n in names for c in self.components if c.name == n)
        return TargetSet(comps, self.correlation[np.ix_(idx, idx)])


def nearest_correlation(corr: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """Clip negative eigenvalues and rescale to unit diagonal.

    Returns the repaired matrix and the most negative eigenvalue found in the
    input (0 when the input was already positive semi-definite).
    """
    corr = 0.5 * (corr + corr.T)
    w, v = np.linalg.eigh(corr)
    min_eig = float(min(w.min(), 0.0))
    if min_eig >= -eps:
        return corr, 0.0
    w = np.clip(w, eps, None)
    fixed = (v * w) @ v.T
    d = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(d, d)
    return 0.5 * (fixed + fixed.T), min_eig


@dataclass(frozen=True)
class SelectionProblem:
    """Everything an optimiser needs, as flat float arrays.

    ``x``      (N, D) log IMs of every database record at the target coordinates.
    ``valid``  (N,) records allowed at all (Vs30 known, usable frequency, user filters).
    ``eqid``   (N,) event id used for the per-event cap.
    ``weight_corr``  weight of the optional correlation term (0: off); see
    :func:`suitespot.objective.correlation_term`.
    """

    targets: TargetSet
    x: np.ndarray
    valid: np.ndarray
    eqid: np.ndarray
    n_select: int
    max_per_event: int = 5
    scale_min: float = 0.1
    scale_max: float = 5.0
    band_sigma: float | None = 1.9
    weight_mean: float = 1.0
    weight_std: float = 2.0
    weight_corr: float = 0.0
    is_scaled: bool = True
    record_ids: np.ndarray | None = None
    fixed_log_scale: np.ndarray | None = None
    extras: dict = field(default_factory=dict)

    @property
    def n_records(self) -> int:
        return int(self.x.shape[0])

    @property
    def dim(self) -> int:
        return int(self.x.shape[1])

    @property
    def log_scale_bounds(self) -> tuple[float, float]:
        if not self.is_scaled:
            return 0.0, 0.0
        return float(np.log(self.scale_min)), float(np.log(self.scale_max))

    @property
    def band(self) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = self.targets.mean, self.targets.std
        if self.band_sigma is None:
            return np.full_like(mu, -np.inf), np.full_like(mu, np.inf)
        return mu - self.band_sigma * sd, mu + self.band_sigma * sd

    def feasible_shift_interval(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-record interval [lo, hi] of log-scale shifts that keep every
        coordinate inside the band (empty when lo > hi)."""
        lo_b, hi_b = self.band
        a = self.targets.alpha
        c_lo, c_hi = self.log_scale_bounds
        if self.fixed_log_scale is not None:
            # Conditional scaling: each record's shift is fixed (e.g. to match
            # Sa(T*)); the record is usable only if that shift is in bounds.
            f = np.asarray(self.fixed_log_scale, dtype=np.float64)
            inside = (f >= c_lo - 1e-9) & (f <= c_hi + 1e-9) & np.isfinite(f)
            lo = np.where(inside, f, np.inf)
            hi = np.where(inside, f, -np.inf)
        else:
            lo = np.full(self.n_records, c_lo)
            hi = np.full(self.n_records, c_hi)
        for d in range(self.dim):
            if a[d] == 0:
                bad = (self.x[:, d] < lo_b[d]) | (self.x[:, d] > hi_b[d])
                lo = np.where(bad, np.inf, lo)
                continue
            if not np.isfinite(lo_b[d]) and not np.isfinite(hi_b[d]):
                continue
            l_d = (lo_b[d] - self.x[:, d]) / a[d]
            h_d = (hi_b[d] - self.x[:, d]) / a[d]
            if a[d] < 0:
                l_d, h_d = h_d, l_d
            lo = np.maximum(lo, l_d)
            hi = np.minimum(hi, h_d)
        lo = np.where(self.valid, lo, np.inf)
        return lo, hi

    def band_feasible_records(self) -> np.ndarray:
        lo, hi = self.feasible_shift_interval()
        return lo <= hi

    def max_feasible_suite_size(self) -> int:
        """Largest suite meeting the band, the Vs30/validity filter and the event cap."""
        feas = self.band_feasible_records()
        if not feas.any():
            return 0
        # Event ids are compared by value; a negative id (unknown event, e.g.
        # -999 in NGA-West2) is treated as one shared event, which is the
        # conservative reading of the cap.
        _, counts = np.unique(self.eqid[feas], return_counts=True)
        return int(np.minimum(counts, self.max_per_event).sum())

    def smallest_feasible_band(self, upper: float = 6.0, tol: float = 0.01) -> float | None:
        """Smallest band half-width (in target sigmas) for which a suite of
        ``n_select`` records meeting every constraint exists, or ``None`` if
        even ``upper`` sigmas is not enough."""
        from dataclasses import replace

        if replace(self, band_sigma=upper).max_feasible_suite_size() < self.n_select:
            return None
        lo, hi = 0.0, upper
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if replace(self, band_sigma=mid).max_feasible_suite_size() >= self.n_select:
                hi = mid
            else:
                lo = mid
        return hi

    def with_n(self, n_select: int) -> "SelectionProblem":
        from dataclasses import replace

        return replace(self, n_select=int(n_select))


PERIOD_TOLERANCE = 1e-3   # |ln(T_database / T_target)| above which a period match is reported


def _period_columns(database, comp) -> np.ndarray:
    """Database column of every target period of ``comp`` (nearest period).  Two target periods
    may not share a column: the second would repeat the first and add a constant to the
    objective.  A target period that is not on the database grid is reported."""
    idx = database.matched_period_indices(comp.periods)
    periods = np.asarray(comp.periods, dtype=np.float64).reshape(-1)
    cols, counts = np.unique(idx, return_counts=True)
    if np.any(counts > 1):
        shared = [(float(database.periods[c]), periods[idx == c].tolist()) for c in cols[counts > 1]]
        raise ValueError(
            f"Target periods of {comp.name!r} share a database period (database period, target periods): "
            f"{shared}. Use target periods on the database grid, or drop one of each pair."
        )
    off = np.abs(np.log(database.periods[idx] / periods))
    if np.any(off > PERIOD_TOLERANCE):
        import warnings

        far = periods[off > PERIOD_TOLERANCE]
        warnings.warn(
            f"{len(far)} target period(s) of {comp.name!r} are not on the database grid and are matched to "
            f"the nearest database period (largest difference {100 * float(np.expm1(off.max())):.1f}%): "
            f"{np.round(far, 4).tolist()}.",
            UserWarning,
            stacklevel=3,
        )
    return idx


def problem_from_database(
    database,
    targets: TargetSet,
    *,
    n_select: int,
    max_per_event: int = 5,
    scale_min: float = 0.1,
    scale_max: float = 5.0,
    band_sigma: float | None = 1.9,
    weight_mean: float = 1.0,
    weight_std: float = 2.0,
    weight_corr: float = 0.0,
    is_scaled: bool = True,
    require_vs30: bool = True,
    use_lowest_usable_frequency: bool = False,
    record_mask: np.ndarray | None = None,
    columns: dict[str, np.ndarray] | None = None,
) -> SelectionProblem:
    """Build a problem from a :class:`suitespot.GroundMotionDatabase`.

    Each target component is looked up by name among the database's spectral
    arrays (matched to the nearest database period) or scalar IMs; ``columns``
    may supply or override arrays.  ``require_vs30`` excludes records with
    unknown Vs30.  ``use_lowest_usable_frequency`` excludes records
    whose usable period range does not cover every target period.
    """
    blocks = []
    usable = np.ones(database.n_records, dtype=bool)
    lufreq = database.metadata.get("lowest_usable_frequency")
    for comp in targets.components:
        if columns and comp.name in columns:
            arr = np.asarray(columns[comp.name], dtype=np.float64)
            arr = arr.reshape(-1, 1) if arr.ndim == 1 else arr
            idx = None if arr.shape[1] == 1 else _period_columns(database, comp)
        elif comp.name in database.spectra:
            idx = _period_columns(database, comp)
            arr = database.spectra[comp.name]
        elif comp.name in database.scalars:
            idx, arr = None, database.scalars[comp.name].reshape(-1, 1)
        else:
            raise KeyError(f"Target component {comp.name!r} is not in the database.")
        vals = arr if idx is None else arr[:, idx]
        # A record with a missing or non-positive value of a target IM cannot be used.
        present = np.isfinite(vals) & (vals > 0)
        usable &= present.all(axis=1)
        blocks.append(np.log(np.where(present, vals, 1.0)))
        if use_lowest_usable_frequency and idx is not None and lufreq is not None:
            fmin = np.asarray(lufreq, dtype=np.float64).reshape(-1)
            tmax_usable = np.where(fmin > 0, 1.0 / np.maximum(fmin, 1e-12), np.inf)
            usable &= np.all(database.periods[idx][None, :] <= tmax_usable[:, None], axis=1)
    x = np.concatenate(blocks, axis=1)
    valid = usable.copy()
    if require_vs30:
        valid &= np.isfinite(database.vs30)
    if record_mask is not None:
        valid &= np.asarray(record_mask, dtype=bool)
    return SelectionProblem(
        targets=targets,
        x=x,
        valid=valid,
        eqid=np.asarray(database.eqid, dtype=np.int64),
        n_select=int(n_select),
        max_per_event=int(max_per_event),
        scale_min=float(scale_min),
        scale_max=float(scale_max),
        band_sigma=band_sigma,
        weight_mean=float(weight_mean),
        weight_std=float(weight_std),
        weight_corr=float(weight_corr),
        is_scaled=bool(is_scaled),
        record_ids=np.asarray(database.record_ids),
    )
