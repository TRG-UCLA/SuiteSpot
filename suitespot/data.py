"""Ground-motion record database.

A database holds, for N records, any number of named spectral arrays on a
common period grid (for example ``"H"`` for RotD50 and ``"V"`` for the
vertical component), optional scalar intensity measures (PGV, Arias
intensity, significant duration, ...), an event identifier for the per-event
cap, and free-form metadata used for screening (magnitude, distance, ...).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

# File layout of the NGA-West2 text export used by the examples: one row per
# record, whitespace separated; spectra in g; Vs30 = -1 when unknown.
NGA_WEST2_SPECTRA = {"H": "RotD50.txt", "V": "PSA_V.txt"}
NGA_WEST2_METADATA = {
    "magnitude": "Magnitude.txt",
    "rjb": "Rjb.txt",
    "eq_year": "EQ_year.txt",
    "lowest_usable_frequency": "lowest_usable_freq.txt",
}


def _read_numeric(path: Path, dtype=np.float64) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Required data file was not found: {path}")
    return np.loadtxt(path, dtype=dtype)


def _read_lines(path: Path) -> np.ndarray:
    return np.asarray([line.strip() for line in path.read_text(errors="replace").splitlines()], dtype=str)


def _file_stamp(path: Path) -> tuple:
    """Name, size and modification time: a changed file invalidates the binary copy."""
    st = path.stat()
    return (path.name, st.st_size, st.st_mtime_ns)


@dataclass(frozen=True)
class GroundMotionDatabase:
    periods: np.ndarray                      # (P,) periods of every spectral array (s)
    spectra: dict[str, np.ndarray]           # name -> (N, P) spectral values (g)
    eqid: np.ndarray                         # (N,) event identifier
    record_ids: np.ndarray                   # (N,) record identifier, e.g. NGA RSN
    vs30: np.ndarray                         # (N,) m/s, NaN when unknown
    scalars: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (N,) scalar IMs
    metadata: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N,) screening data

    def __post_init__(self) -> None:
        n = len(self.eqid)
        for name, arr in self.spectra.items():
            if arr.shape != (n, len(self.periods)):
                raise ValueError(f"Spectrum {name!r} has shape {arr.shape}, expected {(n, len(self.periods))}.")
        for group in (self.scalars, self.metadata):
            for name, arr in group.items():
                if len(arr) != n:
                    raise ValueError(f"{name!r} has {len(arr)} rows, expected {n}.")

    @property
    def n_records(self) -> int:
        return int(len(self.eqid))

    def matched_period_indices(self, target_periods) -> np.ndarray:
        """Index of the nearest database period for every target period."""
        target_periods = np.asarray(target_periods, dtype=np.float64).reshape(-1)
        return np.abs(self.periods[None, :] - target_periods[:, None]).argmin(axis=1).astype(np.int64)

    def subset(self, mask) -> "GroundMotionDatabase":
        mask = np.asarray(mask)
        return replace(
            self,
            spectra={k: v[mask] for k, v in self.spectra.items()},
            eqid=self.eqid[mask],
            record_ids=self.record_ids[mask],
            vs30=self.vs30[mask],
            scalars={k: v[mask] for k, v in self.scalars.items()},
            metadata={k: v[mask] for k, v in self.metadata.items()},
        )

    @classmethod
    def from_arrays(cls, periods, spectra, eqid, record_ids=None, vs30=None, scalars=None, metadata=None):
        eqid = np.asarray(eqid, dtype=np.int64).reshape(-1)
        n = len(eqid)
        return cls(
            periods=np.asarray(periods, dtype=np.float64).reshape(-1),
            spectra={k: np.asarray(v, dtype=np.float64) for k, v in spectra.items()},
            eqid=eqid,
            record_ids=np.arange(n) if record_ids is None else np.asarray(record_ids),
            vs30=np.full(n, np.nan) if vs30 is None else np.asarray(vs30, dtype=np.float64),
            scalars={k: np.asarray(v, dtype=np.float64) for k, v in (scalars or {}).items()},
            metadata={k: np.asarray(v) for k, v in (metadata or {}).items()},
        )

    @classmethod
    def from_dataframe(
        cls,
        table,
        spectra: dict,
        *,
        event: str,
        record_id: str | None = None,
        vs30: str | None = None,
        scalars: dict[str, str] | None = None,
        metadata: dict[str, str] | None = None,
        missing: tuple = (-999.0,),
    ) -> "GroundMotionDatabase":
        """Database from a table with one row per record: a pandas ``DataFrame``
        or any mapping from column names to arrays (a flatfile read with
        ``pandas.read_csv``, for example).

        ``spectra`` maps each component name to its columns, either as a dict
        ``{period: column}`` or as a regular expression whose one group is the
        period, such as ``r"T([0-9.]+)S"``.  All components must have the same
        periods.  ``scalars`` (scalar IMs) and ``metadata`` map names to
        columns; ``event``, ``record_id`` and ``vs30`` name single columns.
        Numbers equal to one of ``missing`` are read as missing values."""
        import re

        names = [str(c) for c in (table.columns if hasattr(table, "columns") else table.keys())]

        def numbers(column):
            a = np.asarray(table[column], dtype=np.float64)
            return np.where(np.isin(a, np.asarray(missing, dtype=np.float64)), np.nan, a)

        periods, arrays = None, {}
        for name, columns in spectra.items():
            if isinstance(columns, str):
                found = [(float(m.group(1)), c) for c in names if (m := re.fullmatch(columns, c))]
                if not found:
                    raise KeyError(f"No column matches {columns!r} for component {name!r}.")
            else:
                found = [(float(t), c) for t, c in columns.items()]
            found.sort()
            t = np.asarray([p for p, _ in found])
            if periods is None:
                periods = t
            elif t.shape != periods.shape or not np.allclose(t, periods):
                raise ValueError(f"Component {name!r} does not have the periods of the other components.")
            arrays[name] = np.stack([numbers(c) for _, c in found], axis=1)
        if periods is None:
            raise ValueError("At least one spectral component is needed.")
        eqid = np.asarray(table[event])
        return cls.from_arrays(
            periods,
            arrays,
            eqid,
            record_ids=None if record_id is None else np.asarray(table[record_id]).astype(str),
            vs30=None if vs30 is None else numbers(vs30),
            scalars={k: numbers(c) for k, c in (scalars or {}).items()},
            metadata={k: np.asarray(table[c]) for k, c in (metadata or {}).items()},
        )

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        spectra: dict[str, str] | None = None,
        metadata: dict[str, str] | None = None,
        *,
        cache: bool = True,
    ) -> "GroundMotionDatabase":
        """Read the NGA-West2 text layout (``Periods.txt``, one file per
        spectrum, ``EQID.txt``, ``RSN.txt``, ``soil-Vs30.txt`` and metadata
        files).  With ``cache=True`` a binary copy is written next to the
        files on first use and read on later calls."""
        folder = Path(folder)
        spectra = dict(spectra or NGA_WEST2_SPECTRA)
        metadata = dict(NGA_WEST2_METADATA if metadata is None else metadata)
        cache_path = folder / ".suitespot_cache.npz"
        sources = ["Periods.txt", "EQID.txt", "RSN.txt", "soil-Vs30.txt", *spectra.values(), *metadata.values()]
        stamps = sorted(_file_stamp(folder / f) for f in set(sources) if (folder / f).exists())
        key = repr(sorted(spectra.items())) + repr(sorted(metadata.items())) + repr(stamps)
        if cache and cache_path.exists():
            data = np.load(cache_path)
            if str(data["key"]) == key:
                return cls(
                    periods=data["periods"],
                    spectra={k: data[f"spec_{k}"] for k in spectra},
                    eqid=data["eqid"],
                    record_ids=data["record_ids"],
                    vs30=data["vs30"],
                    metadata={k: data[f"meta_{k}"] for k in metadata if f"meta_{k}" in data},
                )
        periods = _read_numeric(folder / "Periods.txt").reshape(-1)
        spec = {name: _read_numeric(folder / fname) for name, fname in spectra.items()}
        vs30 = _read_numeric(folder / "soil-Vs30.txt").reshape(-1)
        vs30 = np.where(vs30 == -1, np.nan, vs30)
        meta = {}
        for name, fname in metadata.items():
            path = folder / fname
            if path.exists():
                try:
                    meta[name] = _read_numeric(path).reshape(-1)
                except ValueError:
                    meta[name] = _read_lines(path)
        db = cls(
            periods=periods,
            spectra=spec,
            eqid=_read_numeric(folder / "EQID.txt", dtype=np.int64).reshape(-1),
            record_ids=_read_lines(folder / "RSN.txt").astype(str),
            vs30=vs30,
            metadata=meta,
        )
        if cache:
            try:
                np.savez(
                    cache_path,
                    key=np.asarray(key),
                    periods=db.periods,
                    eqid=db.eqid,
                    record_ids=db.record_ids,
                    vs30=db.vs30,
                    **{f"spec_{k}": v for k, v in db.spectra.items()},
                    **{f"meta_{k}": v for k, v in db.metadata.items()},
                )
            except OSError:
                pass
        return db


def read_target_file(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a target spectrum file with columns ``period  median_Sa(g)  sigma_lnSa``.
    Returns periods, log-median and log-standard deviation."""
    table = np.loadtxt(Path(path), dtype=np.float64)
    return table[:, 0], np.log(table[:, 1]), table[:, 2]
