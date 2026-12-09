"""Shared parts of the structural example: the buildings, the stored selections, and the reading of PEER records."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# One building per conditioning period T* of the paper's conditional-spectrum problems. Each is a uniform shear
# building whose first period equals T*; its base shear at first yield is (target median Sa at T*) / R times its
# weight. Damping (5%) and hardening (2%) are those of the oscillators of the paper's ductility check.
BUILDINGS = {
    "1": {"t_star": 1.0, "stories": 8, "label": "8-story building, first period 1.0 s"},
    "0.2": {"t_star": 0.2, "stories": 2, "label": "2-story building, first period 0.2 s"},
    "3": {"t_star": 3.0, "stories": 24, "label": "24-story building, first period 3.0 s"},
}
STRENGTH_REDUCTIONS = (2.0, 4.0, 8.0)
STORY_HEIGHT_M = 3.5
FLOOR_MASS_T = 100.0
HARDENING = 0.02
DAMPING_RATIO = 0.05

METHODS = {  # key in data/suites.json -> (label, what it is)
    "cs_selection": "CS_Selection",
    "anneal": "Annealed Gibbs sampling (default)",
    "anneal_corr1": "Annealed Gibbs sampling, correlation term",
    "anneal_divn": "Annealed Gibbs sampling, objective of CS_Selection",
    "coordinate_divn": "Coordinate descent, objective of CS_Selection",
}


def load_problem() -> dict:
    return json.loads((HERE / "data" / "cs_problem.json").read_text())


def load_suites() -> list[dict]:
    return json.loads((HERE / "data" / "suites.json").read_text())


def package_name(case: str, r: float) -> str:
    return f"Tstar{case}s_R{r:g}"


def suite_records(case: str) -> set[int]:
    """The candidate records of a case that appear in at least one stored suite."""
    return {r for s in load_suites() if f"{s['t_star']:g}" == case for r in s["rsn"]}


# ----------------------------------------------------------------------------- PEER records
_HEADER = re.compile(r"NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*([0-9.Ee+-]+)", re.I)  # NPTS=  7807, DT=   .0050 SEC
_HEADER_2005 = re.compile(r"^\s*(\d+)\s*,?\s+([0-9.Ee+-]+)\s+NPTS\s*,\s*DT", re.I)  # 7807    0.0050    NPTS, DT
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?")
_VERTICAL = re.compile(r"(?:[-_.]?(?:UP|DWN|DN|VER|VRT|VERT|UD|V|Z))$", re.I)


def read_at2(path: Path) -> tuple[list[float], float]:
    """Acceleration in g and the time step of a PEER .AT2 file (the header of NGA-West2 or that of the 2005 database)."""
    lines = Path(path).read_text(errors="replace").splitlines()
    for k, line in enumerate(lines[:12]):
        m = _HEADER.search(line) or _HEADER_2005.search(line)
        if m:
            try:
                npts, dt = int(m.group(1)), float(m.group(2))
            except ValueError:
                raise ValueError(f"{path}: the line with NPTS and DT could not be read: {line.strip()!r}") from None
            try:
                values = [float(v) for row in lines[k + 1:] for v in row.split()]
            except ValueError:  # numbers written without a blank between them
                values = [float(v.replace("D", "E").replace("d", "e")) for v in _NUMBER.findall("\n".join(lines[k + 1:]))]
            if len(values) < npts:
                raise ValueError(f"{path}: the header gives {npts} points; the file holds {len(values)}.")
            if not dt > 0:
                raise ValueError(f"{path}: the header gives a time step of {dt}.")
            return values[:npts], dt
    raise ValueError(f"{path}: no line with NPTS and DT was found; is this a PEER .AT2 file?")


def _folders(folders) -> list[Path]:
    return [Path(folders)] if isinstance(folders, (str, Path)) else [Path(f) for f in folders]


UNZIPPED = HERE / "unzipped"


def with_unzipped(folders, report=None) -> list[Path]:
    """The folders, and a copy of the records inside any zip file found under them.

    PEER delivers a download as a zip file. Each zip that holds .AT2 files is unpacked once into `unzipped/` beside
    this file (only its .AT2 files and PEER's _SearchResults.csv, in their folders), and that copy is searched like
    any other folder. Nothing is written into the folders that were given.
    """
    import hashlib
    import zipfile

    out = _folders(folders)
    for z in sorted(g for folder in list(out) for g in folder.rglob("*.zip") if UNZIPPED not in g.parents):
        try:
            with zipfile.ZipFile(z) as zf:
                keep = [m for m in zf.infolist() if not m.is_dir() and (m.filename.lower().endswith(".at2") or "searchresults" in m.filename.lower())]
                if not any(m.filename.lower().endswith(".at2") for m in keep):
                    continue
                stat = z.stat()
                dest = UNZIPPED / f"{z.stem}_{hashlib.sha1(f'{z.resolve()}|{stat.st_size}|{int(stat.st_mtime)}'.encode()).hexdigest()[:10]}"
                if not (dest / "unpacked.txt").exists():
                    for m in keep:
                        parts = [q for q in Path(m.filename.replace(chr(92), "/")).parts if q not in ("", ".", "..", "/") and ":" not in q]
                        if parts:
                            target = dest.joinpath(*parts)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(zf.read(m))
                    (dest / "unpacked.txt").write_text(f"Unpacked from {z}\n")
                    if report:
                        report(f"unpacked {z.name}: {sum(1 for m in keep if m.filename.lower().endswith('.at2'))} .AT2 files, into {dest}")
                out.append(dest)
        except (zipfile.BadZipFile, OSError) as e:
            if report:
                report(f"could not read {z}: {e}")
    return out


def _search_results(folders) -> dict[int, tuple[str, str]]:
    """Horizontal file names by RSN, read from PEER's _SearchResults.csv files if any are in the folders."""
    out = {}
    for f in sorted(g for folder in _folders(folders) for g in folder.rglob("*SearchResults*.csv")):
        rows = list(csv.reader(f.read_text(errors="replace").splitlines(), skipinitialspace=True))
        for i, row in enumerate(rows):
            head = [c.strip() for c in row]
            if "Record Sequence Number" in head and any(c.startswith("Horizontal-1 Acc") for c in head):
                ir = head.index("Record Sequence Number")
                i1 = next(j for j, c in enumerate(head) if c.startswith("Horizontal-1 Acc"))
                i2 = next(j for j, c in enumerate(head) if c.startswith("Horizontal-2 Acc"))
                for body in rows[i + 1:]:
                    if len(body) <= max(ir, i1, i2) or not body[ir].strip().isdigit():
                        break
                    out[int(body[ir])] = (body[i1].strip(), body[i2].strip())
                break
    return out


def names_2005() -> dict[int, tuple[str, str]]:
    """Horizontal file names of the 2005 PEER NGA database (EVENT/FILE.AT2) for the candidates numbered up to 3551,
    as listed in CS_Selection's copy of that database."""
    return {int(k): tuple(v) for k, v in json.loads((HERE / "data" / "names_2005.json").read_text()).items()}


def find_horizontals(folders) -> tuple[dict[int, tuple[Path, Path]], dict[int, str]]:
    """The two horizontal .AT2 files of every record found under `folders` (one folder or several, searched with
    their subfolders), by RSN, and what went wrong for the rest.

    Files of NGA-West2 are named RSN<number>_<event>_<station><component>.AT2. Where PEER's _SearchResults.csv is
    there its file names are used; otherwise the files of an RSN are taken, those of the vertical component are set
    aside by the ending of their names, and exactly two must remain. Copies of a file in several folders count once.

    Files of the 2005 database carry no record number. They are recognized by that database's own names for the two
    horizontal files of a record, as EVENT/FILE.AT2 or EVENT_FILE.AT2 (IMPVALL/I-ELC180.AT2), or, failing that, by a
    folder named after the record (NGA0006 or 6) or a name NGA_no_6_<file>.AT2, with the ending rule above. They
    are used only for a record that has no NGA-West2 file.
    """
    west2: dict[int, dict[str, Path]] = {}
    numbered: dict[int, dict[str, Path]] = {}
    exact: dict[int, dict[int, Path]] = {}
    key = {}
    for rsn, pair in names_2005().items():
        for k, name in enumerate(pair):
            event, _, file = name.lower().partition("/")
            key[(event, file)] = (rsn, k)
    by_name = {}
    for f in sorted(g for folder in _folders(folders) for g in folder.rglob("*")):
        if f.suffix.lower() != ".at2" or not f.is_file():
            continue
        name = f.name.lower()
        by_name.setdefault(name, f)
        m = re.match(r"RSN(\d+)_", f.name, re.I)
        if m:
            west2.setdefault(int(m.group(1)), {}).setdefault(name, f)
            continue
        hit = key.get((f.parent.name.lower(), name)) or key.get(tuple(name.partition("_")[::2]))
        m = re.match(r"NGA_no_(\d+)_(.+)", f.name, re.I)
        if not hit and m:
            hit = next((v for (event, file), v in key.items() if v[0] == int(m.group(1)) and file == m.group(2).lower()), None)
        if hit:
            exact.setdefault(hit[0], {}).setdefault(hit[1], f)
        m = m or re.fullmatch(r"(?:NGA)?0*(\d+)", f.parent.name, re.I)
        if m:
            numbered.setdefault(int(m.group(1)), {}).setdefault(name, f)
    listed = _search_results(folders)
    found, problems = {}, {}
    for rsn in sorted(set(west2) | set(numbered) | set(exact) | set(listed)):
        if rsn in listed:
            pair = [by_name.get(n.lower()) for n in listed[rsn]]
            if all(pair):
                found[rsn] = (pair[0], pair[1])
                continue
        if rsn not in west2 and len(exact.get(rsn, {})) == 2:
            found[rsn] = (exact[rsn][0], exact[rsn][1])
            continue
        files = sorted((west2.get(rsn) or numbered.get(rsn) or {}).values(), key=lambda p: p.name.lower())
        horizontal = [f for f in files if not _VERTICAL.search(f.stem)]
        if len(horizontal) == 2:
            found[rsn] = (horizontal[0], horizontal[1])
        elif files:
            problems[rsn] = f"{len(files)} file(s), {len(horizontal)} taken as horizontal: " + ", ".join(f.name for f in files)
        elif rsn in exact:
            problems[rsn] = "only one of the two horizontal files of the 2005 database was found: " + ", ".join(f.name for f in exact[rsn].values())
    return found, problems


def is_west2(path: Path) -> bool:
    return bool(re.match(r"RSN\d+_", Path(path).name, re.I))


# ----------------------------------------------------------------------------- spectra of the files, as a check
def oscillator_displacement(acc, dt: float, period: float, damping: float = 0.05, per_cycle: int = 40):
    """Relative displacement of a linear oscillator under `acc`, and its time step.

    Solved in the frequency domain. Zeros are added after the record, 30 periods of them, so that the response has
    died out before the end (the solution is periodic), and the response is resampled to at least `per_cycle`
    points per period, so that its peak is not missed between the points of a coarsely sampled record.
    """
    import numpy as np

    acc = np.asarray(acc, dtype=float)
    n = len(acc) + int(np.ceil(max(30.0 * period, 5.0) / dt))
    nfft = 1 << (n - 1).bit_length()
    wn = 2.0 * np.pi / period
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, dt)
    u_hat = -np.fft.rfft(acc, nfft) / (wn ** 2 - w ** 2 + 2j * damping * wn * w)
    up = max(1, int(np.ceil(per_cycle * dt / period)))
    return np.fft.irfft(u_hat, up * nfft)[: up * n] * up, dt / up


def rotd50(acc1, dt1: float, acc2, dt2: float, periods, damping: float = 0.05) -> list[float]:
    """RotD50 pseudo-acceleration of two horizontal components at `periods` (same unit as the accelerations): the
    median, over all rotation angles, of the peak response of the rotated motion (Boore, 2010). The components
    must have one time step and are taken to start together; the longer one is cut to the length of the other."""
    import numpy as np

    if abs(dt1 - dt2) > 1e-6 * max(dt1, dt2):
        raise ValueError(f"the two components have different time steps ({dt1} and {dt2} s)")
    n = min(len(acc1), len(acc2))
    a1, a2 = np.asarray(acc1[:n], dtype=float), np.asarray(acc2[:n], dtype=float)
    angle = np.deg2rad(np.arange(180.0))
    out = []
    for t in periods:
        u1, _ = oscillator_displacement(a1, dt1, t, damping)
        u2, _ = oscillator_displacement(a2, dt1, t, damping)
        peak = np.empty(len(angle))
        for k in range(0, len(angle), 20):
            a = angle[k:k + 20, None]
            peak[k:k + 20] = np.abs(np.cos(a) * u1 + np.sin(a) * u2).max(axis=1)
        out.append(float((2.0 * np.pi / t) ** 2 * np.median(peak)))
    return out
