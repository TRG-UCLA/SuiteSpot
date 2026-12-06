"""Writing selected suites to disk."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def selection_table(database, result) -> list[dict]:
    """One row per selected record: identifier, event, scale factor and any
    numeric metadata the database carries (magnitude, distance, ...)."""
    rows = []
    for i, (r, c) in enumerate(zip(result.records, result.log_scales)):
        row = {
            "slot": i + 1,
            "record_id": str(database.record_ids[r]),
            "event_id": int(database.eqid[r]),
            "scale_factor": float(np.exp(c)),
            "vs30": float(database.vs30[r]),
        }
        for name, arr in database.metadata.items():
            if np.issubdtype(np.asarray(arr).dtype, np.number):
                row[name] = float(arr[r])
        rows.append(row)
    return rows


def write_selection_csv(path, database, result) -> Path:
    path = Path(path)
    rows = selection_table(database, result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        if rows:  # an empty selection gives an empty file
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return path
