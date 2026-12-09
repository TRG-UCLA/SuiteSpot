# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, E. Taciroglu. See LICENSE.
"""The run package: one folder holding a model, its ground motions, a run script and a manifest.

Whoever runs it, on their own computer or on a remote one, does the same thing: `python run.py`. It writes
`results.json`, in the results format read by `results.py`. See docs/formats.md.

    manifest.json     what is in the package, and how it is to be analyzed
    model.py          the model: defines build()
    motions/ID.txt    one ground motion each: acceleration in g, one value per line
    run.py            the run script; needs only Python and OpenSeesPy
    README.txt        how to run it
"""
import datetime
import hashlib
import json
import os
import re

from . import MADE_WITH
from .run_script import RUN_PY

FORMAT = "shakeready-run-package/1"
README = """ShakeReady run package: {title}

To run it, with Python 3.9 or later:

    pip install openseespy
    python run.py

It runs {n} ground motion{s} through the model in model.py and writes results.json beside this file.
To run a single motion:  python run.py --only ID

model.py is an ordinary OpenSeesPy script and can be read and edited. If you edit it, the results will say
so: they record a checksum of the model that was run.

Made with {made}.
"""


def _id(text):
    s = re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")
    if not s:
        raise ValueError("An identifier needs at least one letter or digit.")
    return s


def motion(id, acceleration_g, dt, scale_factor=1.0, source=None):
    """One ground motion for a package: acceleration in g at a constant time step, and the factor to apply to it."""
    acc = [float(v) for v in acceleration_g]
    if len(acc) < 2 or not (dt > 0) or not (scale_factor > 0):
        raise ValueError("A motion needs at least two values, a positive time step and a positive scale factor.")
    if any(v != v or abs(v) == float("inf") for v in acc):
        raise ValueError(f"Motion {id} holds a value that is not a number.")
    return {"id": _id(id), "dt": float(dt), "npts": len(acc), "scale_factor": float(scale_factor), "units": "g", "source": source or {}, "_acc": acc}


def write(folder, model_source, model_info, motions, id, title, analysis=None):
    """Write a run package into `folder` (created if needed). Returns the manifest.

    model_source   the text of model.py
    model_info     what is known about the model: its kind and parameters (kept in the manifest as a record)
    motions        a list made with motion(); a suite, or a single motion
    """
    if not motions:
        raise ValueError("A package needs at least one ground motion.")
    ids = [m["id"] for m in motions]
    if len(set(ids)) != len(ids):
        raise ValueError("Each motion needs its own identifier.")
    if "def build" not in model_source:
        raise ValueError("The model must define build().")
    os.makedirs(os.path.join(folder, "motions"), exist_ok=True)
    listed = []
    for m in motions:
        rel = f"motions/{m['id']}.txt"
        text = "".join(f"{v!r}\n" for v in m["_acc"])
        with open(os.path.join(folder, rel), "w", encoding="utf-8") as f:
            f.write(text)
        listed.append({"id": m["id"], "file": rel, "dt": m["dt"], "npts": m["npts"], "scale_factor": m["scale_factor"], "units": "g",
                       "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "source": m["source"]})
    a = {"max_step_s": 0.005, "free_vibration_s": None, "tolerance": 1e-8}
    a.update(analysis or {})
    manifest = {"format": FORMAT, "id": _id(id), "title": title, "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "made_with": MADE_WITH,
                "model": dict(model_info, file="model.py", sha256=hashlib.sha256(model_source.encode("utf-8")).hexdigest()),
                "motions": listed, "analysis": a,
                "outputs": ["peak_story_drift_ratio", "residual_story_drift_ratio", "peak_floor_acceleration_g", "peak_base_shear"],
                "requires": {"python": ">=3.9", "openseespy": ">=3.5"}}
    for name, text in (("model.py", model_source), ("run.py", RUN_PY), ("manifest.json", json.dumps(manifest, indent=1)),
                       ("README.txt", README.format(title=title, n=len(listed), s="" if len(listed) == 1 else "s", made=MADE_WITH))):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)
    return manifest
