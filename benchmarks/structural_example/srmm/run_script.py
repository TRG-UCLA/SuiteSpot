# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, E. Taciroglu. See LICENSE.
"""The run script that goes inside every run package, as text. It needs only Python and OpenSeesPy."""

RUN_PY = r'''"""Run this package: every ground motion in manifest.json through the model in model.py, with OpenSeesPy.

    pip install openseespy
    python run.py                 run every motion
    python run.py --only ID       run one motion

Writes results.json beside this file. Written by SR-ModelMaker, made by E. Taciroglu; part of ShakeReady.
SPDX-License-Identifier: BSD-3-Clause
"""
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FORMAT = "shakeready-results/1"


def load_model(path):
    spec = importlib.util.spec_from_file_location("package_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build"):
        raise SystemExit("model.py must define build(), which builds the model and returns a description of it.")
    return module


def read_motion(path):
    with open(path) as f:
        return [float(line) for line in f if line.strip() and not line.startswith("#")]


def run_one(ops, model, motion, analysis):
    """One motion through the model. Returns its result as a dict."""
    started = time.time()
    ops.wipe()
    info = model.build()
    direction, floors, base = info["direction"], info["floor_nodes"], info["base_nodes"]
    heights, g = info["story_heights"], info["g"]
    acc = read_motion(os.path.join(HERE, motion["file"]))
    if len(acc) != motion["npts"]:
        raise SystemExit(f"{motion['file']} holds {len(acc)} values; the manifest says {motion['npts']}.")
    dt, factor = motion["dt"], motion["scale_factor"]
    period = info["periods_s"][0] if info.get("periods_s") else 1.0
    fixed_tail = analysis.get("free_vibration_s")     # None: carry on after the shaking until the building is at rest
    ops.timeSeries("Path", 1, "-dt", dt, "-values", *acc, "-factor", factor * g)
    ops.pattern("UniformExcitation", 1, direction, "-accel", 1)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    tol = analysis.get("tolerance", 1e-8)
    ops.test("NormDispIncr", tol, 25)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    step = dt / max(1, math.ceil(dt / analysis.get("max_step_s", 0.005) - 1e-9))
    duration = (len(acc) - 1) * dt
    n = len(floors)
    peak_drift, peak_acc, peak_shear, pga = [0.0] * n, [0.0] * n, 0.0, 0.0

    def ground(t):                                 # the ground acceleration at time t, in model units
        if t >= duration or t < 0:
            return 0.0
        x = t / dt
        i = min(int(x), len(acc) - 2)
        return (acc[i] + (acc[i + 1] - acc[i]) * (x - i)) * factor * g

    def advance(h):
        """One step of h seconds, falling back to other solution methods and then to smaller steps."""
        if ops.analyze(1, h) == 0:
            return True
        for algorithm in (("ModifiedNewton", "-initial"), ("NewtonLineSearch",), ("KrylovNewton",)):
            ops.algorithm(*algorithm)
            ok = ops.analyze(1, h) == 0
            ops.algorithm("Newton")
            if ok:
                return True
        if h > step / 64.0:
            return advance(h / 2.0) and advance(h / 2.0)
        return False

    status, failed_at, steps, t = "completed", None, 0, 0.0
    lo, hi = [0.0] * n, [0.0] * n                  # the range each story's drift swings through, over the latest stretch of free vibration

    def march(until, watch):
        nonlocal status, failed_at, steps, t, pga, peak_shear
        while t < until - 1e-12:
            h = min(step, until - t)
            if not advance(h):
                status, failed_at = "failed", ops.getTime()
                return False
            t = ops.getTime()
            steps += 1
            ag = ground(t)
            pga = max(pga, abs(ag))
            below = 0.0
            for i, node in enumerate(floors):
                u = ops.nodeDisp(node, direction)
                drift = u - below
                below = u
                peak_drift[i] = max(peak_drift[i], abs(drift))
                peak_acc[i] = max(peak_acc[i], abs(ops.nodeAccel(node, direction) + ag))
                if watch:
                    lo[i], hi[i] = min(lo[i], drift), max(hi[i], drift)
            ops.reactions()
            peak_shear = max(peak_shear, abs(sum(ops.nodeReaction(b, direction) for b in base)))
        return True

    at_rest = None
    if march(duration, False):
        if fixed_tail is not None:
            for i, node in enumerate(floors):
                lo[i] = hi[i] = ops.nodeDisp(node, direction) - (ops.nodeDisp(floors[i - 1], direction) if i else 0.0)
            march(duration + fixed_tail, True)
        else:
            at_rest = False
            for _ in range(200):                   # one period at a time, until every story's swing is under a thousandth of its peak drift
                for i, node in enumerate(floors):
                    lo[i] = hi[i] = ops.nodeDisp(node, direction) - (ops.nodeDisp(floors[i - 1], direction) if i else 0.0)
                if not march(t + period, True):
                    break
                if all(hi[i] - lo[i] <= 1e-3 * max(peak_drift[i], 1e-12) for i in range(n)):
                    at_rest = True
                    break
    tail = t - duration if t > duration else 0.0
    residual = [abs(0.5 * (lo[i] + hi[i])) for i in range(n)]      # the middle of whatever swing remains
    out = {"motion": motion["id"], "status": status, "scale_factor": factor, "duration_s": duration, "free_vibration_s": tail,
           "at_rest_at_end": at_rest, "step_s": step, "steps": steps, "peak_ground_acceleration_g": pga / g,
           "peak_story_drift": peak_drift, "peak_story_drift_ratio": [d / h for d, h in zip(peak_drift, heights)],
           "residual_story_drift": residual, "residual_story_drift_ratio": [d / h for d, h in zip(residual, heights)],
           "peak_floor_acceleration_g": [a / g for a in peak_acc], "peak_base_shear": peak_shear, "seconds": round(time.time() - started, 3)}
    if status == "failed":
        out["failed_at_s"] = failed_at
        out["note"] = "The solution did not converge at this time. Values are peaks up to then; residual drifts are not meaningful."
    elif at_rest is False:
        out["note"] = "The building was still moving after 200 periods of free vibration; residual drifts are the middle of its remaining swing."
    return out, info


def main(argv):
    try:
        import openseespy.opensees as ops
    except ImportError:
        raise SystemExit("OpenSeesPy is not installed. Install it with:  pip install openseespy")
    with open(os.path.join(HERE, "manifest.json"), encoding="utf-8") as f:
        raw = f.read()
    manifest = json.loads(raw)
    if manifest.get("format") != "shakeready-run-package/1":
        raise SystemExit("manifest.json is not a ShakeReady run package of a kind this script knows.")
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    motions = [m for m in manifest["motions"] if only is None or m["id"] == only]
    if not motions:
        raise SystemExit("No motion to run" + (f" with id {only}." if only else "."))
    model = load_model(os.path.join(HERE, manifest["model"]["file"]))
    started = datetime.datetime.now(datetime.timezone.utc)
    results, info = [], None
    for k, motion in enumerate(motions, 1):
        print(f"[{k}/{len(motions)}] {motion['id']} ...", end=" ", flush=True)
        result, info = run_one(ops, model, motion, manifest.get("analysis", {}))
        results.append(result)
        print(result["status"], f"in {result['seconds']} s; largest story drift ratio {max(result['peak_story_drift_ratio']):.4f}")
    ops.wipe()
    with open(os.path.join(HERE, manifest["model"]["file"]), "rb") as f:
        model_sha = hashlib.sha256(f.read()).hexdigest()
    version = ops.version()
    out = {"format": RESULTS_FORMAT, "package": {"id": manifest.get("id"), "title": manifest.get("title"), "manifest_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(), "model_sha256": model_sha},
           "model": {"kind": manifest["model"].get("kind"), "stories": len(info["floor_nodes"]), "story_heights": info["story_heights"], "periods_s": info.get("periods_s"), "units": info.get("units"), "g": info["g"]},
           "motions": results, "completed": sum(1 for r in results if r["status"] == "completed"), "failed": sum(1 for r in results if r["status"] != "completed"),
           "environment": {"openseespy": str(version), "python": platform.python_version(), "platform": platform.platform()},
           "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"Done: {out['completed']} completed, {out['failed']} failed. Results are in results.json.")
    return 0 if out["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''
