# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, E. Taciroglu. See LICENSE.
"""Reading the results a run package writes."""
import hashlib
import json

FORMAT = "shakeready-results/1"
PER_STORY = ("peak_story_drift", "peak_story_drift_ratio", "residual_story_drift", "residual_story_drift_ratio", "peak_floor_acceleration_g")


def check(results):
    """Raise ValueError if `results` is not a well-formed results record. Returns it otherwise."""
    if not isinstance(results, dict) or results.get("format") != FORMAT:
        raise ValueError(f'Results must have "format": "{FORMAT}".')
    n = results.get("model", {}).get("stories")
    if not isinstance(n, int) or n < 1:
        raise ValueError("The results do not say how many stories the model has.")
    for r in results.get("motions") or []:
        if r.get("status") not in ("completed", "failed"):
            raise ValueError(f"Motion {r.get('motion')}: unknown status.")
        for key in PER_STORY:
            v = r.get(key)
            if not isinstance(v, list) or len(v) != n or any(not isinstance(x, (int, float)) or x != x or x < 0 for x in v):
                raise ValueError(f"Motion {r.get('motion')}: {key} must hold one non-negative number per story.")
    if not results.get("motions"):
        raise ValueError("The results hold no motions.")
    return results


def load(path):
    with open(path, encoding="utf-8") as f:
        return check(json.load(f))


def matches(results, manifest_text, model_text):
    """Whether results came from this manifest and this model, by their checksums: (manifest matches, model matches)."""
    p = results.get("package", {})
    return (p.get("manifest_sha256") == hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
            p.get("model_sha256") == hashlib.sha256(model_text.encode("utf-8")).hexdigest())


def summary(results):
    """Across the motions that completed: for each story, the median and the largest of each quantity."""
    done = [r for r in results["motions"] if r["status"] == "completed"]
    out = {"motions": len(results["motions"]), "completed": len(done)}

    def median(xs):
        xs = sorted(xs)
        k = len(xs)
        return xs[k // 2] if k % 2 else 0.5 * (xs[k // 2 - 1] + xs[k // 2])
    for key in ("peak_story_drift_ratio", "residual_story_drift_ratio", "peak_floor_acceleration_g"):
        cols = list(zip(*[r[key] for r in done])) if done else []
        out[key] = {"median": [median(c) for c in cols], "largest": [max(c) for c in cols]}
    return out
