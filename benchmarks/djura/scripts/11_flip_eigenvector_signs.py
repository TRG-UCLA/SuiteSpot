"""Why Djura's suites of case A differ between machines: the signs of two eigenvectors.

Djura 2.3.0 draws its simulated spectra as V sqrt(W) u, with V and W from numpy.linalg.eigh of the target covariance
(record_selection/utilities.py, random_multivariate_normal).  The sign of an eigenvector is arbitrary and Djura does not
fix it, so a machine that returns an eigenvector with the other sign draws other spectra, and selects other suites, for
the same seed.  For the covariance of case A (15 by 15), eigenvectors 6 and 7 (counted from 0, in eigh's order) came out
with opposite signs on the benchmark machine and on the second machine.

This script reruns Djura's three settings for case A with the chosen eigenvectors reversed and counts how many of its
suites equal those of two stored runs:

    python scripts/11_flip_eigenvector_signs.py inputs/input1_v2.3.0.json 6,7 out/gpu/suites.jsonl out/second_machine/suites.jsonl
    python scripts/11_flip_eigenvector_signs.py inputs/input1_v2.3.0.json none out/gpu/suites.jsonl out/second_machine/suites.jsonl

On the benchmark machine, "none" returns the suites of out/gpu and "6,7" those of out/second_machine; on the second
machine it is the other way round (120 of 120 in each direction there, 31 December 2026).  About one minute.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_lib as tl  # noqa: E402
import djura.record_selection.utilities as du  # noqa: E402

inp_path, flips = sys.argv[1], sys.argv[2]
FLIP = () if flips == "none" else tuple(int(v) for v in flips.split(","))
real_eigh = np.linalg.eigh
calls = {"n": 0, "sizes": set()}


class _Linalg:                       # numpy.linalg as Djura's sampler sees it, with the chosen signs reversed
    def __getattr__(self, k):
        return getattr(np.linalg, k)

    def eigh(self, a):
        w, v = real_eigh(a)
        v = np.array(v)
        calls["n"] += 1
        calls["sizes"].add(len(w))
        for i in FLIP:
            v[:, i] *= -1
        return w, v


class _Numpy:
    linalg = _Linalg()

    def __getattr__(self, k):
        return getattr(np, k)


du.np = _Numpy()

SETTINGS = {"djura-default": dict(over={}, tolerance_off=False),
            "djura-10x10": dict(over={"greedy-loops": 10, "nreplicate": 10}, tolerance_off=False),
            "djura-100-passes": dict(over={"greedy-loops": 100}, tolerance_off=True)}
base = copy.deepcopy(json.loads(Path(inp_path).read_text()))
base["context_limits"] = {}
base["im-star"]["value"] = 0.7        # case A


def stored(path):
    out = {}
    with open(path) as f:
        for line in f:
            s = json.loads(line)
            out[(s["case"], s["n"], s["seed"], s["method"])] = sorted(s["rows"])
    return out


refs = [(p, stored(p)) for p in sys.argv[3:]]
dp = tl.extract_problem(tl.djura_objects(base, num_records=40, seed=1), 40, {})
for name, v in SETTINGS.items():
    same = [0] * len(refs)
    total = 0
    for n in (10, 20, 30, 40):
        for seed in range(1, 11):
            g = tl.djura_objects(base, num_records=n, seed=seed, **v["over"])
            if v["tolerance_off"]:
                g._parent.TOLERANCE = -1.0
            rows, _ = tl.djura_suite_rows(dp, g.select()["selected_scaled_best"])
            rows = sorted(int(r) for r in rows)
            total += 1
            for i, (_, ref) in enumerate(refs):
                same[i] += int(rows == ref.get(("A", n, seed, name)))
    print(f"signs reversed: {FLIP or 'none'} | {name}: {total} suites | " + " | ".join(f"same records as {p}: {s}" for (p, _), s in zip(refs, same)), flush=True)
print("calls of eigh through Djura's sampler:", calls["n"], "| matrix sizes:", sorted(calls["sizes"]))
