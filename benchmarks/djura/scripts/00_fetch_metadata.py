"""Fetch Djura's bundled ESM metadata with Djura's own loader and list what it holds.

Djura downloads the file from its GitHub release, checks its SHA-256 against the value pinned in the
package, and caches it at ~/.cache/djura/flatfile_shallow_v1.pickle.
"""
import time

import numpy as np

t = time.perf_counter()
from djura.data_loader import _cache_path, load_data  # noqa: E402

data = load_data()
print(f"loaded in {time.perf_counter() - t:.1f} s from {_cache_path()} ({_cache_path().stat().st_size / 1e6:.0f} MB)")
print("type:", type(data).__name__, "| keys:", len(data))
for k, v in data.items():
    if isinstance(v, np.ndarray):
        print(f"  {k:28s} array {str(v.shape):16s} {v.dtype}")
    else:
        s = repr(v)
        print(f"  {k:28s} {type(v).__name__:8s} {s[:90]}")
