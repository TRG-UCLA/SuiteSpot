# Run on the second machine (25 December 2026)

The first run of the scripts of this folder, on a cloud machine with two CPU cores and no GPU: Djura 2.3.0,
SuiteSpot 1.0.0, Python 3.13.18, JAX 0.12.2 (`pip_freeze.txt`). Its environment sets
`OPENBLAS_CORETYPE=Haswell`.

Used in the paper for one remark only: Djura's suites of case A for a given seed differ from those of the
benchmark machine (see the README of `benchmarks/djura`). Not comparable with `out/gpu` and `out/cpu` in two
respects: the annealed search of case U ran with 8 chains here (method `ss-anneal-8`), and all times are
from two CPU cores.
