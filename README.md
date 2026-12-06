# SuiteSpot: GPU-accelerated, constraint-aware ground-motion selection for multiple target spectra

SuiteSpot selects and amplitude-scales earthquake ground-motion records so that a suite matches the log-mean and log-standard deviation of one or more target components: horizontal and vertical spectra, conditional spectra, or scalar intensity measures. It is written in [JAX](https://docs.jax.dev/) and runs on a GPU when one is available, otherwise on the CPU.

What it does:

- **Any number of target components.** Each component has its own target mean, standard deviation, weight and scaling exponent (1 for spectral accelerations, 2 for Arias intensity, 0 for durations).
- **Constraints checked before searching.** Scale-factor bounds, a band around the target (every scaled coordinate within ±β σ), a cap on records per earthquake, known Vs30 and any user filter. If no suite of the requested size can meet them, SuiteSpot says so and reports the smallest band that would work.
- **Searches that converge.** Coordinate descent until no single replacement improves the match, with continuous scale factors; multi-start descent and annealed Gibbs sampling over many parallel GPU chains; the classical fixed-pass greedy for comparison.
- **Many targets at once.** `optimize_batch` solves many target sets (for example conditional spectra at several hazard levels) in one compiled call.
- **One yardstick.** Every result is scored with the same double-precision objective and checked against every constraint.

## Installation

```bash
python -m pip install -e .                 # CPU
python -m pip install -e . "jax[cuda13]"   # NVIDIA GPU, CUDA 13 as tested (see the JAX installation guide)
python -m pip install -e ".[cs,plot,test]" # conditional spectra (pygmm), plots, tests
python -m pip install -e ".[examples]"     # gdown and matplotlib, for Example/ and download_database.py
python -m pip install -e ".[notebooks]"    # Jupyter, pandas, pygmm, matplotlib, for the notebooks in Example/
```

## Quick start

```python
import suitespot

db = suitespot.GroundMotionDatabase.from_folder("Example/NGA-West2")   # NGA-West2 text export
targets = suitespot.TargetSet.from_files(
    "Example/Inputs/InputSpectra_Horizontal.txt",
    "Example/Inputs/InputSpectra_Vertical.txt",               # omit for horizontal only
)
problem = suitespot.problem_from_database(
    db, targets, n_select=50,
    band_sigma=1.9, max_per_event=5, scale_min=0.1, scale_max=5.0,
)
print("largest feasible suite:", problem.max_feasible_suite_size())

result = suitespot.optimize(problem, method="anneal", seed=0)
report = suitespot.evaluate(problem, result.records, result.log_scales)
print(report["objective"], report["feasible"])
suitespot.write_selection_csv("Example/Outputs/suite.csv", db, result)
```

Conditional spectra, and many targets in one call:

```python
import numpy as np

periods = db.periods[(db.periods >= 0.1) & (db.periods <= 10)]   # database periods, T* = 1 s among them
cs = suitespot.bssa14_conditional_spectrum(periods, t_star=1.0, epsilon=2.0,
                                      mag=7.0, dist_jb=10.0, v_s30=400.0)        # needs pygmm
k = int(np.argmin(abs(cs.components[0].periods - 1.0)))
p = suitespot.problem_from_database(db, cs, n_select=30, band_sigma=None, max_per_event=3)
p = suitespot.with_conditional_scaling(p, "H", k)
results = suitespot.optimize_batch([p, p2, p3])    # p2, p3: problems built like p for other T* (same n_select)
```

Methods of `suitespot.optimize`. The default, `anneal` with 64 chains and 20 sweeps, is the recommended
method on a GPU: in the benchmarks of the paper it gave the lowest objective. Raise `n_chains` or
`anneal_sweeps` for a lower objective at a higher cost (`anneal_sweeps=0` is multi-start coordinate descent).
Use `coordinate` on a CPU and for batches (`optimize_batch`): it converges to a local optimum in a fraction
of the time of `anneal`. `greedy` is the classical fixed-pass rule: in the benchmarks of the paper it was the
fastest (1.3 to 5 times faster than `coordinate`), at a higher objective. A list of scale factors
(`scale_grid`) is supported by `greedy` and `coordinate`.

| `method` | What it does |
|---|---|
| `anneal` (default) | `n_chains` parallel annealed Gibbs chains, each finished by coordinate descent; best chain polished |
| `coordinate` | Slot replacements until none improves the objective; continuous scale factors |
| `greedy` | Classical fixed-pass greedy (Jayaram et al. 2011; Baker and Lee 2018; Shokrabadi et al. 2022) for any number of components |

Correlations between periods (and components) are matched as well when the problem has a correlation
weight, for example `problem_from_database(..., weight_corr=1.0)`. The term is about `weight_corr` times
the mean squared error of the suite's correlations; the reported `objective` stays the mean and
standard-deviation mismatch, and `evaluate` adds `corr_term` and `correlation_rmse`. In the benchmarks of
the paper, searches with the term took about 1.3 times (conditional spectra, 31 periods) to 5 times
(horizontal plus vertical) as long; the cost grows with the number of period pairs. In the paper,
`weight_corr=1` on conditional spectra kept the mismatch 48 % below CS_Selection's and its correlation
error below that of random samples from the target.

Databases from tables, and targets in files:

```python
import pandas as pd

table = pd.read_csv("flatfile.csv")                   # one row per record; use your table's column names below
db = suitespot.GroundMotionDatabase.from_dataframe(
    table, {"H": r"T([0-9.]+)S"},                     # spectral columns by pattern, or {period: column}
    event="EQID", record_id="Record Sequence Number", vs30="Vs30 (m/s)",
    scalars={"Ds595": "5-95% Duration (sec)"},        # scalar IMs become target components by name
)
targets.to_json("targets.json")
targets = suitespot.TargetSet.from_json("targets.json")
```

A record with a missing or non-positive value of any target IM is left out. Inputs and results are NumPy
arrays, so they pass to and from pandas or PyTorch without conversion code.

Large pools and memory. By default every record that can meet the constraints is a candidate; `max_pool`
caps the pool, with a warning. Candidates are scored in blocks when one scoring array would exceed about
1 GiB, so a search over a whole database with the correlation term stays within GPU memory; `score_chunk`
sets the block size. JAX reserves most of the GPU memory when it starts: set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing `suitespot` to share a GPU with PyTorch or other
programs.

Platforms. On a CPU the package runs on Linux, macOS and Windows. On an NVIDIA GPU it needs the CUDA build
of JAX, which is available for Linux (on Windows, through WSL2).

Plots (need matplotlib and `import suitespot.plotting`): `suitespot.plotting.plot_suite` draws the scaled records of one component with
the median and spread of the suite and of the target, and `suitespot.plotting.plot_moment_errors` the error
of the suite's mean and standard deviation at every coordinate.

Example scripts: `Example/select_hv.py` (horizontal + vertical targets) and `Example/select_cs.py` (conditional spectra, batched). The NGA-West2 text files are downloaded by `python Example/download_database.py`.

Example notebooks in `Example/` (run from that folder; outputs saved from one NVIDIA RTX A6000):

| Notebook | What it shows |
|---|---|
| `01_conditional_spectrum.ipynb` | Quick start: a conditional spectrum, one suite with the default search, its check, plots and CSV |
| `02_horizontal_vertical.ipynb` | Horizontal and vertical targets from files, band and event constraints, the three methods compared |
| `03_batched_selection.ipynb` | Ten conditional spectra (five $T^*$, two $\varepsilon$) in one `optimize_batch` call against one call each |
| `04_correlation_term.ipynb` | `weight_corr`: mismatch against correlation error over four weights and five seeds |

## Tests

```bash
python -m pip install -e ".[test]"
pytest
```

## Benchmarks and comparisons

The benchmarks of the paper (scripts, result files, and the scripts that compute the paper's numbers and
figures from them) are on the
[`benchmarks` branch](https://github.com/TRG-UCLA/SuiteSpot/tree/benchmarks) of this repository. The
baseline codes they compare against, Baker and Lee's CS_Selection and the GPU platform of Shokrabadi et al.
(2022), are not part of SuiteSpot.

Shokrabadi, M., Bozorgnia, Y., Burton, H. V., Baker, J. W., Askari, M. (2022). An Efficient Computational Platform for Selecting and Scaling Ground Motion Records while Considering Multiple Target Spectra. https://doi.org/10.34948/N3K01N

## License

BSD 3-Clause License; see `LICENSE`.
