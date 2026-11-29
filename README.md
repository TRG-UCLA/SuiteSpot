# gmselect: GPU-accelerated, constraint-aware ground-motion selection for multiple target spectra

`gmselect` selects and amplitude-scales earthquake ground-motion records so that a suite matches the log-mean and log-standard deviation of one or more target components: horizontal and vertical spectra, conditional spectra, or scalar intensity measures. It is written in [JAX](https://docs.jax.dev/) and runs on a GPU when one is available, otherwise on the CPU.

What it does:

- **Any number of target components.** Each component has its own target mean, standard deviation, weight and scaling exponent (1 for spectral accelerations, 2 for Arias intensity, 0 for durations).
- **Constraints checked before searching.** Scale-factor bounds, a band around the target (every scaled coordinate within ±β σ), a cap on records per earthquake, known Vs30 and any user filter. If no suite of the requested size can meet them, `gmselect` says so and reports the smallest band that would work.
- **Searches that converge.** Coordinate descent until no single replacement improves the match, with continuous scale factors; multi-start descent and annealed Gibbs sampling over many parallel GPU chains; the classical fixed-pass greedy for comparison.
- **Many targets at once.** `optimize_batch` solves many target sets (for example conditional spectra at several hazard levels) in one compiled call.
- **One yardstick.** Every result is scored with the same double-precision objective and checked against every constraint.

## Installation

```bash
python -m pip install -e .                 # CPU
python -m pip install -e . "jax[cuda13]"   # NVIDIA GPU, CUDA 13 as tested (see the JAX installation guide)
python -m pip install -e ".[cs,plot,test]" # conditional spectra (pygmm), plots, tests
```

## Quick start

```python
import gmselect

db = gmselect.GroundMotionDatabase.from_folder("Example/NGA-West2")   # NGA-West2 text export
targets = gmselect.TargetSet.from_files(
    "Example/Inputs/InputSpectra_Horizontal.txt",
    "Example/Inputs/InputSpectra_Vertical.txt",               # omit for horizontal only
)
problem = gmselect.problem_from_database(
    db, targets, n_select=50,
    band_sigma=1.9, max_per_event=5, scale_min=0.1, scale_max=5.0,
)
print("largest feasible suite:", problem.max_feasible_suite_size())

result = gmselect.optimize(problem, method="anneal", seed=0)
report = gmselect.evaluate(problem, result.records, result.log_scales)
print(report["objective"], report["feasible"])
gmselect.write_selection_csv("Example/Outputs/suite.csv", db, result)
```

Conditional spectra, and many targets in one call:

```python
import numpy as np

cs = gmselect.bssa14_conditional_spectrum(np.logspace(-1, 1, 30), t_star=1.0, epsilon=2.0,
                                      mag=7.0, dist_jb=10.0, v_s30=400.0)        # needs pygmm
k = int(np.argmin(abs(cs.components[0].periods - 1.0)))
p = gmselect.problem_from_database(db, cs, n_select=30, band_sigma=None, max_per_event=3)
p = gmselect.with_conditional_scaling(p, "H", k)
results = gmselect.optimize_batch([p, p_other, p_third])    # same n_select, one device call
```

Methods of `gmselect.optimize`. The default, `anneal` with 64 chains and 20 sweeps, is the recommended
method on a GPU: in the benchmarks of the paper it gave the lowest objective. Raise `n_chains` or
`anneal_sweeps` for a lower objective at a higher cost (`anneal_sweeps=0` is multi-start coordinate descent).
Use `coordinate` when run time matters most, on a CPU, and for batches (`optimize_batch`). `greedy` is the
classical rule: it gives a higher objective than `coordinate`, and is faster only when the candidate pool is
very large (no band), most of all on a CPU.

| `method` | What it does |
|---|---|
| `anneal` (default) | `n_chains` parallel annealed Gibbs chains, each finished by coordinate descent; best chain polished |
| `coordinate` | Slot replacements until none improves the objective; continuous scale factors |
| `greedy` | Classical fixed-pass greedy (Jayaram et al. 2011; Baker and Lee 2018; Shokrabadi et al. 2022) for any number of components |

Correlations between periods (and components) are matched as well when the problem has a correlation
weight, for example `problem_from_database(..., weight_corr=1.0)`. The term is about `weight_corr` times
the mean squared error of the suite's correlations; the reported `objective` stays the mean and
standard-deviation mismatch, and `evaluate` adds `corr_term` and `correlation_rmse`. Searches with the term
take about 1.5 times (conditional spectra) to 6 times (horizontal plus vertical) as long. In the paper,
`weight_corr=1` on conditional spectra kept the mismatch 48 % below CS_Selection's and its correlation
error below that of random samples from the target.

Example scripts: `Example/select_hv.py` (horizontal + vertical targets) and `Example/select_cs.py` (conditional spectra, batched). The NGA-West2 text files are downloaded by `python Example/download_database.py`.

## Tests

```bash
python -m pip install -e ".[test]"
pytest
```

## Benchmarks and comparisons

The benchmarks of the paper, their result files and figure scripts, and the baselines they compare
against live in the companion repository
[mhmdaskari/jax-ground-motion-selection](https://github.com/mhmdaskari/jax-ground-motion-selection):
the original PyOpenCL code and notebook of the GPU platform of Shokrabadi et al. (2022), an earlier JAX
reimplementation of it, and the scripts that run Baker and Lee's CS_Selection. None of them is part of
`gmselect`.

Shokrabadi, M., Bozorgnia, Y., Burton, H. V., Baker, J. W., Askari, M. (2022). An Efficient Computational Platform for Selecting and Scaling Ground Motion Records while Considering Multiple Target Spectra. https://doi.org/10.34948/N3K01N

## License

GNU General Public License v3.0.
