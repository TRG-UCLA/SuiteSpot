# Benchmarks of the SuiteSpot paper

This branch holds the scripts and the results of the benchmarks reported in the paper on SuiteSpot
(Askari and Taciroglu, *Advances in Engineering Software*, submitted). The package itself is on `main`.

## Contents

| Path | What it is |
|---|---|
| `results/` | Result files of every benchmark in the paper (CSV and JSON) |
| `paper/paper_numbers.py`, `paper/paper_numbers.md` | Every number quoted in the paper, computed from `results/`, and its output |
| `paper/make_figures.py`, `paper/fig_feasibility.py`, `paper/fig_match.py`, `paper/paper_style.py` | The result figures of the paper, written to `paper/figures/`: one file per panel, whose labels (a), (b) the paper sets in LaTeX, and the whole figure |
| `paper/table_methods.py`, `paper/schematic_numbers.py` | The tables of the three methods and of memory; the computed coordinates of two schematics |
| `structural_example/` | The eight-story building under the stored suites (Section 5.6, Table 3, Figure 12): record check, analyses, summary and results. `runs/` holds the description and the peak responses of each run package, without the ground motions |
| `mismatch_study/` | Error of the median drift against the mismatch (end of Section 5.6, Table 4), from the stored responses of the building |
| `djura/` | SuiteSpot and Djura 2.3.0 on targets built by Djura (Section 5.8, Table 5). The scripts call Djura, which is licensed under AGPL-3.0-or-later; they are kept apart from the package, which is BSD 3-Clause and does not use Djura |
| `run_all.sh`, `review_rerun.sh` | Driver scripts for the runs, stage by stage |
| `run_experiments.py` | Experiments with SuiteSpot: quality, run time, scaling, memory, ablation, batching, grids, correlation term |
| `compare_cs_matlab.py`, `matlab/` | The conditional-spectrum problems of CS_Selection (Baker and Lee, 2018) solved by SuiteSpot |
| `score_opencl.py`, `run_opencl_seeds.py`, `check_strict_parity.py` | Runs of the code of Shokrabadi et al. (2022) and their scoring |
| `repeat_runs.py`, `compare_runs.py` | Repeatability across processes and devices |
| `sdof_lookup.py` | Ductility of nonlinear oscillators for the stored suites, by lookup in the NGA-West2 inelastic-response database |
| `correlation_yardstick.py`, `rescore_cs_matlab.py` | Correlation error of random target samples; rescoring of the CS_Selection suites |

## Result files

| Files | Benchmark |
|---|---|
| `hv_quality__*`, `hv_strict__*`, `hv_strict_suites__*`, `hv_opencl.csv`, `opencl/opencl_runs.json`, `strict_parity.*` | Horizontal and vertical targets: SuiteSpot against the code of Shokrabadi et al. (2022) |
| `cs_quality__*`, `cs_matlab.csv`, `cs_matlab_divn*.{csv,json}`, `cs_selection_runs.json` | Conditional spectra: SuiteSpot against CS_Selection, on Eq. (1) and on the objective of CS_Selection |
| `corr_hv__*`, `corr_cs__*`, `corr_suites__*`, `correlation_yardstick.csv` | Correlation term |
| `sdof__*`, `sdof_target.csv` | Oscillator ductility |
| `methods_*`, `coldstart__*`, `scaling_*`, `memory__*` | Run time, first call, scaling with suite size and pool size, memory |
| `pareto__*`, `ablation__*`, `cd_trace__*` | Settings of annealing, ablation of the joint scale step |
| `batch__*`, `stripes__*`, `stripes_targets__*` | Batched selection and target grids |
| `repeat__*` | Repeated runs in separate processes, on the CPU and the GPU |
| `feasibility__*` | Largest feasible suite size |
| `cs_matlab_sizes.csv`, `cs_matlab_own_objective.csv` | What `paper/paper_numbers.py` takes from the `.mat` files of CS_Selection: sizes of the problems, and the default suites on the objective of CS_Selection |
| `environment.json` | Software and hardware of the runs |

`cs_selection_runs.json` holds the selections, scale factors, target and run times of CS_Selection, taken from the
`.mat` files that `matlab/run_cs_selection.m` writes. Its `rec_id` holds 1-based positions in the screened candidate
list of CS_Selection, not RSNs, with one column per seed. `opencl/opencl_runs.json` holds the selections of the code of
Shokrabadi et al., whose record numbers are the RSN of the NGA-West2 flatfile.

## What is not here

- The ground-motion databases (NGA-West2 flatfile and the NGA-West2 inelastic-response database of Mazzoni et
  al., 2023); they are distributed by PEER.
- The `.mat` files of CS_Selection and the `.npz` files of the runs of Shokrabadi et al., which also carry spectra
  of database records. `paper/paper_numbers.py` runs without them, from the two small tables listed above.
- The spectra of the suite that `paper/fig_match.py` plots; the script selects the suite again (seed 0), which needs
  the H+V setup below.
- The baseline codes: CS_Selection (github.com/bakerjw/CS_Selection) and the code of Shokrabadi et al. (2022).
  The stages that run them, and the H+V setup of `run_experiments.py`, need those codes.

## Runs

All runs were made on one NVIDIA RTX A6000 and an AMD Ryzen Threadripper PRO 5955WX (`environment.json`), with
development versions of SuiteSpot 1.0.0. The fixes made after the runs (input checks; target periods that share a
database column now raise an error) do not change these runs. Regenerate the numbers and figures with

```bash
python benchmarks/paper/paper_numbers.py > benchmarks/paper/paper_numbers.md
python benchmarks/paper/make_figures.py
python benchmarks/paper/fig_feasibility.py
python benchmarks/paper/table_methods.py
python benchmarks/mismatch_study/scripts/06_paper_numbers.py benchmarks/mismatch_study/out/run1    # Table 4
```

(needs NumPy, pandas, SciPy and Matplotlib). The figures of the paper were drawn with Matplotlib 3.10.9; version 3.11.2
places the axes slightly differently and cuts off some long axis labels.
