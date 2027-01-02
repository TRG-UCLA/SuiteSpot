# SuiteSpot and Djura on targets built by Djura

The comparison of Section 5.8 and Table 5 of the paper: SuiteSpot 1.0.0 and Djura 2.3.0 (Shahnazaryan,
Ozsarac and O'Reilly, Earthquake Spectra 43(1), e70151) on Djura's documented example and three variants
of it. It follows the design of `benchmarks/compare_cs_matlab.py`: the other code computes the target and
the candidate table, the identical problem is built in SuiteSpot, and every suite is scored by one function
outside both packages.

## What is compared

Djura builds a target and holds the candidates: its metadata of the Engineering Strong Motion flatfile,
20,672 records; with one component per record selected, 41,344 candidates.

| Case | Target | Scale factors | Usable candidates |
|---|---|---|---|
| A | Djura's documented example (`input1.json`): Sa at 14 periods and the 5-95% significant duration, conditional on Sa(1.0 s) = 0.7 g, two rupture scenarios, two ground-motion models | fixed by the conditioning value, between 1/3 and 3 | 165 |
| B | as A with Sa(1.0 s) = 0.3 g | as A | 447 |
| C | as A with Sa(1.0 s) = 0.1 g | as A | 1335 |
| U | unconditional spectrum: Sa at 14 periods, one rupture scenario (magnitude 6.3 at 10 km), one model (BooreEtAl2020); candidates of magnitude 5.3 to 7.3 within 50 km | free, between 1/3 and 3 | 1286 |

Suites of 10, 20, 30 and 40 records, seeds 1 to 10.

Settings:

- Djura, default: one greedy pass, one set of simulated spectra.
- Djura, 10 passes and 10 sets: the documented inputs `greedy-loops` and `nreplicate`.
- Djura, to convergence: 50 and 100 greedy passes with the 10% tolerance check disabled. This sets the
  class constant `TOLERANCE` to a negative value; it is not an input of Djura. Both gave the same suites.
- SuiteSpot: greedy (two passes), coordinate descent, and annealed Gibbs sampling with the package
  defaults (64 chains, 20 sweeps) in every case.

SuiteSpot minimizes the quantity Djura's greedy search reduces (weights 1 and 2, standard deviation with
divisor n), through the exact equivalence used in `compare_cs_matlab.py`. No band and no cap on records
per earthquake, as in Djura, except in the cap runs of `07_checks.py`.

## Runs

| Folder | Machine | When | Notes |
|---|---|---|---|
| `out/gpu` | the benchmark machine of the paper: one NVIDIA RTX A6000, AMD Ryzen Threadripper PRO 5955WX (16 cores), Ubuntu 22.04 | 28 December 2026 | SuiteSpot on the GPU |
| `out/cpu` | the same machine | 28 December 2026 | SuiteSpot on the CPU |
| `out/second_machine` | a cloud machine with two CPU cores, no GPU | 25 December 2026 | the first run of these scripts; see below |
| `out/cpu_cores` | the benchmark machine | 2 January 2027 | times of cases A to C on 1 to 16 cores |

Djura 2.3.0 and SuiteSpot 1.0.0 in all of them. The benchmark machine ran Python 3.12.16 and JAX 0.12.1
(`hardware.txt` and `pip_freeze.txt` in each folder); the second machine Python 3.13.18 and JAX 0.12.2.
Djura runs on the CPU in every run, so `out/gpu` and `out/cpu` hold two sets of timings of Djura.

The paper uses `out/gpu` and `out/cpu`. `out/second_machine` holds only `results.csv`, `suites.jsonl` and
`pip_freeze.txt`, and is used for one remark: Djura's suites for a given seed depend on the machine (next
section). On that machine the annealed search of case U ran with 8 chains, so its case U and all its times
are not comparable with the other two folders.

## Results

`scripts/10_paper_numbers.py` prints every number that Section 5.8 quotes and writes the body of Table 5:
`out/paper_numbers.txt` and `out/table_djura.tex`. `out/gpu/RESULTS.md` and `out/cpu/RESULTS.md` give the
full tables of each session, and `summary.txt`, `checks.txt` and `verify.txt` the checks.

Ratio of objectives, paired by suite size and seed (median; pairs in which SuiteSpot is lower). Both
sessions give the same table:

| Case | Annealed Gibbs / Djura default | Annealed Gibbs / Djura, 10 passes and 10 sets | Annealed Gibbs / Djura to convergence | Coordinate descent / Djura to convergence |
|---|---|---|---|---|
| A | 0.76 (40/40) | 0.88 (40/40) | 0.86 (40/40) | 0.99 (21/40) |
| B | 0.29 (40/40) | 0.33 (40/40) | 0.52 (38/40) | 1.13 (17/40) |
| C | 0.33 (40/40) | 0.40 (40/40) | 0.52 (40/40) | 1.04 (19/40) |
| U | 0.026 (39/39) | 0.024 (40/40) | 0.053 (39/39) | 0.13 (38/39) |

Djura's default and its runs to convergence stopped with an error for one problem (case U, 30 records,
seed 2: a record could be matched only beyond the scale limit), so case U has 39 pairs for those settings.

## Why Djura's suites of case A differ between machines

On the second machine Djura returned other suites in case A than on the benchmark machine, for the same
seeds: in 39, 37 and 38 of the 40 problems of its three settings. Its suites of cases B and C, and
SuiteSpot's suites of cases A to C, have the same records on both machines. The median ratio of annealed
Gibbs sampling to Djura's default in case A is 0.70 there and 0.76 on the benchmark machine.

The cause is the sign of two eigenvectors. Djura draws its simulated spectra as V sqrt(W) u, with V and W
from `numpy.linalg.eigh` of the target covariance (`record_selection/utilities.py`,
`random_multivariate_normal`). The sign of an eigenvector is arbitrary and Djura does not fix it. For the
covariance of case A (15 by 15), eigenvectors 6 and 7 (counted from 0; eigenvalues 0.031 and 0.046) come
out with opposite signs on the two machines; the covariance itself agrees to 4e-16.

- With these two signs reversed on the benchmark machine, Djura returns the second machine's suites in all
  120 runs of case A, and without the reversal those of `out/gpu` in all 120
  (`scripts/11_flip_eigenvector_signs.py`, 2 January 2027).
- With them reversed on the second machine, Djura returns the benchmark machine's suites in all 120 runs
  of case A, and without the reversal those of `out/second_machine` in all 120
  (`scripts/11_flip_eigenvector_signs.py`, 31 December 2026).
- On the second machine the signs follow the kernels of OpenBLAS, the linear-algebra library numpy uses:
  its environment sets `OPENBLAS_CORETYPE=Haswell`, and with `SKYLAKEX` Djura returns the benchmark
  machine's suites there. On the benchmark machine the Nehalem and Sandybridge kernels did not change the
  result, so the kernel set alone does not decide the signs.

Both sets of suites are valid results of Djura 2.3.0. Its seeds are not portable between machines for this
target, so a comparison with Djura is a comparison of medians over seeds.

## CPU times and the number of cores

On the 16 cores of the benchmark machine, annealed Gibbs sampling takes longer in case B (447 candidates) than in
case C (1335): 3.3 s against 1.0 s for 40 records, in every run. The reason is how the compiled program uses the
cores, not the work of the search. `scripts/12_cpu_cores.py` repeated the calls on a restricted set of cores
(2 January 2027; `out/cpu_cores/times.csv`; median of 6 calls in seconds, and in parentheses the processor time
divided by the wall-clock time, the mean number of cores in use):

| Cores | A, 165 candidates | B, 447 | C, 1335 |
|---|---|---|---|
| 1 | 0.64 (1.0) | 1.6 (1.0) | 4.7 (1.0) |
| 2 | 0.50 (1.6) | 1.4 (1.2) | 2.6 (1.9) |
| 4 | 0.50 (1.6) | 3.1 (1.3) | 1.5 (3.5) |
| 8 | 0.51 (1.6) | 3.2 (1.4) | 0.91 (5.8) |
| 16 | 0.58 (1.6) | 3.3 (1.3) | 0.75 (8.1) |
| 16, both threads of each | 0.82 (1.6) | 3.3 (1.4) | 1.1 (8.5) |

On one core the time grows with the number of candidates. With four cores or more the program spreads case C
over the cores, but not case B, which then takes twice the time it needs on one core. Where the compiler (XLA)
draws that line was not examined. Table 5 of the paper gives the times with all cores available.

## Checks made while running

- The candidate table and the scale rule reproduce the scaled intensity measures Djura returns for its
  own suites (to 1e-9 in ln IM).
- The error measures computed here equal the ones Djura reports (`median_error`, `std_error`).
- SuiteSpot's `evaluate` and the function in `trial_lib.py` give the same objective for every suite.
- Every suite has distinct records and scale factors within the bounds; every repeated call returned the
  identical suite.
- `08_verify_headlines.py` recomputes the objective of all stored suites with separately written code.
- The stored objectives of all 1,117 suites of each session were reproduced on another machine, with the
  candidate table rebuilt by Djura there (largest relative difference 1.2e-6).

## To run it again

    python -m venv env
    env/bin/pip install "djura[record_selection]==2.3.0" /path/to/SuiteSpot matplotlib
    env/bin/python scripts/00_fetch_metadata.py        # Djura downloads its metadata file on first use
    for c in A B C U; do env/bin/python scripts/05_run_trial.py inputs/input1_v2.3.0.json out/new $c; done
    env/bin/python scripts/06_summarize.py out/new
    env/bin/python scripts/07_checks.py inputs/input1_v2.3.0.json out/new
    env/bin/python scripts/08_verify_headlines.py inputs/input1_v2.3.0.json out/new
    env/bin/python scripts/09_results_md.py out/new out/new/RESULTS.md
    env/bin/python scripts/10_paper_numbers.py out/gpu out/cpu > out/paper_numbers.txt

`05_run_trial.py` appends to `results.csv` and skips rows already there, so use a new folder for a new
run. SuiteSpot runs on the device JAX selects; the two sessions were run with and without a visible GPU.
`09_results_md.py` takes the machine from `hardware.txt` of the folder, if there is one.

## Limits

- Candidates are from the Engineering Strong Motion flatfile only, not NGA-West2.
- Case A is Djura's documented example; cases B, C and U are variants made for this comparison.
- Djura 2.3.0 gave the significant duration a standard deviation of 1.0 in the unconditional target, so
  case U uses spectral accelerations only. Its changelog lists a fix among the unreleased changes.
- The two timed calls do not cover the same work: Djura's `select()` also screens the database, and
  SuiteSpot is timed from the candidate table.
- On the CPU, annealed Gibbs sampling took longer in case B than in case C; see "CPU times and the number
  of cores".
- No response analyses: the comparison is of the match to the target only.
- `scripts/trial_lib.py` calls private methods of Djura 2.3.0 to obtain the arrays its `select()` works
  on; another version of Djura may need changes there.

## Licences

The scripts call Djura, which is licensed under AGPL-3.0-or-later, and are kept apart from the SuiteSpot
package (BSD 3-Clause). `inputs/input1_v2.3.0.json` is Djura's example input, copied unchanged; its
source and licence are in `inputs/NOTICE.md`.
