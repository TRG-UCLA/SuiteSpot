# SuiteSpot and Djura on targets built by Djura: trial of 25 December 2026

**Runs of the benchmark machine, 28 December 2026.** `out/gpu` and `out/cpu` hold two complete runs on the machine of the
paper's benchmarks (one NVIDIA RTX A6000; AMD Ryzen Threadripper PRO 5955WX), with Djura 2.3.0, SuiteSpot 1.0.0, JAX 0.12.1
and Python 3.12.16; `hardware.txt` and `pip_freeze.txt` in each folder give the details. They differ from the trial
described below in one setting: annealed Gibbs sampling uses 64 chains in case U as well. The lines of
`RESULTS.md` that mention 8 chains in case U, two CPU cores and no GPU are fixed text of `scripts/09_results_md.py` that
describes the trial, not these runs. The results of the trial itself are not stored here.

A first comparison of SuiteSpot 1.0.0 with Djura 2.3.0 (Shahnazaryan, Ozsarac and O'Reilly, Earthquake
Spectra 43(1), e70151). It follows the design of `benchmarks/compare_cs_matlab.py` in the SuiteSpot
repository: the other code computes the target and the candidate table, the identical problem is built in
SuiteSpot, and every suite is scored by one function outside both packages.

It was run on a cloud machine with two CPU cores and no GPU. It is a trial, not a benchmark for the
paper: the times in particular must be measured again on the paper's hardware.

## What is compared

Djura builds a target and holds the candidates (its bundled metadata of the Engineering Strong-Motion
database, 20,672 records; with one component per record selected, 41,344 candidates).

| Case | Target | Scale factors | Usable candidates |
|---|---|---|---|
| A | Djura's documented example (`input1.json`): Sa at 14 periods and the 5-95% significant duration, conditional on Sa(1.0 s) = 0.7 g, two rupture scenarios, two ground-motion models | fixed by the conditioning value, at most 3 | 165 |
| B | as A with Sa(1.0 s) = 0.3 g | as A | 447 |
| C | as A with Sa(1.0 s) = 0.1 g | as A | 1335 |
| U | unconditional spectrum: Sa at 14 periods, one rupture scenario (magnitude 6.3 at 10 km), one model (BooreEtAl2020); candidates of magnitude 5.3 to 7.3 within 50 km | free, between 1/3 and 3 | 1286 |

Suites of 10, 20, 30 and 40 records, seeds 1 to 10.

Settings:

- Djura, default: one greedy pass, one set of simulated realizations.
- Djura, 10 passes and 10 replicates: the documented inputs `greedy-loops` and `nreplicate`.
- Djura, to convergence: 50 and 100 greedy passes with the 10% tolerance check disabled. This sets the
  class constant `TOLERANCE` to a negative value; it is not an input of Djura. Both gave the same suites.
- SuiteSpot: greedy (two passes), coordinate descent, and annealed Gibbs sampling (64 chains and 20
  sweeps in cases A to C; 8 chains in case U, because 64 take about 50 s a call on two cores).

SuiteSpot minimizes the quantity Djura's greedy search reduces (weights 1 and 2, standard deviation with
divisor n), through the exact equivalence used in `compare_cs_matlab.py`. No band and no cap on records
per earthquake, as in Djura, except in the cap runs of `07_checks.py`.

## Checks made while running

- The candidate table and the scale rule reproduce the scaled intensity measures Djura returns for its
  own suites (to 1e-9 in ln IM).
- The error measures computed here equal the ones Djura reports (`median_error`, `std_error`).
- SuiteSpot's `evaluate` and the function in `trial_lib.py` give the same objective for every suite.
- Every suite has distinct records and scale factors within the bounds; every repeated call returned the
  identical suite.
- `08_verify_headlines.py` recomputes the objective of all stored suites with separately written code.

## Results

See `out/RESULTS.md` (generated from `out/run1/results.csv`), `out/summary_run1.txt` and
`out/checks_run1.txt`. The suites are in `out/run1/suites.jsonl` as rows of Djura's candidate table and
log scale factors.

## To run it again

    python -m venv env
    env/bin/pip install "djura[record_selection]==2.3.0" /path/to/SuiteSpot matplotlib
    env/bin/python scripts/00_fetch_metadata.py        # Djura downloads its metadata file on first use
    for c in A B C U; do env/bin/python scripts/05_run_trial.py inputs/input1_v2.3.0.json out/run1 $c; done
    env/bin/python scripts/06_summarize.py out/run1
    env/bin/python scripts/07_checks.py inputs/input1_v2.3.0.json out/run1
    env/bin/python scripts/08_verify_headlines.py inputs/input1_v2.3.0.json out/run1
    env/bin/python scripts/09_results_md.py out/run1 out/RESULTS.md

`05_run_trial.py` skips rows already in `results.csv`; delete the folder to start again. On a GPU, set
the annealed search of case U to 64 chains in the `SUITESPOT` table of `05_run_trial.py`. Package
versions used here are in `out/pip_freeze.txt` (Python 3.13.18, Linux).

## Limits

- Candidates are from the Engineering Strong-Motion database only, not NGA-West2.
- Case A is Djura's documented example; cases B, C and U are variants made for this trial.
- Djura 2.3.0 gave the significant duration a standard deviation of 1.0 in the unconditional target, so
  case U uses spectral accelerations only. Its changelog lists a fix among the unreleased changes.
- Times are from two CPU cores, and the two timed calls do not cover the same work: Djura's `select()`
  also screens the database.
- No response analyses: the comparison is of the match to the target only.
- `scripts/trial_lib.py` calls private methods of Djura 2.3.0 to obtain the arrays its `select()` works
  on; another version of Djura may need changes there.

## Licences

The scripts call Djura, which is licensed under AGPL-3.0-or-later, and are kept apart from the SuiteSpot
package (BSD 3-Clause). `inputs/input1_v2.3.0.json` is Djura's example input, copied unchanged from
`tests/rs/assets/gcim_inputs/input1.json` of its repository at tag v2.3.0.
