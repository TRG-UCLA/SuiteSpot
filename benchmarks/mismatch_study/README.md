# Response against mismatch: how close a match is close enough?

Study of 26 December 2026 for the SuiteSpot paper (Askari and Taciroglu). In the paper it is the last
paragraph of Section 5.6 and Table 4 (`tab:closeenough` in `sections/examples.tex`).

The study was designed, written and run with an AI tool: Claude (Anthropic; model Claude Fable 5.2), in a
chat with E. Taciroglu. M. Askari reran it on 28 December 2026 on the machine of the paper's benchmarks and
obtained the same suites and the same table ("How the stored results were made" below). "To check it
against the paper" says how; the runs behind the table take about 8 minutes on two CPU cores.

There are no new structural analyses. The study uses two files stored with the building example
(`benchmarks/structural_example` on the `benchmarks` branch of TRG-UCLA/SuiteSpot, unchanged since
commit 793e9d6):

- `data/cs_problem.json`: the conditional-spectrum problem at T* = 1 s, with its 368 candidates and
  their scale factors, which are fixed by Sa(T*);
- `out/response_table.csv`: the response histories of the 8-story building, complete for 361 of the
  candidates at R = 2, 4 and 8.

## What it does

Suites of 10, 20, 30 and 40 records are selected with increasing effort. For every suite the mismatch
(Eq. 1 of the paper) and the median and dispersion of the peak story drift ratio are computed from the
stored responses. The scale factors are fixed, and there is no band and no cap on records per earthquake.

| Row of Table 4 | Name in the files | How a suite is selected |
|---|---|---|
| Random | `random` | n candidates drawn at random |
| Simulated spectra matched in turn, no search | `matched` | n simulated spectra (the best of 20 draws); each in turn takes the nearest unused record |
| Simulated spectra assigned, no search | `matched_opt` | n simulated spectra whose means and standard deviations equal the target exactly, assigned to records at the least total distance |
| Greedy, one sweep | `greedy1` | `optimize(..., "greedy", init="sample-sequential", n_passes=1)`: a start built as in `matched`, then one sweep |
| Greedy, two sweeps | `greedy` | the same with `n_passes=2` |
| CD | `coordinate` | `optimize(..., "coordinate", init="sample-optimal")`: the package defaults, from a start built as in `matched_opt` |
| Annealed Gibbs sampling (default) | `anneal` | `optimize(..., "anneal", init="sample-optimal", n_chains=64, anneal_sweeps=20)`: the package defaults, from the same kind of start |

Two sets of runs:

- `split`, the one in the paper. The 361 candidates are split at random into two halves of 180 with no
  record in common (300 splits; 100 for annealing), and a suite is selected from each half. The two
  suites are independent estimates of the same response, so the root-mean-square difference of their
  log medians, divided by sqrt(2), is the standard error of the log median of one suite. This measure
  does not depend on suites sharing records.
- `full`, not in the paper. All 361 candidates, 1000 seeds per level (2000 random suites, 200
  annealed): how the typical result and its seed-to-seed scatter change with effort.

## Result

From the `split` runs at R = 4, as in the paper. Random suites overestimate the median drift by 27 to
28% against the default search and have 2.1 to 2.3 times the error of the searched suites. Suites
matched to simulated spectra without a search are 2 to 4% above it and have 15 to 37% more error. Among
the four searches the error is about 0.18 / sqrt(n) at R = 4 and 8 and 0.15 / sqrt(n) at R = 2, and for
10 to 30 records it does not follow the mismatch: one greedy sweep, at 1.7 to 2.0 times the mismatch of
the default search, gives the same error. For 40 records the error after coordinate descent and after
the default search is 10 and 15% below that after one greedy sweep, and the 90% bootstrap intervals of
the paired differences exclude zero.

`out/RESULTS.md` has the tables for all three strengths and for the `full` runs. With all 361
candidates the mismatch reached is lower than in the halves, and the median drift of random and of
matched suites is 25 to 29% and 1 to 4% above that of the default search.

## To check it against the paper

1. From the stored results. This needs numpy and pandas only and takes a few seconds:

       python scripts/06_paper_numbers.py out/run1

   It prints Table 4 and every number in the paragraph next to the wording of the paper, and counts how
   many of the 56 values of the table equal those printed in the paper. `out/paper_numbers_run1.txt` is
   its output for the stored results (56 of 56). The table and the wording are those of the draft of
   26 December 2026 and are kept at the top of the script.

2. Run the selections again, into a new folder. This needs SuiteSpot 1.0.0 as well:

       S=PATH/TO/benchmarks/structural_example
       python scripts/01_check_inputs.py $S
       for n in 10 20 30 40; do
         python scripts/02_run_study.py $S out/rerun split $n
         python scripts/02_run_study.py $S out/rerun split $n matched_opt
       done
       python scripts/06_paper_numbers.py out/run1 out/rerun
       python scripts/05_verify.py $S out/rerun

   Do not point the runs at `out/run1`: `02_run_study.py` skips every suite that is already in the CSV
   file of its output folder, so nothing would run there.

   The last lines of `06_paper_numbers.py` compare the two folders suite by suite. `05_verify.py`
   recomputes the mismatch, the errors and the intervals from the suites themselves with plain numpy
   (no pandas, no SuiteSpot), and checks that every suite lies inside its half.

3. If the rerun does not give Table 4 exactly, the table and the paragraph should be changed to the
   numbers of the machine that the benchmark archive is made on, so that the archive and the paper
   agree. `PAPER_TABLE` in `06_paper_numbers.py` then changes with them.

## The complete study

The `full` runs take about 12 minutes more on two CPU cores:

    for n in 10 20 30 40; do
      python scripts/02_run_study.py $S out/rerun full $n
      python scripts/02_run_study.py $S out/rerun full $n matched_opt
    done
    python scripts/03_summarize.py out/rerun
    python scripts/04_results_md.py out/rerun out/RESULTS_rerun.md

`03_summarize.py` needs both sets of runs. The suites themselves (`full_suites.jsonl` and
`split_suites.jsonl`, 8 MB) are left out of the zip; the runs write them.

## How the stored results were made

- 26 December 2026, on a Linux x86-64 machine with two CPU cores and no GPU.
- Python 3.13.18, SuiteSpot 1.0.0 (package code identical to release v1.0.0, commit a0971ca), JAX 0.12.2,
  numpy 2.5.5, pandas 3.1.2.
- The runs are deterministic in the seeds. A second run of the `split` runs on the same machine gave the
  same 15,200 suites, record for record, and the same stored values.
- Rerun of the `split` runs on 28 December 2026 on the machine of the paper's benchmarks (AMD Ryzen Threadripper PRO
  5955WX, CPU only; Python 3.12.16, JAX 0.12.1): the same 15,200 suites and stored values, and 56 of 56 values of
  Table 4. `out/rerun/hardware.txt`, `out/paper_numbers_rerun.txt` and `out/verify_rerun.txt` are from that run; its
  `split.csv` differs from `out/run1/split.csv` only in the column `seconds` and is not stored twice.
- It has not been run on a GPU. Floating-point results can differ there in the last digits, and a search can
  then end in a different suite.

## For the benchmarks branch

The paper says that the scripts behind every table are on the `benchmarks` branch, so this study belongs
there, for example as `benchmarks/mismatch_study`. Table 4 and the paragraph need `scripts/` and
`out/run1/split.csv` (3.4 MB). `out/run1/full.csv` (6.3 MB) is used only by `out/RESULTS.md`.

## Limits

One building (shear type, first-mode period equal to T*), peak story drift only, one target, scale
factors fixed by the conditioning value, 361 candidates. The halves hold 180 candidates, so the lowest
mismatch reached there is higher than with all candidates. The true response is unknown: the error
measured is the random error of the estimate, not a bias common to both halves.
