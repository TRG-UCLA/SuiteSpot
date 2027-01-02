# Structural example for the SuiteSpot paper: analysis kit

This kit runs the structural example of the paper (Section 5.6, Table 3 and Figure 12): the suites stored with
the paper's benchmarks, applied to a nonlinear multistory building by response-history analysis. Everything is
here except the ground-motion time series, which PEER does not allow to be redistributed.

The table and the figure can be written again from the stored results, without any ground motion:
`python 3_summarize.py` reads `runs/` and writes `out/` (the figure needs Matplotlib 3.10.9 for the same layout).

## What is needed

The two horizontal `.AT2` files of every record that appears in a stored suite of the conditional-spectrum problem
at T* = 1 s: **251 records** (502 files). The problem has 368 candidates; the other 117 are in no stored suite, are
analyzed if they are found, and only add to a reference fit in step 3. `records_needed.csv` lists all of them with
their scale factors, and `rsn_lists/` holds the record sequence numbers, at most 100 to a file, ready to paste into
PEER's search at ngawest2.berkeley.edu. PEER limits downloads to about 200 records every two weeks and 400 a month.
The problems at T* = 0.2 s and 3 s are optional; their stored suites use 151 and 146 records beyond these
(270 together, 521 for all three).

Files may come from two databases, in any mix of folders (subfolders are searched, several folders can be given).
PEER's downloads can be left as the zip files they arrive in: every zip found under the folders is unpacked once
into `unzipped/` inside the kit and searched too. A `.rar` has to be unpacked by hand.

- **NGA-West2**, as PEER names them (`RSN<number>_<event>_<station><component>.AT2`). If PEER's
  `_SearchResults.csv` is beside them it is used to tell the horizontal files from the vertical one; otherwise the
  endings of the names are used, and a record is refused unless exactly two files are left.
- **The 2005 PEER NGA database**, which holds records 1 to 3551 under names without a record number. They are
  recognized by that database's own file names (`IMPVALL/I-ELC180.AT2`, or `NGA0006/IMPVALL_I-ELC180.AT2` as on the
  TRG G-Drive), listed in `data/names_2005.json`. These are the same recordings, processed before NGA-West2, and
  the suites were selected with NGA-West2's spectra, so a 2005 file is acceptable only if step 0 finds that it
  gives NGA-West2's spectrum. If a record is there in both forms, the NGA-West2 files are used.

On the TRG G-Drive (looked at on 7 December 2026 through its lists of files; no time series was opened):

| Where | What | Of the 251 |
|---|---|---|
| `data/200 GMs on Shake Table/200 GM Data/<RSN>/` | 200 NGA-West2 records, one folder each | 5 (1158, 1602, 1787, 5827, 5829) |
| `.../200 GM Data/MetaData/PEERNGARecords_Unscaled_7to8.zip` (35 MB) | NGA-West2 files of magnitude 7 to 8; Drive lists only its first 30 names (records 1148, 1158, 1182, 1193) | 1182 and 1193 for certain; 71 of the 251 have such a magnitude |
| `data/PEER GM Database/data2/NGA0001` to `NGA0161` | 2005 database, records 1 to 161 | 12 |
| `data/PEER GM Database/Original Data-PEER GM.rar` (518 MB) | too large for Drive to list; the small zip beside it holds `data2`, so this is probably the rest of the 2005 database | up to 146 |
| nowhere on the drive (records above 3551 exist in NGA-West2 only) | to be downloaded: `rsn_lists/Tstar1s_in_suites_RSN_above_3551.txt` holds these and 5827, 5829 | at least 66, at most 88 |

## How to run

    pip install openseespy numpy matplotlib
    python 0_check_records.py --at2 FOLDER [FOLDER ...]    # what is there, what is missing, are the files the right ones
    python 1_make_packages.py --at2 FOLDER [FOLDER ...]    # writes runs/Tstar1s_R2, _R4, _R8
    python 2_run_packages.py                               # a few minutes per package
    python 3_summarize.py                                  # writes out/

Step 0 writes `out/records_to_get_Tstar1s.txt`, the records still missing as lines to paste into PEER's search,
and `out/record_check_Tstar1s.csv`. For each record found it computes the RotD50 spectrum of the two files at
T*/3, T* and 2T* and compares it with the database the suites were selected from; a record further than 5% from it
at any of the three is listed for replacement by an NGA-West2 download. Step 1 refuses to go on while a record of
a stored suite is missing (`--allow-missing` overrides this; step 3 then reports the share of each suite that was
analyzed). Add `--cases 1 0.2 3` to steps 0 and 1 for all three conditioning periods.
`python selftest_synthetic.py` checks that every step runs, on made-up motions; its numbers mean nothing.

What to keep: `out/` holds everything the paper needs (the responses of every record, the suite statistics, the
table, the figure and the record check) and no ground motion, so it can go into the repository. Of `runs/`, only
`manifest.json` and `results.json` of each run package are kept: the description of the model and of the motions,
and the peak responses, with no time series. The rest of `runs/`, and `unzipped/`, hold PEER's records and must not
go into the repository; `.gitignore` leaves them out.

## What it computes

- **Building.** A uniform shear building whose first period is T* (8 stories for T* = 1 s; periods 1.00, 0.34
  and 0.21 s), one bilinear spring per story with 2% hardening, 5% Rayleigh damping at the first and third
  modes. Base shear at first yield = (target median Sa at T*) x weight / R, for R = 2, 4 and 8; story
  strengths follow a mass-times-height load pattern. Damping and hardening are those of the oscillators of
  the paper's ductility check. The model and the run packages are written by SR-ModelMaker (copied
  unchanged into `srmm/`; see `srmm/VERSION.txt`) and analyzed with OpenSeesPy.
- **Records.** In a conditional-spectrum problem a candidate has one scale factor whatever suite it is in, so
  each candidate is analyzed once per strength, each horizontal component separately. The response of a
  record is the geometric mean of its two components.
- **Suites.** `data/suites.json` holds 600 stored suites as record numbers: CS_Selection, and SuiteSpot's
  default search, the search with the correlation term, and the default search and coordinate descent on
  the objective of CS_Selection; three T*, four sizes, ten seeds.
- **Outputs.** For every suite, the median and the dispersion of the peak story drift ratio (largest over the
  stories) and of the peak roof acceleration; for every method, the ratio to the CS_Selection suite of the
  same size and seed and the seed-to-seed spread; a LaTeX table and a figure in the paper's style;
  `out/summary.md` with the numbers in sentences.

## What was checked, and what was not

- The candidate lists were rebuilt from CS_Selection's database (commit 69ee206) and its screening rules.
  They give 1,225 screened records and 398, 368 and 365 candidates, as in the paper, and they reproduce the
  scale factors of all 3,000 record uses of the stored CS_Selection suites and all 27,000 of the stored
  SuiteSpot suites (largest difference 6e-8 in the log scale factor).
- The spectrum check of step 0 was run on the two NGA-West2 records that come with the open-source library
  pyrotd (RSN 8883 and 8884). Its RotD50 is within 0.1% of the selection database's from 0.3 to 5 s and within
  1.2% at 0.1 s, and within 1.2% of PEER's own values from 0.1 to 10 s.
- The kit ran end to end on made-up motions for all 368 candidates (`selftest_synthetic.py`), written in every
  layout described above, some inside zip files and some twice: 736 analyses, 400 suite summaries.
- The analyses were run in December 2026 on the machine of the paper's benchmarks, with OpenSeesPy 3.7.1: 361 of the
  368 candidates (197 from NGA-West2 files, 164 from files of the 2005 database that passed the check of step 0),
  722 motions at each of the three strengths, and all 2,166 analyses completed. The other seven candidates, all of
  the 2008 Wenchuan earthquake, could not be obtained; one of them is in a stored suite.
- Not included: the horizontal-and-vertical problem. Its scale factors differ from suite to suite, and a
  building that moves only sideways says nothing about vertical shaking; it needs a different model.

One correction to pass on: in `benchmarks/results/cs_selection_runs.json` the note says `rec_id` holds record
sequence numbers, one row per seed. It holds 1-based positions in the screened list, one column per seed.
