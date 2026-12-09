"""Step 0. See which of the records the example needs are in your folders, and whether they are the right ones.

    python 0_check_records.py --at2 FOLDER [FOLDER ...] [--cases 1] [--out out]

For each conditioning period it reports the candidate records found, with those that appear in a stored suite
(the ones the example needs) counted apart from the other candidates (which only add to a reference fit), and it
writes what is still missing as lists ready for PEER's search box.

It also checks that each pair of files is the record the selection was made with: the RotD50 spectrum of the two
horizontal files is computed and compared, at T* and at a period on either side, with the value of the database
the suites were selected from (CS_Selection's copy of the NGA-West2 flatfile). Files from NGA-West2 agree within
about 1%. A file processed differently (for example a record of the 2005 database), a wrong component or a wrong
record shows up as a ratio away from 1.

Writes, into --out:
    record_check_Tstar<T>s.csv     one line per candidate record
    records_to_get_Tstar<T>s.txt   the records still to be obtained, and those to be replaced

Zip files found under the folders (PEER delivers its downloads as zip files) are unpacked into unzipped/ beside
this script and searched too; .rar files are not, and have to be unpacked by hand.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import kitlib as kl

TOLERANCE = 0.05  # a computed spectral ordinate further than this from the database's is reported


def check_periods(p: dict) -> list[int]:
    """Columns of the problem's period list nearest T*/3, T* and 2 T*."""
    periods, k = p["periods"], p["index_t_star"]
    cols = []
    for t in (periods[k] / 3.0, periods[k], 2.0 * periods[k]):
        i = min(range(len(periods)), key=lambda j: abs(math.log(periods[j] / t)))
        if i not in cols:
            cols.append(i)
    return sorted(cols)


def batches(rsn: list[int], size: int = 100) -> list[str]:
    return [",".join(str(r) for r in rsn[i:i + size]) for i in range(0, len(rsn), size)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--at2", required=True, type=Path, nargs="+", help="folder(s) holding PEER .AT2 files (searched with their subfolders)")
    ap.add_argument("--out", default=kl.HERE / "out", type=Path)
    ap.add_argument("--cases", nargs="+", default=["1"], choices=sorted(kl.BUILDINGS), help="conditioning periods T*")
    ap.add_argument("--no-spectra", action="store_true", help="only look for the files; do not compute their spectra")
    a = ap.parse_args()
    for folder in a.at2:
        if not folder.is_dir():
            print(f"{folder} is not a folder.")
            return 2
    problem = kl.load_problem()
    found, problems = kl.find_horizontals(kl.with_unzipped(a.at2, report=print))
    print(f"{len(found)} records with two horizontal files were found under {', '.join(str(f) for f in a.at2)}.")
    a.out.mkdir(parents=True, exist_ok=True)
    status = 0
    for case in a.cases:
        p = problem[case]
        pool, needed = p["pool_rsn"], kl.suite_records(case)
        cols = check_periods(p)
        periods = [p["periods"][i] for i in cols]
        database = {r: [math.exp(row[i]) for i in cols] for r, row in zip(pool, p["pool_ln_sa_unscaled"])}
        rows, differ, unread = [], [], []
        for n_done, r in enumerate(pool, 1):
            row = {"RSN": r, "in_a_stored_suite": int(r in needed), "files": "found" if r in found else ("unclear" if r in problems else "missing"),
                   "horizontal_1": "", "horizontal_2": "", "files_named_by": "", "time_step_s": "", "points": "", "largest_difference": "", "verdict": ""}
            row.update({f"sa_file_over_database_{t:g}s": "" for t in periods})
            if r in found:
                f1, f2 = found[r]
                row["horizontal_1"], row["horizontal_2"] = f1.name, f2.name
                row["files_named_by"] = "NGA-West2" if kl.is_west2(f1) and kl.is_west2(f2) else "2005 database"
                if not a.no_spectra:
                    try:
                        (acc1, dt1), (acc2, dt2) = kl.read_at2(f1), kl.read_at2(f2)
                        row["time_step_s"], row["points"] = f"{dt1:g}", min(len(acc1), len(acc2))
                        ratio = [c / d for c, d in zip(kl.rotd50(acc1, dt1, acc2, dt2, periods, kl.DAMPING_RATIO), database[r])]
                        for t, q in zip(periods, ratio):
                            row[f"sa_file_over_database_{t:g}s"] = f"{q:.4f}"
                        worst = max(ratio, key=lambda q: abs(math.log(q)))
                        row["largest_difference"] = f"{worst - 1.0:+.1%}"
                        row["verdict"] = "agrees" if abs(math.log(worst)) <= math.log(1.0 + TOLERANCE) else "differs"
                        if row["verdict"] == "differs":
                            differ.append((r, worst, periods[ratio.index(worst)]))
                    except (ValueError, OSError) as e:
                        row["verdict"] = f"not checked: {e}"
                        unread.append(r)
                    if n_done % 50 == 0:
                        print(f"  T* = {case} s: {n_done} of {len(pool)} candidates looked at ...", flush=True)
            elif r in problems:
                row["verdict"] = problems[r]
            rows.append(row)
        with open(a.out / f"record_check_Tstar{case}s.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        got = {r for r in pool if r in found}
        miss_needed = [r for r in pool if r in needed and r not in got]
        miss_other = [r for r in pool if r not in needed and r not in got]
        bad_needed = [r for r, _, _ in differ if r in needed]
        print(f"T* = {case} s: {len(pool)} candidate records, {len(needed)} of them in a stored suite.")
        print(f"  found: {len(needed) - len(miss_needed)} of the {len(needed)} in a stored suite, {len(pool) - len(needed) - len(miss_other)} of the {len(pool) - len(needed)} others.")
        earlier = [row for row in rows if row["files_named_by"] == "2005 database"]
        if earlier:
            ok = sum(1 for row in earlier if row["verdict"] == "agrees")
            print(f"  {len(earlier)} of those found are files of the 2005 database" + ("." if a.no_spectra else f"; {ok} of them agree with NGA-West2's spectra."))
        unclear = [r for r in pool if r in problems and r not in got]
        if unclear:
            print(f"  {len(unclear)} have files whose horizontal components could not be told apart (see the csv): {', '.join(str(r) for r in unclear[:12])}{' ...' if len(unclear) > 12 else ''}")
        if not a.no_spectra and got:
            agree = sum(1 for row in rows if row["verdict"] == "agrees")
            print(f"  spectra of the files against the database (RotD50 at {', '.join(f'{t:g}' for t in periods)} s): {agree} of {len(got)} within {TOLERANCE:.0%}.")
            for r, q, t in sorted(differ, key=lambda x: -abs(math.log(x[1])))[:15]:
                print(f"    RSN {r}: {q:.2f} times the database at {t:g} s" + ("" if r in needed else " (not in a stored suite)"))
            if len(differ) > 15:
                print(f"    ... and {len(differ) - 15} more; all are in record_check_Tstar{case}s.csv.")
            if unread:
                print(f"  {len(unread)} could not be checked (see the csv): {', '.join(str(r) for r in unread[:12])}")
        lines = [f"Records still to be obtained for the conditional-spectrum problem at T* = {case} s.",
                 "Each line is one search at ngawest2.berkeley.edu (at most 100 records): paste it into the box for record sequence numbers.", ""]
        lines += [f"NEEDED: in a stored suite and not found (number of records: {len(miss_needed)})"] + (batches(miss_needed) or ["(none)"]) + [""]
        lines += [f"TO REPLACE: found, in a stored suite, but the spectrum of the files differs from the database by more than {TOLERANCE:.0%} (number of records: {len(bad_needed)})"]
        lines += (batches(sorted(bad_needed)) or ["(none)"]) + [""]
        lines += [f"TO LOOK AT BY HAND: found, in a stored suite, but the files could not be read or compared; see record_check_Tstar{case}s.csv (number of records: {len([r for r in unread if r in needed])})"]
        lines += (batches(sorted(r for r in unread if r in needed)) or ["(none)"]) + [""]
        lines += [f"OPTIONAL: other candidates not found; they only add to the reference fit of step 3 (number of records: {len(miss_other)})"] + (batches(miss_other) or ["(none)"])
        (a.out / f"records_to_get_Tstar{case}s.txt").write_text("\n".join(lines) + "\n")
        unread_needed = [r for r in unread if r in needed]
        if miss_needed or bad_needed or unread_needed:
            status = 1
            print(f"  not ready: {len(miss_needed)} to obtain, {len(bad_needed)} to replace" + (f", {len(unread_needed)} to look at by hand" if unread_needed else "")
                  + f"; the lists are in {a.out / f'records_to_get_Tstar{case}s.txt'}")
        else:
            print(f"  ready for step 1: every record of the stored suites is there" + ("." if a.no_spectra else " and agrees with the database."))
    return status


if __name__ == "__main__":
    sys.exit(main())
