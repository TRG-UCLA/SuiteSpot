"""A check that the kit runs end to end, on made-up motions. ITS NUMBERS MEAN NOTHING.

    python selftest_synthetic.py [--work selftest_work] [--keep]

It writes synthetic .AT2 files for every candidate record of the T* = 1 s problem, laid out in the ways real files
come: PEER's names in one folder, one folder per record with PEER's _SearchResults.csv, and folders of the 2005
database (NGA0153/EVENT_STATION.AT2, with that database's header). A few records are there twice. It then runs
steps 0 to 3 with R = 4 only. The motions are filtered noise scaled to the database's spectral ordinate at T*, not
earthquake records; only the fact that every step runs, and that the outputs are complete, is being checked.
Never use its outputs in the paper.
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import kitlib as kl

PEER_CSV = """  
PEER Ground Motion Database, Time Series Search Report -- NGA-West2 -- (synthetic stand-in)  
  
 -- Summary of PEER Ground Motion Database Search Criteria --  
Record Sequence Number:, {rsn}  
Damping Ratio:, 0.05  
  
 -- Summary of Metadata of Selected Records --  
Result ID, Spectral Ordinate, Record Sequence Number, Mean Squared Error, Scale Factor, Tp-Pulse Period (sec), 5-75% Duration (sec), 5-95% Duration (sec), Arias Intensity (m/sec), Earthquake Name, Year, Station Name, Magnitude, Mechanism, Rjb (km), Rrup (km), Vs30 (m/sec), Lowest Useable Frequency (Hz), Initial-search Scale Factor, Horizontal-1 Acc. Filename, Horizontal-2 Acc. Filename, Vertical Acc. Filename  
1, SRSS, {rsn}, -, 1.0, -, 3.8, 10.7, 0.0, "Synthetic", 2000, "Station, with a comma", 7.0, strike slip, 10.0, 10.0, 400.0, 0.1, 1.0, {h1}, {h2} , {v}   
  
 -- Scaled Spectra used in Search & Scaling --  
Period (sec),Arithmetic Mean pSa (g)  
1.0,0.1  
"""


def synthetic(rng, seconds=10.0, dt=0.01):
    t = np.arange(0.0, seconds, dt)
    acc = np.zeros_like(t)
    for f in rng.uniform(0.3, 8.0, 24):
        acc += rng.normal() * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi)) / math.sqrt(f)
    return acc * np.sin(math.pi * t / seconds) ** 2, dt


def write_at2(path: Path, acc, dt, title, style="west2"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["PEER NGA STRONG MOTION DATABASE RECORD (SYNTHETIC STAND-IN, NOT A RECORD)", title, "ACCELERATION TIME SERIES IN UNITS OF G",
            f"NPTS=  {len(acc)}, DT=   {dt:.4f} SEC," if style == "west2" else f"{len(acc):6d}    {dt:.4f}    NPTS, DT"]
    rows += ["  ".join(f"{v: .7E}" for v in acc[i:i + 5]) for i in range(0, len(acc), 5)]
    path.write_text("\n".join(rows) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=kl.HERE / "selftest_work", type=Path)
    ap.add_argument("--keep", action="store_true", help="keep the work folder")
    a = ap.parse_args()
    if a.work.exists():
        shutil.rmtree(a.work)
    one, two = a.work / "at2_one_folder", a.work / "at2_other_folders"
    rng = np.random.default_rng(1)
    p = kl.load_problem()["1"]
    pool, k = p["pool_rsn"], p["index_t_star"]
    old_names = kl.names_2005()
    endings = [("000", "090", "-UP"), ("-E", "-N", "-V"), ("NS", "EW", "UD"), ("270", "360", "DWN")]
    for i, (rsn, row) in enumerate(zip(pool, p["pool_ln_sa_unscaled"])):
        (h1, dt), (h2, _), (v, _) = synthetic(rng), synthetic(rng), synthetic(rng)
        factor = math.exp(row[k]) / kl.rotd50(h1, dt, h2, dt, [p["periods"][k]])[0]  # the database's ordinate at T*
        h1, h2, v = factor * h1, factor * h2, 0.5 * factor * v
        e = endings[i % len(endings)]
        title = f"Synthetic stand-in for RSN {rsn}"
        layout = i % 5
        if layout <= 2:  # PEER's names, all in one folder
            for acc, end in zip((h1, h2, v), e):
                write_at2(one / f"RSN{rsn}_SYNTH_STA{end}.AT2", acc, dt, title)
        elif layout == 3:  # one folder per record, as PEER delivers a single record
            names = [f"RSN{rsn}_SYNTH_STA{end}.AT2" for end in e]
            for acc, name in zip((h1, h2, v), names):
                write_at2(two / "by_record" / str(rsn) / name, acc, dt, title)
            (two / "by_record" / str(rsn) / "_SearchResults.csv").write_text(PEER_CSV.format(rsn=rsn, h1=names[0], h2=names[1], v=names[2]))
        elif rsn in old_names and i % 2:  # the 2005 database as PEER kept it: EVENT/FILE.AT2, no record number anywhere
            for acc, name in zip((h1, h2), old_names[rsn]):
                write_at2(two / "database_2005_by_event" / name, acc, dt, title, style="2005")
            write_at2(two / "database_2005_by_event" / (old_names[rsn][0][:-7] + "-UP.AT2"), v, dt, title, style="2005")
        elif rsn in old_names:  # the 2005 database as on the TRG G-Drive: NGA0006/IMPVALL_I-ELC180.AT2
            for acc, name in zip((h1, h2), old_names[rsn]):
                write_at2(two / "database_2005" / f"NGA{rsn:04d}" / name.replace("/", "_"), acc, dt, title, style="2005")
            write_at2(two / "database_2005" / f"NGA{rsn:04d}" / (old_names[rsn][0][:-7].replace("/", "_") + "-UP.AT2"), v, dt, title, style="2005")
        else:  # a folder named after the record, files without the record number
            for acc, end in zip((h1, h2, v), e):
                write_at2(two / "database_2005" / f"NGA{rsn:04d}" / f"SYNTH_STA{end}.AT2", acc, dt, title, style="2005")
        if i % 40 == 0:  # the same files a second time, in another folder
            for acc, end in zip((h1, h2, v), e):
                write_at2(two / "copies" / f"RSN{rsn}_SYNTH_STA{end}.AT2", acc, dt, title)
        if i % 40 == 5:  # files of both databases for one record: those of NGA-West2 are to be used
            for acc, end in zip((h1, h2, v), e):
                write_at2(two / "database_2005" / f"NGA{rsn:04d}" / f"SYNTH_STA{end}.AT2", 1.5 * acc, dt, title, style="2005")
            for acc, name in zip((h1, h2), old_names.get(rsn, ())):
                write_at2(two / "database_2005_by_event" / name, 1.5 * acc, dt, title, style="2005")
    # two zip files as PEER delivers them: PEER's names and its _SearchResults.csv at the top, the files nowhere else
    import zipfile
    in_one = sorted({int(f.name.split("_")[0][3:]) for f in one.glob("RSN*.AT2")})
    for part, name in ((in_one[0::7], "PEERNGARecords_Unscaled.zip"), (in_one[3::7], "PEERNGARecords_Unscaled (1).zip")):
        with zipfile.ZipFile(two / name, "w", zipfile.ZIP_DEFLATED) as zf:
            for rsn in part:
                files = sorted(one.glob(f"RSN{rsn}_*.AT2"))
                e = endings[pool.index(rsn) % len(endings)]
                names = [f"RSN{rsn}_SYNTH_STA{end}.AT2" for end in e]
                for f in files:
                    zf.write(f, f.name)
                    f.unlink()
                zf.writestr(f"_SearchResults_{rsn}.csv", PEER_CSV.format(rsn=rsn, h1=names[0], h2=names[1], v=names[2]))
    if kl.UNZIPPED.exists():
        shutil.rmtree(kl.UNZIPPED)
    py = sys.executable
    folders = [str(one), str(two)]
    steps = ([py, "0_check_records.py", "--at2", *folders, "--out", str(a.work / "out"), "--cases", "1"],
             [py, "1_make_packages.py", "--at2", *folders, "--out", str(a.work / "runs"), "--cases", "1", "--strengths", "4"],
             [py, "2_run_packages.py", "--runs", str(a.work / "runs"), "--jobs", "1"],
             [py, "3_summarize.py", "--runs", str(a.work / "runs"), "--out", str(a.work / "out")])
    for cmd in steps:
        print("$", " ".join(cmd[1:]), flush=True)
        code = subprocess.call(cmd, cwd=kl.HERE)
        # step 0 says "not ready" here, rightly: made-up motions match the database at T* only
        if code != 0 and cmd[1] != "0_check_records.py":
            print(f"FAILED at {cmd[1]} (exit {code})")
            return 1
    check = list(csv.DictReader(open(a.work / "out" / "record_check_Tstar1s.csv")))
    at_t_star = [float(r["sa_file_over_database_1s"]) for r in check if r["sa_file_over_database_1s"]]
    found_all = len(check) == len(pool) and all(r["files"] == "found" for r in check) and len(at_t_star) == len(pool)
    matched = found_all and max(abs(q - 1.0) for q in at_t_star) < 0.002
    need = ["response_table.csv", "story_drifts_Tstar1s.csv", "suite_stats.csv", "summary_by_method.csv", "summary.md", "table_structure.tex", "fig_structure.pdf",
            "records_to_get_Tstar1s.txt"]
    missing = [n for n in need if not (a.work / "out" / n).exists()]
    rows = sum(1 for _ in open(a.work / "out" / "response_table.csv")) - 1
    suites = sum(1 for _ in open(a.work / "out" / "suite_stats.csv")) - 1
    print(f"records found: {sum(r['files'] == 'found' for r in check)} of {len(pool)}; spectra at T* equal to the database's: {'yes' if matched else 'NO'}; "
          f"response rows: {rows} (expected {2 * len(pool)}); suite rows: {suites} (expected {2 * 200}); missing outputs: {missing or 'none'}")
    ok = not missing and rows == 2 * len(pool) and suites == 400 and found_all and matched
    print("SELF-TEST PASSED (mechanics only; the numbers are from made-up motions)" if ok else "SELF-TEST FAILED")
    if ok and not a.keep:
        shutil.rmtree(a.work)
        shutil.rmtree(kl.UNZIPPED, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
