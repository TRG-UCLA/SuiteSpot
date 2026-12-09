"""Step 1. Make the run packages: one per building and strength, holding the building and every candidate record found.

    python 1_make_packages.py --at2 FOLDER [FOLDER ...] [--cases 1] [--out runs]

The candidate records of a conditional-spectrum problem each have one scale factor (the one that brings the
record to the target at T*), whatever suite they are in. So every candidate is analyzed once per building and
strength, both horizontal components, and step 3 then reads any stored suite from that table of responses.
The records that appear in a stored suite must all be there (251 of the 368 candidates at T* = 1 s); the other
candidates are analyzed if they are found and only add to the reference fit of step 3.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import kitlib as kl
from srmm import runpackage, shear_building


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--at2", required=True, type=Path, nargs="+", help="folder(s) holding the PEER .AT2 files (searched with their subfolders)")
    ap.add_argument("--out", default=kl.HERE / "runs", type=Path)
    ap.add_argument("--cases", nargs="+", default=["1"], choices=sorted(kl.BUILDINGS), help="conditioning periods T* to prepare")
    ap.add_argument("--strengths", nargs="+", type=float, default=list(kl.STRENGTH_REDUCTIONS), help="R = (target median Sa at T*) / (yield coefficient)")
    ap.add_argument("--allow-missing", action="store_true", help="make the packages even if records of the stored suites are not in the folder")
    a = ap.parse_args()

    problem = kl.load_problem()
    found, problems = kl.find_horizontals(kl.with_unzipped(a.at2, report=print))
    print(f"{len(found)} records with two horizontal files were found under {', '.join(str(f) for f in a.at2)}.")
    status = 0
    for case in a.cases:
        p, b = problem[case], kl.BUILDINGS[case]
        scale = dict(zip(p["pool_rsn"], p["pool_scale"]))
        needed = kl.suite_records(case)
        missing = [r for r in p["pool_rsn"] if r not in found]
        missing_needed = [r for r in missing if r in needed]
        if missing:
            lines = [f"{r} ({'in a stored suite' if r in needed else 'other candidate'}): {problems.get(r, 'no file named RSN' + str(r) + '_*.AT2 and no folder named after the record')}" for r in missing]
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"missing_records_Tstar{case}s.txt").write_text("\n".join(lines) + "\n")
            print(f"T* = {case} s: {len(missing_needed)} of the {len(needed)} records of the stored suites and {len(missing) - len(missing_needed)} of the "
                  f"{len(p['pool_rsn']) - len(needed)} other candidates are missing; see {a.out / ('missing_records_Tstar' + case + 's.txt')}")
            if missing_needed and not a.allow_missing:
                print("  no package was made; get the missing records of the stored suites (0_check_records.py lists them for PEER) or add --allow-missing.")
                status = 1
                continue
        motions = []
        for r in p["pool_rsn"]:
            if r not in found:
                continue
            for k, f in enumerate(found[r], 1):
                acc, dt = kl.read_at2(f)
                motions.append(runpackage.motion(f"RSN{r}-H{k}", acc, dt, scale_factor=scale[r], source={"rsn": r, "component": k, "file": f.name, "database": "PEER NGA-West2" if kl.is_west2(f) else "PEER NGA, 2005"}))
        for r_value in a.strengths:
            cy = p["sa_target_t_star_g"] / r_value
            params = shear_building.from_period(b["stories"], kl.STORY_HEIGHT_M, kl.FLOOR_MASS_T, b["t_star"], cy, hardening=kl.HARDENING,
                                                damping_ratio=kl.DAMPING_RATIO, name=f"{b['label']}, R = {r_value:g}")
            params["example"] = {"case": case, "strength_reduction": r_value, "yield_coefficient": cy, "target_sa_t_star_g": p["sa_target_t_star_g"]}
            folder = a.out / kl.package_name(case, r_value)
            runpackage.write(str(folder), shear_building.model_source(params), {"kind": params["kind"], "parameters": params}, motions,
                             id=kl.package_name(case, r_value), title=f"{b['label']}, R = {r_value:g}: {len(motions)} motions")
            print(f"wrote {folder}: {len(motions)} motions, yield coefficient {cy:.3f}")
    return status


if __name__ == "__main__":
    sys.exit(main())
