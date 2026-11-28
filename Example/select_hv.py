"""Select 50 records matching horizontal and vertical target spectra."""
from pathlib import Path

import gmselect

HERE = Path(__file__).resolve().parent
db = gmselect.GroundMotionDatabase.from_folder(HERE / "NGA-West2")
targets = gmselect.TargetSet.from_files(HERE / "Inputs" / "InputSpectra_Horizontal.txt",
                                    HERE / "Inputs" / "InputSpectra_Vertical.txt")
problem = gmselect.problem_from_database(db, targets, n_select=50, band_sigma=1.9, max_per_event=5)
print("candidate records:", int(problem.band_feasible_records().sum()),
      "| largest feasible suite:", problem.max_feasible_suite_size())

for method in ["greedy", "coordinate", "anneal"]:
    res = gmselect.optimize(problem, method=method, seed=0)
    rep = gmselect.evaluate(problem, res.records, res.log_scales)
    print(f"{method:10s} objective {rep['objective']:.4f}  feasible {rep['feasible']}  {res.seconds:.2f} s")
gmselect.write_selection_csv(HERE / "Outputs" / "suite_hv_n50.csv", db, res)
