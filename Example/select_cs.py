"""Conditional-spectrum selection for several conditioning periods in one batched call
(needs `pip install pygmm`)."""
from pathlib import Path

import numpy as np

import suitespot

HERE = Path(__file__).resolve().parent
db = suitespot.GroundMotionDatabase.from_folder(HERE / "NGA-West2")
mag, rjb = db.metadata["magnitude"], db.metadata["rjb"]
screen = (mag >= 6) & (mag <= 8.2) & (rjb <= 50)

# Target periods on the database grid (0.1 to 10 s), so that every coordinate reads its own column;
# each T* below is a database period.
periods = db.periods[(db.periods >= 0.1) & (db.periods <= 10)]
problems = []
for t_star in [0.2, 0.5, 1.0, 2.0, 3.0]:
    cs = suitespot.bssa14_conditional_spectrum(periods, t_star, 2.0, mag=7.0, dist_jb=10.0, v_s30=400.0)
    k = int(np.argmin(abs(cs.components[0].periods - t_star)))
    p = suitespot.problem_from_database(db, cs, n_select=30, band_sigma=None, max_per_event=3,
                                   scale_min=1e-3, record_mask=screen)
    problems.append(suitespot.with_conditional_scaling(p, "H", k))

results = suitespot.optimize_batch(problems, seed=0)
for p, r in zip(problems, results):
    rep = suitespot.evaluate(p, r.records, r.log_scales)
    print(f"objective {rep['objective']:.4f}  feasible {rep['feasible']}")
print(f"{len(problems)} suites in {results[0].seconds:.2f} s")
