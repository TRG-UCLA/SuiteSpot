"""Conditional-spectrum selection for several conditioning periods in one batched call
(needs `pip install pygmm`)."""
from pathlib import Path

import numpy as np

import gmselect

HERE = Path(__file__).resolve().parent
db = gmselect.GroundMotionDatabase.from_folder(HERE / "NGA-West2")
mag, rjb = db.metadata["magnitude"], db.metadata["rjb"]
screen = (mag >= 6) & (mag <= 8.2) & (rjb <= 50)

problems = []
for t_star in [0.2, 0.5, 1.0, 2.0, 3.0]:
    cs = gmselect.bssa14_conditional_spectrum(np.logspace(-1, 1, 30), t_star, 2.0, mag=7.0, dist_jb=10.0, v_s30=400.0)
    k = int(np.argmin(abs(cs.components[0].periods - t_star)))
    p = gmselect.problem_from_database(db, cs, n_select=30, band_sigma=None, max_per_event=3,
                                   scale_min=1e-3, record_mask=screen)
    problems.append(gmselect.with_conditional_scaling(p, "H", k))

results = gmselect.optimize_batch(problems, seed=0)
for p, r in zip(problems, results):
    rep = gmselect.evaluate(p, r.records, r.log_scales)
    print(f"objective {rep['objective']:.4f}  feasible {rep['feasible']}")
print(f"{len(problems)} suites in {results[0].seconds:.2f} s")
