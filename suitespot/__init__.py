"""SuiteSpot: GPU-accelerated, constraint-aware selection of ground-motion records
for multiple target spectra.

Typical use::

    db = suitespot.GroundMotionDatabase.from_folder("NGA-West2")
    targets = suitespot.TargetSet.from_files("InputSpectra_Horizontal.txt", "InputSpectra_Vertical.txt")
    problem = suitespot.problem_from_database(db, targets, n_select=50)
    result = suitespot.optimize(problem, method="anneal")
    report = suitespot.evaluate(problem, result.records, result.log_scales)
"""

from .data import GroundMotionDatabase, read_target_file
from .devices import DeviceChoice, available_devices, select_device
from .io import selection_table, write_selection_csv
from .objective import check_constraints, evaluate, objective, quality_metrics
from .optimizers import OptimizeResult, build_pool, optimize, optimize_batch
from .problem import Component, SelectionProblem, TargetSet, nearest_correlation, problem_from_database
from .targets import bssa14_conditional_spectrum, conditional_spectrum, with_conditional_scaling

__version__ = "1.0.0"

__all__ = [
    "Component",
    "GroundMotionDatabase",
    "DeviceChoice",
    "OptimizeResult",
    "SelectionProblem",
    "TargetSet",
    "build_pool",
    "bssa14_conditional_spectrum",
    "check_constraints",
    "conditional_spectrum",
    "available_devices",
    "evaluate",
    "nearest_correlation",
    "objective",
    "optimize",
    "optimize_batch",
    "problem_from_database",
    "quality_metrics",
    "read_target_file",
    "select_device",
    "selection_table",
    "with_conditional_scaling",
    "write_selection_csv",
]
