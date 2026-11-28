"""Suite-level objective and constraint check, in float64 NumPy.

This is the single yardstick every optimiser is scored with.  For a suite of
records ``r_1..r_n`` with log-scale shifts ``c_1..c_n`` the scaled log IMs are
``y_i = x[r_i] + alpha * c_i`` and

    f = sum_d  lambda_d * ( w_mu * (mean_d(y) - mu_d)^2 + w_sigma * (std_d(y) - sigma_d)^2 )

with the sample standard deviation (ddof = 1), ``lambda_d`` the component
weight of coordinate ``d``, and ``(w_mu, w_sigma)`` the mean and
standard-deviation weights (pass other weights to ``objective_terms``).

With ``problem.weight_corr > 0`` the searches minimise ``f + f_rho``, where
``f_rho`` (:func:`correlation_term`) penalises the mismatch of the suite's
inter-coordinate correlations; ``f`` alone stays the reported objective.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis, skew

from .problem import MIN_TARGET_STD, SelectionProblem


def scaled_suite(problem: SelectionProblem, records, log_scales) -> np.ndarray:
    records = np.asarray(records, dtype=np.int64)
    c = np.asarray(log_scales, dtype=np.float64).reshape(-1, 1)
    return problem.x[records].astype(np.float64) + c * problem.targets.alpha[None, :]


def pair_spread_mismatch(problem: SelectionProblem, y: np.ndarray) -> float:
    """Unweighted correlation mismatch of scaled log IMs ``y`` (n, D):

        (1 / |P|) * sum_{(d, e) in P} sd_de^2 * (std(u_d + sign_de * u_e) - sd_de)^2

    over the pairs of :meth:`TargetSet.correlation_pairs`.  When the suite's
    standard deviations match the target, each term is close to
    ``(rho_hat_de - rho_de)^2``, so the value is close to the mean squared
    correlation error."""
    t = problem.targets
    d, e, sign, sd = t.correlation_pairs()
    if len(d) == 0:
        return 0.0
    u = (y - t.mean[None, :]) / np.where(t.std > 0, t.std, 1.0)[None, :]
    s = (u[:, d] + sign[None, :] * u[:, e]).std(0, ddof=1)
    return float(np.mean(sd**2 * (s - sd) ** 2))


def correlation_term(problem: SelectionProblem, records, log_scales) -> float:
    """``f_rho = weight_corr * pair_spread_mismatch``; 0 when the weight is 0."""
    if problem.weight_corr == 0:
        return 0.0
    return problem.weight_corr * pair_spread_mismatch(problem, scaled_suite(problem, records, log_scales))


def objective_terms(problem: SelectionProblem, records, log_scales, weights=None) -> dict[str, float]:
    y = scaled_suite(problem, records, log_scales)
    w_mu, w_sd = weights if weights is not None else (problem.weight_mean, problem.weight_std)
    lam = problem.targets.coordinate_weights
    mu, sd = problem.targets.mean, problem.targets.std
    m = y.mean(0)
    s = y.std(0, ddof=1)
    mean_term = float(np.sum(lam * w_mu * (m - mu) ** 2))
    std_term = float(np.sum(lam * w_sd * (s - sd) ** 2))
    corr_term = problem.weight_corr * pair_spread_mismatch(problem, y) if problem.weight_corr else 0.0
    return {"objective": mean_term + std_term, "mean_term": mean_term, "std_term": std_term,
            "corr_term": corr_term, "search_objective": mean_term + std_term + corr_term}


def objective(problem: SelectionProblem, records, log_scales) -> float:
    return objective_terms(problem, records, log_scales)["objective"]


@dataclass(frozen=True)
class ConstraintReport:
    unique: bool
    valid_records: bool
    event_cap: bool
    scale_bounds: bool
    band_violating_records: int
    band_violating_coordinates: int
    max_records_per_event: int

    @property
    def feasible(self) -> bool:
        return (
            self.unique
            and self.valid_records
            and self.event_cap
            and self.scale_bounds
            and self.band_violating_records == 0
        )


def check_constraints(problem: SelectionProblem, records, log_scales, tol: float = 1e-6) -> ConstraintReport:
    records = np.asarray(records, dtype=np.int64)
    c = np.asarray(log_scales, dtype=np.float64)
    lo_c, hi_c = problem.log_scale_bounds
    y = scaled_suite(problem, records, c)
    lo, hi = problem.band
    outside = (y < lo[None, :] - tol) | (y > hi[None, :] + tol)
    _, counts = np.unique(problem.eqid[records], return_counts=True)
    return ConstraintReport(
        unique=len(np.unique(records)) == len(records),
        valid_records=bool(np.all(problem.valid[records])),
        event_cap=bool(counts.max() <= problem.max_per_event),
        scale_bounds=bool(np.all((c >= lo_c - tol) & (c <= hi_c + tol))),
        band_violating_records=int(outside.any(1).sum()),
        band_violating_coordinates=int(outside.sum()),
        max_records_per_event=int(counts.max()),
    )


def quality_metrics(problem: SelectionProblem, records, log_scales) -> dict[str, float]:
    """Diagnostics, including ones no optimiser here targets directly
    (covariance, correlation and distribution shape)."""
    y = scaled_suite(problem, records, log_scales)
    t = problem.targets
    out: dict[str, float] = {}
    for comp in t.components:
        sl = t.slices[comp.name]
        out[f"mean_rmse_{comp.name}"] = float(np.sqrt(np.mean((y[:, sl].mean(0) - comp.mean_log) ** 2)))
        out[f"std_rmse_{comp.name}"] = float(
            np.sqrt(np.mean((y[:, sl].std(0, ddof=1) - comp.std_log) ** 2))
        )
    # Cross-coordinate and shape diagnostics use only coordinates with a target
    # spread: at a conditioning period every scaled record has the target value,
    # so the suite's spread there is round-off and its correlations are noise.
    live = t.std > MIN_TARGET_STD
    y, mean_t, std_t = y[:, live], t.mean[live], t.std[live]
    corr_t = t.correlation[np.ix_(live, live)]
    cov_s = np.cov(y.T)
    cov_t = corr_t * np.outer(std_t, std_t)
    out["covariance_rmse"] = float(np.sqrt(np.mean((cov_s - cov_t) ** 2)))
    sd_s = np.sqrt(np.clip(np.diag(cov_s), 1e-300, None))
    corr_s = cov_s / np.outer(sd_s, sd_s)
    iu = np.triu_indices(corr_t.shape[0], 1)
    out["correlation_rmse"] = float(np.sqrt(np.mean((corr_s[iu] - corr_t[iu]) ** 2)))
    z = (y - mean_t[None, :]) / std_t[None, :]
    out["mean_abs_skewness"] = float(np.mean(np.abs(skew(z, axis=0))))
    out["mean_abs_excess_kurtosis"] = float(np.mean(np.abs(kurtosis(z, axis=0))))
    # Kolmogorov-Smirnov distance of each coordinate to the target normal (log space).
    from scipy.stats import norm

    n = y.shape[0]
    zs = np.sort(z, axis=0)
    cdf = norm.cdf(zs)
    ecdf_hi = np.arange(1, n + 1)[:, None] / n
    ecdf_lo = np.arange(0, n)[:, None] / n
    ks = np.maximum(np.abs(ecdf_hi - cdf), np.abs(cdf - ecdf_lo)).max(0)
    out["mean_ks_distance"] = float(np.mean(ks))
    scales = np.exp(np.asarray(log_scales, dtype=np.float64))
    out["scale_factor_median"] = float(np.median(scales))
    out["scale_factor_max"] = float(np.max(scales))
    out["n_events"] = int(len(np.unique(problem.eqid[np.asarray(records)])))
    return out


def evaluate(problem: SelectionProblem, records, log_scales) -> dict:
    terms = objective_terms(problem, records, log_scales)
    rep = check_constraints(problem, records, log_scales)
    return {
        **terms,
        "feasible": rep.feasible,
        "band_violating_records": rep.band_violating_records,
        "max_records_per_event": rep.max_records_per_event,
        **quality_metrics(problem, records, log_scales),
    }
