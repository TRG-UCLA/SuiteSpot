"""Target construction helpers: conditional spectra and conditional scaling."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .problem import Component, SelectionProblem, TargetSet


def conditional_spectrum(
    periods: np.ndarray,
    ln_median: np.ndarray,
    ln_std: np.ndarray,
    correlation: np.ndarray,
    t_star_index: int,
    epsilon: float,
    name: str = "H",
) -> TargetSet:
    """Conditional spectrum (Baker 2011) from GMPE moments and a correlation model.

    Mean    mu(T) + rho(T, T*) * eps * sigma(T)
    Cov     Sigma - Sigma[:, T*] Sigma[T*, :] / sigma(T*)^2
    """
    periods = np.asarray(periods, dtype=np.float64)
    mu = np.asarray(ln_median, dtype=np.float64)
    sd = np.asarray(ln_std, dtype=np.float64)
    rho = np.asarray(correlation, dtype=np.float64)
    r = rho[:, t_star_index]
    mean = mu + r * epsilon * sd
    cov = rho * np.outer(sd, sd)
    cov_c = cov - np.outer(cov[:, t_star_index], cov[t_star_index, :]) / cov[t_star_index, t_star_index]
    std_c = np.sqrt(np.clip(np.diag(cov_c), 0.0, None))
    safe = np.where(std_c > 1e-12, std_c, 1.0)
    corr_c = cov_c / np.outer(safe, safe)
    corr_c[np.diag_indices_from(corr_c)] = 1.0
    # The conditioning period has zero variance; give it unit self-correlation
    # and zero cross-correlation so the matrix stays well defined.
    corr_c[t_star_index, :] = 0.0
    corr_c[:, t_star_index] = 0.0
    corr_c[t_star_index, t_star_index] = 1.0
    comp = Component(name, periods, mean, std_c, 1.0, 1.0)
    return TargetSet((comp,), corr_c)


def bssa14_conditional_spectrum(
    periods,
    t_star: float,
    epsilon: float,
    *,
    mag: float,
    dist_jb: float,
    v_s30: float,
    mechanism: str = "SS",
    region: str = "california",
) -> TargetSet:
    """Conditional spectrum from BSSA14 and Baker & Jayaram (2008) correlations.
    ``region`` is the regional adjustment of BSSA14, as named by ``pygmm``.

    Requires the optional ``pygmm`` package.
    """
    import pygmm
    from pygmm import baker_jayaram_2008 as bj08

    periods = np.asarray(periods, dtype=np.float64)
    if not np.any(np.isclose(periods, t_star)):
        periods = np.sort(np.append(periods, t_star))
    k = int(np.argmin(np.abs(periods - t_star)))
    scen = pygmm.Scenario(mag=mag, dist_jb=dist_jb, v_s30=v_s30, mechanism=mechanism, region=region)
    model = pygmm.BooreStewartSeyhanAtkinson2014(scen)
    ln_med = np.log(model.interp_spec_accels(periods))
    ln_sd = model.interp_ln_stds(periods)
    rho = np.array([bj08.calc_correls(periods, float(a)) for a in periods])
    return conditional_spectrum(periods, ln_med, ln_sd, rho, k, epsilon)


def with_conditional_scaling(problem: SelectionProblem, component: str, t_star_index: int) -> SelectionProblem:
    """Fix each record's scale so its ``component`` value at ``t_star_index``
    equals the target mean there (the usual conditional-spectrum scaling)."""
    sl = problem.targets.slices[component]
    d = sl.start + t_star_index
    alpha = problem.targets.alpha[d]
    shift = (problem.targets.mean[d] - problem.x[:, d]) / alpha
    return replace(problem, fixed_log_scale=shift)
