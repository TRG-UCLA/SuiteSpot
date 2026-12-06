from pathlib import Path

import numpy as np
import pytest

from suitespot.objective import check_constraints, evaluate, objective
from suitespot.optimizers import (
    _g,
    _suite_value,
    build_pool,
    make_consts,
    optimize,
    optimize_batch,
)
from suitespot.problem import Component, SelectionProblem, TargetSet, nearest_correlation
from suitespot.targets import conditional_spectrum, with_conditional_scaling

ROOT = Path(__file__).resolve().parents[1]


def synthetic_problem(n_select=8, seed=0, band=2.5, n_rec=400, n_ev=40, cap=3):
    rng = np.random.default_rng(seed)
    periods = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
    mu_h = np.log([0.8, 1.0, 0.7, 0.4, 0.2, 0.08])
    mu_v = mu_h - 0.5
    sd = np.full(6, 0.5)
    ts = TargetSet.independent(
        [Component("H", periods, mu_h, sd, 1.0), Component("V", periods, mu_v, sd, 3.0)]
    )
    shape = rng.normal(0, 0.6, (n_rec, 12))
    level = rng.normal(0, 1.0, (n_rec, 1))
    x = np.concatenate([mu_h, mu_v])[None, :] + shape + level
    return SelectionProblem(
        targets=ts,
        x=x,
        valid=rng.uniform(size=n_rec) > 0.05,
        eqid=rng.integers(0, n_ev, n_rec),
        n_select=n_select,
        max_per_event=cap,
        band_sigma=band,
    )


def brute_objective(problem, records, c):
    y = problem.x[records] + np.asarray(c)[:, None] * problem.targets.alpha[None, :]
    lam = problem.targets.coordinate_weights
    m, s = y.mean(0), y.std(0, ddof=1)
    total = 0.0
    for d in range(y.shape[1]):
        total += lam[d] * (
            problem.weight_mean * (m[d] - problem.targets.mean[d]) ** 2
            + problem.weight_std * (s[d] - problem.targets.std[d]) ** 2
        )
    return total


def test_objective_matches_brute_force():
    p = synthetic_problem()
    rng = np.random.default_rng(1)
    rec = rng.choice(np.flatnonzero(p.valid), 8, replace=False)
    c = rng.uniform(-1, 1, 8)
    assert objective(p, rec, c) == pytest.approx(brute_objective(p, rec, c), rel=1e-12)


def test_constraint_report_flags_each_violation():
    p = synthetic_problem()
    good = np.flatnonzero(p.valid)
    rep = check_constraints(p, [good[0], good[0], good[1]], [0, 0, 0])
    assert not rep.unique
    bad = np.flatnonzero(~p.valid)[:1]
    assert not check_constraints(p, np.r_[bad, good[:2]], [0, 0, 0]).valid_records
    ev = p.eqid[good[0]]
    same = np.flatnonzero((p.eqid == ev) & p.valid)[: p.max_per_event + 1]
    if len(same) > p.max_per_event:
        assert not check_constraints(p, same, np.zeros(len(same))).event_cap
    assert not check_constraints(p, good[:2], [10.0, 0.0]).scale_bounds


def test_incremental_moments_match_full_evaluation():
    p = synthetic_problem(band=None)
    pool = build_pool(p)
    k = make_consts(p, pool)
    sel = np.arange(8)
    c = np.linspace(-0.3, 0.3, 8).astype(np.float32)
    y = np.asarray(k.x)[sel] + c[:, None] * np.asarray(k.alpha)[None, :]
    b1 = y[1:].sum(0)
    b2 = (y[1:] ** 2).sum(0)
    g = float(_g(k, y[0], b1, b2, np.float32(8)))
    assert g == pytest.approx(float(_suite_value(k, sel, c)), rel=1e-4)
    f64 = objective(p, pool.records[sel], c)
    assert g == pytest.approx(f64, rel=1e-4)


@pytest.mark.parametrize("method", ["greedy", "coordinate", "anneal"])
def test_methods_return_feasible_suites(method):
    p = synthetic_problem()
    kw = dict(n_chains=8, chain_batch=4, anneal_sweeps=3) if method == "anneal" else {}
    grid = np.linspace(0.1, 5.0, 50) if method == "greedy" else None
    res = optimize(p, method, seed=3, scale_grid=grid, **kw)
    rep = check_constraints(p, res.records, res.log_scales)
    assert rep.feasible, rep
    assert len(res.records) == p.n_select


@pytest.mark.parametrize("method", ["multistart", "steepest", "nonsense"])
def test_unknown_method_names_are_rejected(method):
    with pytest.raises(ValueError, match="Unknown method"):
        optimize(synthetic_problem(), method)


def test_zero_annealing_sweeps_is_multistart_descent():
    p = synthetic_problem()
    res = optimize(p, "anneal", seed=4, n_chains=8, chain_batch=4, anneal_sweeps=0)
    assert check_constraints(p, res.records, res.log_scales).feasible
    single = optimize(p, "coordinate", seed=4)
    # chain 0 starts from the same assigned suite as the single run, so the best chain is no worse
    assert objective(p, res.records, res.log_scales) <= objective(p, single.records, single.log_scales) + 1e-6


def test_search_improves_on_its_starting_suite():
    p = synthetic_problem(n_select=12)
    start = optimize(p, "coordinate", seed=2, max_sweeps=0)
    done = optimize(p, "coordinate", seed=2)
    assert objective(p, done.records, done.log_scales) <= objective(p, start.records, start.log_scales) + 1e-9


def test_batch_matches_individual_runs():
    probs = [synthetic_problem(seed=s) for s in range(3)]
    batch = optimize_batch(probs, seed=0)
    for p, b in zip(probs, batch):
        single = optimize(p, "coordinate", seed=0)
        assert objective(p, b.records, b.log_scales) == pytest.approx(
            objective(p, single.records, single.log_scales), rel=1e-4
        )


def test_max_feasible_suite_counts_event_cap():
    p = synthetic_problem(band=None, cap=1)
    expected = len(np.unique(p.eqid[p.valid]))
    assert p.max_feasible_suite_size() == expected


def test_conditional_scaling_hits_target_at_t_star():
    periods = np.array([0.1, 0.3, 1.0, 3.0])
    rho = np.exp(-np.abs(np.log(periods[:, None] / periods[None, :])))
    ts = conditional_spectrum(periods, np.log([0.5, 0.6, 0.3, 0.1]), np.full(4, 0.6), rho, 2, 1.5)
    assert ts.std[2] == pytest.approx(0.0, abs=1e-9)
    rng = np.random.default_rng(0)
    p = SelectionProblem(ts, rng.normal(-1, 0.8, (200, 4)), np.ones(200, bool), np.arange(200), 10, band_sigma=None, scale_min=1e-3)
    p = with_conditional_scaling(p, "H", 2)
    res = optimize(p, "coordinate", seed=0)
    y = p.x[res.records, 2] + res.log_scales
    assert np.allclose(y, ts.mean[2], atol=1e-5)


def test_nearest_correlation_repairs_negative_eigenvalue():
    c = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.9], [0.2, 0.9, 1.0]])
    fixed, min_eig = nearest_correlation(c)
    assert min_eig < 0
    assert np.linalg.eigvalsh(fixed).min() > -1e-10
    assert np.allclose(np.diag(fixed), 1.0)


def test_three_components_with_unscaled_and_squared_ims():
    """K = 3: a spectrum (alpha = 1), an Arias-like IM (alpha = 2) and a
    duration-like IM (alpha = 0) are matched together."""
    rng = np.random.default_rng(5)
    periods = np.array([0.2, 1.0, 3.0])
    comps = [
        Component("Sa", periods, np.log([0.6, 0.3, 0.05]), np.full(3, 0.5), 1.0, 1.0),
        Component("AI", np.array([0.0]), np.log([1.0]), np.array([0.8]), 1.0, 2.0),
        Component("D595", np.array([0.0]), np.log([12.0]), np.array([0.4]), 1.0, 0.0),
    ]
    ts = TargetSet.independent(comps)
    assert ts.alpha.tolist() == [1, 1, 1, 2, 0]
    n_rec = 500
    x = np.concatenate(
        [rng.normal(np.log([0.3, 0.15, 0.02]), 0.7, (n_rec, 3)),
         rng.normal(-1.0, 1.0, (n_rec, 1)),
         rng.normal(np.log(12.0), 0.5, (n_rec, 1))], axis=1)
    p = SelectionProblem(ts, x, np.ones(n_rec, bool), rng.integers(0, 80, n_rec), 15, band_sigma=3.0)
    res = optimize(p, "coordinate", seed=0)
    assert check_constraints(p, res.records, res.log_scales).feasible
    y = p.x[res.records] + res.log_scales[:, None] * ts.alpha[None, :]
    # The duration coordinate must be unchanged by scaling.
    assert np.allclose(y[:, 4], p.x[res.records, 4])
    start = optimize(p, "coordinate", seed=0, max_sweeps=0)
    assert objective(p, res.records, res.log_scales) < objective(p, start.records, start.log_scales)


def test_negative_event_ids_are_one_capped_group():
    p = synthetic_problem(band=None, cap=2)
    eq = p.eqid.copy()
    eq[:10] = -999
    from dataclasses import replace

    p = replace(p, eqid=eq, valid=np.ones(len(eq), bool))
    rep = check_constraints(p, np.arange(3), np.zeros(3))
    assert not rep.event_cap
    res = optimize(p, "coordinate", seed=0)
    assert check_constraints(p, res.records, res.log_scales).event_cap


def _scale_polish_gain(p, records, c):
    """Relative objective decrease a float64 bounded quasi-Newton polish of the
    scale factors alone (records fixed) still finds."""
    from scipy.optimize import minimize

    lo, hi = p.feasible_shift_interval()
    bounds = list(zip(lo[records], hi[records]))
    f0 = objective(p, records, c)
    res = minimize(lambda cc: objective(p, records, cc), np.asarray(c, float), method="L-BFGS-B", bounds=bounds)
    return (f0 - res.fun) / f0


@pytest.mark.parametrize("band", [None, 2.5])
def test_coordinate_descent_converges_to_jointly_optimal_scales(band):
    p = synthetic_problem(n_select=20, band=band, n_rec=1500, n_ev=150)
    res = optimize(p, "coordinate", seed=0, max_sweeps=200)
    assert res.iterations < 50
    assert _scale_polish_gain(p, res.records, res.log_scales) < 1e-4


def test_batch_accepts_different_numbers_of_coordinates():
    p1 = synthetic_problem(seed=0)
    p2 = synthetic_problem(seed=1)
    keep = np.r_[0:5, 6:11]  # drop one period from each component
    t = p2.targets
    comps = [
        Component("H", t.components[0].periods[:5], t.mean[:5], t.std[:5], 1.0),
        Component("V", t.components[1].periods[:5], t.mean[6:11], t.std[6:11], 3.0),
    ]
    p2 = SelectionProblem(
        targets=TargetSet.independent(comps), x=p2.x[:, keep], valid=p2.valid, eqid=p2.eqid,
        n_select=p2.n_select, max_per_event=p2.max_per_event, band_sigma=p2.band_sigma,
    )
    batch = optimize_batch([p1, p2], seed=0)
    for p, b in zip((p1, p2), batch):
        single = optimize(p, "coordinate", seed=0)
        assert check_constraints(p, b.records, b.log_scales).feasible
        assert objective(p, b.records, b.log_scales) == pytest.approx(
            objective(p, single.records, single.log_scales), rel=1e-4
        )


@pytest.mark.parametrize("seed", [28, 36])
def test_grid_greedy_keeps_band_feasible_records_inside_the_band(seed):
    # Grid scale values a hair outside a record's interval used to pass when
    # the soft penalty was smaller than the objective gain.
    p = synthetic_problem(n_select=10, seed=seed, band=1.5)
    res = optimize(p, "greedy", seed=seed, scale_grid=np.linspace(0.1, 5.0, 50), init="sample-sequential")
    assert check_constraints(p, res.records, res.log_scales).feasible


# --------------------------------------------------------------------------
# Correlation term
# --------------------------------------------------------------------------


def correlated_problem(weight_corr=0.0, n_select=10, seed=0, n_rec=500):
    """One component of 8 periods with exponentially decaying target correlation,
    records drawn with a weaker correlation so the term has something to fix."""
    rng = np.random.default_rng(seed)
    periods = np.geomspace(0.1, 4.0, 8)
    lag = np.abs(np.log(periods)[:, None] - np.log(periods)[None, :])
    corr = np.exp(-lag / 1.5)
    mu, sd = np.log(np.geomspace(1.0, 0.05, 8)), np.full(8, 0.6)
    weak = np.exp(-lag / 0.4)
    x = mu + 0.9 * rng.multivariate_normal(np.zeros(8), weak * 0.6**2, n_rec) + rng.normal(0, 0.5, (n_rec, 1))
    return SelectionProblem(
        targets=TargetSet((Component("H", periods, mu, sd),), corr), x=x, valid=np.ones(n_rec, bool),
        eqid=np.arange(n_rec), n_select=n_select, max_per_event=n_rec, band_sigma=None, weight_corr=weight_corr,
    )


def brute_correlation_term(problem, records, c):
    t = problem.targets
    y = problem.x[records] + np.asarray(c)[:, None] * t.alpha[None, :]
    u = (y - t.mean) / t.std
    live = np.flatnonzero(t.std > 1e-4)
    terms = []
    for a in range(len(live)):
        for b in range(a + 1, len(live)):
            d, e = live[a], live[b]
            rho = t.correlation[d, e]
            sgn = -1.0 if rho < 0 else 1.0
            target = np.sqrt(2 + 2 * abs(rho))
            terms.append(target**2 * (np.std(u[:, d] + sgn * u[:, e], ddof=1) - target) ** 2)
    return problem.weight_corr * np.mean(terms)


def test_correlation_term_matches_brute_force():
    from suitespot.objective import objective_terms

    p = correlated_problem(weight_corr=0.7)
    rng = np.random.default_rng(3)
    rec = rng.choice(p.n_records, 10, replace=False)
    c = rng.uniform(-0.5, 0.5, 10)
    terms = objective_terms(p, rec, c)
    assert terms["corr_term"] == pytest.approx(brute_correlation_term(p, rec, c), rel=1e-12)
    assert terms["objective"] == pytest.approx(brute_objective(p, rec, c), rel=1e-12)
    assert terms["search_objective"] == pytest.approx(terms["objective"] + terms["corr_term"], rel=1e-12)


def test_correlation_term_is_close_to_squared_correlation_error():
    """With the suite's standard deviations equal to the target, the term is
    the mean squared correlation error to second order."""
    from suitespot.objective import pair_spread_mismatch

    p = correlated_problem(weight_corr=1.0)
    t = p.targets
    rng = np.random.default_rng(0)
    y = rng.multivariate_normal(t.mean, 0.9 * t.covariance + 0.1 * np.diag(t.std**2), 4000)
    y = t.mean + (y - y.mean(0)) / y.std(0, ddof=1) * t.std  # exact means and standard deviations
    rho_hat = np.corrcoef(y.T)
    iu = np.triu_indices(8, 1)
    mse = np.mean((rho_hat[iu] - t.correlation[iu]) ** 2)
    assert pair_spread_mismatch(p, y) == pytest.approx(mse, rel=0.05)


def test_correlation_term_vanishes_for_moment_exact_suite():
    from suitespot.objective import objective_terms

    p = correlated_problem(weight_corr=1.0)
    t = p.targets
    rng = np.random.default_rng(1)
    z = rng.standard_normal((40, 8))
    z -= z.mean(0)
    z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T)).T)  # sample covariance = identity
    y = t.mean + z @ np.linalg.cholesky(t.covariance).T
    q = SelectionProblem(targets=t, x=y, valid=np.ones(40, bool), eqid=np.arange(40), n_select=40,
                         max_per_event=40, band_sigma=None, weight_corr=1.0)
    terms = objective_terms(q, np.arange(40), np.zeros(40))
    assert terms["objective"] < 1e-20
    assert terms["corr_term"] < 1e-20


def test_zero_correlation_weight_adds_no_coordinates():
    p0 = correlated_problem(weight_corr=0.0)
    p1 = correlated_problem(weight_corr=1.0)
    pool = build_pool(p0)
    assert make_consts(p0, pool).x.shape[1] == 8
    assert make_consts(p1, pool).x.shape[1] == 8 + 28


def test_kernel_value_includes_correlation_term():
    from suitespot.objective import objective_terms

    p = correlated_problem(weight_corr=2.0)
    pool = build_pool(p)
    k = make_consts(p, pool)
    sel = np.arange(10)
    c = np.linspace(-0.3, 0.3, 10).astype(np.float32)
    y = np.asarray(k.x)[sel] + c[:, None] * np.asarray(k.alpha)[None, :]
    g = float(_g(k, y[0], y[1:].sum(0), (y[1:] ** 2).sum(0), np.float32(10)))
    assert g == pytest.approx(float(_suite_value(k, sel, c)), rel=1e-4)
    terms = objective_terms(p, pool.records[sel], c)
    assert terms["corr_term"] > 0.1 * terms["objective"]
    assert g == pytest.approx(terms["search_objective"], rel=1e-4)


def test_correlation_weight_lowers_correlation_error():
    from suitespot.objective import quality_metrics

    errs = {0.0: [], 3.0: []}
    for w in errs:
        p = correlated_problem(weight_corr=w)
        for seed in range(3):
            r = optimize(p, "anneal", seed=seed, n_chains=16, anneal_sweeps=10)
            errs[w].append(quality_metrics(p, r.records, r.log_scales)["correlation_rmse"])
    assert np.median(errs[3.0]) < 0.8 * np.median(errs[0.0])


def test_batch_supports_correlation_term():
    p1 = correlated_problem(weight_corr=1.0, seed=0)
    p2 = correlated_problem(weight_corr=1.0, seed=1)
    from suitespot.objective import objective_terms

    batch = optimize_batch([p1, p2], seed=0)
    for p, b in zip((p1, p2), batch):
        single = optimize(p, "coordinate", seed=0)
        assert objective_terms(p, b.records, b.log_scales)["search_objective"] == pytest.approx(
            objective_terms(p, single.records, single.log_scales)["search_objective"], rel=1e-3
        )
