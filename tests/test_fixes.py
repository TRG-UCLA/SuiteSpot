"""Pool size, invalid records, feasibility helpers, warnings and small input/output cases."""
from dataclasses import replace

import jax
import numpy as np
import pytest

import suitespot
from suitespot.optimizers import _random_suite, build_pool, make_consts, optimize, optimize_batch
from suitespot.problem import SelectionProblem
from suitespot.targets import conditional_spectrum, with_conditional_scaling

from test_data import _write_folder
from test_optimizers import synthetic_problem


# ---- candidate pool

def test_pool_keeps_every_candidate_by_default():
    p = synthetic_problem(band=None, n_rec=9000)
    pool = build_pool(p)
    assert len(pool.records) == int(p.valid.sum()) > 8192


def test_pool_cap_warns_and_recounts_the_largest_suite():
    p = synthetic_problem(n_rec=2000, n_ev=400, cap=1)
    full = build_pool(p)
    with pytest.warns(RuntimeWarning, match="candidate pool was cut"):
        cut = build_pool(p, max_pool=50)
    assert len(cut.records) == 50
    assert np.array_equal(cut.records, full.records[:50])
    kept_events = len(np.unique(p.eqid[cut.records[cut.band_feasible]]))
    assert cut.max_suite == kept_events < full.max_suite


def test_optimize_and_batch_pass_the_pool_cap_on():
    p = synthetic_problem(n_rec=600)
    with pytest.warns(RuntimeWarning, match="candidate pool was cut"):
        assert optimize(p, "coordinate", max_pool=120).pool_size == 120
    with pytest.warns(RuntimeWarning, match="candidate pool was cut"):
        assert optimize_batch([p], max_pool=120)[0].pool_size == 120


def test_random_start_takes_band_feasible_records_first():
    # A band so narrow that the feasible records cannot fill the suite: the pool
    # then also holds records outside the band.
    for band in np.arange(0.5, 2.5, 0.05):
        p = synthetic_problem(n_select=40, band=float(band), cap=100)
        pool = build_pool(p)
        feasible = int(pool.band_feasible.sum())
        if 5 <= feasible < p.n_select:
            break
    else:
        pytest.fail("no band gives a partly feasible pool")
    k = make_consts(p, pool)
    for seed in range(5):
        sel, _ = _random_suite(k, jax.random.PRNGKey(seed), p.n_select, pool.n_events)
        assert set(np.flatnonzero(pool.band_feasible)) <= set(np.asarray(sel).tolist())


# ---- records with missing values

def test_missing_or_nonpositive_values_make_a_record_invalid():
    rng = np.random.default_rng(0)
    h = rng.uniform(0.05, 1.0, (8, 3))
    h[1, 0], h[2, 1], h[3, 2] = 0.0, -999.0, np.nan
    arias = np.full(8, 2.5e7)   # a large scalar IM must not be clipped
    arias[4] = 0.0
    db = suitespot.GroundMotionDatabase.from_arrays([0.1, 1.0, 2.0], {"H": h}, np.arange(8), scalars={"Ia": arias})
    ts = suitespot.TargetSet.independent([
        suitespot.Component("H", np.array([0.1, 1.0, 2.0]), np.log([0.3, 0.2, 0.1]), np.full(3, 0.5), 1.0),
        suitespot.Component("Ia", np.array([0.0]), np.log([1e7]), np.array([0.8]), 1.0, alpha=2.0),
    ])
    p = suitespot.problem_from_database(db, ts, n_select=2, band_sigma=None, require_vs30=False)
    assert p.valid.tolist() == [True, False, False, False, False, True, True, True]
    assert np.all(np.isfinite(p.x))
    assert np.allclose(p.x[0, :3], np.log(h[0]))
    assert p.x[0, 3] == pytest.approx(np.log(2.5e7))
    assert not set(optimize(p, "coordinate").records) & {1, 2, 3, 4}


# ---- fixed scale factors

def conditional_target():
    periods = np.array([0.1, 0.3, 1.0, 3.0])
    rho = np.exp(-np.abs(np.log(periods[:, None] / periods[None, :])))
    return conditional_spectrum(periods, np.log([0.5, 0.6, 0.3, 0.1]), np.full(4, 0.6), rho, 2, 1.5)


def test_conditional_scaling_with_a_band_keeps_the_records_inside_it():
    ts = conditional_target()
    assert ts.std[2] == pytest.approx(0.0, abs=1e-9)   # the band has no width at the conditioning period
    rng = np.random.default_rng(0)
    x = ts.mean[None, :] + rng.normal(0, 0.5, (400, 4))
    p = SelectionProblem(ts, x, np.ones(400, bool), np.arange(400), 10, band_sigma=2.0, scale_min=1e-3, scale_max=1e3)
    p = with_conditional_scaling(p, "H", 2)
    lo, hi = p.feasible_shift_interval()
    y = p.x + p.fixed_log_scale[:, None]
    band_lo, band_hi = p.band
    others = [0, 1, 3]
    inside = np.all((y[:, others] >= band_lo[others]) & (y[:, others] <= band_hi[others]), axis=1)
    assert np.array_equal(lo <= hi, inside)
    assert 10 < inside.sum() < 400
    res = optimize(p, "coordinate")
    assert inside[res.records].all()


def test_scale_grid_is_rejected_when_scales_are_fixed():
    p = with_conditional_scaling(synthetic_problem(band=None), "H", 3)
    with pytest.raises(ValueError, match="scale_grid"):
        optimize(p, "greedy", scale_grid=np.linspace(0.1, 5, 50))
    with pytest.raises(ValueError, match="scale_grid"):
        optimize(replace(synthetic_problem(band=None), is_scaled=False), "greedy", scale_grid=np.linspace(0.1, 5, 50))


# ---- feasibility helpers and warnings

def test_smallest_feasible_band_is_the_threshold():
    p = synthetic_problem(n_select=30, band=1.0)
    band = p.smallest_feasible_band(tol=0.01)
    assert replace(p, band_sigma=band).max_feasible_suite_size() >= 30
    assert replace(p, band_sigma=band - 0.02).max_feasible_suite_size() < 30


def test_smallest_feasible_band_is_none_when_no_band_is_enough():
    p = synthetic_problem(n_select=30, n_rec=200, n_ev=5, cap=2)   # at most 10 records
    assert p.smallest_feasible_band() is None


def narrow_problem():
    """A band that admits some records, but fewer than the suite needs."""
    for band in np.arange(0.5, 2.5, 0.05):
        p = synthetic_problem(n_select=12, band=float(band))
        if 0 < p.max_feasible_suite_size() < 12:
            return p
    pytest.fail("no band gives a partly feasible problem")


def test_optimize_warns_when_no_feasible_suite_exists():
    with pytest.warns(RuntimeWarning, match="No suite of 12 records"):
        optimize(narrow_problem(), "coordinate")


def test_batch_warns_when_no_feasible_suite_exists():
    with pytest.warns(RuntimeWarning, match="No suite of 12 records"):
        optimize_batch([narrow_problem()])


def test_batch_of_nothing_is_empty():
    assert optimize_batch([]) == []


def test_batch_runs_on_a_named_device():
    p = synthetic_problem()
    res = optimize_batch([p, synthetic_problem(seed=1)], device="cpu")
    assert len(res) == 2 and len(res[0].records) == p.n_select


# ---- input, output, plots

def test_cache_is_rebuilt_when_a_source_file_changes(tmp_path):
    folder = _write_folder(tmp_path)
    first = suitespot.GroundMotionDatabase.from_folder(folder)
    np.load(folder / ".suitespot_cache.npz")["record_ids"]   # readable without pickle
    np.savetxt(folder / "RotD50.txt", 2.0 * first.spectra["H"], fmt="%.9e")
    second = suitespot.GroundMotionDatabase.from_folder(folder)
    assert np.allclose(second.spectra["H"], 2.0 * first.spectra["H"])
    third = suitespot.GroundMotionDatabase.from_folder(folder)
    assert np.array_equal(third.spectra["H"], second.spectra["H"])
    assert third.record_ids.tolist() == first.record_ids.tolist()


def test_selection_file_of_an_empty_selection_is_empty(tmp_path):
    db = suitespot.GroundMotionDatabase.from_folder(_write_folder(tmp_path), cache=False)
    empty = suitespot.OptimizeResult(
        records=np.zeros(0, np.int64), log_scales=np.zeros(0), method="coordinate", seconds=0.0, iterations=0,
        pool_size=0, max_feasible_suite=0,
    )
    path = suitespot.io.write_selection_csv(tmp_path / "out" / "none.csv", db, empty)
    assert path.read_text() == ""


def test_moment_error_plot_shades_every_other_component():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from suitespot.plotting import plot_moment_errors

    p = synthetic_problem()   # two components with six periods each
    res = optimize(p, "coordinate")
    ax = plot_moment_errors(p, res.records, res.log_scales)
    shades = [patch.get_facecolor() for patch in ax.patches]
    assert len(shades) == 2 and shades[0] != shades[1]


def test_conditional_spectrum_takes_a_region():
    pytest.importorskip("pygmm")
    periods = np.array([0.1, 0.5, 1.0, 2.0])
    kw = dict(mag=7.0, dist_jb=10.0, v_s30=400.0)
    default = suitespot.targets.bssa14_conditional_spectrum(periods, 1.0, 1.5, **kw)
    same = suitespot.targets.bssa14_conditional_spectrum(periods, 1.0, 1.5, region="california", **kw)
    other = suitespot.targets.bssa14_conditional_spectrum(periods, 1.0, 1.5, region="japan", **kw)
    assert np.allclose(default.mean, same.mean)
    assert not np.allclose(default.mean, other.mean)


# ---- final polish of 'anneal'

def test_polish_stops_when_no_move_lowers_the_objective():
    """The final polish accepts a move on the objective of the new suite, so it stops at a local optimum
    after a few moves.  It used to accept on a predicted change, whose rounding noise could pass for an
    improvement until the limit of 10 n iterations (seen on the CPU for the H+V problem at 150 records)."""
    p = synthetic_problem(n_select=60, n_rec=600, n_ev=60, band=None)
    for seed in range(3):
        res = optimize(p, "anneal", seed=seed, n_chains=8, anneal_sweeps=2)
        assert res.info["polish_iterations"] < 10 * p.n_select


def test_polish_does_not_raise_the_objective():
    p = synthetic_problem(n_select=40, n_rec=500, n_ev=50, band=None)
    kw = dict(seed=0, n_chains=8, anneal_sweeps=2)
    polished = optimize(p, "anneal", **kw)
    plain = optimize(p, "anneal", polish=False, **kw)
    value = lambda r: suitespot.objective(p, r.records, r.log_scales)
    assert value(polished) <= value(plain) * (1 + 1e-6)


def test_anneal_reports_the_sweeps_of_every_chain():
    p = synthetic_problem(n_select=10, band=None)
    res = optimize(p, "anneal", seed=0, n_chains=8, anneal_sweeps=2, max_sweeps=50)
    sweeps = res.info["chain_sweeps"]
    assert sweeps.shape == res.info["chain_objectives"].shape == (8,)
    assert sweeps.min() >= 1 and sweeps.max() <= 50


# ---- review of 2026-12-02: extended pool, scale lists, period matching, input checks

def _partly_feasible(n_select=40, n_rec=120, cap=100):
    """A band so narrow that the band-feasible records cannot fill the suite, in a database
    with few records outside the band, so that the pool is extended by almost all of them."""
    for band in np.arange(0.5, 2.5, 0.05):
        p = synthetic_problem(n_select=n_select, band=float(band), cap=cap, n_rec=n_rec)
        pool = build_pool(p)
        if 5 <= int(pool.band_feasible.sum()) < p.n_select:
            return p, pool
    pytest.fail("no band gives a partly feasible pool")


def test_extended_pool_holds_each_record_once():
    p, pool = _partly_feasible()
    assert len(np.unique(pool.records)) == len(pool.records)


@pytest.mark.parametrize("method", ["coordinate", "anneal"])
def test_suite_never_repeats_a_record(method):
    p, _ = _partly_feasible()
    with pytest.warns(RuntimeWarning, match="band"):
        r = optimize(p, method, seed=0, n_chains=8, anneal_sweeps=2)
    assert len(np.unique(r.records)) == len(r.records) == p.n_select


def test_event_cap_that_cannot_be_met_raises():
    p = synthetic_problem(n_select=12, band=None, n_rec=200, n_ev=3, cap=3)   # at most 9 records
    with pytest.raises(ValueError, match="event cap"):
        optimize(p, "coordinate")
    with pytest.raises(ValueError, match="event cap"):
        optimize_batch([p])


@pytest.mark.parametrize("method", ["greedy", "coordinate"])
def test_scale_list_is_respected(method):
    p = synthetic_problem(n_select=8, band=None)
    grid = np.array([0.5, 1.0, 2.0])
    r = optimize(p, method, seed=0, scale_grid=grid)
    sf = np.exp(np.asarray(r.log_scales, float))
    assert np.all(np.min(np.abs(sf[:, None] - grid[None, :]), axis=1) < 1e-4)


def test_scale_list_with_anneal_raises():
    p = synthetic_problem(n_select=8, band=None)
    with pytest.raises(ValueError, match="scale_grid"):
        optimize(p, "anneal", scale_grid=[0.5, 1.0, 2.0])


def test_scale_list_outside_the_limits_is_dropped():
    p = synthetic_problem(n_select=8, band=None)          # scale limits 0.1 to 5
    with pytest.warns(UserWarning, match="outside"):
        r = optimize(p, "coordinate", seed=0, scale_grid=[0.5, 1.0, 8.0])
    assert np.all(np.exp(r.log_scales) <= 5.0 + 1e-6)
    with pytest.raises(ValueError, match="positive"):
        optimize(p, "coordinate", scale_grid=[0.0, 1.0])


def test_unknown_method_or_init_raises_before_any_work():
    p = synthetic_problem(n_select=8, band=None)
    with pytest.raises(ValueError, match="method"):
        optimize(p, "steepest")
    with pytest.raises(ValueError, match="init"):
        optimize(p, "coordinate", init="sample_optimal")


def test_chain_count_rounding_is_reported():
    p = synthetic_problem(n_select=8, band=None)
    with pytest.warns(UserWarning, match="n_chains"):
        r = optimize(p, "anneal", seed=0, n_chains=20, chain_batch=16, anneal_sweeps=1)
    assert r.info["chain_objectives"].shape == (16,)


def _db_and_target(target_periods):
    db_periods = np.array([0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 2.2, 3.0])
    rng = np.random.default_rng(0)
    db = suitespot.GroundMotionDatabase.from_arrays(db_periods, {"H": rng.uniform(0.05, 1.0, (30, 8))}, np.arange(30))
    t = np.asarray(target_periods, float)
    comp = suitespot.Component("H", t, np.log(np.full(t.size, 0.2)), np.full(t.size, 0.5), 1.0)
    return db, suitespot.TargetSet.independent([comp])


def test_two_target_periods_on_one_database_period_raise():
    db, ts = _db_and_target([0.2, 1.0, 2.0, 2.0434])
    with pytest.raises(ValueError, match="share a database period"):
        suitespot.problem_from_database(db, ts, n_select=5, band_sigma=None, require_vs30=False)


def test_target_period_off_the_database_grid_warns():
    db, ts = _db_and_target([0.2, 1.0, 2.5])
    with pytest.warns(UserWarning, match="not on the database grid"):
        suitespot.problem_from_database(db, ts, n_select=5, band_sigma=None, require_vs30=False)
