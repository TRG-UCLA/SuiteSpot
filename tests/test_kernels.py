"""Candidate scoring: the fixed-scale path, the golden-section refinement and scoring in blocks."""
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import suitespot.optimizers as opt
from suitespot.optimizers import _g, _record_scores, _score_chunk, _state_from, build_pool, make_consts, optimize, optimize_batch
from suitespot.targets import with_conditional_scaling

from test_optimizers import synthetic_problem


def conditional_problem(**kw):
    return with_conditional_scaling(synthetic_problem(band=None, **kw), "H", 3)


def base_suite(problem, n=8):
    """Constants, and the sums of a suite of n pool records with one slot freed."""
    pool = build_pool(problem)
    k = make_consts(problem, pool)
    sel = jnp.arange(n, dtype=jnp.int32)
    c = jnp.clip(jnp.zeros(n, jnp.float32), k.c_lo[sel], k.c_hi[sel])
    y, s1, s2, _, _ = _state_from(k, sel, c, pool.n_events)
    return k, s1 - y[0], s2 - y[0] * y[0], jnp.float32(n)


@pytest.mark.parametrize("method", ["greedy", "coordinate", "anneal"])
@pytest.mark.parametrize("scaled", [True, False])
def test_fixed_scale_path_returns_the_suite_of_the_general_path(monkeypatch, method, scaled):
    p = conditional_problem() if scaled else replace(synthetic_problem(band=None), is_scaled=False)
    kw = dict(seed=3, n_chains=8, chain_batch=8, anneal_sweeps=4)
    fast = optimize(p, method, **kw)
    monkeypatch.setattr(opt, "_has_fixed_scales", lambda problem: False)
    general = optimize(p, method, **kw)
    assert np.array_equal(fast.records, general.records)
    assert np.allclose(fast.log_scales, general.log_scales, atol=1e-6)


def test_fixed_scale_path_scores_each_record_at_its_only_shift():
    p = conditional_problem()
    k, b1, b2, n = base_suite(p)
    g, c = _record_scores(k, b1, b2, n, 24, 12, fixed_scales=True)
    assert np.array_equal(np.asarray(c), np.asarray(k.c_lo))
    expected = _g(k, k.x + k.c_lo[:, None] * k.alpha, b1, b2, n)
    assert np.allclose(np.asarray(g), np.asarray(expected), rtol=1e-6)


def test_batch_uses_the_fixed_scale_path_only_when_every_problem_has_fixed_scales(monkeypatch):
    seen = []
    kernel = opt._cd_batch_kernel
    monkeypatch.setattr(opt, "_cd_batch_kernel", lambda *a, **kw: (seen.append(kw["fixed_scales"]), kernel(*a, **kw))[1])
    optimize_batch([conditional_problem(seed=0), conditional_problem(seed=1)])
    optimize_batch([conditional_problem(seed=0), synthetic_problem(seed=1)])
    assert seen == [True, False]


def test_golden_section_finds_the_best_shift_of_every_record():
    p = synthetic_problem(band=None)
    k, b1, b2, n = base_suite(p)
    g, c = _record_scores(k, b1, b2, n, 24, 12)
    # Dense search over each record's interval.
    t = jnp.linspace(0.0, 1.0, 4001)
    cs = k.c_lo[:, None] + (k.c_hi - k.c_lo)[:, None] * t[None, :]
    dense = np.stack([np.asarray(_g(k, k.x[i] + cs[i][:, None] * k.alpha, b1, b2, n)).min() for i in range(0, k.x.shape[0], 7)])
    found = np.asarray(g)[::7]
    # Never worse than the coarse grid allows, and close to the dense minimum
    # (the objective can have several local minima in the shift).
    assert np.all(found <= dense * (1 + 2e-2) + 1e-6)
    assert np.median(np.abs(found - dense) / dense) < 1e-4
    assert np.all((np.asarray(c) >= np.asarray(k.c_lo) - 1e-6) & (np.asarray(c) <= np.asarray(k.c_hi) + 1e-6))


def test_golden_section_without_refinement_returns_the_grid_value():
    p = synthetic_problem(band=None)
    k, b1, b2, n = base_suite(p)
    g0, _ = _record_scores(k, b1, b2, n, 24, 0)
    g12, _ = _record_scores(k, b1, b2, n, 24, 12)
    assert np.all(np.asarray(g12) <= np.asarray(g0) + 1e-6)


@pytest.mark.parametrize("case", ["continuous", "grid", "fixed"])
def test_scoring_in_blocks_equals_scoring_at_once(case):
    p = conditional_problem() if case == "fixed" else synthetic_problem()
    k, b1, b2, n = base_suite(p)
    grid = jnp.log(jnp.linspace(0.2, 5.0, 25)) if case == "grid" else None
    kw = dict(scale_grid=grid, fixed_scales=case == "fixed")
    g, c = _record_scores(k, b1, b2, n, 24, 12, **kw)
    for chunk in (64, 100, k.x.shape[0] - 1):   # sizes that do not divide M: the last block overlaps the one before
        gb, cb = _record_scores(k, b1, b2, n, 24, 12, chunk=chunk, **kw)
        assert gb.shape == g.shape
        assert np.allclose(np.asarray(gb), np.asarray(g), rtol=1e-6, atol=1e-7)
        # Grid and fixed shifts are the same numbers.  A refined shift sits at a flat minimum, where
        # rounding can turn one golden-section comparison; the last interval is about 1e-3 wide.
        assert np.allclose(np.asarray(cb), np.asarray(c), atol=5e-3 if case == "continuous" else 1e-6)


@pytest.mark.parametrize("method", ["coordinate", "anneal"])
def test_search_in_blocks_returns_the_same_suite(method):
    p = synthetic_problem()
    kw = dict(seed=1, n_chains=8, chain_batch=8, anneal_sweeps=4)
    whole = optimize(p, method, score_chunk=0, **kw)
    blocks = optimize(p, method, score_chunk=97, **kw)
    assert np.array_equal(whole.records, blocks.records)
    assert np.allclose(whole.log_scales, blocks.log_scales, atol=1e-5)


@pytest.mark.parametrize("fixed", [True, False])
def test_batched_search_in_blocks_returns_the_same_suites(fixed):
    # The pool arrays carry a batch axis here, so each block is cut out of a batched array.
    make = conditional_problem if fixed else synthetic_problem
    probs = [make(seed=0), make(seed=1)]
    whole = optimize_batch(probs, seed=0, score_chunk=0)
    blocks = optimize_batch(probs, seed=0, score_chunk=97)
    for a, b in zip(whole, blocks):
        assert np.array_equal(a.records, b.records)
        # Blocks change the order of single-precision sums, and the objective is flat at its minimum, so the
        # shifts agree to about 1e-5 only (2.3e-5 on macOS with JAX 0.12.2).
        assert np.allclose(a.log_scales, b.log_scales, atol=1e-4)


def test_block_size_is_chosen_from_the_scoring_array():
    # The H+V example with the correlation term (561 records, 903 coordinates) fits at once.
    assert _score_chunk(None, 561, 903, 24, 16) == 0
    # The whole database with the correlation term does not.
    chunk = _score_chunk(None, 21538, 903, 24, 16)
    assert 64 <= chunk < 21538 and 16 * chunk * 24 * 903 <= opt.SCORE_ELEMENTS
    # An explicit value is used as given; 0 or a value above the pool turns blocks off.
    assert _score_chunk(500, 21538, 42, 24, 1) == 500
    assert _score_chunk(0, 21538, 903, 24, 16) == 0
    assert _score_chunk(30000, 21538, 42, 24, 1) == 0
