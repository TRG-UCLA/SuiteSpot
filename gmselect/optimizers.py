"""GPU optimisers for the suite-level selection problem.

All methods work on a reduced *candidate pool*: the valid records that can be
scaled into the target band at every coordinate (or, when the band cannot be
met by ``n_select`` records, the least-violating records with a soft penalty).

The classical greedy (Jayaram et al. 2011; Baker and Lee 2018; Shokrabadi
et al. 2022) is block-coordinate descent: each step frees one slot of the suite
and refills it with the best (record, scale) given the other ``n - 1``
records, for a fixed number of passes on a grid of scale factors.  This
module applies that step to any stack of K components, profiles the scale
factor out continuously, and offers three searches built on it:

``greedy``      the fixed-pass rule itself (``n_passes`` sweeps).
``coordinate``  sweeps to convergence (no fixed pass count).
``anneal``      many independent chains of annealed Gibbs sampling over slots
                (heat-bath moves at a falling temperature), each finished by
                coordinate descent; the best chain is polished by the best
                single swap over all slots until none improves.

After the pool is built, greedy and coordinate descent run as one compiled (``jax.jit``)
program; annealed Gibbs sampling runs as two (the chains, then the polish).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np

from .problem import SelectionProblem

BIG = 1.0e30
VAR_FLOOR = 1.0e-12  # keeps sqrt differentiable where a coordinate has no spread


# --------------------------------------------------------------------------
# Pool construction (host side)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Pool:
    records: np.ndarray       # (M,) database row of each pool entry
    x: np.ndarray             # (M, D) log IMs centred on the target mean
    c_lo: np.ndarray          # (M,) search interval for the log-scale shift
    c_hi: np.ndarray
    event: np.ndarray         # (M,) compact event index 0..E-1
    n_events: int
    band_feasible: np.ndarray  # (M,) bool
    max_suite: int            # largest suite meeting band and event cap


def build_pool(problem: SelectionProblem, extra_factor: float = 3.0, max_pool: int | None = None) -> Pool:
    """Candidate records of a problem: every valid record that some admissible
    shift puts inside the band.  When these cannot fill the suite, the valid
    records closest to the band are added.  ``max_pool`` keeps only the first
    ``max_pool`` candidates in database order, with a warning; by default all
    are kept."""
    lo, hi = problem.feasible_shift_interval()
    feas = (lo <= hi) & problem.valid
    c_lo_b, c_hi_b = problem.log_scale_bounds
    max_suite = problem.max_feasible_suite_size()
    rows = np.flatnonzero(feas)
    if max_suite < problem.n_select:
        # Not enough band-feasible records: add the least-violating valid
        # records so the soft penalty can choose among them.
        viol = _min_violation(problem)
        order = np.argsort(np.where(problem.valid & ~feas, viol, np.inf), kind="stable")
        need = int(max(extra_factor * problem.n_select * 5, 256))
        extra = order[:need]
        # Only records outside the band: the band-feasible ones are already in ``rows``.
        extra = extra[np.isfinite(viol[extra]) & problem.valid[extra] & ~feas[extra]]
        rows = np.concatenate([rows, extra])
    if max_pool is not None and len(rows) > max_pool:
        import warnings

        warnings.warn(
            f"The candidate pool was cut from {len(rows)} to {max_pool} records (max_pool): "
            "the search will not see the others.",
            RuntimeWarning,
            stacklevel=3,
        )
        rows = rows[:max_pool]
        kept = rows[feas[rows]]
        counts = np.unique(problem.eqid[kept], return_counts=True)[1] if len(kept) else np.zeros(0, int)
        max_suite = int(np.minimum(counts, problem.max_per_event).sum())
    # Shrink feasible intervals slightly so float32 rounding cannot step
    # outside the band.
    shrink = np.minimum(1e-4, 0.25 * np.maximum(hi[rows] - lo[rows], 0.0))
    c_lo = np.where(feas[rows], lo[rows] + shrink, c_lo_b)
    c_hi = np.where(feas[rows], hi[rows] - shrink, c_hi_b)
    if problem.fixed_log_scale is not None:
        f = np.asarray(problem.fixed_log_scale, dtype=np.float64)[rows]
        c_lo = f
        c_hi = f
    if not problem.is_scaled:
        c_lo = np.zeros_like(c_lo)
        c_hi = np.zeros_like(c_hi)
    ev_unique, ev_idx = np.unique(problem.eqid[rows], return_inverse=True)
    return Pool(
        records=rows.astype(np.int64),
        x=(problem.x[rows] - problem.targets.mean[None, :]).astype(np.float32),
        c_lo=c_lo.astype(np.float32),
        c_hi=c_hi.astype(np.float32),
        event=ev_idx.astype(np.int32),
        n_events=int(len(ev_unique)),
        band_feasible=feas[rows],
        max_suite=max_suite,
    )


def _min_violation(problem: SelectionProblem, n_grid: int = 64) -> np.ndarray:
    lo_b, hi_b = problem.band
    c_lo, c_hi = problem.log_scale_bounds
    if problem.fixed_log_scale is not None:
        y = problem.x + np.asarray(problem.fixed_log_scale)[:, None] * problem.targets.alpha[None, :]
        v = (np.maximum(lo_b - y, 0) ** 2 + np.maximum(y - hi_b, 0) ** 2).sum(1)
        f = np.asarray(problem.fixed_log_scale)
        return np.where((f >= c_lo) & (f <= c_hi), v, np.inf)
    cs = np.linspace(c_lo, c_hi, n_grid) if problem.is_scaled else np.zeros(1)
    a = problem.targets.alpha
    best = np.full(problem.n_records, np.inf)
    for c in cs:
        y = problem.x + c * a[None, :]
        v = (np.maximum(lo_b - y, 0) ** 2 + np.maximum(y - hi_b, 0) ** 2).sum(1)
        best = np.minimum(best, v)
    return best


# --------------------------------------------------------------------------
# Device kernels
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Consts:
    """Device arrays shared by every kernel (a pytree)."""

    x: jnp.ndarray
    c_lo: jnp.ndarray
    c_hi: jnp.ndarray
    event: jnp.ndarray
    alpha: jnp.ndarray
    sd: jnp.ndarray
    lam_mu: jnp.ndarray
    lam_sd: jnp.ndarray
    band_lo: jnp.ndarray
    band_hi: jnp.ndarray
    rho: jnp.ndarray
    cap: jnp.ndarray
    ok: jnp.ndarray
    hard: jnp.ndarray  # band-feasible record: its band is a hard limit on grid scales


jax.tree_util.register_dataclass(
    Consts,
    data_fields=["x", "c_lo", "c_hi", "event", "alpha", "sd", "lam_mu", "lam_sd", "band_lo", "band_hi", "rho", "cap", "ok", "hard"],
    meta_fields=[],
)


def make_consts(
    problem: SelectionProblem,
    pool: Pool,
    rho: float = 1.0e6,
    pad_to: int | None = None,
    pad_dims: int | None = None,
) -> Consts:
    """Device constants.  ``problem.weight_corr > 0`` appends one virtual
    coordinate per pair of :meth:`TargetSet.correlation_pairs`, the sum (or
    difference) of the two standardized log IMs, with no mean weight and no
    band; matching their spread is the correlation term."""
    t = problem.targets
    lam = t.coordinate_weights
    lo, hi = problem.band
    mu = t.mean
    x = pool.x.astype(np.float64)
    alpha = t.alpha.astype(np.float64)
    sd = t.std.astype(np.float64)
    lam_mu = lam * problem.weight_mean
    lam_sd = lam * problem.weight_std
    b_lo = np.where(np.isfinite(lo), lo - mu, -1e6)
    b_hi = np.where(np.isfinite(hi), hi - mu, 1e6)
    if problem.weight_corr > 0:
        d, e, sign, sd_pair = t.correlation_pairs()
        n_pairs = len(d)
        if n_pairs:
            w = np.zeros((t.std.shape[0], n_pairs))
            cols = np.arange(n_pairs)
            w[d, cols] = 1.0 / t.std[d]
            w[e, cols] = sign / t.std[e]
            x = np.concatenate([x, pool.x.astype(np.float64) @ w], axis=1)
            alpha = np.concatenate([alpha, t.alpha @ w])
            sd = np.concatenate([sd, sd_pair])
            lam_mu = np.concatenate([lam_mu, np.zeros(n_pairs)])
            lam_sd = np.concatenate([lam_sd, problem.weight_corr * sd_pair**2 / n_pairs])
            b_lo = np.concatenate([b_lo, np.full(n_pairs, -1e6)])
            b_hi = np.concatenate([b_hi, np.full(n_pairs, 1e6)])
    if pad_dims is not None and pad_dims > x.shape[1]:
        # Zero-weight coordinates, so that target sets with different numbers
        # of coordinates can share one batched call.
        extra = pad_dims - x.shape[1]
        x = np.concatenate([x, np.zeros((x.shape[0], extra))], axis=1)
        alpha, sd = np.concatenate([alpha, np.zeros(extra)]), np.concatenate([sd, np.zeros(extra)])
        lam_mu, lam_sd = np.concatenate([lam_mu, np.zeros(extra)]), np.concatenate([lam_sd, np.zeros(extra)])
        b_lo, b_hi = np.concatenate([b_lo, np.full(extra, -1e6)]), np.concatenate([b_hi, np.full(extra, 1e6)])
    m = x.shape[0]
    ok = np.ones(m, bool)
    hard = np.asarray(pool.band_feasible, bool)
    c_lo, c_hi, event = pool.c_lo, pool.c_hi, pool.event
    if pad_to is not None and pad_to > m:
        pad = pad_to - m
        x = np.concatenate([x, np.zeros((pad, x.shape[1]))])
        c_lo = np.concatenate([c_lo, np.zeros(pad, np.float32)])
        c_hi = np.concatenate([c_hi, np.zeros(pad, np.float32)])
        event = np.concatenate([event, np.zeros(pad, np.int32)])
        ok = np.concatenate([ok, np.zeros(pad, bool)])
        hard = np.concatenate([hard, np.zeros(pad, bool)])
    f32 = lambda a: jnp.asarray(np.asarray(a, dtype=np.float32))
    return Consts(
        x=f32(x),
        c_lo=f32(c_lo),
        c_hi=f32(c_hi),
        event=jnp.asarray(np.asarray(event, np.int32)),
        alpha=f32(alpha),
        sd=f32(sd),
        lam_mu=f32(lam_mu),
        lam_sd=f32(lam_sd),
        band_lo=f32(b_lo),
        band_hi=f32(b_hi),
        rho=jnp.float32(rho),
        cap=jnp.int32(problem.max_per_event),
        ok=jnp.asarray(ok),
        hard=jnp.asarray(hard),
    )


def _g(k: Consts, y, s1, s2, n):
    """Objective of (base suite with sums s1, s2) + one record y; y (..., D)."""
    m = (s1 + y) / n
    var = ((s2 + y * y) / n - m * m) * (n / (n - 1.0))
    s = jnp.sqrt(jnp.maximum(var, VAR_FLOOR))
    f = jnp.sum(k.lam_mu * m * m + k.lam_sd * (s - k.sd) ** 2, axis=-1)
    viol = jnp.maximum(k.band_lo - y, 0.0) + jnp.maximum(y - k.band_hi, 0.0)
    return f + k.rho * jnp.sum(viol * viol, axis=-1)


def _suite_value(k: Consts, sel, c):
    y = k.x[sel] + c[:, None] * k.alpha[None, :]
    n = sel.shape[0]
    s1 = jnp.sum(y, 0)
    s2 = jnp.sum(y * y, 0)
    m = s1 / n
    var = (s2 / n - m * m) * (n / (n - 1.0))
    s = jnp.sqrt(jnp.maximum(var, VAR_FLOOR))
    viol = jnp.maximum(k.band_lo - y, 0.0) + jnp.maximum(y - k.band_hi, 0.0)
    return jnp.sum(k.lam_mu * m * m + k.lam_sd * (s - k.sd) ** 2) + k.rho * jnp.sum(viol * viol)


def _record_scores(k: Consts, s1, s2, n, n_grid: int, n_golden: int, scale_grid=None, fixed_scales=False, chunk=0):
    """Best objective and log-shift for every pool record added to a base suite.
    With ``chunk`` > 0 the records are scored in blocks of at most that size, one
    after the other, so the working arrays hold at most ``chunk`` records at a time."""
    m = k.x.shape[0]
    if not chunk or m <= chunk:
        return _score_block(k, s1, s2, n, n_grid, n_golden, scale_grid, fixed_scales)
    n_blocks = -(-m // chunk)
    chunk = -(-m // n_blocks)  # blocks of equal size, at most the size asked for: almost no record is scored twice
    # Each block is cut out of the pool arrays when its turn comes (no padded copy of the pool).  The last
    # block starts at m - chunk, so it overlaps the one before it; only its new records are kept.
    starts = jnp.minimum(jnp.arange(n_blocks) * chunk, m - chunk)
    cut = lambda a, i: jax.lax.dynamic_slice_in_dim(a, i, chunk)

    def one(i):
        kb = replace(k, x=cut(k.x, i), c_lo=cut(k.c_lo, i), c_hi=cut(k.c_hi, i), hard=cut(k.hard, i))
        return _score_block(kb, s1, s2, n, n_grid, n_golden, scale_grid, fixed_scales)

    g, c = jax.lax.map(one, starts)
    overlap = n_blocks * chunk - m
    join = lambda a: jnp.concatenate([a[:-1].reshape(-1), a[-1, overlap:]])
    return join(g), join(c)


def _score_block(k: Consts, s1, s2, n, n_grid: int, n_golden: int, scale_grid=None, fixed_scales=False):
    if scale_grid is not None:
        # Discrete scale grid (classical setting): no refinement.  For a
        # band-feasible record, grid values that put any coordinate outside the
        # band are excluded outright (the soft penalty alone lets a point just
        # outside through when the violation is tiny).  Records of the
        # infeasible extension of the pool keep the soft penalty.
        cs = jnp.broadcast_to(scale_grid[None, :], (k.x.shape[0], scale_grid.shape[0]))
        y = k.x[:, None, :] + cs[..., None] * k.alpha
        out = jnp.any((y < k.band_lo) | (y > k.band_hi), axis=-1)
        g = jnp.where(k.hard[:, None] & out, BIG, _g(k, y, s1, s2, n))
        j = jnp.argmin(g, axis=1)
        idx = jnp.arange(k.x.shape[0])
        return g[idx, j], cs[idx, j]
    if fixed_scales:
        # Conditional scaling or no scaling: each record has one admissible shift.
        return _g(k, k.x + k.c_lo[:, None] * k.alpha, s1, s2, n), k.c_lo
    t = jnp.linspace(0.0, 1.0, n_grid)
    width = k.c_hi - k.c_lo
    cs = k.c_lo[:, None] + width[:, None] * t[None, :]
    y = k.x[:, None, :] + cs[..., None] * k.alpha
    g = _g(k, y, s1, s2, n)
    j = jnp.argmin(g, axis=1)
    step = width / max(n_grid - 1, 1)
    best_c = k.c_lo + step * j
    a = jnp.maximum(best_c - step, k.c_lo)
    b = jnp.minimum(best_c + step, k.c_hi)
    phi = 0.6180339887498949

    def f_of(c):
        return _g(k, k.x + c[:, None] * k.alpha, s1, s2, n)

    def shrink(a, b, c1, c2, f1, f2):
        left = f1 < f2
        return left, jnp.where(left, a, c1), jnp.where(left, c2, b)

    def body(_, state):
        # One new evaluation per step: the interior point that stays inside the
        # shrunk interval keeps its value.
        a, b, c1, c2, f1, f2 = state
        left, a, b = shrink(a, b, c1, c2, f1, f2)
        c_new = jnp.where(left, b - phi * (b - a), a + phi * (b - a))
        f_new = f_of(c_new)
        return (
            a, b,
            jnp.where(left, c_new, c2), jnp.where(left, c1, c_new),
            jnp.where(left, f_new, f2), jnp.where(left, f1, f_new),
        )

    if n_golden > 0:
        c1 = b - phi * (b - a)
        c2 = a + phi * (b - a)
        state = jax.lax.fori_loop(0, n_golden - 1, body, (a, b, c1, c2, f_of(c1), f_of(c2)))
        _, a, b = shrink(*state)
    c = 0.5 * (a + b)
    gc = f_of(c)
    g0 = g[jnp.arange(g.shape[0]), j]
    better = gc < g0
    return jnp.where(better, gc, g0), jnp.where(better, c, best_c)


def _state_from(k: Consts, sel, c, n_events: int):
    y = k.x[sel] + c[:, None] * k.alpha[None, :]
    used = jnp.zeros(k.x.shape[0], bool).at[sel].set(True)
    counts = jnp.zeros(n_events, jnp.int32).at[k.event[sel]].add(1)
    return y, jnp.sum(y, 0), jnp.sum(y * y, 0), used, counts


def _free_slot(k, sel, y, s1, s2, used, counts, j):
    """Sums, used flags and event counts of the suite without slot j."""
    old = sel[j]
    return s1 - y[j], s2 - y[j] * y[j], used.at[old].set(False), counts.at[k.event[old]].add(-1)


def _slot_candidates(k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, scale_grid, fixed_scales=False, chunk=0):
    """Scores of all pool records for slot j (others fixed), masked by eligibility."""
    b1, b2, used_o, counts_o = _free_slot(k, sel, y, s1, s2, used, counts, j)
    elig = (~used_o) & (counts_o[k.event] < k.cap) & k.ok
    g, cbest = _record_scores(k, b1, b2, n, n_grid, n_golden, scale_grid, fixed_scales, chunk)
    g = jnp.where(elig, g, BIG)
    g_cur = _g(k, y[j], b1, b2, n)
    return g, cbest, g_cur, b1, b2, used_o, counts_o


def _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, r, cr):
    yr = k.x[r] + cr * k.alpha
    sel = sel.at[j].set(r)
    c = c.at[j].set(cr)
    y = y.at[j].set(yr)
    used = used_o.at[r].set(True)
    counts = counts_o.at[k.event[r]].add(1)
    return sel, c, y, b1 + yr, b2 + yr * yr, used, counts


def _scale_newton(k: Consts, sel, c, n_iter: int = 20):
    """All log-scale shifts of a fixed suite at once: projected
    Levenberg-Marquardt steps on the exact Hessian, within each record's
    interval.  One-at-a-time scale updates converge slowly because every shift
    moves the suite mean and spread that all slots share; this step removes
    that slow direction."""
    lo, hi = k.c_lo[sel], k.c_hi[sel]
    fun = lambda cc: _suite_value(k, sel, cc)
    eye = jnp.eye(sel.shape[0], dtype=c.dtype)

    def body(_, state):
        c, f, mu = state
        g = jax.grad(fun)(c)
        h = jax.hessian(fun)(c)
        free = ~(((c <= lo) & (g > 0)) | ((c >= hi) & (g < 0)))
        both = free[:, None] & free[None, :]
        scale = jnp.mean(jnp.abs(jnp.diag(h))) + 1e-12
        a = jnp.where(both, h, 0.0) + eye * jnp.where(free, mu * scale, 1.0)
        step = -jnp.linalg.solve(a, jnp.where(free, g, 0.0))
        c_new = jnp.clip(c + jnp.where(jnp.isfinite(step), step, 0.0), lo, hi)
        f_new = fun(c_new)
        better = f_new < f
        return (
            jnp.where(better, c_new, c),
            jnp.where(better, f_new, f),
            jnp.where(better, jnp.maximum(mu * 0.3, 1e-7), jnp.minimum(mu * 4.0, 1e7)),
        )

    c, f, _ = jax.lax.fori_loop(0, n_iter, body, (c, fun(c), jnp.asarray(1e-3, c.dtype)))
    return c, f


def _coordinate_descent(
    k, sel, c, n_events, max_sweeps, n_grid, n_golden, scale_grid, tol=1e-7, fixed_sweeps=False, sweep_tol=1e-6,
    joint_scales=True, fixed_scales=False, chunk=0,
):
    """Sweeps of slot steps.  With continuous scales each sweep ends with a
    joint step on all scale factors (``_scale_newton``).  Stops when a sweep
    lowers the objective by less than ``sweep_tol`` (relative), or after
    ``max_sweeps``; the classical fixed-pass rule runs exactly ``max_sweeps``."""
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    joint = joint_scales and scale_grid is None and not fixed_sweeps and not fixed_scales
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)

    def sweep(state):
        sel, c, y, s1, s2, used, counts, f_prev, _, it = state

        def slot(carry, j):
            sel, c, y, s1, s2, used, counts, improved = carry
            g, cb, g_cur, b1, b2, used_o, counts_o = _slot_candidates(
                k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, scale_grid, fixed_scales, chunk
            )
            r = jnp.argmin(g)
            take = g[r] < g_cur - tol * jnp.maximum(1.0, jnp.abs(g_cur))
            if fixed_sweeps:
                take = g[r] < BIG  # classical fixed-pass rule: always refill with the best candidate
            r = jnp.where(take, r, sel[j])
            cr = jnp.where(take, cb[r], c[j])
            out = _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, r, cr)
            return (*out, improved | take), None

        (sel, c, y, s1, s2, used, counts, _), _ = jax.lax.scan(
            slot, (sel, c, y, s1, s2, used, counts, jnp.bool_(False)), jnp.arange(nsel)
        )
        if joint:
            c, _ = _scale_newton(k, sel, c)
            y = k.x[sel] + c[:, None] * k.alpha[None, :]
        # Re-accumulate sums each sweep to stop float32 drift.
        s1 = jnp.sum(y, 0)
        s2 = jnp.sum(y * y, 0)
        f = _suite_value(k, sel, c)
        progress = (f_prev - f) > sweep_tol * jnp.abs(f_prev)
        return sel, c, y, s1, s2, used, counts, f, progress, it + 1

    def cond(state):
        progress, it = state[-2], state[-1]
        if fixed_sweeps:
            return it < max_sweeps
        return progress & (it < max_sweeps)

    state = (sel, c, y, s1, s2, used, counts, _suite_value(k, sel, c), jnp.bool_(True), jnp.int32(0))
    state = jax.lax.while_loop(cond, sweep, state)
    return state[0], state[1], state[-1]


def _steepest(k, sel, c, n_events, max_iter, n_grid, n_golden, tol=1e-7, joint_scales=True, fixed_scales=False, chunk=0):
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)
    f0 = _suite_value(k, sel, c)

    def one(state):
        sel, c, y, s1, s2, used, counts, f, _, it = state

        def per_slot(j):
            g, cb, g_cur, *_ = _slot_candidates(
                k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, None, fixed_scales, chunk
            )
            r = jnp.argmin(g)
            return g[r] - g_cur, r, cb[r]

        delta, rs, cs = jax.lax.map(per_slot, jnp.arange(nsel))
        j = jnp.argmin(delta)
        b1, b2, used_o, counts_o = _free_slot(k, sel, y, s1, s2, used, counts, j)
        sel_n, c_n, y_n, _, _, used_n, counts_n = _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, rs[j], cs[j])
        # Accept on the objective of the new suite itself.  The predicted change is a difference of
        # single-precision sums: its rounding noise can pass for an improvement on every iteration, and
        # the loop then runs to max_iter without lowering the objective (seen on the CPU at 150 records).
        f_n = _suite_value(k, sel_n, c_n)
        ok = (delta[j] < 0) & (f_n < f - tol * jnp.maximum(1.0, jnp.abs(f)))
        new = (sel_n, c_n, y_n, jnp.sum(y_n, 0), jnp.sum(y_n * y_n, 0), used_n, counts_n)  # sums from scratch: no drift
        pick = lambda a, b: jax.tree.map(lambda u, v: jnp.where(ok, u, v), a, b)
        sel, c, y, s1, s2, used, counts = pick(new, (sel, c, y, s1, s2, used, counts))
        return sel, c, y, s1, s2, used, counts, jnp.where(ok, f_n, f), ok, it + 1

    state = (sel, c, y, s1, s2, used, counts, f0, jnp.bool_(True), jnp.int32(0))
    state = jax.lax.while_loop(lambda s: s[-2] & (s[-1] < max_iter), one, state)
    sel = state[0]
    c = _scale_newton(k, sel, state[1])[0] if joint_scales and not fixed_scales else state[1]
    return sel, c, state[-1]


def _random_suite(k: Consts, key, nsel: int, n_events: int):
    """Uniform random suite that respects uniqueness and the event cap,
    taking band-feasible records before the others."""
    m = k.x.shape[0]
    pref = k.hard.astype(jnp.float32)

    def pick(carry, kk):
        used, counts = carry
        elig = (~used) & (counts[k.event] < k.cap) & k.ok
        u = jax.random.uniform(kk, (m,)) + pref
        r = jnp.argmax(jnp.where(elig, u, -1.0))
        return (used.at[r].set(True), counts.at[k.event[r]].add(1)), r

    keys = jax.random.split(key, nsel)
    _, sel = jax.lax.scan(pick, (jnp.zeros(m, bool), jnp.zeros(n_events, jnp.int32)), keys)
    # Least-squares shift towards the target mean, clipped to the interval.
    a = k.alpha
    lam = k.lam_mu
    c = -jnp.sum(lam * a * k.x[sel], 1) / jnp.maximum(jnp.sum(lam * a * a), 1e-12)
    c = jnp.clip(c, k.c_lo[sel], k.c_hi[sel])
    return sel.astype(jnp.int32), c


def _anneal_chain(
    k, key, sel, c, n_events, n_steps, t0, t1, n_grid, n_golden, max_sweeps, a_grid, a_golden, joint_scales=True,
    fixed_scales=False, chunk=0,
):
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)
    f = _suite_value(k, sel, c)
    # The steps come in sweeps over the slots (n_steps is a whole number of sweeps).
    n_sweeps = n_steps // nsel
    temps = (t0 * (t1 / t0) ** (jnp.arange(n_steps) / jnp.maximum(n_steps - 1, 1))).reshape(n_sweeps, nsel)
    keys = jax.random.split(key, n_steps)
    keys = keys.reshape((n_sweeps, nsel) + keys.shape[1:])

    def keep_best(better, sel, c, f, best_sel, best_c, best_f):
        return jnp.where(better, sel, best_sel), jnp.where(better, c, best_c), jnp.where(better, f, best_f)

    def step(carry, inp):
        sel, c, y, s1, s2, used, counts, f, best_sel, best_c, best_f = carry
        temp, kk, j = inp
        g, cb, g_cur, b1, b2, used_o, counts_o = _slot_candidates(
            k, sel, y, s1, s2, used, counts, j, n, a_grid, a_golden, None, fixed_scales, chunk
        )
        logits = -(g - jnp.min(g)) / (temp * jnp.maximum(jnp.abs(f), 1e-6))
        logits = jnp.where(g < BIG, logits, -jnp.inf)
        r = jax.random.categorical(kk, logits)
        out = _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, r, cb[r])
        sel, c, y, s1, s2, used, counts = out
        f = f - g_cur + g[r]  # running value
        # The suite after the last slot of a sweep is compared with the best one in `sweep`, on its exact value.
        best = keep_best((f < best_f) & (j < nsel - 1), sel, c, f, best_sel, best_c, best_f)
        return (sel, c, y, s1, s2, used, counts, f, *best), None

    def sweep(carry, inp):
        carry, _ = jax.lax.scan(step, carry, (*inp, jnp.arange(nsel)))
        sel, c, y, s1, s2, used, counts, f, best_sel, best_c, best_f = carry
        # Once per sweep the running value and the running sums are replaced by exact ones, so that
        # single-precision updates do not accumulate.
        f = _suite_value(k, sel, c)
        best = keep_best(f < best_f, sel, c, f, best_sel, best_c, best_f)
        return (sel, c, y, jnp.sum(y, 0), jnp.sum(y * y, 0), used, counts, f, *best), None

    carry = (sel, c, y, s1, s2, used, counts, f, sel, c, f)
    carry, _ = jax.lax.scan(sweep, carry, (temps, keys))
    best_sel, best_c = carry[8], carry[9]
    sel, c, sweeps = _coordinate_descent(
        k, best_sel, best_c, n_events, max_sweeps, n_grid, n_golden, None, joint_scales=joint_scales,
        fixed_scales=fixed_scales, chunk=chunk,
    )
    return sel, c, _suite_value(k, sel, c), sweeps


@partial(
    jax.jit,
    static_argnames=("n_events", "max_sweeps", "n_grid", "n_golden", "fixed_sweeps", "joint_scales", "fixed_scales", "chunk"),
)
def _cd_kernel(
    k, sel, c, scale_grid, *, n_events, max_sweeps, n_grid, n_golden, fixed_sweeps, joint_scales=True, fixed_scales=False,
    chunk=0,
):
    sel, c, it = _coordinate_descent(
        k, sel, c, n_events, max_sweeps, n_grid, n_golden, scale_grid, fixed_sweeps=fixed_sweeps, joint_scales=joint_scales,
        fixed_scales=fixed_scales, chunk=chunk,
    )
    return sel, c, it, _suite_value(k, sel, c)


@partial(jax.jit, static_argnames=("n_events", "max_iter", "n_grid", "n_golden", "joint_scales", "fixed_scales", "chunk"))
def _steepest_kernel(k, sel, c, *, n_events, max_iter, n_grid, n_golden, joint_scales=True, fixed_scales=False, chunk=0):
    sel, c, it = _steepest(
        k, sel, c, n_events, max_iter, n_grid, n_golden, joint_scales=joint_scales, fixed_scales=fixed_scales, chunk=chunk
    )
    return sel, c, it, _suite_value(k, sel, c)


@partial(
    jax.jit,
    static_argnames=(
        "nsel", "n_events", "n_chains", "n_steps", "n_grid", "n_golden", "max_sweeps", "chain_batch", "a_grid", "a_golden",
        "joint_scales", "fixed_scales", "chunk",
    ),
)
def _anneal_kernel(
    k, key, init_sel, init_c, t0, t1, *, nsel, n_events, n_chains, n_steps, n_grid, n_golden, max_sweeps, chain_batch,
    a_grid, a_golden, joint_scales=True, fixed_scales=False, chunk=0,
):
    keys = jax.random.split(key, 2 * n_chains).reshape(2, n_chains, 2)
    starts = jax.vmap(lambda kk: _random_suite(k, kk, nsel, n_events))(keys[0])
    sels = starts[0].at[0].set(init_sel)
    cs = starts[1].at[0].set(init_c)

    def run(args):
        kk, s, c = args
        return _anneal_chain(
            k, kk, s, c, n_events, n_steps, t0, t1, n_grid, n_golden, max_sweeps, a_grid, a_golden, joint_scales,
            fixed_scales, chunk,
        )

    batched = jax.vmap(run)
    nb = n_chains // chain_batch
    resh = lambda a: a.reshape((nb, chain_batch) + a.shape[1:])
    out_sel, out_c, out_f, out_sweeps = jax.lax.map(batched, (resh(keys[1]), resh(sels), resh(cs)))
    out_sel = out_sel.reshape(n_chains, nsel)
    out_c = out_c.reshape(n_chains, nsel)
    out_f = out_f.reshape(n_chains)
    b = jnp.argmin(out_f)
    return out_sel[b], out_c[b], out_f, out_sweeps.reshape(n_chains)


# --------------------------------------------------------------------------
# Initial suites (host + device)
# --------------------------------------------------------------------------


def simulate_target_samples(problem: SelectionProblem, n: int, seed: int, n_trials: int = 20, exact_moments: bool = False):
    """Draw ``n`` joint target vectors (centred on the mean).

    ``exact_moments=False``: classical rule, best of ``n_trials`` random draws.
    ``exact_moments=True``: one draw re-centred and re-coloured so its sample
    mean and covariance equal the target exactly (possible when n > D;
    otherwise mean and per-coordinate std are made exact).
    """
    t = problem.targets
    from .problem import nearest_correlation

    corr, min_eig = nearest_correlation(t.correlation)
    if min_eig < 0:
        import warnings

        warnings.warn(
            f"Target correlation matrix is not positive semi-definite (smallest eigenvalue "
            f"{min_eig:.3g}); for sampling it is repaired by raising its negative eigenvalues to a small "
            f"positive value and rescaling to a unit diagonal.",
            RuntimeWarning,
            stacklevel=3,
        )
    cov = corr * np.outer(t.std, t.std)
    rng = np.random.default_rng(seed)
    d = len(t.std)
    if not exact_moments:
        best, best_dev = None, np.inf
        lam = t.coordinate_weights
        for _ in range(n_trials):
            z = rng.multivariate_normal(np.zeros(d), cov, size=n)
            dev = np.sum(lam * (problem.weight_mean * z.mean(0) ** 2 + problem.weight_std * (z.std(0, ddof=1) - t.std) ** 2))
            if dev < best_dev:
                best, best_dev = z, dev
        return best
    z = rng.standard_normal((n, d))
    z -= z.mean(0)
    if n > d:
        sc = np.cov(z.T)
        w, v = np.linalg.eigh(sc)
        whiten = v @ np.diag(1.0 / np.sqrt(np.clip(w, 1e-12, None))) @ v.T
        w2, v2 = np.linalg.eigh(cov)
        color = v2 @ np.diag(np.sqrt(np.clip(w2, 0, None))) @ v2.T
        return z @ whiten @ color
    # n <= D: draw correlated samples, then fix mean and std exactly.
    z = rng.multivariate_normal(np.zeros(d), cov, size=n)
    z -= z.mean(0)
    z *= (t.std / np.maximum(z.std(0, ddof=1), 1e-12))[None, :]
    return z


def match_samples(problem: SelectionProblem, pool: Pool, samples: np.ndarray, assignment: str = "sequential"):
    """Assign each target sample to a distinct pool record (with its best shift).

    ``sequential``: classical rule, nearest unused record for sample 1, 2, ...
    ``optimal``:    minimum-cost assignment of all samples at once
                    (Hungarian algorithm), then repaired for the event cap.
    Distances are lambda-weighted squared errors after the best shift.
    """
    from scipy.optimize import linear_sum_assignment

    lam = problem.targets.coordinate_weights.astype(np.float64)
    a = problem.targets.alpha.astype(np.float64)
    x = pool.x.astype(np.float64)
    z = np.asarray(samples, dtype=np.float64)
    # cost[i, r] = min_c sum_d lam (x_rd + a_d c - z_id)^2, c within the record's
    # interval.  Expanded as A + 2 c B + c^2 L so that only (n, M) arrays and one
    # matrix product are formed (never an (n, M, D) array).
    la = lam * a
    denom = max(float(np.sum(la * a)), 1e-12)
    sq = np.sum(lam * x * x, axis=1)[None, :] - 2.0 * (z * lam) @ x.T + np.sum(lam * z * z, axis=1)[:, None]
    lin = (x @ la)[None, :] - (z @ la)[:, None]
    c = np.clip(-lin / denom, pool.c_lo[None, :], pool.c_hi[None, :])
    cost = np.maximum(sq + 2.0 * c * lin + c * c * denom, 0.0)
    cost = np.where(pool.band_feasible[None, :], cost, cost + 1e6)
    n = samples.shape[0]
    cap = problem.max_per_event
    if assignment == "optimal":
        # Event cap as capacity: replicate each event's columns is unnecessary
        # because each record is used once; enforce the cap by a repair pass.
        # In an optimal assignment every sample gets one of its n cheapest
        # records (otherwise one of those is free and swapping to it costs no
        # more), so the assignment is solved on the union of those columns.
        m = cost.shape[1]
        if m > 4 * n:
            near = np.unique(np.argpartition(cost, n - 1, axis=1)[:, :n])
            rows, cc = linear_sum_assignment(cost[:, near])
            cols = near[cc]
        else:
            rows, cols = linear_sum_assignment(cost)
        order = np.argsort(rows)
        sel = cols[order]
        counts = np.bincount(pool.event[sel], minlength=pool.n_events)
        used = np.zeros(len(pool.records), bool)
        used[sel] = True
        for i in np.argsort(-cost[np.arange(n), sel]):
            e = pool.event[sel[i]]
            if counts[e] > cap:
                counts[e] -= 1
                used[sel[i]] = False
                elig = (~used) & (counts[pool.event] < cap)
                r = int(np.argmin(np.where(elig, cost[i], np.inf)))
                sel[i] = r
                used[r] = True
                counts[pool.event[r]] += 1
        return sel.astype(np.int32), c[np.arange(n), sel].astype(np.float32)
    used = np.zeros(len(pool.records), bool)
    counts = np.zeros(pool.n_events, int)
    sel = np.empty(n, dtype=np.int64)
    for i in range(n):
        elig = (~used) & (counts[pool.event] < cap)
        r = int(np.argmin(np.where(elig, cost[i], np.inf)))
        sel[i] = r
        used[r] = True
        counts[pool.event[r]] += 1
    return sel.astype(np.int32), c[np.arange(n), sel].astype(np.float32)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


@dataclass
class OptimizeResult:
    records: np.ndarray        # database rows
    log_scales: np.ndarray
    method: str
    seconds: float
    iterations: int
    pool_size: int
    max_feasible_suite: int
    info: dict = field(default_factory=dict)

    @property
    def scale_factors(self) -> np.ndarray:
        return np.exp(self.log_scales)


def optimize(
    problem: SelectionProblem,
    method: str = "anneal",
    *,
    seed: int = 0,
    init: str = "sample-optimal",
    scale_grid: np.ndarray | None = None,
    n_grid: int = 24,
    n_golden: int = 12,
    max_sweeps: int = 200,
    n_chains: int = 64,
    chain_batch: int = 16,
    anneal_sweeps: int = 20,
    t0: float = 0.05,
    t1: float = 1.0e-4,
    anneal_grid: int = 8,
    anneal_golden: int = 4,
    polish: bool = True,
    pool: Pool | None = None,
    device=None,  # None (JAX default), "auto", "gpu", "cpu" or a jax.Device
    initial: tuple[np.ndarray, np.ndarray] | None = None,
    n_passes: int = 2,
    joint_scales: bool = True,
    score_chunk: int | None = None,
    max_pool: int | None = None,
) -> OptimizeResult:
    """Select ``problem.n_select`` records.

    The default, annealed Gibbs sampling with 64 chains and 20 sweeps, is the
    recommended method; more chains or sweeps lower the objective further at a
    higher cost.  ``"coordinate"`` converges to a local optimum in a fraction
    of the time and is the method of ``optimize_batch``; ``"greedy"`` reproduces
    the classical fixed-pass rule and is the fastest, at a higher objective.

    ``method``: ``"anneal"``, ``"coordinate"`` or ``"greedy"`` (``n_passes``
    fixed sweeps of slot replacements, the classical rule of Jayaram et al. 2011
    and Shokrabadi et al. 2022, for any number of components).
    ``anneal_sweeps``: annealing sweeps per chain; 0 gives multi-start
    coordinate descent (``n_chains`` starts in parallel, no annealing).
    ``init``: ``"sample-sequential"`` (classical), ``"sample-optimal"`` (moment-exact
    samples + optimal assignment) or ``"random"``.
    ``scale_grid``: discrete scale factors for ``greedy`` and ``coordinate``
    (values outside [scale_min, scale_max] are dropped); ``None`` means continuous.
    ``joint_scales``: end each coordinate-descent sweep with a joint step on all
    scale factors (continuous scales only); ``False`` reproduces one-at-a-time
    scale updates, for ablation.
    ``score_chunk``: candidate records scored at a time; ``None`` chooses it from
    the pool size so that memory stays bounded, 0 scores all records at once.
    ``max_pool``: keep at most this many candidate records (default: all).
    """
    t_start = time.perf_counter()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; use 'anneal', 'coordinate' or 'greedy'.")
    if initial is None and init not in INITS:
        raise ValueError(f"Unknown init {init!r}; use 'sample-optimal', 'sample-sequential' or 'random'.")
    if method == "anneal" and (t0 <= 0 or t1 <= 0 or n_chains < 1 or chain_batch < 1):
        raise ValueError("t0 and t1 must be positive, n_chains and chain_batch at least 1.")
    fixed_scales = _has_fixed_scales(problem)
    if fixed_scales and scale_grid is not None:
        raise ValueError("scale_grid cannot be used when scale factors are fixed (conditional scaling or is_scaled=False).")
    if scale_grid is not None:
        if method == "anneal":
            raise ValueError(
                "scale_grid is supported by method='greedy' and method='coordinate' only; "
                "annealed Gibbs sampling searches continuous scale factors."
            )
        scale_grid = _checked_scale_grid(problem, scale_grid)
    pool = pool or build_pool(problem, max_pool=max_pool)
    m = len(pool.records)
    nsel = problem.n_select
    _check_capacity(problem, pool)
    _warn_if_infeasible(problem, pool)
    if m < nsel:
        raise ValueError(f"Only {m} candidate records for a suite of {nsel}.")
    k = make_consts(problem, pool)
    points = 1 if fixed_scales else (len(scale_grid) if scale_grid is not None else n_grid)
    parallel = min(chain_batch, n_chains) if method == "anneal" else 1
    chunk = _score_chunk(score_chunk, m, int(k.x.shape[1]), points, parallel)
    if device is not None:
        if isinstance(device, str):
            from .devices import select_device

            device = select_device(device).device
        k = jax.device_put(k, device)
    rng_seed = int(seed)

    if initial is not None:
        # Start from a given suite (database rows and log-scale shifts).
        where = {int(r): i for i, r in enumerate(pool.records)}
        rows, shifts = np.asarray(initial[0]), np.asarray(initial[1], dtype=np.float32)
        missing = [int(r) for r in rows if int(r) not in where]
        if missing:
            raise ValueError(f"Initial records {missing[:5]} are not in the candidate pool.")
        sel0 = np.asarray([where[int(r)] for r in rows], dtype=np.int32)
        c0 = np.clip(shifts, pool.c_lo[sel0], pool.c_hi[sel0])
    elif init == "random":
        sel0, c0 = _random_suite(k, jax.random.PRNGKey(rng_seed), nsel, pool.n_events)
        sel0, c0 = np.asarray(sel0), np.asarray(c0)
    else:
        exact = init == "sample-optimal"
        z = simulate_target_samples(problem, nsel, rng_seed, exact_moments=exact)
        sel0, c0 = match_samples(problem, pool, z, "optimal" if exact else "sequential")
    grid = None
    if scale_grid is not None:
        grid = jnp.asarray(np.log(np.asarray(scale_grid, dtype=np.float32)))
        c0 = np.asarray(grid)[np.argmin(np.abs(np.asarray(grid)[None, :] - c0[:, None]), axis=1)]
    sel0 = jnp.asarray(sel0, jnp.int32)
    c0 = jnp.asarray(c0, jnp.float32)
    info: dict = {}

    if method in ("greedy", "coordinate"):
        fixed = method == "greedy"
        sel, c, it, f = _cd_kernel(
            k, sel0, c0, grid,
            n_events=pool.n_events,
            max_sweeps=n_passes if fixed else max_sweeps,
            n_grid=n_grid, n_golden=n_golden, fixed_sweeps=fixed, joint_scales=joint_scales,
            fixed_scales=fixed_scales, chunk=chunk,
        )
    elif method == "anneal":
        chain_batch = min(chain_batch, n_chains)
        rounded = max(chain_batch, (n_chains // chain_batch) * chain_batch)
        if rounded != n_chains:
            import warnings

            warnings.warn(
                f"n_chains={n_chains} is not a multiple of chain_batch={chain_batch}; running {rounded} chains.",
                UserWarning,
                stacklevel=2,
            )
        n_chains = rounded
        steps = anneal_sweeps * nsel
        sel, c, fs, chain_sweeps = _anneal_kernel(
            k, jax.random.PRNGKey(rng_seed), sel0, c0, jnp.float32(t0), jnp.float32(t1),
            nsel=nsel, n_events=pool.n_events, n_chains=n_chains,
            n_steps=steps, n_grid=n_grid, n_golden=n_golden,
            max_sweeps=max_sweeps, chain_batch=chain_batch,
            a_grid=anneal_grid, a_golden=anneal_golden, joint_scales=joint_scales,
            fixed_scales=fixed_scales, chunk=chunk,
        )
        it = jnp.int32(steps)
        info["chain_objectives"] = np.asarray(fs)
        # Sweeps of the descent that ends each chain.  The chains of one batch run together, so a batch
        # takes as many sweeps as its slowest chain.
        info["chain_sweeps"] = np.asarray(chain_sweeps)
        if polish:
            sel, c, it2, f = _steepest_kernel(
                k, sel, c, n_events=pool.n_events, max_iter=10 * nsel, n_grid=n_grid, n_golden=n_golden,
                joint_scales=joint_scales, fixed_scales=fixed_scales, chunk=chunk,
            )
            info["polish_iterations"] = int(it2)
    else:
        raise ValueError(f"Unknown method {method!r}; use 'anneal', 'coordinate' or 'greedy'.")
    sel = np.asarray(jax.block_until_ready(sel))
    c = np.asarray(c, dtype=np.float64)
    seconds = time.perf_counter() - t_start
    return OptimizeResult(
        records=pool.records[sel],
        log_scales=c,
        method=method,
        seconds=seconds,
        iterations=int(it),
        pool_size=m,
        max_feasible_suite=pool.max_suite,
        info=info,
    )


METHODS = ("anneal", "coordinate", "greedy")
INITS = ("sample-optimal", "sample-sequential", "random")


def _checked_scale_grid(problem: SelectionProblem, scale_grid) -> np.ndarray:
    """A user list of scale factors: positive, and inside [scale_min, scale_max]
    (values outside are dropped with a warning, so the scale limits stay hard)."""
    g = np.unique(np.asarray(scale_grid, dtype=np.float64).reshape(-1))
    if g.size == 0 or not np.all(np.isfinite(g)) or np.any(g <= 0):
        raise ValueError("scale_grid must hold positive, finite scale factors.")
    lo, hi = problem.scale_min * (1 - 1e-6), problem.scale_max * (1 + 1e-6)
    inside = (g >= lo) & (g <= hi)
    if not inside.all():
        import warnings

        warnings.warn(
            f"{int((~inside).sum())} value(s) of scale_grid lie outside [scale_min, scale_max] = "
            f"[{problem.scale_min:g}, {problem.scale_max:g}] and are not used.",
            UserWarning,
            stacklevel=3,
        )
    if not inside.any():
        raise ValueError("No value of scale_grid lies within [scale_min, scale_max].")
    return g[inside]


def _check_capacity(problem: SelectionProblem, pool: Pool) -> None:
    """A suite of n_select distinct records must exist under the event cap, band or not."""
    counts = np.bincount(pool.event, minlength=pool.n_events)
    capacity = int(np.minimum(counts, problem.max_per_event).sum())
    if capacity < problem.n_select:
        raise ValueError(
            f"No suite of {problem.n_select} distinct records meets the event cap: the candidate records "
            f"allow at most {capacity} (at most {problem.max_per_event} per earthquake). Raise max_per_event, "
            "widen the scale limits or the record filters, or select fewer records."
        )


def _warn_if_infeasible(problem: SelectionProblem, pool: Pool, stacklevel: int = 3) -> None:
    nsel = problem.n_select
    if pool.max_suite >= nsel:
        return
    import warnings

    band = problem.smallest_feasible_band()
    hint = (
        f" A band of {band:.2f} sigma would admit {nsel} records."
        if band is not None
        else " Relax the event cap or the scale limits."
    )
    warnings.warn(
        f"No suite of {nsel} records meets the band, event-cap and scale constraints "
        f"(largest feasible suite: {pool.max_suite}). The result will contain "
        f"band-violating records.{hint}",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


def _has_fixed_scales(problem: SelectionProblem) -> bool:
    """One admissible shift per record: conditional scaling, or no scaling."""
    return problem.fixed_log_scale is not None or not problem.is_scaled


SCORE_ELEMENTS = 2**28  # numbers in one scoring array (1 GiB in single precision) before records are scored in blocks


def _score_chunk(score_chunk, m: int, dims: int, grid_points: int, parallel: int) -> int:
    """Block size for candidate scoring (0: all records at once).  ``score_chunk``
    None picks the largest block that keeps one scoring array, of shape
    (parallel suites, records, grid points, coordinates), within ``SCORE_ELEMENTS``."""
    if score_chunk is not None:
        return int(score_chunk) if 0 < int(score_chunk) < m else 0
    block = SCORE_ELEMENTS // max(parallel * grid_points * dims, 1)
    return 0 if block >= m else max(int(block), 64)


# --------------------------------------------------------------------------
# Batched selection: many target sets in one device call
# --------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("n_events", "max_sweeps", "n_grid", "n_golden", "fixed_scales", "chunk"))
def _cd_batch_kernel(k, sel, c, *, n_events, max_sweeps, n_grid, n_golden, fixed_scales=False, chunk=0):
    def one(kk, s, cc):
        s, cc, it = _coordinate_descent(
            kk, s, cc, n_events, max_sweeps, n_grid, n_golden, None, fixed_scales=fixed_scales, chunk=chunk
        )
        return s, cc, it, _suite_value(kk, s, cc)

    return jax.vmap(one)(k, sel, c)


def optimize_batch(
    problems: list[SelectionProblem],
    *,
    seed: int = 0,
    init: str = "sample-optimal",
    n_grid: int = 24,
    n_golden: int = 12,
    max_sweeps: int = 200,
    score_chunk: int | None = None,
    max_pool: int | None = None,
    device=None,  # None (JAX default), "auto", "gpu", "cpu" or a jax.Device
) -> list[OptimizeResult]:
    """Coordinate descent for S problems at once (same suite size), vmapped
    over target sets.  Pools are padded to a common size with masked entries and
    coordinates to a common count with zero-weight entries."""
    t_start = time.perf_counter()
    if not problems:
        return []
    nsel = problems[0].n_select
    if any(p.n_select != nsel for p in problems):
        raise ValueError("All problems in a batch must select the same number of records.")
    pools = [build_pool(p, max_pool=max_pool) for p in problems]
    for prob, pool in zip(problems, pools):
        _check_capacity(prob, pool)
        _warn_if_infeasible(prob, pool)
        if len(pool.records) < nsel:
            raise ValueError(f"Only {len(pool.records)} candidate records for a suite of {nsel}.")
    m_max = max(len(p.records) for p in pools)
    e_max = max(p.n_events for p in pools)
    d_max = max(p.x.shape[1] + (len(p.targets.correlation_pairs()[0]) if p.weight_corr > 0 else 0) for p in problems)
    consts, sels, cs = [], [], []
    for prob, pool in zip(problems, pools):
        consts.append(make_consts(prob, pool, pad_to=m_max, pad_dims=d_max))
        if init == "random":
            s0, c0 = _random_suite(consts[-1], jax.random.PRNGKey(seed), nsel, pool.n_events)
        else:
            exact = init == "sample-optimal"
            z = simulate_target_samples(prob, nsel, seed, exact_moments=exact)
            s0, c0 = match_samples(prob, pool, z, "optimal" if exact else "sequential")
        sels.append(np.asarray(s0, np.int32))
        cs.append(np.asarray(c0, np.float32))
    k = jax.tree.map(lambda *a: jnp.stack(a), *consts)
    if device is not None:
        if isinstance(device, str):
            from .devices import select_device

            device = select_device(device).device
        k = jax.device_put(k, device)
    fixed_scales = all(_has_fixed_scales(p) for p in problems)
    chunk = _score_chunk(score_chunk, m_max, d_max, 1 if fixed_scales else n_grid, len(problems))
    sel, c, it, vals = _cd_batch_kernel(
        k, jnp.asarray(np.stack(sels)), jnp.asarray(np.stack(cs)),
        n_events=e_max, max_sweeps=max_sweeps, n_grid=n_grid, n_golden=n_golden,
        fixed_scales=fixed_scales, chunk=chunk,
    )
    sel = np.asarray(jax.block_until_ready(sel))
    c = np.asarray(c, np.float64)
    it = np.asarray(it)
    seconds = time.perf_counter() - t_start
    return [
        OptimizeResult(
            records=pool.records[sel[i]], log_scales=c[i], method="coordinate-batch",
            seconds=seconds, iterations=int(it[i]), pool_size=len(pool.records),
            max_feasible_suite=pool.max_suite,
        )
        for i, pool in enumerate(pools)
    ]
