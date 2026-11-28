"""GPU optimisers for the suite-level selection problem.

All methods work on a reduced *candidate pool*: the valid records that can be
scaled into the target band at every coordinate (or, when the band cannot be
met by ``n_select`` records, the least-violating records with a soft penalty).

The classical greedy (Jayaram et al. 2011; Baker and Lee 2018; Shokrabadi
et al. 2022) is block-coordinate descent: each step frees one slot of the suite
and refills it with the best (record, scale) given the other ``n - 1``
records, for a fixed number of passes on a grid of scale factors.  This
module applies that step to any stack of K components, profiles the scale
factor out continuously, and builds three searches on top of it:

``coordinate``  sweeps to convergence (no fixed pass count).
``steepest``    best single swap over all slots, until no swap improves.
``anneal``      many independent chains of annealed Gibbs sampling over slots
                (heat-bath moves at a falling temperature), each finished by
                coordinate descent; the best chain wins.

Everything after the pool is built runs inside one ``jax.jit`` call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


def build_pool(problem: SelectionProblem, extra_factor: float = 3.0, max_pool: int = 8192) -> Pool:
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
        need = int(min(max_pool - len(rows), max(extra_factor * problem.n_select * 5, 256)))
        extra = order[:need]
        extra = extra[np.isfinite(viol[extra]) & problem.valid[extra]]
        rows = np.concatenate([rows, extra])
    if len(rows) > max_pool:
        rows = rows[:max_pool]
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


def _record_scores(k: Consts, s1, s2, n, n_grid: int, n_golden: int, scale_grid=None):
    """Best objective and log-shift for every pool record added to a base suite."""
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

    def body(_, ab):
        a, b = ab
        c1 = b - phi * (b - a)
        c2 = a + phi * (b - a)
        left = f_of(c1) < f_of(c2)
        return jnp.where(left, a, c1), jnp.where(left, c2, b)

    a, b = jax.lax.fori_loop(0, n_golden, body, (a, b))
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


def _slot_candidates(k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, scale_grid):
    """Scores of all pool records for slot j (others fixed), masked by eligibility."""
    old = sel[j]
    b1 = s1 - y[j]
    b2 = s2 - y[j] * y[j]
    used_o = used.at[old].set(False)
    counts_o = counts.at[k.event[old]].add(-1)
    elig = (~used_o) & (counts_o[k.event] < k.cap) & k.ok
    g, cbest = _record_scores(k, b1, b2, n, n_grid, n_golden, scale_grid)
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
    joint_scales=True,
):
    """Sweeps of slot steps.  With continuous scales each sweep ends with a
    joint step on all scale factors (``_scale_newton``).  Stops when a sweep
    lowers the objective by less than ``sweep_tol`` (relative), or after
    ``max_sweeps``; the classical fixed-pass rule runs exactly ``max_sweeps``."""
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    joint = joint_scales and scale_grid is None and not fixed_sweeps
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)

    def sweep(state):
        sel, c, y, s1, s2, used, counts, f_prev, _, it = state

        def slot(carry, j):
            sel, c, y, s1, s2, used, counts, improved = carry
            g, cb, g_cur, b1, b2, used_o, counts_o = _slot_candidates(
                k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, scale_grid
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


def _steepest(k, sel, c, n_events, max_iter, n_grid, n_golden, tol=1e-7, joint_scales=True):
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)
    f0 = _suite_value(k, sel, c)

    def one(state):
        sel, c, y, s1, s2, used, counts, f, _, it = state

        def per_slot(j):
            g, cb, g_cur, *_ = _slot_candidates(k, sel, y, s1, s2, used, counts, j, n, n_grid, n_golden, None)
            r = jnp.argmin(g)
            return g[r] - g_cur, r, cb[r]

        delta, rs, cs = jax.lax.map(per_slot, jnp.arange(nsel))
        j = jnp.argmin(delta)
        ok = delta[j] < -tol * jnp.maximum(1.0, jnp.abs(f))
        _, _, _, b1, b2, used_o, counts_o = _slot_candidates(
            k, sel, y, s1, s2, used, counts, j, n, 2, 0, None
        )
        new = _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, rs[j], cs[j])
        pick = lambda a, b: jax.tree.map(lambda u, v: jnp.where(ok, u, v), a, b)
        sel, c, y, s1, s2, used, counts = pick(new, (sel, c, y, s1, s2, used, counts))
        return sel, c, y, s1, s2, used, counts, f + jnp.where(ok, delta[j], 0.0), ok, it + 1

    state = (sel, c, y, s1, s2, used, counts, f0, jnp.bool_(True), jnp.int32(0))
    state = jax.lax.while_loop(lambda s: s[-2] & (s[-1] < max_iter), one, state)
    sel = state[0]
    c = _scale_newton(k, sel, state[1])[0] if joint_scales else state[1]
    return sel, c, state[-1]


def _random_suite(k: Consts, key, nsel: int, n_events: int):
    """Uniform random suite that respects uniqueness and the event cap,
    preferring band-feasible records (finite interval)."""
    m = k.x.shape[0]
    pref = (k.c_hi >= k.c_lo).astype(jnp.float32)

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


def _anneal_chain(k, key, sel, c, n_events, n_steps, t0, t1, n_grid, n_golden, max_sweeps, a_grid, a_golden, joint_scales=True):
    n = jnp.float32(sel.shape[0])
    nsel = sel.shape[0]
    y, s1, s2, used, counts = _state_from(k, sel, c, n_events)
    f = _suite_value(k, sel, c)
    temps = t0 * (t1 / t0) ** (jnp.arange(n_steps) / jnp.maximum(n_steps - 1, 1))
    keys = jax.random.split(key, n_steps)

    def step(carry, inp):
        sel, c, y, s1, s2, used, counts, f, best_sel, best_c, best_f = carry
        temp, kk, it = inp
        j = it % nsel
        g, cb, g_cur, b1, b2, used_o, counts_o = _slot_candidates(
            k, sel, y, s1, s2, used, counts, j, n, a_grid, a_golden, None
        )
        logits = -(g - jnp.min(g)) / (temp * jnp.maximum(jnp.abs(f), 1e-6))
        logits = jnp.where(g < BIG, logits, -jnp.inf)
        r = jax.random.categorical(kk, logits)
        out = _apply(k, sel, c, y, used_o, counts_o, b1, b2, j, r, cb[r])
        sel, c, y, s1, s2, used, counts = out
        f = f - g_cur + g[r]
        better = f < best_f
        best_sel = jnp.where(better, sel, best_sel)
        best_c = jnp.where(better, c, best_c)
        best_f = jnp.where(better, f, best_f)
        s1 = jnp.where(j == nsel - 1, jnp.sum(y, 0), s1)
        s2 = jnp.where(j == nsel - 1, jnp.sum(y * y, 0), s2)
        return (sel, c, y, s1, s2, used, counts, f, best_sel, best_c, best_f), None

    carry = (sel, c, y, s1, s2, used, counts, f, sel, c, f)
    carry, _ = jax.lax.scan(step, carry, (temps, keys, jnp.arange(n_steps)))
    best_sel, best_c = carry[8], carry[9]
    sel, c, _ = _coordinate_descent(k, best_sel, best_c, n_events, max_sweeps, n_grid, n_golden, None, joint_scales=joint_scales)
    return sel, c, _suite_value(k, sel, c)


@partial(jax.jit, static_argnames=("n_events", "max_sweeps", "n_grid", "n_golden", "fixed_sweeps", "joint_scales"))
def _cd_kernel(k, sel, c, scale_grid, *, n_events, max_sweeps, n_grid, n_golden, fixed_sweeps, joint_scales=True):
    sel, c, it = _coordinate_descent(
        k, sel, c, n_events, max_sweeps, n_grid, n_golden, scale_grid, fixed_sweeps=fixed_sweeps, joint_scales=joint_scales
    )
    return sel, c, it, _suite_value(k, sel, c)


@partial(jax.jit, static_argnames=("n_events", "max_iter", "n_grid", "n_golden", "joint_scales"))
def _steepest_kernel(k, sel, c, *, n_events, max_iter, n_grid, n_golden, joint_scales=True):
    sel, c, it = _steepest(k, sel, c, n_events, max_iter, n_grid, n_golden, joint_scales=joint_scales)
    return sel, c, it, _suite_value(k, sel, c)


@partial(
    jax.jit,
    static_argnames=("nsel", "n_events", "n_chains", "n_steps", "n_grid", "n_golden", "max_sweeps", "chain_batch", "a_grid", "a_golden", "joint_scales"),
)
def _anneal_kernel(k, key, init_sel, init_c, t0, t1, *, nsel, n_events, n_chains, n_steps, n_grid, n_golden, max_sweeps, chain_batch, a_grid, a_golden, joint_scales=True):
    keys = jax.random.split(key, 2 * n_chains).reshape(2, n_chains, 2)
    starts = jax.vmap(lambda kk: _random_suite(k, kk, nsel, n_events))(keys[0])
    sels = starts[0].at[0].set(init_sel)
    cs = starts[1].at[0].set(init_c)

    def run(args):
        kk, s, c = args
        return _anneal_chain(k, kk, s, c, n_events, n_steps, t0, t1, n_grid, n_golden, max_sweeps, a_grid, a_golden, joint_scales)

    batched = jax.vmap(run)
    nb = n_chains // chain_batch
    resh = lambda a: a.reshape((nb, chain_batch) + a.shape[1:])
    out_sel, out_c, out_f = jax.lax.map(batched, (resh(keys[1]), resh(sels), resh(cs)))
    out_sel = out_sel.reshape(n_chains, nsel)
    out_c = out_c.reshape(n_chains, nsel)
    out_f = out_f.reshape(n_chains)
    b = jnp.argmin(out_f)
    return out_sel[b], out_c[b], out_f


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
            f"{min_eig:.3g}); the nearest valid correlation matrix is used for sampling.",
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
) -> OptimizeResult:
    """Select ``problem.n_select`` records.

    The default, annealed Gibbs sampling with 64 chains and 20 sweeps, is the
    recommended method; more chains or sweeps lower the objective further at a
    higher cost.  ``"coordinate"`` is the fastest option, and ``"greedy"``
    reproduces the classical fixed-pass rule.

    ``method``: ``"greedy"`` (``n_passes`` fixed sweeps of slot replacements,
    the classical rule of Jayaram et al. 2011 and Shokrabadi et al. 2022, for any
    number of components), ``"coordinate"``,
    ``"steepest"``, ``"multistart"`` (coordinate descent from ``n_chains``
    starts in parallel) or ``"anneal"``.
    ``init``: ``"sample-sequential"`` (classical), ``"sample-optimal"`` (moment-exact
    samples + optimal assignment) or ``"random"``.
    ``scale_grid``: discrete scale factors; ``None`` means continuous.
    ``joint_scales``: end each coordinate-descent sweep with a joint step on all
    scale factors (continuous scales only); ``False`` reproduces one-at-a-time
    scale updates, for ablation.
    """
    t_start = time.perf_counter()
    pool = pool or build_pool(problem)
    m = len(pool.records)
    nsel = problem.n_select
    if pool.max_suite < nsel:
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
            stacklevel=2,
        )
    if m < nsel:
        raise ValueError(f"Only {m} candidate records for a suite of {nsel}.")
    k = make_consts(problem, pool)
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
        )
    elif method == "steepest":
        sel, c, it, f = _steepest_kernel(
            k, sel0, c0, n_events=pool.n_events, max_iter=50 * nsel, n_grid=n_grid, n_golden=n_golden,
            joint_scales=joint_scales,
        )
    elif method in ("anneal", "multistart"):
        chain_batch = min(chain_batch, n_chains)
        n_chains = max(chain_batch, (n_chains // chain_batch) * chain_batch)
        steps = 0 if method == "multistart" else anneal_sweeps * nsel
        sel, c, fs = _anneal_kernel(
            k, jax.random.PRNGKey(rng_seed), sel0, c0, jnp.float32(t0), jnp.float32(t1),
            nsel=nsel, n_events=pool.n_events, n_chains=n_chains,
            n_steps=steps, n_grid=n_grid, n_golden=n_golden,
            max_sweeps=max_sweeps, chain_batch=chain_batch,
            a_grid=anneal_grid, a_golden=anneal_golden, joint_scales=joint_scales,
        )
        it = jnp.int32(steps)
        info["chain_objectives"] = np.asarray(fs)
        if polish:
            sel, c, it2, f = _steepest_kernel(
                k, sel, c, n_events=pool.n_events, max_iter=10 * nsel, n_grid=n_grid, n_golden=n_golden,
                joint_scales=joint_scales,
            )
            info["polish_iterations"] = int(it2)
    else:
        raise ValueError(f"Unknown method {method!r}.")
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


# --------------------------------------------------------------------------
# Batched selection: many target sets in one device call
# --------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("n_events", "max_sweeps", "n_grid", "n_golden"))
def _cd_batch_kernel(k, sel, c, *, n_events, max_sweeps, n_grid, n_golden):
    def one(kk, s, cc):
        s, cc, it = _coordinate_descent(kk, s, cc, n_events, max_sweeps, n_grid, n_golden, None)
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
) -> list[OptimizeResult]:
    """Coordinate descent for S problems at once (same suite size), vmapped
    over target sets.  Pools are padded to a common size with masked entries and
    coordinates to a common count with zero-weight entries."""
    t_start = time.perf_counter()
    nsel = problems[0].n_select
    if any(p.n_select != nsel for p in problems):
        raise ValueError("All problems in a batch must select the same number of records.")
    pools = [build_pool(p) for p in problems]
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
    sel, c, it, vals = _cd_batch_kernel(
        k, jnp.asarray(np.stack(sels)), jnp.asarray(np.stack(cs)),
        n_events=e_max, max_sweeps=max_sweeps, n_grid=n_grid, n_golden=n_golden,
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
