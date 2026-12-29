"""Djura and SuiteSpot on one selection problem.

The target and the candidate table are computed by Djura itself (version 2.3.0); the identical problem
is then built in SuiteSpot, and every suite is scored by the functions below in double precision,
independently of either search code.  Modelled on benchmarks/compare_cs_matlab.py of SuiteSpot.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
from scipy.stats import ksone, norm

SIGMA_FIXED = 1.0e-6   # a coordinate with a smaller target standard deviation is fixed by the conditioning


@dataclass
class DjuraProblem:
    """What Djura's select() works on, extracted with the calls select() itself makes."""

    names: list            # IM type of every coordinate
    periods: list          # period of every coordinate (nan for a scalar IM)
    im_idxs: dict          # IM type -> coordinate indices
    x: np.ndarray          # (N, D) log IMs of every candidate, unscaled
    mu: np.ndarray         # (D,) target mean of ln IM
    sigma: np.ndarray      # (D,) target standard deviation of ln IM
    corr: np.ndarray       # (D, D) target correlations
    alpha: np.ndarray      # (D,) power of the scale factor each IM follows
    log_sf: np.ndarray     # (N,) log of the scale factor fixed by the conditioning IM (nan if unconditional)
    max_sf: float
    eqid: np.ndarray       # (N,) earthquake id
    rsn: np.ndarray        # (N,) record sequence number
    pool_pos: np.ndarray   # (N,) position of each candidate in Djura's pool
    n_meta: int            # records in the metadata (the pool is H1 then H2 when one component is selected)

    @property
    def usable(self) -> np.ndarray:
        """Candidates whose fixed scale factor is within the bounds."""
        if not np.all(np.isfinite(self.log_sf)):
            return np.ones(len(self.x), dtype=bool)
        lim = np.log(self.max_sf)
        return (self.log_sf >= -lim - 1e-12) & (self.log_sf <= lim + 1e-12)


def djura_objects(inp: dict, **over):
    """A GCIM object with its target built."""
    from djura.record_selection import GCIM

    # Djura reads '_' in a key as '-'; do the same here so that an override replaces the input's value.
    d = {k.replace("_", "-"): v for k, v in copy.deepcopy(inp).items()}
    d.update({k.replace("_", "-"): v for k, v in over.items()})
    g = GCIM(data=d, conditional=d.get("im-star") is not None)
    g.create()
    return g


def extract_problem(g, n: int, context_limits: dict | None = None) -> DjuraProblem:
    """The arrays of _GCIMSelect.select (Djura 2.3.0), obtained by the same calls in the same order."""
    p = g._parent
    oc = g.output_create
    tg = oc["target"]
    num_components = oc["num_components"]
    component_definition = "rotd50" if num_components == 1 else oc["component_definition"]
    imi = tg["IMi"]
    alpha_hash = p._get_alpha(list(imi.keys()))
    im_star_db = p._get_im_star_db()
    im_known, context, f1, f2, rsn, eq_id, allowed = p._filter_database(
        imi, int(n), context_limits or {}, num_components, component_definition)
    if im_star_db is not None:
        alpha_hash.update(p._get_alpha([oc["im-star"]["type"]]))
        im_star_db = np.asarray(im_star_db)[allowed]
    imi_db, mu, sigma, corr, alpha, cov = p._combine_imi(im_known, tg, alpha_hash, len(rsn))
    names, periods = [None] * len(mu), [np.nan] * len(mu)
    for name, idxs in tg["im_idxs"].items():
        per = list(np.asarray(imi[name], dtype=float).ravel()) if np.size(imi[name]) else [np.nan] * len(idxs)
        for k, j in enumerate(idxs):
            names[j], periods[j] = name, float(per[k]) if k < len(per) else np.nan
    if im_star_db is not None:
        a_star = alpha_hash[oc["im-star"]["type"]]
        log_sf = (np.log(float(oc["im-star"]["value"])) - np.log(im_star_db)) / a_star
    else:
        log_sf = np.full(len(rsn), np.nan)
    return DjuraProblem(
        names=names, periods=periods, im_idxs={k: list(map(int, v)) for k, v in tg["im_idxs"].items()},
        x=np.log(np.asarray(imi_db, dtype=np.float64)), mu=np.asarray(mu, dtype=np.float64),
        sigma=np.asarray(sigma, dtype=np.float64), corr=np.asarray(corr, dtype=np.float64),
        alpha=np.asarray(alpha, dtype=np.float64), log_sf=np.asarray(log_sf, dtype=np.float64),
        max_sf=float(g.data["max-scaling-factor"]), eqid=np.asarray(eq_id).astype(np.int64),
        rsn=np.asarray(rsn).astype(np.int64), pool_pos=np.asarray(allowed).astype(np.int64),
        n_meta=len(g.metadata["RSN"]))


def djura_suite_rows(dp: DjuraProblem, best: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``dp.x`` and log scale factors of the suite Djura returned."""
    sel = np.asarray(best["Rec_ID"]).astype(np.int64)
    comp = np.asarray(best["gm_components"]).astype(str)
    pos = sel + np.where(comp == "H2", dp.n_meta, 0)
    row_of = {int(a): i for i, a in enumerate(dp.pool_pos)}
    rows = np.array([row_of[int(q)] for q in pos], dtype=np.int64)
    return rows, np.log(np.asarray(best["sf"], dtype=np.float64))


# ---------------------------------------------------------------------------------------------------
# Scores, independent of both search codes
# ---------------------------------------------------------------------------------------------------

def scaled(dp: DjuraProblem, rows, log_scales) -> np.ndarray:
    return dp.x[np.asarray(rows)] + np.asarray(log_scales, dtype=np.float64)[:, None] * dp.alpha[None, :]


def objective_divn(dp: DjuraProblem, rows, log_scales) -> float:
    """The quantity Djura's greedy search reduces: weights 1 and 2, standard deviation with divisor n,
    unit IM weights (numba_utils.greedy_algorithm_fast and the 'initial error' of _GCIMSelect.select)."""
    y = scaled(dp, rows, log_scales)
    return float(np.sum((y.mean(0) - dp.mu) ** 2) + 2.0 * np.sum((y.std(0, ddof=0) - dp.sigma) ** 2))


def objective_eq1(dp: DjuraProblem, rows, log_scales) -> float:
    """Eq. (1) of the SuiteSpot paper: the same with the sample standard deviation (divisor n - 1)."""
    y = scaled(dp, rows, log_scales)
    return float(np.sum((y.mean(0) - dp.mu) ** 2) + 2.0 * np.sum((y.std(0, ddof=1) - dp.sigma) ** 2))


def djura_errors(dp: DjuraProblem, rows, log_scales) -> tuple[float, float]:
    """Djura's own error measures (_estimate_errors): largest error of the median and of the standard
    deviation (divisor n) over the IMs, in percent, leaving out the conditioning IM."""
    y = scaled(dp, rows, log_scales)
    live = dp.sigma > SIGMA_FIXED
    med = np.exp(y[:, live].mean(0))
    sd = y[:, live].std(0, ddof=0)
    return (float(np.max(np.abs(med / np.exp(dp.mu[live]) - 1.0)) * 100.0),
            float(np.max(np.abs(sd / dp.sigma[live] - 1.0)) * 100.0))


def ks_rejections(dp: DjuraProblem, rows, log_scales, alpha: float = 0.05) -> tuple[int, float]:
    """Number of IMs whose Kolmogorov-Smirnov test against the target lognormal rejects at ``alpha``,
    with Djura's critical value ksone.ppf(1 - alpha / 2, n), and the largest KS statistic.  The
    conditioning IM is left out."""
    y = scaled(dp, rows, log_scales)
    live = dp.sigma > SIGMA_FIXED
    z = np.sort((y[:, live] - dp.mu[live]) / dp.sigma[live], axis=0)
    n = z.shape[0]
    cdf = norm.cdf(z)
    hi = np.arange(1, n + 1)[:, None] / n
    lo = np.arange(0, n)[:, None] / n
    ks = np.maximum(np.abs(hi - cdf), np.abs(cdf - lo)).max(0)
    crit = ksone.ppf(1 - alpha / 2, n)
    return int(np.sum(ks > crit)), float(ks.max())


def correlation_rmse(dp: DjuraProblem, rows, log_scales) -> float:
    y = scaled(dp, rows, log_scales)
    live = dp.sigma > SIGMA_FIXED
    c = np.corrcoef(y[:, live].T)
    t = dp.corr[np.ix_(live, live)]
    iu = np.triu_indices(c.shape[0], 1)
    return float(np.sqrt(np.mean((c[iu] - t[iu]) ** 2)))


def check_suite(dp: DjuraProblem, rows, log_scales) -> dict:
    rows = np.asarray(rows)
    ls = np.asarray(log_scales, dtype=np.float64)
    lim = np.log(dp.max_sf)
    _, counts = np.unique(dp.eqid[rows], return_counts=True)
    fixed_ok = True
    if np.all(np.isfinite(dp.log_sf)):
        fixed_ok = bool(np.allclose(ls, dp.log_sf[rows], rtol=0, atol=1e-9))
    return dict(unique=len(np.unique(rows)) == len(rows),
                scale_in_bounds=bool(np.all((ls >= -lim - 1e-9) & (ls <= lim + 1e-9))),
                scale_as_conditioned=fixed_ok,
                max_per_event=int(counts.max()), n_events=int(len(counts)),
                n_recordings=int(len(np.unique(dp.pool_pos[rows] % dp.n_meta))))


def score(dp: DjuraProblem, rows, log_scales) -> dict:
    med_err, sd_err = djura_errors(dp, rows, log_scales)
    n_rej, ks_max = ks_rejections(dp, rows, log_scales)
    return dict(objective_divn=objective_divn(dp, rows, log_scales), objective_eq1=objective_eq1(dp, rows, log_scales),
                median_error_pct=med_err, std_error_pct=sd_err, ks_rejections=n_rej, ks_max=ks_max,
                correlation_rmse=correlation_rmse(dp, rows, log_scales), **check_suite(dp, rows, log_scales))


# ---------------------------------------------------------------------------------------------------
# The same problem in SuiteSpot
# ---------------------------------------------------------------------------------------------------

def suitespot_problem(dp: DjuraProblem, n: int, divisor: str = "n", max_per_event: int | None = None,
                      band_sigma: float | None = None, weight_corr: float = 0.0):
    """Djura's problem as a suitespot.SelectionProblem: its candidates, target, scale rule and bounds, no
    band and no cap on records per earthquake unless given.

    divisor="n":   the objective of Djura's greedy search.  Since s_n = s_{n-1} sqrt((n-1)/n),
                   (s_n - sigma)^2 = ((n-1)/n) (s_{n-1} - sigma sqrt(n/(n-1)))^2, so it is Eq. (1) with the
                   target standard deviations multiplied by sqrt(n/(n-1)) and the weight of the
                   standard-deviation term by (n-1)/n, exactly (as in compare_cs_matlab.py).
    divisor="n-1": Eq. (1) of the SuiteSpot paper.
    """
    import suitespot
    from suitespot import Component, SelectionProblem, TargetSet

    if divisor == "n":
        sd_t, w_sd = dp.sigma * np.sqrt(n / (n - 1)), 2.0 * (n - 1) / n
    elif divisor == "n-1":
        sd_t, w_sd = dp.sigma, 2.0
    else:
        raise ValueError(divisor)
    comps = []
    order = []
    for name, idxs in dp.im_idxs.items():
        a = dp.alpha[idxs]
        assert np.all(a == a[0]), name
        per = np.array([dp.periods[j] if np.isfinite(dp.periods[j]) else 0.0 for j in idxs])
        comps.append(Component(name, per, dp.mu[idxs], sd_t[idxs], 1.0, float(a[0])))
        order += list(idxs)
    order = np.array(order)
    assert np.array_equal(order, np.arange(len(dp.mu))), "coordinates are not stored component by component"
    corr = dp.corr.copy()
    fixed = dp.sigma <= SIGMA_FIXED
    corr[fixed, :] = 0.0
    corr[:, fixed] = 0.0
    np.fill_diagonal(corr, 1.0)
    ts = TargetSet(tuple(comps), corr)
    n_rec = dp.x.shape[0]
    conditional = bool(np.all(np.isfinite(dp.log_sf)))
    prob = SelectionProblem(
        targets=ts, x=dp.x, valid=np.ones(n_rec, dtype=bool), eqid=dp.eqid, n_select=int(n),
        max_per_event=int(max_per_event if max_per_event is not None else n_rec),
        scale_min=1.0 / dp.max_sf, scale_max=dp.max_sf, band_sigma=band_sigma,
        weight_mean=1.0, weight_std=w_sd, weight_corr=float(weight_corr), is_scaled=True,
        record_ids=np.arange(n_rec), fixed_log_scale=dp.log_sf if conditional else None)
    assert suitespot.__version__ == "1.0.0"
    return prob


def timed(fn, repeats: int = 3):
    """Cold time (first call) and the median of ``repeats`` further calls, as in the SuiteSpot benchmarks."""
    t = time.perf_counter()
    out = fn()
    cold = time.perf_counter() - t
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, cold, float(np.median(times))
