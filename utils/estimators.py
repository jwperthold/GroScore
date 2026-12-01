#!/usr/bin/env python3
"""Free-energy estimators shared by groscore.py and groscore_fe.py.

Currently the Bennett Acceptance Ratio (BAR) and the overlap statistic that
gates it. The Crooks average and CGI stay where they are; see tests/test_cgi.py
for why those three copies are pinned by test rather than shared.

CONVENTIONS, stated once, because getting either wrong is silent.

  Sign. `fwd` is the forward work of a leg and `rev` is the reverse work IN ITS
  OWN SIGN, NOT negated. That is the convention the Crooks relation is written
  in, P_f(W) / P_r(-W) = exp((W - dG) / RT), and it is the convention
  groscore_fe.py already stores (its `rev` arrays are raw; _stream_avg negates
  internally). It is also pymbar's, verified empirically rather than from its
  docstring, which is silent, and against bar_zero's header formula, which is
  written for the negated quantity and contradicts its own code.

  groscore.py is the exception: its `pushes` are already sign-ALIGNED, because
  job.run calls integrate.py without -r for both directions so the reversed
  force integral flips the sign for free. That call site must pass -pushes. The
  negation is done there rather than here so this module has exactly one
  convention and the asymmetry stays visible where it originates.

  Units. Works are kJ/mol and `rt` is RT in kJ/mol. The solver reduces to kT
  internally and converts back, so callers never see kT.

Nothing here raises, and nothing here returns a number with a caveat attached.
Every entry point returns either a value and an empty reason, or NaN and a
reason token. There is deliberately no third state: a BAR value carrying a flag
still gets plotted and regressed by everything that does not read the flag.
"""

import numpy as np
from scipy.special import logsumexp

# Three cycles, matching N_MIN_OVL and the ncyc >= 3 gate CGI already uses in
# groscore_fe.py, so the two estimators agree about when there is enough data.
BAR_MIN_N = 3

# Bisection halves the bracket each pass, so 45 passes take a 1000 kT bracket to
# 3e-11 kT. Fixed count with no early exit: an early exit needs per-row
# branching, which would cost the vectorisation that makes the bootstrap
# affordable at all.
_BISECT_ITERS = 45


def overlap_count(fwd, rev):
    """How many of the 2n works lie inside the OTHER direction's observed range.

    Order statistics only, no distributional assumption, which is the point:
    this gates BAR, and BAR assumes no distribution either. Returns 0 when the
    forward and sign-aligned reverse works are cleanly separated, which is the
    condition under which every bidirectional estimator is extrapolating rather
    than measuring.
    """
    f = np.asarray(fwd, dtype=float).ravel()
    r = -np.asarray(rev, dtype=float).ravel()          # sign-aligned reverse
    if f.size == 0 or r.size == 0:
        return 0
    if not (np.isfinite(f).all() and np.isfinite(r).all()):
        return 0
    return int(((f >= r.min()) & (f <= r.max())).sum()
               + ((r >= f.min()) & (r <= f.max())).sum())


def _fzero(dF, WF, WR, M):
    """Bennett's implicit function, vectorised over rows. Zero at the BAR root.

    This is pymbar's bar_zero. It is MONOTONICALLY INCREASING in dF, which is
    what lets the bisection below be branch-free: fzero > 0 means dF is too
    large. WF/WR are (n_rows, n_samples) in kT; dF is (n_rows,) in kT.
    """
    d = np.atleast_1d(dF)[:, None]
    lf = -np.logaddexp(0.0, M + WF - d)
    lr = -np.logaddexp(0.0, -(M - WR - d))
    return logsumexp(lf, axis=1) - logsumexp(lr, axis=1)


def _bar_rows_kt(WF, WR):
    """BAR for every row of WF/WR, in kT. NaN where the root is not bracketed.

    WF, WR: (n_rows, n_samples) arrays of forward and reverse work in kT, the
    reverse in its own sign.
    """
    WF = np.atleast_2d(WF)
    WR = np.atleast_2d(WR)
    nF, nR = WF.shape[1], WR.shape[1]
    M = np.log(float(nF) / float(nR))

    lo_seed = np.minimum(WF.min(1), -WR.max(1))
    hi_seed = np.maximum(WF.max(1), -WR.min(1))
    span = hi_seed - lo_seed
    lo = lo_seed - 10.0 - span
    hi = hi_seed + 10.0 + span

    # A bracket that does not straddle the root would give a confident wrong
    # answer, which is the one outcome this module exists to prevent. Two extra
    # evaluations out of 47.
    with np.errstate(invalid="ignore"):
        bad = ~((_fzero(lo, WF, WR, M) < 0) & (_fzero(hi, WF, WR, M) > 0))
        for _ in range(_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            z = _fzero(mid, WF, WR, M)
            hi = np.where(z > 0, mid, hi)
            lo = np.where(z > 0, lo, mid)

    out = 0.5 * (lo + hi)
    out[bad] = np.nan
    return out


def _validate(f, r, min_n, require_overlap):
    """Shared precondition check. Returns a reason token, or "" if the inputs
    are usable.

    Ordered cheapest and most decisive first, and run BEFORE any solve, so a
    zero-overlap leg costs nothing. That ordering is what makes the classic
    engine, where essentially every leg is rejected here, effectively free.
    """
    if f.size != r.size:
        return "BAR_UNPAIRED"
    if not (np.isfinite(f).all() and np.isfinite(r).all()):
        return "BAR_NONFINITE"
    if f.size < min_n:
        return "BAR_N_LT_%d" % min_n
    if require_overlap and overlap_count(f, r) == 0:
        return "BAR_NO_OVERLAP"
    return ""


def bar(fwd, rev, rt, min_n=BAR_MIN_N, require_overlap=True):
    """BAR for one leg. Returns (value_kJ_per_mol, reason).

    reason is "" on success, and on failure the value is NaN and reason is one
    of BAR_UNPAIRED, BAR_NONFINITE, BAR_N_LT_<n>, BAR_NO_OVERLAP,
    BAR_UNBRACKETED.

    require_overlap defaults True and should stay True for anything written to a
    score file. None of the catastrophic inputs is detectable from the solver's
    own output: identical works with no overlap return a confident finite value,
    a single cycle returns a finite value, and real data at 132 RT dissipation
    returns a finite value with the wrong sign. The solver brackets cleanly in
    every one of those cases. overlap_count == 0 is the only check that catches
    them, which is why it is not optional in practice.
    """
    f = np.asarray(fwd, dtype=float).ravel()
    r = np.asarray(rev, dtype=float).ravel()
    reason = _validate(f, r, min_n, require_overlap)
    if reason:
        return float("nan"), reason
    v = _bar_rows_kt(f[None, :] / rt, r[None, :] / rt)[0] * rt
    if not np.isfinite(v):
        return float("nan"), "BAR_UNBRACKETED"
    return float(v), ""


def bar_bootstrap(fwd, rev, rt, idx, require_overlap=True):
    """One BAR per bootstrap row, in kJ/mol. NaN where a row is unusable.

    idx is an (n_rows, n_cycles) index array. Pass a PREFIX of the caller's
    existing shared index rather than drawing a new one: in groscore_fe.py the
    same index resamples every leg, so slicing it keeps the intro/unbind pairing
    that makes the combined dG_bind interval carry their covariance.

    A resample can lose overlap even when the full sample has it, so the overlap
    test is applied per row and the losers become NaN. Callers use np.nanstd,
    exactly as the CGI block already does.
    """
    f = np.asarray(fwd, dtype=float).ravel()
    r = np.asarray(rev, dtype=float).ravel()
    if _validate(f, r, 1, False):
        return np.full(np.shape(idx)[0], np.nan)

    WF = f[idx] / rt
    WR = r[idx] / rt
    out = _bar_rows_kt(WF, WR) * rt

    if require_overlap:
        # Same order statistic as overlap_count, vectorised: two comparisons
        # over the array, negligible beside 45 logaddexp passes.
        A = f[idx]
        B = -r[idx]
        amin, amax = A.min(1)[:, None], A.max(1)[:, None]
        bmin, bmax = B.min(1)[:, None], B.max(1)[:, None]
        n_in = (((A >= bmin) & (A <= bmax)).sum(1)
                + ((B >= amin) & (B <= amax)).sum(1))
        out = np.where(n_in == 0, np.nan, out)
    return out


# ============================================================================
# EQUILIBRIUM ESTIMATORS, for the lambda-state ladders of GroScore-FE (fe-2.0).
#
# Every sample here comes from a state at equilibrium, so the inputs are reduced
# potentials rather than works: u_kn[k, n] is the energy of sample n in state k, in
# kT, and any constant added to one sample's column (the same for every k) changes
# nothing, which is why the energy DIFFERENCES GROMACS writes to dhdl.xvg can be
# used as they are. Samples are ordered by the state they were drawn in: the first
# N_k[0] from state 0, then N_k[1] from state 1, and so on.
#
# Numpy and scipy only, like the rest of this module. tests/test_mbar.py checks
# mbar(), bar_pair() and statistical_inefficiency() against pymbar 4.
# ============================================================================


def statistical_inefficiency(x, mintime=3, fast=True):
    """g = 1 + 2 tau of a time series (pymbar's estimator): the number of
    consecutive samples that carry one independent one. Summed up to the first
    non-positive autocorrelation after `mintime` lags; with `fast` the lag step
    grows by one each time, as in pymbar, which is exact enough for subsampling and
    keeps a 10^4-sample series to a few hundred dot products. 1.0 for a constant or
    too short a series."""
    a = np.asarray(x, dtype=float).ravel()
    n = a.size
    if n < 2:
        return 1.0
    d = a - a.mean()
    s2 = float(np.dot(d, d)) / n
    if s2 <= 0.0 or not np.isfinite(s2):
        return 1.0
    g, t, inc = 1.0, 1, 1
    while t < n - 1:
        c = float(np.dot(d[:n - t], d[t:])) / ((n - t) * s2)
        if c <= 0.0 and t > mintime:
            break
        g += 2.0 * c * (1.0 - float(t) / n) * inc
        t += inc
        if fast:
            inc += 1
    return max(1.0, g)


def subsample(n, g):
    """Indices of a series of length n kept at stride g (rounded up, at least 1),
    counted back from the END, so the last, best-equilibrated sample is always kept."""
    stride = max(1, int(np.ceil(g - 1e-9)))
    return np.arange(n - 1, -1, -stride)[::-1]


def _mbar_log_denom(f, u_kn, logN):
    return logsumexp(f[:, None] - u_kn + logN[:, None], axis=0)


def mbar(u_kn, N_k, tol=1e-9, max_newton=200):
    """MBAR (Shirts & Chodera 2008). Returns (f_k, dF_kk, W_nk, O_kk) or raises
    ValueError on unusable input.

      f_k    dimensionless free energies, kT, f_0 = 0
      dF_kk  asymptotic standard error of f_j - f_i, kT
      W_nk   the MBAR weight of sample n in state k (each column sums to 1)
      O_kk   the overlap matrix, O_ij = N_j sum_n W_ni W_nj (rows sum to 1)

    Solved as pymbar does it: a few self-consistent iterations to get close, then
    Newton-Raphson on the convex MBAR objective with f_0 held at 0. The covariance
    is pymbar's 'svd-ew' form, Theta = V S (I - S V' N V S)^+ S V'."""
    u = np.asarray(u_kn, dtype=float)
    N_k = np.asarray(N_k, dtype=float)
    K, N = u.shape
    if N_k.size != K or int(round(N_k.sum())) != N:
        raise ValueError("u_kn is %dx%d but N_k sums to %g over %d states"
                         % (K, N, N_k.sum(), N_k.size))
    if not np.isfinite(u).all():
        raise ValueError("u_kn holds non-finite energies")
    if (N_k <= 0).any():
        raise ValueError("every state needs samples")
    logN = np.log(N_k)

    # Start from the exponential average of each state's samples into the next,
    # chained: close enough for Newton to converge in a handful of steps.
    f = np.zeros(K)
    off = np.concatenate([[0], np.cumsum(N_k.astype(int))])
    for k in range(1, K):
        s = slice(off[k - 1], off[k])
        f[k] = f[k - 1] - (logsumexp(-(u[k, s] - u[k - 1, s])) - np.log(N_k[k - 1]))
    for _ in range(20):
        ld = _mbar_log_denom(f, u, logN)
        f = -logsumexp(-u - ld[None, :], axis=1)
        f -= f[0]

    def objective(fr):
        ff = np.concatenate([[0.0], fr])
        ld = _mbar_log_denom(ff, u, logN)
        return ld.sum() - (N_k * ff).sum(), ff, ld

    obj, ff, ld = objective(f[1:])
    for _ in range(max_newton):
        W = np.exp(ff[:, None] - u - ld[None, :])          # (K, N), rows sum to 1
        grad = N_k * W.sum(1) - N_k
        NW = N_k[:, None] * W
        H = -NW @ NW.T + np.diag(N_k * W.sum(1))
        g, Hr = grad[1:], H[1:, 1:]
        if np.max(np.abs(g)) < tol * max(1.0, N_k.max()):
            break
        try:
            step = -np.linalg.solve(Hr, g)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(Hr, g, rcond=None)[0]
        # Backtracking: the objective is convex, so a halved step always ends up
        # lower once it is small enough.
        t = 1.0
        while t > 1e-8:
            o2, ff2, ld2 = objective(ff[1:] + t * step)
            if o2 <= obj + 1e-12 * abs(obj):
                break
            t *= 0.5
        if t <= 1e-8:
            break
        obj, ff, ld = o2, ff2, ld2
    f = ff
    Wn = np.exp(f[None, :] - u.T - ld[:, None])             # (N, K)
    Wn /= Wn.sum(0, keepdims=True)

    U, S, Vt = np.linalg.svd(Wn, full_matrices=False)
    V = Vt.T
    Sg = np.diag(S)
    A = np.eye(K) - Sg @ V.T @ np.diag(N_k) @ V @ Sg
    Theta = V @ Sg @ np.linalg.pinv(A, rcond=1e-10) @ Sg @ V.T
    d = np.diag(Theta)
    var = d[:, None] + d[None, :] - 2.0 * Theta
    dF = np.sqrt(np.clip(var, 0.0, None))
    O = N_k[None, :] * (Wn.T @ Wn)
    return f, dF, Wn, O


def bar_pair(w_f, w_r):
    """BAR between two states from forward and reverse energy differences, in kT.

    w_f = u_j - u_i on samples of state i, w_r = u_i - u_j on samples of state j
    (each in its own sign, as everywhere in this module). The two sets need not be
    the same size. Returns (dF, sd) with Bennett's asymptotic variance, pymbar's
    'BAR' uncertainty; (nan, nan) when the root is not bracketed or the input is
    unusable."""
    wf = np.asarray(w_f, dtype=float).ravel()
    wr = np.asarray(w_r, dtype=float).ravel()
    if wf.size == 0 or wr.size == 0 or not (np.isfinite(wf).all() and np.isfinite(wr).all()):
        return float("nan"), float("nan")
    dF = float(_bar_rows_kt(wf[None, :], wr[None, :])[0])
    if not np.isfinite(dF):
        return float("nan"), float("nan")
    nF, nR = float(wf.size), float(wr.size)
    M = np.log(nF / nR)
    lfF = -np.logaddexp(0.0, M + wf - dF)
    lfR = -np.logaddexp(0.0, -(M - wr - dF))
    # <f^2>/<f>^2 from logs, so a wide distribution cannot overflow.
    rF = np.exp(logsumexp(2 * lfF) - np.log(nF) - 2 * (logsumexp(lfF) - np.log(nF)))
    rR = np.exp(logsumexp(2 * lfR) - np.log(nR) - 2 * (logsumexp(lfR) - np.log(nR)))
    var = rF / nF + rR / nR - (nF + nR) / (nF * nR)
    return dF, float(np.sqrt(max(var, 0.0)))
