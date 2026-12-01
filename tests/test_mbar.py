#!/usr/bin/env python3
"""utils/estimators.py's equilibrium estimators against pymbar 4 and closed forms.

GroScore-FE (fe-2.0) scores every leg with mbar() and bar_pair() on the energy
differences of a lambda ladder and subsamples each state with
statistical_inefficiency(). None of them may depend on pymbar at run time (see
estimators.py), so they are pinned here:

  1. mbar() on a harmonic ladder with a closed-form answer: f_k within 4 standard
     errors of exact, and the standard error within 25% of the scatter over 40
     independent ladders.
  2. mbar() and its covariance and overlap matrix against pymbar.MBAR on the same
     u_kn, to 1e-6 kT.
  3. bar_pair() against pymbar.bar, value and Bennett uncertainty, for equal and
     unequal sample counts.
  4. statistical_inefficiency() against pymbar.timeseries on an AR(1) series (fast
     lag stepping), and the full lag sum fe_analysis.py uses against the AR(1)
     closed form (1 + phi) / (1 - phi).

Sections 2-4 SKIP when pymbar is not installed (it is a test-only dependency).

Run:  python3 tests/test_mbar.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
import estimators as est

FAIL = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def harmonic_ladder(rng, lams, sigma0=0.3, kspr=40.0, n=400):
    """x ~ N(0, s_l^2), 1/s_l^2 = 1/sigma0^2 + l k; u_l(x) = 0.5 l k x^2 (kT).
    Exact f_l = 0.5 ln(1 + l k sigma0^2)."""
    xs = [rng.normal(0.0, 1.0 / math.sqrt(1 / sigma0 ** 2 + l * kspr), n) for l in lams]
    x = np.concatenate(xs)
    u = np.array([0.5 * l * kspr * x ** 2 for l in lams])
    exact = np.array([0.5 * math.log(1 + l * kspr * sigma0 ** 2) for l in lams])
    return u, [n] * len(lams), exact


def main():
    rng = np.random.default_rng(7)
    lams = [0.0, 0.05, 0.15, 0.35, 0.65, 1.0]

    # 1. closed form, and the error bar against the scatter
    u, N, exact = harmonic_ladder(rng, lams)
    f, dF, W, O = est.mbar(u, N)
    z = np.abs(f - exact) / np.where(dF[0] > 0, dF[0], 1)
    check(bool((z[1:] < 4).all()), "mbar recovers the closed form (max |z| %.2f)" % z[1:].max())
    check(np.allclose(W.sum(0), 1.0), "MBAR weights: every column sums to 1")
    check(np.allclose(O.sum(1), 1.0), "overlap matrix: every row sums to 1")
    ends = []
    for rep in range(40):
        u2, N2, _ = harmonic_ladder(rng, lams)
        f2, dF2, _, _ = est.mbar(u2, N2)
        ends.append((f2[-1], dF2[0, -1]))
    ends = np.array(ends)
    ratio = ends[:, 1].mean() / ends[:, 0].std(ddof=1)
    check(0.75 < ratio < 1.33, "asymptotic error / scatter over 40 ladders = %.2f" % ratio)

    try:
        import pymbar
        from pymbar import timeseries
    except ImportError:
        print("SKIP  pymbar not installed: sections 2-4")
        return finish()

    # 2. against pymbar.MBAR
    m = pymbar.MBAR(u, np.array(N), solver_protocol="robust")
    res = m.compute_free_energy_differences()
    check(np.allclose(f, res["Delta_f"][0], atol=1e-6),
          "mbar f_k matches pymbar (max diff %.1e)" % np.abs(f - res["Delta_f"][0]).max())
    check(np.allclose(dF, res["dDelta_f"], atol=1e-6),
          "mbar covariance matches pymbar (max diff %.1e)" % np.abs(dF - res["dDelta_f"]).max())
    Op = m.compute_overlap()["matrix"]
    check(np.allclose(O, Op, atol=1e-8), "overlap matrix matches pymbar")

    # 3. bar_pair against pymbar.bar
    for nf, nr in ((300, 300), (500, 180)):
        x0 = rng.normal(0, 1, nf)
        x1 = rng.normal(0.4, 0.8, nr)
        uf = lambda x: 0.5 * 2.0 * (x - 0.6) ** 2 - 0.5 * x ** 2     # u1 - u0
        wf, wr = uf(x0), -uf(x1)
        d, s = est.bar_pair(wf, wr)
        p = pymbar.other_estimators.bar(wf, wr, uncertainty_method="BAR")
        check(abs(d - p["Delta_f"]) < 1e-6 and abs(s - p["dDelta_f"]) < 1e-6,
              "bar_pair (%d/%d samples) = %.6f +- %.6f, pymbar %.6f +- %.6f"
              % (nf, nr, d, s, p["Delta_f"], p["dDelta_f"]))

    # 4. statistical inefficiency
    phi = 0.9
    e = np.random.default_rng(11).normal(size=200000)
    x = np.zeros(e.size)
    for i in range(1, x.size):
        x[i] = phi * x[i - 1] + e[i]
    g = est.statistical_inefficiency(x)
    gp = timeseries.statistical_inefficiency(x, fast=True)
    exact_g = (1 + phi) / (1 - phi)
    gs = est.statistical_inefficiency(x, fast=False)
    check(abs(g - gp) < 1e-6 * gp, "statistical_inefficiency (fast) %.3f, pymbar %.3f" % (g, gp))
    # The fast lag stepping overestimates by 15-25% here (conservative); the full
    # sum, which fe_analysis.py uses, is what must land on the closed form.
    check(abs(gs - exact_g) / exact_g < 0.15,
          "AR(1) closed form %.1f, full-sum estimate %.2f" % (exact_g, gs))
    idx = est.subsample(100, 3.2)
    check(idx[-1] == 99 and np.all(np.diff(idx) == 4), "subsample keeps the last sample, stride ceil(g)")
    return finish()


def finish():
    if FAIL:
        print("\n%d check(s) FAILED" % len(FAIL))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
