#!/usr/bin/env python3
"""utils/fe_analysis.py end to end, on synthetic ladders with known free energies.

Every file is written in the layout GROMACS 2026 gives a state of an mdrun
-multidir -replex run with calc-lambda-neighbors = -1 (the legends and columns of
dhdl.xvg, the 'Repl ex' lines and the closing statistics of hremd.log), and
fe_analysis.py is run on them as job_fe.run runs it.

  1. bound: N independent interface springs switched on, k = l k_inter, whose free
     energy is 0.5 kT sum_j ln(1 + k_inter s_j^2 / kT). The ladder is the one
     fe_protocol.measured_schedule() places from l = 0 samples, so the setup's
     schedule is exercised too. The first 10% of every state is drawn from the
     wrong distribution and must be dropped by --equil-ps.
  2. a ramp stage: the Hamiltonian GROMACS with pull-coordN-initB gives a stage
     (fe_protocol.py, THE CYCLE), on Gaussian coordinates. A spring fading
     k_a -> k_b while its reference moves a -> b (the interface springs), and one
     switched on the same way (the Boresch distance), each on a weak harmonic
     background, so every state is Gaussian and the free energy is exact. dH/dl is
     merge request 6572's: 0.5 (k_b - k_a) dev^2 - k(l) dev (b - a). Run on stage
     I's own ladder with --span, which must add the ramp lambda of every state.
  4. the exchange statistics: acceptance from the closing block, round trips from
     the 'Repl ex' lines, against the values the synthetic log was built with.
  5. refusals: a dhdl.xvg without every state's energy, and states out of order,
     exit 1 and write nothing.

Run:  python3 tests/test_fe_analysis.py
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "utils"))
import fe_protocol as P

T = 310.0
kT = P.kT(T)
FAIL = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def write_dhdl(path, lams, k, dhdl, dH, dt=2.0):
    with open(path, "w") as f:
        f.write("# This file was created by a synthetic test\n")
        f.write('@    title "dH/d\\xl\\f{}, \\xD\\f{}H"\n')
        f.write('@    xaxis  label "Time (ps)"\n')
        f.write('@ s0 legend "dH/d\\xl\\f{} restraint-lambda = %.4f"\n' % lams[k])
        for j, l in enumerate(lams):
            f.write('@ s%d legend "\\xD\\f{}H \\xl\\f{} to %.4f"\n' % (j + 1, l))
        f.write('@ s%d legend "pV (kJ/mol)"\n' % (len(lams) + 1))
        for i in range(len(dhdl)):
            f.write("%.4f %.7g %s 27.1\n" % (i * dt, dhdl[i], " ".join("%.7g" % x for x in dH[i])))


def write_log(path, K, nattempt, p_acc, rng):
    """A replica-exchange log: alternate even/odd neighbour attempts, each accepted
    with p_acc, and the closing statistics GROMACS prints."""
    acc = np.zeros(K - 1)
    tried = np.zeros(K - 1)
    conf = list(range(K))
    last = [None] * K
    last[0], last[K - 1] = 0, K - 1
    trips = 0.0
    with open(path, "w") as f:
        for a in range(nattempt):
            line, swaps = "Repl ex ", []
            for i in range(a % 2, K - 1, 2):
                tried[i] += 1
                if rng.random() < p_acc:
                    acc[i] += 1
                    swaps.append(i)
            i = 0
            toks = []
            while i < K:
                if i in swaps:
                    toks.append("%2d x %2d" % (i, i + 1))
                    conf[i], conf[i + 1] = conf[i + 1], conf[i]
                    i += 2
                else:
                    toks.append("%2d" % i)
                    i += 1
            f.write(line + "   ".join(toks) + "\n")
            for end in (0, K - 1):
                c = conf[end]
                if last[c] is not None and last[c] != end:
                    trips += 0.5
                last[c] = end
        f.write("\nReplica exchange statistics\n")
        f.write("Repl  %d attempts, %d odd, %d even\n" % (nattempt, nattempt // 2, nattempt - nattempt // 2))
        f.write("Repl  average probabilities:\n")
        f.write("Repl " + "".join("%5d" % i for i in range(K)) + "\n")
        f.write("Repl   " + "".join("%5s" % ("%.2f" % (x / max(t, 1))).lstrip("0") for x, t in zip(acc, tried)) + "\n")
    return acc / np.maximum(tried, 1), trips


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "utils", "fe_analysis.py")] + args,
                       capture_output=True, text=True)
    return r


def read_row(path):
    head = None
    with open(path) as f:
        for line in f:
            if line.startswith("# ID"):
                head = line[1:].split()
            elif not line.startswith("#") and line.strip():
                return dict(zip(head, line.split()))
    return None


def ar1(rng, n, phi):
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    c = math.sqrt(1 - phi * phi)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + c * e[i]
    return x


def bound_case(tmp, rng):
    nspring = 40
    k_in = 12500.0 / nspring
    s0 = rng.uniform(0.03, 0.12, nspring)                 # spread of each pair at l = 0
    exact = 0.5 * kT * np.log(1 + k_in * s0 ** 2 / kT).sum()
    x0 = rng.normal(size=(5000, nspring)) * s0
    u0 = 0.5 * k_in * (x0 ** 2).sum(1) / kT
    sch = P.measured_schedule(u0, rho=k_in * s0 ** 2 / kT)
    lams = sch["lambdas"]
    n, neq, phi = 3000, 300, 0.8
    d = os.path.join(tmp, "bound")
    for k, l in enumerate(lams):
        sd = 1.0 / np.sqrt(1.0 / s0 ** 2 + l * k_in / kT)
        x = np.stack([ar1(rng, n, phi) for _ in range(nspring)], 1) * sd
        x[:neq] += 3.0 * sd                   # unequilibrated start, to be dropped
        u = 0.5 * k_in * (x ** 2).sum(1)
        dH = np.outer(u, np.array(lams) - l)
        os.makedirs(os.path.join(d, "s%02d" % k))
        write_dhdl(os.path.join(d, "s%02d" % k, "dhdl.xvg"), lams, k, u, dH)
    write_log(os.path.join(d, "s00", "hremd.log"), len(lams), 1500, 0.6, rng)
    out = os.path.join(tmp, "res", "X_r1_bound.gs")
    r = run(["--dir", d, "--leg", "bound", "-T", "%g" % T, "--equil-ps", "%g" % (neq * 2.0),
             "--prod-ps", "%g" % ((n - neq) * 2.0 - 2.0), "--id", "X", "--repeat", "1",
             "--lambdas"] + ["%.6f" % l for l in lams] + ["--out", out])
    check(r.returncode == 0, "bound: fe_analysis exits 0 (%s)" % r.stderr.strip()[-200:])
    row = read_row(out)
    for est in ("mbar", "bar", "ti"):
        v, s = float(row["dG_" + est]), float(row["se_" + est])
        tol = 4 * s + (0.25 if est == "ti" else 0.0)    # TI carries a quadrature error too
        check(abs(v - exact) < tol, "bound %s %.3f +- %.3f vs exact %.3f kJ/mol" % (est, v, s, exact))
    check(row["complete"] == "1", "bound: a full record is complete")
    check(float(row["ovl_min"]) > 0.1, "bound: the setup's schedule overlaps (min %.3f)" % float(row["ovl_min"]))
    check("HALVES_DIFFER" not in row["note"] and "INCOMPLETE" not in row["note"],
          "bound: no spurious flags (%s)" % row["note"])
    # Without the equilibration drop the biased start must show.
    r2 = run(["--dir", d, "--leg", "bound", "-T", "%g" % T, "--equil-ps", "0", "--id", "X",
              "--lambdas"] + ["%.6f" % l for l in lams] + ["--out", out + "2"])
    row2 = read_row(out + "2")
    check(r2.returncode == 0 and abs(float(row2["dG_mbar"]) - exact) > abs(float(row["dG_mbar"]) - exact),
          "bound: keeping the unequilibrated start moves the estimate away from exact")


# Stage I of the ramp on two Gaussian coordinates: (background kappa, k_a, k_b, a, b).
# The first is an interface spring fading out on its chord, the second the Boresch
# distance switched on while its reference moves out by the stage's 0.378 nm.
STAGE = P.leg("unbindI")
_K = 12500.0 / 300
COORDS = [(40.0, _K * (1 - STAGE["lam_from"]), _K * (1 - STAGE["lam_to"]), 0.62, 1.01),
          (10.0, P.K_DIST * STAGE["lam_from"], P.K_DIST * STAGE["lam_to"],
           1.10 + STAGE["u_from"], 1.10 + STAGE["u_to"])]


def stage_state(l):
    """Per coordinate (k, m, mean, sd) of state l: H = 0.5 kappa x^2 + 0.5 k (x - m)^2."""
    out = []
    for kap, ka, kb, a, b in COORDS:
        k = ka + l * (kb - ka)
        m = a + l * (b - a)
        out.append((k, m, k * m / (kap + k), math.sqrt(kT / (kap + k))))
    return out


def stage_F(l):
    return sum(0.5 * kT * math.log(kap + k) + 0.5 * kap * k * m * m / (kap + k)
               for (kap, _, _, _, _), (k, m, _, _) in zip(COORDS, stage_state(l)))


def stage_case(tmp, rng):
    lams = list(STAGE["ladder"])
    exact = stage_F(1.0) - stage_F(0.0)
    n, phi = 4000, 0.7
    d = os.path.join(tmp, "unbindI")
    for k, l in enumerate(lams):
        st = stage_state(l)
        x = np.stack([mu + sd * ar1(rng, n, phi) for (_, _, mu, sd) in st], 1)
        def H(lj):
            return sum(0.5 * kap * x[:, c] ** 2 + 0.5 * kk * (x[:, c] - mm) ** 2
                       for c, ((kap, _, _, _, _), (kk, mm, _, _)) in enumerate(zip(COORDS, stage_state(lj))))
        h0 = H(l)
        dH = np.stack([H(lj) - h0 for lj in lams], 1)
        dhdl = np.zeros(n)
        for c, ((kap, ka, kb, a, b), (kk, mm, _, _)) in enumerate(zip(COORDS, st)):
            dev = x[:, c] - mm
            dhdl += 0.5 * (kb - ka) * dev ** 2 - kk * dev * (b - a)
        os.makedirs(os.path.join(d, "s%02d" % k))
        write_dhdl(os.path.join(d, "s%02d" % k, "dhdl.xvg"), lams, k, dhdl, dH)
    acc_true, trips_true = write_log(os.path.join(d, "s00", "hremd.log"), len(lams), 3000, 0.3, rng)
    out = os.path.join(tmp, "res", "X_r1_unbindI.gs")
    r = run(["--dir", d, "--leg", "unbindI", "-T", "%g" % T, "--equil-ps", "100", "--id", "X",
             "--lambdas"] + ["%.6f" % l for l in lams]
            + ["--span", "%g" % STAGE["lam_from"], "%g" % STAGE["lam_to"], "--out", out])
    check(r.returncode == 0, "stage: fe_analysis exits 0 (%s)" % r.stderr.strip()[-200:])
    row = read_row(out)
    for est in ("mbar", "bar", "ti"):
        v, s = float(row["dG_" + est]), float(row["se_" + est])
        tol = 4 * s + (0.3 if est == "ti" else 0.05)
        check(abs(v - exact) < tol, "stage %s %.3f +- %.3f vs exact %.3f kJ/mol" % (est, v, s, exact))
    check(row["note"] in ("-", "LOW_ACCEPTANCE"), "stage: no estimator flags (%s)" % row["note"])
    states = os.path.join(tmp, "res", "X_r1_unbindI_states.gs")
    F = np.loadtxt(states, comments="#")
    check(F.shape == (len(lams), 12), "the states table has one row per state and a lambda_ramp column")
    want = STAGE["lam_from"] + np.array(lams) * (STAGE["lam_to"] - STAGE["lam_from"])
    check(np.abs(F[:, 2] - want).max() < 1e-4, "lambda_ramp is the state's lambda on the whole ramp")
    fk = np.array([stage_F(l) - stage_F(0.0) for l in lams])
    # columns: k lambda lambda_ramp n_prod n_kept g f_kJ se_kJ ...
    check(np.all(np.abs(F[:, 6] - fk) < 4 * F[:, 7] + 0.05),
          "every state's free energy matches the exact profile (worst %.3f kJ/mol, se up to %.3f)"
          % (np.abs(F[:, 6] - fk).max(), F[:, 7].max()))
    return row, acc_true, trips_true


def main():
    rng = np.random.default_rng(2026)
    tmp = tempfile.mkdtemp(prefix="fe_analysis_")
    try:
        bound_case(tmp, rng)
        row, acc_true, trips_true = stage_case(tmp, rng)
        check(abs(float(row["acc_min"]) - acc_true.min()) < 0.006
              and abs(float(row["acc_mean"]) - acc_true.mean()) < 0.006,
              "acceptance read from the log: min %s mean %s (built %.3f / %.3f)"
              % (row["acc_min"], row["acc_mean"], acc_true.min(), acc_true.mean()))
        check(abs(float(row["round_trips"]) - trips_true) < 1e-9,
              "round trips %s (built %.1f)" % (row["round_trips"], trips_true))
        check("tail_force" not in row, "no tail force column any more")

        # refusals
        lams = list(STAGE["ladder"])
        bad = os.path.join(tmp, "bad")
        shutil.copytree(os.path.join(tmp, "unbindI"), bad)
        p = os.path.join(bad, "s03", "dhdl.xvg")
        lines = [l for l in open(p) if 'to %.4f' % lams[-1] not in l]
        open(p, "w").writelines(l if l.startswith(("@", "#")) else " ".join(l.split()[:-2]) + " 27.1\n"
                                for l in lines)
        out = os.path.join(tmp, "res", "bad.gs")
        r = run(["--dir", bad, "--leg", "unbindI", "--equil-ps", "0", "--lambdas"]
                + ["%.6f" % l for l in lams] + ["--out", out])
        check(r.returncode == 1 and not os.path.exists(out),
              "a dhdl.xvg missing one state's energy is refused: %s" % r.stderr.strip()[-120:])
        shutil.rmtree(bad)
        shutil.copytree(os.path.join(tmp, "unbindI"), bad)
        os.rename(os.path.join(bad, "s01"), os.path.join(bad, "tmp"))
        os.rename(os.path.join(bad, "s02"), os.path.join(bad, "s01"))
        os.rename(os.path.join(bad, "tmp"), os.path.join(bad, "s02"))
        r = run(["--dir", bad, "--leg", "unbindI", "--equil-ps", "0", "--lambdas"]
                + ["%.6f" % l for l in lams] + ["--out", out])
        check(r.returncode == 1 and not os.path.exists(out),
              "states out of lambda order are refused: %s" % r.stderr.strip()[-120:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if FAIL:
        print("\n%d check(s) FAILED" % len(FAIL))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
