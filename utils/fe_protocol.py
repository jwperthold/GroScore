#!/usr/bin/env python3
"""The FE protocol, defined once: the fe-1.5 restraint cycle, sampled by Hamiltonian
replica exchange at discrete lambda states instead of nonequilibrium switching.

Everything downstream derives from the definitions in this file: the mdp templates
(utils/make_fe_mdps.py), the restraint blocks and the ladders (utils/make_boresch.py),
the job sequence (job_fe.run, via --shell), the analysis (utils/fe_analysis.py) and
the score (groscore_fe.py).

    python3 utils/fe_protocol.py            human-readable summary
    python3 utils/fe_protocol.py --shell    the same as shell variables, for job_fe.run;
                                            evaluated without FE_RUNNER_HREMD=1 its first
                                            line exits 1 (see _shell)

THE CYCLE IS fe-1.5's, RESTRAINT FOR RESTRAINT.

    bound, unrestrained (elastic network only)
       | dG_intro    leg 'bound': the interface springs (sum_k split over the measured
       |             contact pairs, references the pooled probe means) switched on,
       |             k = lambda * k_inter
    bound, springs at full strength
       | dG_unbind   legs 'unbindA' .. 'unbindI', the nine stages of fe-1.5's ramp:
       |             u = 0 -> PULL_DIST along the Boresch anchor axis, lambda = u /
       |             PULL_DIST; the springs fade, k = (1 - lambda) k_inter, their
       |             references following the rigid-translation arc |r_i + u n| by one
       |             chord per stage; the Boresch distance at r0 + u and the two angles
       |             and three dihedrals at their references, all at k = lambda K
    separated, Boresch-restrained at r0 + PULL_DIST, springs off
       | dG_release  analytical, Boresch et al. 2003 eq. 32
    separated, unrestrained, 1 mol/L

    dG_bind = -(dG_intro + dG_unbind + dG_release),  dG_unbind = sum over the stages

Every state of every ladder has the Hamiltonian fe-1.5's switching legs passed
through at that lambda: the same springs, references, chords, force constants and
elastic network. What changed is how the free energy between them is obtained. Each
ladder is run side by side as one MPI job and exchanged by mdrun (-multidir -replex),
every state writes its energy difference to every other state
(calc-lambda-neighbors = -1), and each leg is MBAR over its ladder, with the sum of
neighbour BAR and TI beside it (utils/fe_analysis.py). No hold is needed: each
state is sampled in its own equilibrium, and the end states of adjacent stages have
the same Hamiltonian, so the stage estimates add.

THE MOVING REFERENCES are pull-coordN-initB (GROMACS merge request 6572): the
reference interpolates linearly between init and initB with restraint-lambdas, like k
between k and kB, and mdrun evaluates the pull energies at every foreign lambda
exactly. A GROMACS without it would read initB as an unknown key and drop it, which
job_fe.run refuses (it checks every grompp log).

WHY ONE LADDER PER STAGE, AND NOT ONE FOR THE WHOLE RAMP. initB moves a reference
linearly in lambda, i.e. along a straight chord between its two ends. fe-1.5 had each
spring follow the arc |r_i + u n| that a rigid translation of the partner traces, by
one chord per stage (0.08-0.55 A from the arc at worst). A single chord over the whole
ramp misses the arc by 0.6-1.6 A rms and up to 4.6 A on the seven v1.5 benchmark
structures measured below, a spring strain of up to 92 kJ/mol mid-ramp (1AKJ): not
the restraint setup fe-1.5 ran. So the stage partition stays exactly fe-1.5's (RAMP),
and each stage is its own ladder whose A and B states are the stage's two ends.

LAMBDA SPACING, MEASURED ON fe-1.5's OWN TRAJECTORIES. Between two states i, j the
energy difference is about |l_j - l_i| * dH/dl, so a ladder needs its THERMODYNAMIC
LENGTH L = integral sd(dH/dl)/kT dl divided by the neighbour width aimed for, and the
states go at equal increments of L. dH/dl of a ladder along fe-1.5's path is the
k-switching term fe-1.5 wrote to dhdl.xvg plus the reference motion, sum_i f_i *
dref_i/dl, from its per-coordinate pull forces and each stage's chord slopes. Binned
over lambda across all cycles of both directions, on eight structures (the seven
unpacked v1.5 structures of bm_fe_amber_3a, 19-20 cycles each, and 2KTF from test20,
48 cycles), in kT:

    stage      A    B    C    D    E    F    G    H     I   total
    median   5.0  2.9  2.1  2.9  3.5  4.1  6.9  7.9  21.4   58.3
    p90      6.2  3.3  2.4  3.7  4.7  5.2  8.7  9.2  25.4   64.4
    range of the total over the eight: 41.4 (1AKJ) to 65.4 (1DFJ)

Forward and reverse give the same length (2KTF: 55.3 and 55.2 kT), so the spread is
the equilibrium fluctuation rather than an artefact of driving. Stage I, where the
springs fade out, holds a third of the path. A harmonic model from the setup geometry
(springs' stiffness along the axis fading, Boresch distance rising) reproduces the
lambda = 0 end but underestimates the total by 0-35% and tracks its spread poorly, so
the ladders are not predicted per structure: STAGE_LADDERS sizes every stage for the
90th percentile at a neighbour width of SIGMA = 1.5 kT (about 29% exchange acceptance
for Gaussian energies, erfc(SIGMA/2); 37-48% on a median structure) and places the
states at equal length of the pooled median profile, which crowds stage I towards its
end. 60 states over the nine stages, 51 intervals.

The bound leg is measured per structure at setup instead: dH/dl there is the spring
energy itself, and the probe frames are samples of its lambda = 0 state
(measured_schedule). Across the eight structures it is 2-6 kT, except 1DFJ at 31 kT,
which is why it is not fixed.

LENGTHS AND EXCHANGES (user decision 2026-12-03, after the first 2KTF repeat at 2 + 10
ns per state and 2 ps exchanges: its first halves exceeded its second halves in 7 of the 8
stages A-H, dG_bind -49.6 from the first halves and -40.4 from the second, and the
states from the end of stage A into stage B decorrelated over nanoseconds, g up to 360
samples of 2 ps): every state runs 20 ns, the first 10 of them dropped, with exchanges
every 5 ps and its energies to every state written every 1 ps (energies only at the
exchanges would be valid samples too, but a state that decorrelates in a few ps would
lose samples, and its correlation time could not be resolved).

COST PER REPEAT: 1.1 ns NVT ladder + 5 ns NPT, 0.5 + 4 ns of seeding, and (6 to 32
bound + 60 stage states) x 20 ns: 1.3 us with 6 bound states (2KTF), 1.8 us at 32,
against 4.95 us for fe-1.5's 50 cycles.
-n in groscore_fe.py counts REPEATS: independent passes through every leg on one
setup, each from its own equilibration and seeding.
"""
import math
import sys

# ---------------------------------------------------------------- the definition

R_GAS = 0.00831446261815324          # kJ/mol/K

PULL_DIST = 1.0          # nm added to the Boresch distance over the whole ramp

# Boresch force constants (OpenFE ABFE defaults). make_boresch.py imports these: the
# restraint it writes and the analytical term it computes must use one K.
K_DIST = 4184.0                      # kJ/mol/nm^2   (10 kcal/mol/A^2)
K_ANG = 334.72                       # kJ/mol/rad^2  (80 kcal/mol/rad^2)

# fe-1.5's ramp partition: (stage letter, u_from, u_to) in nm. The stage boundaries
# are the knots of the springs' chords of the rigid-translation arc, so they are part
# of the restraint setup and stay exactly as fe-1.5 ran them.
RAMP = [
    ("A", 0.0,   0.120),
    ("B", 0.120, 0.166),
    ("C", 0.166, 0.200),
    ("D", 0.200, 0.250),
    ("E", 0.250, 0.310),
    ("F", 0.310, 0.379),
    ("G", 0.379, 0.490),
    ("H", 0.490, 0.622),
    ("I", 0.622, 1.000),
]

# Local lambdas of each stage's ladder (0 = the stage's start, 1 = its end), from the
# measurement in the module docstring.
STAGE_LADDERS = {
    "A": (0.0, 0.230, 0.452, 0.654, 0.842, 1.0),
    "B": (0.0, 0.334, 0.672, 1.0),
    "C": (0.0, 0.491, 1.0),
    "D": (0.0, 0.336, 0.666, 1.0),
    "E": (0.0, 0.248, 0.499, 0.749, 1.0),
    "F": (0.0, 0.255, 0.509, 0.755, 1.0),
    "G": (0.0, 0.160, 0.327, 0.497, 0.672, 0.834, 1.0),
    "H": (0.0, 0.134, 0.269, 0.404, 0.547, 0.693, 0.846, 1.0),
    "I": (0.0, 0.056, 0.113, 0.172, 0.234, 0.296, 0.359, 0.426, 0.492, 0.559, 0.627,
          0.693, 0.755, 0.815, 0.871, 0.921, 0.963, 1.0),
}

# The thermodynamic length each stage's ladder was sized for (the 90th percentile of
# the eight structures, kT), recorded with the ladder in lambda_schedule.gs.
STAGE_LENGTH_KT = {"A": 6.2, "B": 3.3, "C": 2.4, "D": 3.7, "E": 4.7, "F": 5.2,
                   "G": 8.7, "H": 9.2, "I": 25.4}

# Neighbour width aimed for, in kT, and the bound ladder's limits.
SIGMA = 1.5
BOUND_MIN_STATES = 6
BOUND_MAX_STATES = 32

# Simulated time per state, ps. EQUIL is run with exchanges and dropped by the
# analysis; PROD is what the estimate is made from. 10 + 10 ns since 2026-12-03 (the
# docstring's LENGTHS AND EXCHANGES); 2 + 10 ns before.
LEG_EQUIL_PS = 10000.0
LEG_PROD_PS = 10000.0

REPLEX_PS = 5.0      # exchange attempt interval (mdrun -replex); 2 ps before 2026-12-03
DHDL_PS = 1.0        # energy-difference output interval (nstdhdl); 2 ps before 2026-12-03
XOUT_PS = 100.0      # compressed coordinates of Protein_Struct, per state

# Per repeat, before the legs: the NVT ladder of the settings tree (nvt_1..5.mdp),
# then this NPT in the production box with the elastic network on.
NPT_PS = 5000.0
# The seeding: SEED_EQ_PS at lambda = 0 of stage A (springs on, Boresch off), then each
# stage's block swept 0 -> 1 at SEED_PS_PER_NM, chained A to I, writing SEED_FRAMES + 1
# full-precision frames per stage at evenly spaced lambdas. Each state of a stage's
# ladder starts from the frame nearest its lambda.
SEED_EQ_PS = 500.0
SEED_PS_PER_NM = 4000.0
SEED_FRAMES = 50

# The probe replicas of the setup (unchanged from fe-1.5): N_PROBES independent
# equilibrations, the second half of each pooled. They measure the box, the anchor
# rigidity, the restraint references and the bound ladder.
N_PROBES = 5
NPT_INIT_PS = 20000.0
PROBE_SKIP_FRAC = 0.5
XOUT_PS_INIT = 10.0

DEFAULT_REPEATS = 1

# ---------------------------------------------------------------- derived


def kT(temp):
    return R_GAS * temp


def legs():
    """The legs in run order: 'bound', then one per ramp stage.

    Each entry: name, kind ('bound' | 'stage'), mdp (its HREMD template), and for
    stages stage (letter), u_from/u_to (nm), lam_from/lam_to (global lambda =
    u / PULL_DIST, which sets the force constants), seed_mdp, seed_ps and ladder
    (local lambdas). The bound leg's ladder is measured per structure (None here)."""
    out = [dict(name="bound", kind="bound", mdp="hremd_bound.mdp", stage=None,
                u_from=0.0, u_to=0.0, lam_from=0.0, lam_to=1.0, seed_mdp=None,
                seed_ps=0.0, ladder=None)]
    for c, u0, u1 in RAMP:
        out.append(dict(name="unbind" + c, kind="stage", mdp="hremd_unbind%s.mdp" % c,
                        stage=c, u_from=u0, u_to=u1, lam_from=u0 / PULL_DIST,
                        lam_to=u1 / PULL_DIST, seed_mdp="seed_unbind%s.mdp" % c,
                        seed_ps=round(SEED_PS_PER_NM * (u1 - u0), 6),
                        ladder=tuple(STAGE_LADDERS[c])))
    return out


def leg(name):
    for l in legs():
        if l["name"] == name:
            return l
    raise KeyError(name)


def leg_names():
    return [l["name"] for l in legs()]


def stage_legs():
    return [l for l in legs() if l["kind"] == "stage"]


def boundaries():
    """u at every stage boundary of the ramp, 0 to PULL_DIST."""
    return [RAMP[0][1]] + [u1 for _, _, u1 in RAMP]


def block_mdps():
    """Every mdp make_boresch.py writes a restraint block into, in a structure
    directory."""
    out = ["npt_eq_fe.mdp", "seed_eq_fe.mdp"]
    for l in legs():
        out.append(l["mdp"])
        if l["seed_mdp"]:
            out.append(l["seed_mdp"])
    return out


def _profile(u_kt, lams):
    """sd(dH/dl) / kT at each lambda of a linear switch H_l = H_0 + l u, from samples
    of u at l = 0 (u in kT), by reweighting; also the effective sample size."""
    import numpy as np
    from scipy.special import logsumexp
    u = np.asarray(u_kt, float)
    sd, ess = [], []
    for l in lams:
        lw = -l * u
        lw = lw - logsumexp(lw)
        w = np.exp(lw)
        m = (w * u).sum()
        sd.append(math.sqrt(max(0.0, (w * (u - m) ** 2).sum())))
        ess.append(1.0 / (w * w).sum())
    return np.array(sd), np.array(ess)


def _gauss_profile(rho, lams):
    """The same for independent Gaussian coordinates: rho[j] is the lambda = 0
    variance of coordinate j over the variance its full restraint allows (kT/k_j)."""
    import numpy as np
    rho = np.asarray(rho, float)
    return np.array([math.sqrt((0.5 * (rho / (1.0 + l * rho)) ** 2).sum()) for l in lams])


def measured_schedule(u_kt, rho=None, sigma=None, nmin=None, nmax=None, ngrid=4001):
    """The lambdas of a linear switch-on, H_l = H_0 + l u, from samples of the switched
    energy u at l = 0, in kT (the bound leg: u is the spring energy of a probe frame).

    sd(dH/dl) is taken as the LARGER of the reweighted estimate and, when rho is
    given, the independent-Gaussian one. Reweighting from l = 0 thins out towards
    l = 1, where the Gaussian model is good; near l = 0 the data see tails the
    Gaussian misses. The larger of the two can only add states.

    Returns dict(lambdas, L, sigma_pred, n, ess_min)."""
    import numpy as np
    sigma = SIGMA if sigma is None else sigma
    nmin = BOUND_MIN_STATES if nmin is None else nmin
    nmax = BOUND_MAX_STATES if nmax is None else nmax
    lams = np.linspace(0.0, 1.0, ngrid)
    sd, ess = _profile(u_kt, lams)
    if rho is not None:
        sd = np.maximum(sd, _gauss_profile(rho, lams))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (sd[1:] + sd[:-1]) * np.diff(lams))])
    L = float(cum[-1])
    n = int(math.ceil(L / sigma - 1e-9)) + 1
    n = max(nmin, min(nmax, n))
    sched = np.interp(np.linspace(0.0, L, n), cum, lams)
    sched[0], sched[-1] = 0.0, 1.0
    # Never two states closer than 1e-4: the interpolation of a flat stretch can
    # otherwise land two on the same lambda, and GROMACS needs them distinct.
    for i in range(1, n):
        sched[i] = max(sched[i], sched[i - 1] + 1e-4)
    sched = sched / sched[-1]
    return dict(lambdas=[float(x) for x in sched], L=L, sigma_pred=L / (n - 1), n=n,
                ess_min=float(ess.min()))


def _check():
    if RAMP[0][1] != 0.0 or abs(RAMP[-1][2] - PULL_DIST) > 1e-12:
        raise ValueError("the ramp must run u = 0 -> PULL_DIST")
    for a, b in zip(RAMP, RAMP[1:]):
        if abs(a[2] - b[1]) > 1e-12:
            raise ValueError("ramp stages must be contiguous: %s ends at %g, %s starts at %g"
                             % (a[0], a[2], b[0], b[1]))
    if sorted(STAGE_LADDERS) != sorted(c for c, _, _ in RAMP) or \
            sorted(STAGE_LENGTH_KT) != sorted(STAGE_LADDERS):
        raise ValueError("STAGE_LADDERS and STAGE_LENGTH_KT must give one entry per ramp stage")
    for c, lad in STAGE_LADDERS.items():
        if lad[0] != 0.0 or lad[-1] != 1.0 or len(lad) < 2 or \
                any(b <= a for a, b in zip(lad, lad[1:])):
            raise ValueError("stage %s's ladder must rise strictly from 0 to 1" % c)
    if LEG_PROD_PS <= 0 or LEG_EQUIL_PS < 0:
        raise ValueError("a leg needs a positive production length")
    if abs(REPLEX_PS / DHDL_PS - round(REPLEX_PS / DHDL_PS)) > 1e-9 and \
       abs(DHDL_PS / REPLEX_PS - round(DHDL_PS / REPLEX_PS)) > 1e-9:
        raise ValueError("REPLEX_PS and DHDL_PS must be multiples of one another")


_check()


def repeat_ps(bound_states=BOUND_MIN_STATES):
    """Simulated time of one repeat, in ps (the NVT ladder of ~1.1 ns not counted)."""
    states = bound_states + sum(len(l["ladder"]) for l in stage_legs())
    return (NPT_PS + SEED_EQ_PS + SEED_PS_PER_NM * PULL_DIST
            + states * (LEG_EQUIL_PS + LEG_PROD_PS))


# ---------------------------------------------------------------- identity

# WHICH PROTOCOL A SETUP AND A RESULT BELONG TO. PROTOCOL_ID hashes everything that
# changes what a leg samples or how its states are chosen: the legs and their ladders,
# the ramp partition, the force constants, the separation, the bound ladder's rule,
# the lengths, the exchange and output intervals, and the per-repeat equilibration
# and seeding. job_fe.run writes it into protocol_id.gs when a setup completes and
# runs no leg under another one; groscore_fe.py records it in run_config.gs and
# refuses to mix two in one run directory. Equality is tested on the whole string.
PROTOCOL_LABEL = "fe-2.0-hremd"


def _protocol_id():
    import hashlib
    import json
    doc = {"legs": legs(), "k_dist": K_DIST, "k_ang": K_ANG, "pull_dist": PULL_DIST,
           "sigma": SIGMA, "bound_states": [BOUND_MIN_STATES, BOUND_MAX_STATES],
           "leg_ps": [LEG_EQUIL_PS, LEG_PROD_PS], "replex_ps": REPLEX_PS,
           "dhdl_ps": DHDL_PS, "npt_ps": NPT_PS,
           "seed": [SEED_EQ_PS, SEED_PS_PER_NM, SEED_FRAMES]}
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return "%s-%s" % (PROTOCOL_LABEL, hashlib.sha256(blob.encode("ascii")).hexdigest()[:8])


PROTOCOL_ID = _protocol_id()

# ---------------------------------------------------------------- reporting


def _summary():
    print("FE protocol %s: fe-1.5's restraint cycle at discrete lambda states (HREMD)"
          % PROTOCOL_ID)
    print("  dG_bind = -(dG_intro + dG_unbind + dG_release), dG_unbind = sum of %d stages"
          % len(RAMP))
    print("  Boresch K = %g kJ/mol/nm^2 (distance), %g kJ/mol/rad^2 (angles, dihedrals);"
          " ramp %g nm" % (K_DIST, K_ANG, PULL_DIST))
    print("")
    print("  %-9s %-20s %-17s %-15s %6s  %s" % ("leg", "mdp", "u (nm)", "lambda", "states",
                                                "local lambdas"))
    for l in legs():
        if l["kind"] == "bound":
            print("  %-9s %-20s %-17s %-15s %6s  %s" % (l["name"], l["mdp"], "0", "0 -> 1",
                  "%d-%d" % (BOUND_MIN_STATES, BOUND_MAX_STATES), "measured at setup"))
        else:
            print("  %-9s %-20s %-17s %-15s %6d  %s"
                  % (l["name"], l["mdp"], "%.3f -> %.3f" % (l["u_from"], l["u_to"]),
                     "%.3f -> %.3f" % (l["lam_from"], l["lam_to"]), len(l["ladder"]),
                     " ".join("%g" % x for x in l["ladder"])))
    print("")
    print("  %g + %g ns per state; exchanges every %g ps, energies every %g ps"
          % (LEG_EQUIL_PS / 1000.0, LEG_PROD_PS / 1000.0, REPLEX_PS, DHDL_PS))
    print("  per repeat: %g ns NPT, %g + %g ns seeding, %.0f ns in all with %d bound states"
          % (NPT_PS / 1000.0, SEED_EQ_PS / 1000.0, SEED_PS_PER_NM * PULL_DIST / 1000.0,
             repeat_ps() / 1000.0, BOUND_MIN_STATES))


def _shell():
    """Shell variables for job_fe.run. Emitted rather than duplicated, so the runner
    cannot fall out of step with the protocol it is running."""
    # THE FIRST LINE REFUSES A RUNNER THAT PREDATES THE LADDERS. A job.run of fe-1.5
    # or earlier (the copy inside an older structure directory or archive) evaluates
    # this text too, and would find none of the arrays it runs its cycles from; it
    # must stop rather than run nothing and write nothing. Such a runner is only
    # found in a structure set up for an older protocol, so the advice is a fresh
    # setup.
    print('[[ "${FE_RUNNER_HREMD:-0}" == 1 ]] || { '
          'echo "FATAL: FE protocol %s runs Hamiltonian replica exchange ladders, and this'
          ' job.run predates them. The structure was set up for an older protocol: set it'
          ' up again in a fresh run directory with the current job_fe.run." >&2; exit 1; }'
          % PROTOCOL_ID)
    L = legs()
    print('FE_PROTOCOL_ID="%s"' % PROTOCOL_ID)
    print("N_PROBES=%d" % N_PROBES)
    print("FE_PROBE_PS=%g" % NPT_INIT_PS)
    print("FE_PROBE_SKIP_PS=%g" % (NPT_INIT_PS * PROBE_SKIP_FRAC))
    print("FE_PULL_DIST=%g" % PULL_DIST)
    print("FE_LEGS=(%s)" % " ".join(l["name"] for l in L))
    print("FE_LEG_KIND=(%s)" % " ".join(l["kind"] for l in L))
    print("FE_LEG_MDP=(%s)" % " ".join(l["mdp"] for l in L))
    # Empty elements are values and must keep their index, so every one is quoted.
    print("FE_LEG_SEED_MDP=(%s)" % " ".join('"%s"' % (l["seed_mdp"] or "") for l in L))
    print("FE_LEG_SEED_PS=(%s)" % " ".join("%g" % l["seed_ps"] for l in L))
    print("FE_LEG_LAM_FROM=(%s)" % " ".join("%.6g" % l["lam_from"] for l in L))
    print("FE_LEG_LAM_TO=(%s)" % " ".join("%.6g" % l["lam_to"] for l in L))
    print("FE_LEG_EQUIL_PS=%g" % LEG_EQUIL_PS)
    print("FE_LEG_PROD_PS=%g" % LEG_PROD_PS)
    print("FE_REPLEX_PS=%g" % REPLEX_PS)
    print("FE_NPT_PS=%g" % NPT_PS)
    print("FE_SEED_EQ_PS=%g" % SEED_EQ_PS)
    print("FE_SEED_FRAMES=%d" % SEED_FRAMES)
    print("FE_BLOCK_MDPS=(%s)" % " ".join(block_mdps()))


if __name__ == "__main__":
    if "--shell" in sys.argv:
        _shell()
    else:
        _summary()
