#!/usr/bin/env python3
"""Generate the GroScore-FE .mdp templates of every settings tree from that tree's
own npt.mdp, so force-field-specific physics (cutoffs, vdW treatment, DispCorr,
tc-grps) is inherited and only the FE-specific settings are applied.

WHAT each file is for, how long it runs and how often it writes comes from
utils/fe_protocol.py. The parts that differ per structure are written into the
structure's own copies at setup: the restraint block (pull groups and coordinates,
with pull-coordN-initB where a reference moves) and the bound ladder
(restraint-lambdas) by make_boresch.py, the stage ladders by make_boresch.py from
fe_protocol, the state index of every replica and the seeding runs' step counts by
job_fe.run.

    python3 utils/make_fe_mdps.py

Files, per settings tree:
  npt_init_fe.mdp       one probe replica of the setup (no pull code)
  npt_eq_fe.mdp         the NPT of every repeat, in the production box, elastic
                        network on: the lambda = 0 state of the bound leg, which every
                        state of that leg starts from
  hremd_bound.mdp       a state of the bound ladder (interface springs switched on)
  seed_eq_fe.mdp        lambda = 0 of ramp stage A (springs at full strength, Boresch
                        off), before the seeding pulls
  seed_unbind<X>.mdp    stage X's seeding pull: its lambda swept 0 -> 1 in time
                        (delta-lambda), x and v written at evenly spaced lambdas
  hremd_unbind<X>.mdp   a state of stage X's ladder, continuing its seed frame
"""
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fe_protocol as P

SET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "settings")
FFS = ["amber19sb_opc3", "amber19sb_opc", "charmm36", "gromos54a8", "gromos54a8_rf"]

# One barostat for every pressure-coupled run, overriding whatever the base mdp
# carries. C-rescale (Bernetti and Bussi 2020) samples the NPT ensemble and is first
# order, so it runs straight off the NVT ladder; every state of a ladder must be a
# sample of the true ensemble for MBAR, so Berendsen is not an option.
BAROSTAT = ("C-rescale", 2.0)

# Templates this generator no longer writes: fe-1.5's switching legs and holds, and
# the two-spring ladders of the first fe-2.0 draft. main() removes them from the
# settings trees so a structure cannot be set up from a stale template.
OBSOLETE = re.compile(r"^(bind(fwd|rev)[A-Z]_fe|hold[a-z]*\d+_fe|bound(fwd|rev)\d+|"
                      r"nptrev_fe|npt_fe|npt_c_fe|hremd_restrain|hremd_separate|"
                      r"seed_pull_fe)\.mdp$")

NSTCALCENERGY = 100


def read(path):
    with open(path) as f:
        return f.read()


def get_param(text, key):
    m = re.search(r"^%s\s*=\s*(\S+)" % re.escape(key), text, re.M)
    return m.group(1) if m else None


def set_param(text, key, value):
    """Replace 'key = ...' keeping the original column alignment; append if absent."""
    pat = re.compile(r"^(%s\s*=\s*).*$" % re.escape(key), re.M)
    if pat.search(text):
        return pat.sub(lambda m: m.group(1) + str(value), text, count=1)
    return text.rstrip("\n") + "\n%-24s = %s\n" % (key, value)


def strip_pull_block(text):
    """Remove any trailing pull section so it can be re-emitted."""
    i = text.find("pull                     = yes")
    return text[:i].rstrip("\n") + "\n" if i != -1 else text.rstrip("\n") + "\n"


def pull_header():
    """The pull print header every template carries; make_boresch.py appends the
    groups and coordinates below it."""
    return ("\n; ---- COM pulling (groups and coordinates appended by make_boresch.py) ----\n"
            "pull                     = yes\n"
            "pull-print-com1          = no\n"
            "pull-print-com2          = no\n"
            "pull-print-ref-value     = no\n"
            "pull-print-components    = no\n"
            "pull-nstxout             = 0\n"
            "pull-nstfout             = 0\n")


def base(text, ps, xout_ps, xgrps=None):
    """The NPT body of a run of `ps`, with C-rescale and compressed output every
    xout_ps (of xgrps, if given)."""
    dt = float(get_param(text, "dt"))
    text = strip_pull_block(text)
    text = set_param(text, "nsteps", int(round(ps / dt)))
    if get_param(text, "pcoupl") not in (None, "no"):
        text = set_param(text, "pcoupl", BAROSTAT[0])
        text = set_param(text, "tau_p", BAROSTAT[1])
    text = set_param(text, "nstxout-compressed", int(round(xout_ps / dt)) if xout_ps else 0)
    if xgrps:
        text = set_param(text, "compressed-x-grps", xgrps)
    return text, dt


def fe_block(lines):
    return ("\n; ---- Free energy ----\n" + "".join("%-24s = %s\n" % kv for kv in lines))


def hremd(text, leg, dt):
    """A state of a replica-exchange ladder. init-lambda-state and restraint-lambdas
    are placeholders: make_boresch.py writes the structure's ladder, job_fe.run the
    state of each replica."""
    nst = lambda ps: int(round(ps / dt))
    # Energies are computed at the energy-difference outputs and the exchanges, and
    # only there: grompp rounds nstdhdl up to a multiple of nstcalcenergy, and mdrun
    # evaluates the foreign states every gcd(nstdhdl, nstcalcenergy, -replex) steps.
    text = set_param(text, "nstcalcenergy", math.gcd(nst(P.DHDL_PS), nst(P.REPLEX_PS)))
    text = set_param(text, "nstenergy", nst(P.DHDL_PS * 10))
    text = set_param(text, "nstlog", nst(P.DHDL_PS * 10))
    if leg["kind"] == "bound":
        # Every state starts from the same NPT frame; new velocities per state.
        text = set_param(text, "continuation", "no")
        text = set_param(text, "gen_vel", "yes")
        text = set_param(text, "gen_temp", get_param(text, "ref_t") or "310")
        text = set_param(text, "gen_seed", "-1")
    else:
        # Every state continues its own frame of its stage's seeding pull, x and v.
        text = set_param(text, "continuation", "yes")
        text = set_param(text, "gen_vel", "no")
    fe = fe_block([
        ("free-energy", "yes"),
        ("init-lambda-state", "0                ; set per replica by job_fe.run"),
        ("restraint-lambdas", "0 1              ; the leg's ladder, written by make_boresch.py"),
        ("calc-lambda-neighbors", "-1"),
        ("dhdl-derivatives", "yes"),
        ("dhdl-print-energy", "no"),
        ("nstdhdl", nst(P.DHDL_PS)),
        ("separate-dhdl-file", "yes"),
        ("sc-alpha", "0"),
    ])
    return text.rstrip("\n") + "\n" + fe + pull_header()


def headers():
    out = {
        "npt_init_fe.mdp": (
            "; npt_init_fe.mdp - %g ns NPT of one probe replica, in the small probe box; the\n"
            "; setup runs N_PROBES = %d of them. make_boresch.py discards the first %g ns of\n"
            "; each and takes the anchor rigidity, the restraint references and the bound\n"
            "; ladder from the rest, sampled every %g ps; measure_box.py sizes the production\n"
            "; box from every frame.\n"
            % (P.NPT_INIT_PS / 1000.0, P.N_PROBES, P.NPT_INIT_PS * P.PROBE_SKIP_FRAC / 1000.0,
               P.XOUT_PS_INIT)),
        "npt_eq_fe.mdp": (
            "; npt_eq_fe.mdp - %g ns NPT of the bound complex in the production box, once per\n"
            "; repeat, after the NVT ladder: the lambda = 0 state of the bound leg (elastic\n"
            "; network on, interface springs off), which every state of that leg starts from,\n"
            "; and the start of the seeding. make_boresch.py appends the network's pull block\n"
            "; to the structure's copy, or sets pull = no for a structure without network pairs.\n"
            % (P.NPT_PS / 1000.0)),
        "hremd_bound.mdp": (
            "; hremd_bound.mdp - one state of the bound ladder: the interface springs at\n"
            "; k = lambda * k_inter on their bound references (restraint-lambdas), the elastic\n"
            "; network unchanged, no Boresch restraint. %g ns, of which the first %g are\n"
            "; dropped by the analysis; exchanges every %g ps (mdrun -replex), energies to\n"
            "; every state every %g ps.\n"
            % ((P.LEG_EQUIL_PS + P.LEG_PROD_PS) / 1000.0, P.LEG_EQUIL_PS / 1000.0,
               P.REPLEX_PS, P.DHDL_PS)),
        "seed_eq_fe.mdp": (
            "; seed_eq_fe.mdp - %g ns at lambda = 0 of ramp stage A: interface springs at full\n"
            "; strength on their bound references, Boresch restraints at zero strength, the\n"
            "; elastic network on. It relaxes the complex into the springs before the seeding\n"
            "; pulls. Not part of any estimate.\n" % (P.SEED_EQ_PS / 1000.0)),
    }
    for l in P.legs():
        if l["kind"] != "stage":
            continue
        out[l["mdp"]] = (
            "; %s - one state of ramp stage %s's ladder, u %.3f -> %.3f nm (global lambda\n"
            "; %.3f -> %.3f): the interface springs fading k_inter (1 - lambda) on their chord\n"
            "; of the rigid-translation path, the Boresch distance moving r0 + u at k = lambda\n"
            "; K_r, the angles and dihedrals at k = lambda K_ang (pull-coordN-initB carries\n"
            "; the moving references; it needs GROMACS with merge request 6572). %g ns, of\n"
            "; which the first %g are dropped; exchanges every %g ps, energies every %g ps.\n"
            % (l["mdp"], l["stage"], l["u_from"], l["u_to"], l["lam_from"], l["lam_to"],
               (P.LEG_EQUIL_PS + P.LEG_PROD_PS) / 1000.0, P.LEG_EQUIL_PS / 1000.0,
               P.REPLEX_PS, P.DHDL_PS))
        out[l["seed_mdp"]] = (
            "; %s - the seeding pull of stage %s: its block swept from local lambda 0 to 1\n"
            "; in %g ps (delta-lambda and nsteps are set by job_fe.run), continuing the seed of\n"
            "; the stage before, with x and v written at %d evenly spaced lambdas. Each state of\n"
            "; the stage's ladder starts from the frame nearest its lambda, then equilibrates\n"
            "; in its own Hamiltonian for the leg's equilibration time. Not part of any estimate.\n"
            % (l["seed_mdp"], l["stage"], l["seed_ps"], P.SEED_FRAMES + 1))
    return out


def build_all(text):
    """{filename: body} for one settings tree, from its npt.mdp text."""
    out = {}
    body, dt = base(text, P.NPT_INIT_PS, P.XOUT_PS_INIT)
    out["npt_init_fe.mdp"] = body
    body, dt = base(text, P.NPT_PS, P.XOUT_PS, "Protein_Struct")
    out["npt_eq_fe.mdp"] = body.rstrip("\n") + "\n" + pull_header()
    body, dt = base(text, P.SEED_EQ_PS, 0)
    body = set_param(body, "nstcalcenergy", NSTCALCENERGY)
    out["seed_eq_fe.mdp"] = (body.rstrip("\n") + "\n"
                             + fe_block([("free-energy", "yes"), ("init-lambda", "0"),
                                         ("delta-lambda", "0"), ("nstdhdl", "0"),
                                         ("sc-alpha", "0")]) + pull_header())
    for l in P.legs():
        body, dt = base(text, P.LEG_EQUIL_PS + P.LEG_PROD_PS, P.XOUT_PS, "Protein_Struct")
        out[l["mdp"]] = hremd(body, l, dt)
        if l["kind"] != "stage":
            continue
        body, dt = base(text, l["seed_ps"], 0)
        body = set_param(body, "nstcalcenergy", NSTCALCENERGY)
        body = set_param(body, "continuation", "yes")
        body = set_param(body, "gen_vel", "no")
        body = set_param(body, "nstxout", "0                ; set by job_fe.run")
        body = set_param(body, "nstvout", "0                ; set by job_fe.run")
        out[l["seed_mdp"]] = (body.rstrip("\n") + "\n"
                              + fe_block([("free-energy", "yes"), ("init-lambda", "0"),
                                          ("delta-lambda", "0                ; set by job_fe.run"),
                                          ("nstdhdl", "0"), ("sc-alpha", "0")]) + pull_header())
    H = headers()
    for name in out:
        n = int(get_param(out[name], "nsteps"))
        out[name] = H[name] + ";\n; nsteps %d * dt %g = %g ps.\n\n" % (n, dt, n * dt) + out[name]
    return out


def main():
    for ff in FFS:
        d = os.path.join(SET, ff)
        if not os.path.isdir(d):
            print("skip missing %s" % ff)
            continue
        src = os.path.join(d, "npt.mdp")
        if not os.path.isfile(src):
            print("  %s: no npt.mdp, skipped" % ff)
            continue
        files = build_all(read(src))
        for name, body in files.items():
            with open(os.path.join(d, name), "w") as f:
                f.write(body)
        gone = [n for n in sorted(os.listdir(d)) if OBSOLETE.match(n)]
        for n in gone:
            os.remove(os.path.join(d, n))
        print("generated %d FE mdps for %s%s" % (len(files), ff,
              (", removed %d obsolete templates" % len(gone)) if gone else ""))


if __name__ == "__main__":
    main()
