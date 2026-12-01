#!/usr/bin/env python3
"""Interface pull references must stay non-negative along the whole ramp.

THE FAILURE. make_boresch.py builds each interface reference from two sources,

    ref_i(u) = dist_i + |r_i + u L n| - |r_i|

with dist_i the ensemble mean over the probe replicas and r_i the pair vector in
the single reference frame. For a pair whose frame vector points against the pull
axis and whose frame distance exceeds its mean by more than its offset from the
axis, ref_i(u) goes negative. grompp refuses a negative pull-coordN-init (and, with
GROMACS merge request 6572, a negative initB), and under fe-1.5 mdrun stopped at the
first step where init + rate*t < 0:

    Pull reference distance for coordinate 780 (-0.000000) needs to be non-negative

That removed 1IBR (coordinate 780, stage G), 2B42 (666, G) and 1BVN (357, H) from
the second HADDOCK pass in all 20 cycles, and 1AKJ (164, G) from the first.

fe-2.0 runs the same restraints at discrete lambda states: each ramp stage is one
ladder whose references move linearly in lambda from pull-coordN-init (the stage's
start) to pull-coordN-initB (its end). A reference is therefore non-negative at
every state iff both ends are, as written ('%.8f') and read back in single
precision.

WHAT THIS DOES. Loads pair_displacement, interface_chord, elastic_network_coords
and build_coords from the source of utils/make_boresch.py, since the script parses
argv at import. Feeds them a synthetic interface: the four pairs reconstructed from
grompp's own pull tables in the benchmark logs, plus 400 ordinary pairs, and builds
every stage block and the bound block.

Standalone, no pytest: python3 tests/test_pull_ref_floor.py
"""
import math, os, re, sys
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "utils"))
import fe_protocol as P

failures = []


def check(name, ok, detail=""):
    print("  %-70s %s" % (name, "pass" if ok else "FAIL"))
    if not ok:
        failures.append("%s %s" % (name, detail))


def grab(src, name):
    """A top-level def, up to the next top-level statement."""
    i = src.find("\ndef %s(" % name)
    if i < 0:
        return None
    out = []
    for k, ln in enumerate(src[i + 1:].split("\n")):
        if k and ln and not ln[0].isspace() and not ln.startswith("#"):
            break
        out.append(ln)
    return "\n".join(out)


src = open(os.path.join(ROOT, "utils", "make_boresch.py")).read()

# ---------------------------------------------------------------- the interface
nhat = np.array([0.37, -0.51, 0.77]); nhat /= np.linalg.norm(nhat)
perp = np.cross(nhat, [1.0, 0.0, 0.0]); perp /= np.linalg.norm(perp)

# Reconstructed from grompp's "reference at t=0" column at every stage boundary the
# runs reached (bm_fe_amber_2/_ana/pref_fitp.py; residuals <= 0.00044 nm). dist =
# ensemble mean, R = frame distance, cos = cos(frame vector, pull axis). The
# observed series are the numbers grompp printed, to its three decimals.
RECON = [
    # name,        dist,     R,        cos,       failing stage, observed u..., observed ref...
    ("1IBR c780", 0.369129, 0.553371, -0.980756, "G",
     [0.0, 0.12, 0.166, 0.2, 0.25, 0.31, 0.379],
     [0.369, 0.252, 0.208, 0.175, 0.128, 0.072, 0.012]),
    ("2B42 c666", 0.377965, 0.460154, -0.987769, "G",
     [0.0, 0.12, 0.166, 0.2, 0.25, 0.31, 0.379],
     [0.378, 0.260, 0.215, 0.182, 0.135, 0.079, 0.022]),
    ("1BVN c357", 0.526067, 0.668610, -0.989724, "H",
     [0.0, 0.12, 0.166, 0.2, 0.25, 0.31, 0.379, 0.49],
     [0.526, 0.408, 0.362, 0.329, 0.280, 0.222, 0.156, 0.054]),
    ("1AKJ c164", 0.409234, 0.529829, -0.989235, "G",
     [0.0, 0.12, 0.166, 0.2, 0.25, 0.31, 0.379],
     [0.409, 0.291, 0.246, 0.213, 0.164, 0.107, 0.044]),
]
# What the logs say about WHEN each one died (pref_timing.py), for the printout.
EVIDENCE = {"1IBR c780": "no checkpoint in 20 cycles: t* < ~1116 ps",
            "2B42 c666": "checkpoints bound t* to 2270-2854 ps",
            "1BVN c357": "checkpoints bound t* to 771-956 ps",
            "1AKJ c164": "pass 1, every cycle"}

vecs, dists, names = [], [], []
for name, dist, R, c, *_ in RECON:
    vecs.append(R * (c * nhat + math.sqrt(1 - c * c) * perp)); dists.append(dist); names.append(name)

BOUND = [round(b, 6) for b in P.boundaries()]


def composed_min(v, dist):
    """Lowest dist + |v + u n| - |v| over the stage boundaries, computed here and not
    by the code under test."""
    return min(dist + np.linalg.norm(v + u * P.PULL_DIST * nhat) - np.linalg.norm(v)
               for u in BOUND)


rng = np.random.default_rng(20261003)
while len(vecs) < len(RECON) + 400:
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    R = rng.uniform(0.3, 1.2)
    dist = float(np.clip(R - rng.normal(0.15, 0.15), 0.25, 0.6))
    v = R * d
    if composed_min(v, dist) >= 0.0115:      # ordinary: never near the floor
        vecs.append(v); dists.append(dist); names.append("ordinary")
vecs = np.array(vecs)
NPAIR = len(vecs)
NREC = len(RECON)

prot1 = [("ALA1", 1, "CB", 1000 + k, 0.0, 0.0, 0.0) for k in range(NPAIR)]
prot2 = [("GLY2", 2, "CA", 5000 + k, 0.0, 0.0, 0.0) for k in range(NPAIR)]
interdis = [(k, k, dists[k]) for k in range(NPAIR)]

ns = dict(np=np, sys=sys, P=P,
          args=SimpleNamespace(pull_dist=P.PULL_DIST),
          PULL_AXIS=nhat, _pair_vec=vecs, interdis=interdis,
          prot1_data=prot1, prot2_data=prot2, k_inter=12500.0 / NPAIR,
          boresch_group_ndx=lambda r: "bor_%s" % r, ref_r=0.8, K_R=4184.0,
          K_ANG_RAD=334.72, en1dis=[], en2dis=[], protkeep1=[], protkeep2=[],
          enk=250.0, ref_thA=90.0, ref_thB=90.0, ref_phA=-120.0, ref_phB=60.0,
          ref_phC=170.0)
m = re.search(r"^PULL_REF_FLOOR_NM\s*=\s*([0-9.eE+-]+)", src, re.M)
FLOOR = float(m.group(1)) if m else None
if FLOOR is not None:
    ns["PULL_REF_FLOOR_NM"] = FLOOR
for fn in ("pair_displacement", "interface_chord", "elastic_network_coords",
           "build_coords"):
    code = grab(src, fn)
    if code is None:
        if fn in ("interface_chord", "elastic_network_coords"):
            continue          # optional helpers: absent before the floor / v1.5
        sys.exit("make_boresch.py has no %s()" % fn)
    exec(compile(code, fn, "exec"), ns)


# ---------------------------------------------------------------- every block
print("\nsource: utils/make_boresch.py as it is")
check("PULL_REF_FLOOR_NM is defined (got %s)" % FLOOR, FLOOR is not None and 0 < FLOOR < 0.0115)
stages = []
for l in P.stage_legs():
    _pg, co = ns["build_coords"]("stage", l)
    iface = co[:NPAIR]
    init_s = ["%.8f" % c["init"] for c in iface]
    initB_s = ["%.8f" % c.get("initB", c["init"]) for c in iface]
    stages.append(dict(leg=l, co=co, iface=iface, init_s=init_s, initB_s=initB_s,
                       a32=np.array([float(np.float32(float(x))) for x in init_s]),
                       b32=np.array([float(np.float32(float(x))) for x in initB_s])))
_pgb, cob = ns["build_coords"]("bound")

print("\n[1] the reconstruction reproduces what grompp printed at every boundary the runs reached")
for k, (name, dist, R, c, st, us, obs) in enumerate(RECON):
    got = {round(S["leg"]["u_from"], 6): float(S["init_s"][k]) for S in stages}
    err = max(abs(got[round(u, 6)] - o) for u, o in zip(us, obs))
    check("%s: max |init - grompp| = %.4f nm over %d boundaries" % (name, err, len(us)),
          err <= 0.001, "%.4f" % err)

print("\n[2] no interface reference is below zero at any state of any stage")
bad = [(S["leg"]["name"], names[k]) for S in stages for k in range(NPAIR)
       if S["a32"][k] < 0 or S["b32"][k] < 0]
check("init and initB >= 0 as read back (%d stages x %d pairs)" % (len(stages), NPAIR), not bad,
      "%d stage/pair combinations, e.g. %s" % (len(bad), bad[:4]))
neg = [(S["leg"]["name"], names[k]) for S in stages for k in range(NPAIR)
       if float(S["init_s"][k]) < 0 or float(S["initB_s"][k]) < 0]
check("  and as written", not neg, "%d, e.g. %s" % (len(neg), neg[:4]))
lo = min(min(S["a32"].min(), S["b32"].min()) for S in stages)
check("  with headroom: lowest end of any stage >= 1e-6 nm (got %.3e)" % lo, lo >= 1e-6)
floored = sorted({names[k] for S in stages for k in range(NREC)
                  if abs(S["a32"][k] - FLOOR) < 1e-7 or abs(S["b32"][k] - FLOOR) < 1e-7})
check("the four reconstructed pairs are the ones held at the floor (%s)" % ", ".join(floored),
      set(floored) == {r[0] for r in RECON})
check("no ordinary pair is ever floored",
      not any(abs(S["a32"][k] - FLOOR) < 1e-7 or abs(S["b32"][k] - FLOOR) < 1e-7
              for S in stages for k in range(NREC, NPAIR)))

print("\n[3] continuity: each stage starts with the Hamiltonian the one before ends with")
worst_r, worst_k = 0.0, 0.0
for A, B in zip(stages, stages[1:]):
    worst_r = max(worst_r, float(np.abs(A["b32"] - B["a32"]).max()))
    for ca, cb in zip(A["co"], B["co"]):
        worst_k = max(worst_k, abs(ca["kB"] - cb["k"]))
        if ca.get("boresch"):
            worst_r = max(worst_r, abs(ca["initB"] - cb["init"]))
check("references: stage initB = next stage init (max %.2e nm)" % worst_r, worst_r <= 2e-7)
check("force constants: stage kB = next stage k (max %.2e)" % worst_k, worst_k <= 1e-9)
check("stage A starts where the bound leg ends: springs at their references, k_inter",
      all(abs(c["init"] - b["init"]) < 1e-12 and abs(c["k"] - b["kB"]) < 1e-9
          for c, b in zip(stages[0]["iface"], cob[:NPAIR])))
check("  and its Boresch coordinates are off there", all(c["k"] == 0.0 for c in stages[0]["co"]
                                                         if c.get("boresch")))
last = stages[-1]
check("stage I ends with the springs off and the Boresch at full strength, r at r0 + PULL_DIST",
      all(c["kB"] == 0.0 for c in last["iface"])
      and all(abs(c["kB"] - (ns["K_R"] if c["geometry"] == "distance" else ns["K_ANG_RAD"])) < 1e-9
              for c in last["co"] if c.get("boresch"))
      and any(c.get("boresch") and c["geometry"] == "distance"
              and abs(c["initB"] - (ns["ref_r"] + P.PULL_DIST)) < 1e-12 for c in last["co"]))

print("\n[4] each stage is fe-1.5's ramp between its two ends")
dev = 0.0
for S in stages:
    l = S["leg"]
    for c in S["iface"]:
        dev = max(dev, abs(c["k"] - ns["k_inter"] * (1 - l["lam_from"])),
                  abs(c["kB"] - ns["k_inter"] * (1 - l["lam_to"])))
    d0 = ns["pair_displacement"](l["u_from"])
    d1 = ns["pair_displacement"](l["u_to"])
    for k in range(NREC, NPAIR):
        dev = max(dev, abs(S["iface"][k]["init"] - (dists[k] + d0[k])),
                  abs(S["iface"][k]["initB"] - (dists[k] + d1[k])))
    if any(c["rate"] != 0.0 for c in S["co"]):
        dev = max(dev, 1.0)
check("springs k_inter (1 - lambda) at both ends, references on the arc at both ends,"
      " every rate 0 (max dev %.2e)" % dev, dev <= 1e-9)

print()
if failures:
    print("FAILED (%d):" % len(failures))
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("all pull-reference checks passed")
