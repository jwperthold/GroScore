#!/usr/bin/env python3
"""The FE protocol names itself, and the runner pairing is checked both ways.

A structure directory, a leg result and a run directory each record which protocol
made them (fe_protocol.PROTOCOL_ID), so results of two protocols are never run on
one setup or pooled in one directory (review CYC-1/2/4 of fe-1.5, contract F5).

  [1] THE ID of this definition is written out below, so any change to the protocol
      has to change this file too, on purpose.
  [2] IT IS A FUNCTION OF THE DEFINITION ALONE: the same in fresh interpreters under
      different hash seeds.
  [3] WHAT IT COVERS. A state's length, a stage ladder, a ramp boundary, a force
      constant, the bound ladder's rule, the exchange interval, the per-repeat NPT
      and the seeding each change it; the setup shape (probe count, probe length),
      the trajectory interval and the recorded design lengths do not, since they
      change how restraints and ladders are measured or reported, not what a leg
      runs.
  [4] THE EXPORT. --shell carries FE_PROTOCOL_ID, and its FIRST line exits 1 unless
      FE_RUNNER_HREMD=1: an fe-1.5 job.run never declares it, so it stops before
      defining anything. The summary prints the id.
  [5] THE RECORD. job_fe.run writes the id into protocol_id.gs in exactly one
      place, at setup completion, and before setup.done, so a task released by
      setup.done always finds it.

Standalone, no pytest: python3 tests/test_protocol_id.py
"""
import os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO = os.path.join(ROOT, "utils", "fe_protocol.py")
JOB = os.path.join(ROOT, "job_fe.run")

WANT_ID = "fe-2.0-hremd-47b21f3f"
failures = []


def check(name, ok, detail=""):
    print("  %-72s %s" % (name, "pass" if ok else "FAIL  %s" % str(detail)[:300]))
    if not ok:
        failures.append(name)


def id_of(src, seed="0"):
    """PROTOCOL_ID of a fe_protocol.py source text, from a fresh interpreter."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "fe_protocol.py"), "w") as f:
            f.write(src)
        r = subprocess.run([sys.executable, "-c",
                            "import fe_protocol as P; print(P.PROTOCOL_ID)"],
                           cwd=d, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONHASHSEED=seed,
                                    PYTHONDONTWRITEBYTECODE="1"))
        return r.stdout.strip() if r.returncode == 0 else "ERROR " + r.stderr[-200:]


SRC = open(PROTO).read()

print("\n[1] the id of this definition")
got = id_of(SRC)
check("PROTOCOL_ID is %s" % WANT_ID, got == WANT_ID, got)
check("  of the form fe-2.0-hremd-<8 hex>",
      re.match(r"^fe-2\.0-hremd-[0-9a-f]{8}$", got or "") is not None, got)

print("\n[2] a function of the definition alone")
ids = {id_of(SRC, seed) for seed in ("0", "1", "4242", "random")}
check("the same id in fresh interpreters under four hash seeds", ids == {WANT_ID}, ids)

print("\n[3] what it covers, and what it leaves out")
# (what, old text, new text, must the id change?)
EDITS = [
    ("every state's production 1 ns longer",
     "\nLEG_PROD_PS = 10000.0\n", "\nLEG_PROD_PS = 11000.0\n", True),
    ("every state's equilibration shorter",
     "\nLEG_EQUIL_PS = 10000.0\n", "\nLEG_EQUIL_PS = 8000.0\n", True),
    ("a state added to stage C's ladder",
     '"C": (0.0, 0.491, 1.0),', '"C": (0.0, 0.33, 0.66, 1.0),', True),
    ("a ramp boundary moved (B/C at 0.166 -> 0.170 nm)",
     '("B", 0.120, 0.166),\n    ("C", 0.166, 0.200),',
     '("B", 0.120, 0.170),\n    ("C", 0.170, 0.200),', True),
    ("the distance force constant",
     "\nK_DIST = 4184.0 ", "\nK_DIST = 2092.0 ", True),
    ("the bound ladder's spacing target",
     "\nSIGMA = 1.5\n", "\nSIGMA = 1.25\n", True),
    ("the minimum bound ladder",
     "\nBOUND_MIN_STATES = 6\n", "\nBOUND_MIN_STATES = 8\n", True),
    ("the exchange interval",
     "\nREPLEX_PS = 5.0 ", "\nREPLEX_PS = 4.0 ", True),
    ("the per-repeat NPT (NPT_PS 5000 -> 4000)",
     "\nNPT_PS = 5000.0\n", "\nNPT_PS = 4000.0\n", True),
    ("the seeding frames (SEED_FRAMES 50 -> 40)",
     "\nSEED_FRAMES = 50\n", "\nSEED_FRAMES = 40\n", True),
    ("the probe count (N_PROBES 5 -> 4)",
     "\nN_PROBES = 5\n", "\nN_PROBES = 4\n", False),
    ("the probe length (NPT_INIT_PS 20000 -> 10000)",
     "\nNPT_INIT_PS = 20000.0\n", "\nNPT_INIT_PS = 10000.0\n", False),
    ("the trajectory interval of the legs (XOUT_PS 100 -> 200)",
     "\nXOUT_PS = 100.0 ", "\nXOUT_PS = 200.0 ", False),
    ("a recorded design length (STAGE_LENGTH_KT of I)",
     '"G": 8.7, "H": 9.2, "I": 25.4}', '"G": 8.7, "H": 9.2, "I": 26.0}', False),
]
for what, old, new, changes in EDITS:
    if old not in SRC:
        check("%s: %s" % ("changes the id" if changes else "leaves the id", what), False,
              "edit target not found in fe_protocol.py")
        continue
    alt = id_of(SRC.replace(old, new, 1))
    ok = alt.startswith("fe-2.0-hremd-") and ((alt != WANT_ID) == changes)
    check("%s: %s" % ("changes the id" if changes else "leaves the id", what), ok, alt)

print("\n[4] the export and the summary")
r = subprocess.run([sys.executable, PROTO, "--shell"], capture_output=True, text=True)
lines = r.stdout.splitlines() if r.returncode == 0 else []
check("--shell runs", r.returncode == 0, r.stderr[-200:])
check("  its first line is the runner check",
      bool(lines) and lines[0].startswith('[[ "${FE_RUNNER_HREMD:-0}" == 1 ]] ||'), lines[:1])
check("  and it exports FE_PROTOCOL_ID=\"%s\"" % WANT_ID,
      ('FE_PROTOCOL_ID="%s"' % WANT_ID) in lines, [l for l in lines if "PROTOCOL" in l])
exp = r.stdout
r_old = subprocess.run(["bash", "-c", 'FE_RUNNER_HONOURS_START_FROM=1; eval "$1"; '
                        'echo "DEFINED ${#FE_LEGS[@]} $FE_PROTOCOL_ID"', "_", exp],
                       capture_output=True, text=True)
check("an eval by an fe-1.5 job.run (no FE_RUNNER_HREMD) exits 1, defining nothing",
      r_old.returncode == 1 and "DEFINED" not in r_old.stdout and "FATAL" in r_old.stderr,
      (r_old.returncode, r_old.stdout[-80:], r_old.stderr[-120:]))
r_new = subprocess.run(["bash", "-c", 'FE_RUNNER_HREMD=1; eval "$1"; '
                        'echo "DEFINED ${#FE_LEGS[@]} $FE_PROTOCOL_ID ${FE_LEGS[*]}"', "_", exp],
                       capture_output=True, text=True)
check("  with it, the ten legs and the id are defined",
      r_new.returncode == 0 and ("DEFINED 10 %s bound %s" % (WANT_ID, " ".join(
          "unbind" + c for c in "ABCDEFGHI"))) in r_new.stdout,
      (r_new.returncode, r_new.stdout[-80:], r_new.stderr[-120:]))
r = subprocess.run([sys.executable, PROTO], capture_output=True, text=True)
check("the summary prints the id", WANT_ID in r.stdout, r.stdout[:200])

print("\n[5] job_fe.run records it once, at setup completion, before setup.done")
job = open(JOB).read().splitlines()
writes = [i for i, l in enumerate(job, 1) if re.search(r">\s*protocol_id\.gs", l)]
touch = [i for i, l in enumerate(job, 1) if re.match(r"^\s*touch setup\.done\s*$", l)]
check("protocol_id.gs is written in exactly one place", len(writes) == 1, writes)
check("  as the current id", len(writes) == 1
      and 'echo "$FE_PROTOCOL_ID" > protocol_id.gs' in job[writes[0] - 1],
      [job[i - 1] for i in writes])
check("  on the line before the only touch of setup.done",
      len(writes) == 1 and len(touch) == 1 and touch[0] == writes[0] + 1, (writes, touch))

print()
if failures:
    print("FAILED (%d):" % len(failures))
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("all protocol-id checks passed")
