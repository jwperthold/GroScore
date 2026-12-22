#!/usr/bin/env python3
"""job_fe.run end to end: the guards around its setup, its protocol and its repeats.

The real job_fe.run runs in a scratch checkout whose helper scripts are stubs that
log their arguments and write what the runner looks for, with a fake gmx, a fake
gmx_mpi and a fake mpirun that do the same, so every path below is the runner's own
control flow, in seconds.

  [1] A FRESH --sequential --run-local START RUNS, through the real local runner:
      the setup (the reference frame from assemble_frame.py, not trjconv -pbc
      cluster; contract F1, review FR1), the repeat's preparation, every
      replica-exchange ladder (one mpirun of gmx_mpi mdrun -multidir per leg, one
      rank per lambda state), their estimates, and the archive. protocol_id.gs
      records the protocol (F5); every state's dhdl.xvg is gzipped and kept; the
      setup lock is not archived. (fe-1.5's file-time safety check, which made such
      a start exit 0 at once, audit of 2026-10-04, must not come back.)
  [2] ONE SETUP OR LEGACY JOB PER DIRECTORY. While a live job holds job_run.lock a
      second legacy or --setup job exits 1 and touches nothing.
  [3] A lock left by a dead job on this host is reclaimed, and released on exit.
  [4] LEGACY MODE HONOURS setup.done (review CYC-1). An fe-1.5 directory (cycles,
      npt_c_fe.mdp, no protocol_id.gs, no lambda ladders): legacy mode does not set
      it up again, warns, and runs nothing, with no gmx call.
  [5] A SETUP NEVER VOUCHES FOR WORK IT DID NOT START. With setup.done removed over
      fe-1.5 cycles, or over a repeat of another protocol, --setup refuses
      (SETUP_FAIL) instead of rebuilding the restraints under them, and the waiting
      prep and leg tasks then exit on that status. A directory of this protocol
      whose marker groscore_fe.py cleared is set up again as before.
  [6] A REPEAT RUNS ONLY UNDER ITS SETUP'S PROTOCOL: protocol_id.gs of another
      protocol, or none, stops a --prep or --leg task before any gmx call; the right
      one runs, also while a setup or legacy job holds job_run.lock (tasks never
      take it). The preparation: the NVT ladder from emin_solv.gro, the NPT from
      ./npt_eq_fe.mdp, seed_eq from ./seed_eq_fe.mdp, then one seeding pull per ramp
      stage, A to I, each on the end of the one before, with nsteps a whole multiple
      of FE_SEED_FRAMES, one x/v frame per share and lambda 0 -> 1. A stage's state
      is grompp'd from the frame of its stage's seed nearest its lambda, a bound
      state from the NPT; each state's mdp names its init-lambda-state; the analysis
      gets the ladder and, for a stage, its span of the ramp. The task that completes
      the last leg archives. A leg without its preparation, a preparation lock held
      past the wait, an unknown leg, an fe-1.5 --cycle and a repeat beyond the total
      are refused.
  [7] A failed assembly stops the setup as ASSEMBLE_FAIL, before make_boresch.py.
  [8] A make_boresch.py abort prints its reason from boresch_failed.gs, not a fixed
      "anchor selection failed" (review CYC-6).
  [9] merge_ligand.py gets --ligand-param on (AMBER19SB), off-user
      (--no-ligand-param) or off-ff (CHARMM36, GROMOS 54A8), and the ligands are
      parametrised only when on (contract F4); so are the glycans fused
      (fuse_glycans.py, then renumber_pdb.py -f fused.pdb; decision of 2026-10-04).
      A parametrisation that exits non-zero without recording a reason gets its
      line from the runner, as in job.run, and stops the structure.
 [10] A RE-RUN AFTER PROBE_FAIL RESUMES THE PROBE (review S4): after an unreadable
      box padding it measures again on the finished replicas, after a replica that
      died twice it runs that replica again from step 0, never from the checkpoint
      the dead run left; neither redoes the setup or a finished replica.
 [11] AN ESTIMATE IS NEVER SKIPPED, AND A LADDER WITHOUT A CHECKPOINT ITS STATES
      SHARE STARTS AGAIN. A ladder that ran to the end but whose task died before
      its .done is estimated without a gmx call; one that did not finish and left
      no checkpoint is removed and run again from step 0 (GROSCORE_LEG_RETRIES
      attempts) and then fails without a .done; one whose estimate fails gets no
      .done and keeps its states.
 [12] A GROMACS WITHOUT pull-coordN-initB (merge request 6572) is refused: the
      runner's own check (a two-atom grompp whose mdout must keep the key) stops a
      setup before stage 0, a preparation before its NVT, and a stage ladder (gmx or
      GROSCORE_GMX_MPI) before it builds, or reads the checkpoints of, any state;
      the bound leg, which moves no reference, runs.

 [15] AN UNFINISHED LADDER GOES ON FROM THE CHECKPOINTS OF ITS STATES (USER
      2026-12-02), and a hung one is stopped. The newest set that goes together:
      one step in every state, or a split set (3001/3050) with no collective step
      between, read from the tpr (not across one, 3000/3050); each state's
      hremd.cpt or hremd_prev.cpt (renamed to hremd.cpt), every hremd.log cut back
      to the offset its checkpoint recorded, no grompp. From step 0 only before
      the first checkpoint or when the ladder's mdp is not the one the task would
      write; checkpoints with no set that goes together fail the leg with its
      states kept, and a continuation that wrote no newer checkpoint goes on from
      the same one again, the leg then failing with its states kept. An
      mdrun of an earlier run still working in a state is killed first. The
      watchdog stops a run whose states write no output for
      GROSCORE_HREMD_STALL minutes and leaves no mdrun behind.

 [16] ONE WORKFLOW ON SEVERAL GPU NODES: probe replicas on every GPU of the
      allocation, a ladder spread over its nodes, every rank keeping one GPU of its
      node (rank_gpu); one node with one GPU as before.

 [17] PACKED (utils/fe_pack.py): a packed leg launches as srun --overlap --whole -m
      arbitrary, each rank on the node, GPU and cores it was given, and never
      archives; a packed preparation runs each mdrun as a pinned one-task step on its
      node; legacy mode on two A40 nodes packs the preparation and every ladder and
      archives at the end; GROSCORE_FE_PACK=0 runs them in turn.

Standalone, no pytest: python3 tests/test_fe_runner_guards.py
"""
import json, os, re, shutil, signal, subprocess, sys, tarfile, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOB = os.path.join(ROOT, "job_fe.run")
sys.path.insert(0, os.path.join(ROOT, "utils"))
import fe_protocol as P            # scaffolding only: which files a setup leaves

WANT_ID = P.PROTOCOL_ID             # tests/test_protocol_id.py pins how it is made
OTHER_ID = "fe-2.0-hremd-00000000"
HOST = subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()
failures = []

# The ladders the stub setup writes: small, so a run is quick. Stage C gets a middle
# state, so the frame a state starts from is tested off the ends of the seed.
LAM = {"bound": ["0.000000", "0.300000", "1.000000"]}
for _l in P.stage_legs():
    LAM[_l["name"]] = (["0.000000", "0.491000", "1.000000"] if _l["stage"] == "C"
                       else ["0.000000", "1.000000"])
SCHED_TEXT = "# leg n L sigma source lambdas\n" + "".join(
    "%s %d 1.0 1.0 stub %s\n" % (l, len(LAM[l]), " ".join(LAM[l])) for l in LAM)
STAGES = [l["name"] for l in P.stage_legs()]
NFRAMES = P.SEED_FRAMES + 1


def check(name, ok, detail=""):
    print("  %-72s %s" % (name, "pass" if ok else "FAIL  %s" % str(detail)[:300]))
    if not ok:
        failures.append(name)


FAKE_GMX = r"""#!/bin/bash
echo "$*" >> "$GMXLOG"
sub=$1; shift
out=""; deffnm=""; dhdl=""; pf=""; chk=""; cpt=""; tpr=""; po=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out=$2; shift ;;
    -po) po=$2; shift ;;
    -cp) cpt=$2; shift ;;
    -s) tpr=$2; shift ;;
    -deffnm) deffnm=$2; shift ;;
    -dhdl) dhdl=$2; shift ;;
    -pf) pf=$2; shift ;;
    -f) chk=$2; shift ;;
  esac
  shift
done
case "$sub" in
  grompp)
    # A GROMACS without merge request 6572 (FAKE_NO_INITB): it warns about every
    # pull-coordN-initB it meets and writes the tpr anyway, as -maxwarn lets it.
    if [[ -n "$FAKE_NO_INITB" && -n "$chk" ]] && grep -Eq '^pull-coord[0-9]+-initB' "$chk"; then
      echo "WARNING 1 [file $chk, line 300]:"
      echo "  Unknown left-hand 'pull-coord1-initB' in parameter file"
    fi
    # -po: the parameters as read, which drops the key it does not know.
    if [[ -n "$po" && -n "$chk" ]]; then
      if [[ -n "$FAKE_NO_INITB" ]]; then grep -Ev '^ *pull-coord[0-9]+-initB' "$chk" > "$po"
      else cp "$chk" "$po"; fi
    fi
    if [[ -n "$out" ]]; then [[ "$out" == *.tpr ]] || out="$out.tpr"; echo "fake tpr" > "$out"; fi ;;
  mdrun)
    # FAKE_PROBE_SLEEP: every probe NPT runs that long (a TERM ends it), so a test can
    # catch the replicas while they run side by side.
    if [[ -n "$FAKE_PROBE_SLEEP" && "$deffnm" == npt_probe* ]]; then
      echo "$$" > "$deffnm.fakepid"; sleep "$FAKE_PROBE_SLEEP" & wait $!; exit 1
    fi
    # FAKE_SEED_SLEEP: every seeding pull of a preparation takes that long, so a test
    # can see a leg start beside the seeding.
    [[ -n "$FAKE_SEED_SLEEP" && "$deffnm" == */seed_unbind* ]] && { sleep "$FAKE_SEED_SLEEP" & wait $!; }
    if [[ -n "$deffnm" ]]; then
      echo "fake cpt" > "$deffnm.cpt"; echo "fake gro" > "$deffnm.gro"; echo "fake trr" > "$deffnm.trr"
      # without -dhdl, mdrun -deffnm writes dH/dlambda to <deffnm>.xvg
      if [[ -n "$dhdl" ]]; then echo "0 0" > "$dhdl"; else echo "0 0" > "$deffnm.xvg"; fi
      [[ -n "$pf" ]] && echo "0 0" > "$pf"
    fi ;;
  check)
    # The frames of a finished seeding pull (FAKE_FRAMES overrides), in gmx check's
    # layout.
    n=${FAKE_FRAMES:-@NFRAMES@}
    echo "Item        #frames Timestep (ps)"; echo "Coords          ${n:-0}    2000" ;;
  pdb2gmx) [[ -n "$out" ]] && echo "fake gro" > "$out"; echo "fake top" > topol.top ;;
  # A fake checkpoint is already the text gmx dump -cp prints; gmx dump -s prints
  # FAKE_TPR_DUMP (nothing when unset, as of a tpr it cannot read).
  dump) [[ -n "$cpt" && -f "$cpt" ]] && cat "$cpt"
        [[ -n "$tpr" ]] && printf '%s' "$FAKE_TPR_DUMP" ;;
  *) [[ -n "$out" ]] && echo "fake $sub" > "$out" ;;
esac
exit 0
""".replace("@NFRAMES@", str(NFRAMES))

# gmx_mpi mdrun -multidir <dirs> -s hremd.tpr -deffnm hremd -dhdl dhdl.xvg -replex N ...
# writes, in every state directory, what a finished ladder leaves; with -cpi it
# appends a line to each log, as a continuation appends. HREMD_FAIL: only the first
# state finishes and the run exits 1. FAKE_HREMD_HANG=<s>: every state writes its log
# once, then the run hangs that long, writing nothing (a TERM ends it).
FAKE_GMX_MPI = r"""#!/bin/bash
echo "gmx_mpi $*" >> "$GMXLOG"
# the GPUs an mdrun would see, one line per run, in <gmx log>.cvd
[[ "$1" == mdrun ]] && echo "${CUDA_VISIBLE_DEVICES-unset}" >> "$GMXLOG.cvd"
# grompp (job_fe.run's initB check): -po gets the parameters as read, without
# pull-coordN-initB for a GROMACS without merge request 6572 (FAKE_NO_INITB, or
# FAKE_MPI_NO_INITB for this MPI build alone).
if [[ "$1" == grompp ]]; then
  shift; f=""; po=""
  while [[ $# -gt 0 ]]; do
    case "$1" in -f) f=$2; shift ;; -po) po=$2; shift ;; esac
    shift
  done
  if [[ -n "$po" && -n "$f" ]]; then
    if [[ -n "$FAKE_NO_INITB$FAKE_MPI_NO_INITB" ]]; then grep -Ev '^ *pull-coord[0-9]+-initB' "$f" > "$po"
    else cp "$f" "$po"; fi
  fi
  exit 0
fi
shift
dirs=(); multi=0; deffnm=hremd; dhdl=dhdl.xvg; cpi=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -multidir) multi=1; shift; continue ;;
    -deffnm) deffnm=$2; multi=0; shift 2; continue ;;
    -dhdl) dhdl=$2; multi=0; shift 2; continue ;;
    -cpi) cpi=$2; multi=0; shift 2; continue ;;
    -*) multi=0 ;;
  esac
  [[ $multi == 1 ]] && dirs+=("$1")
  shift
done
if [[ -n "$FAKE_HREMD_HANG" ]]; then
  for d in "${dirs[@]}"; do echo "fake log" >> "$d/$deffnm.log"; done
  echo "$$" > "${dirs[0]}/fakepid"
  trap 'kill $nap 2>/dev/null; exit 143' TERM
  sleep "$FAKE_HREMD_HANG" & nap=$!; wait $nap; exit 1
fi
for d in "${dirs[@]}"; do
  if [[ -n "$cpi" ]]; then echo "continued from $cpi" >> "$d/$deffnm.log"; else echo "fake log" > "$d/$deffnm.log"; fi
  echo "0 0" > "$d/$dhdl"; echo "fake gro" > "$d/$deffnm.gro"
  [[ -n "$HREMD_FAIL" ]] && exit 1
done
exit 0
"""

FAKE_MPIRUN = r"""#!/bin/bash
echo "mpirun $*" >> "$GMXLOG"
[[ "$1" == -n ]] && shift 2
exec "$@"
"""

STUB_HEAD = (
    "import os, sys\n"
    "with open(os.environ['STUBLOG'], 'a') as _f:\n"
    "    _f.write('%s %s\\n' % (os.path.basename(sys.argv[0]), ' '.join(sys.argv[1:])))\n"
    "def arg(k):\n"
    "    a = sys.argv[1:]\n"
    "    return a[a.index(k) + 1] if k in a else None\n")

# What make_boresch.py leaves: a restraint block in every block mdp, npt_eq_fe.mdp
# without pull code (no elastic network), both ladders, the analytical record.
MAKE_BORESCH = r"""
reason = os.environ.get("MB_ABORT")
if reason:
    sys.stderr.write("make_boresch: ERROR - stub abort %s\n" % reason)
    open("boresch_failed.gs", "w").write(reason + "\nsecond line\n")
    print("0"); sys.exit(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re, fe_protocol as P
for m in P.block_mdps():
    if m != "npt_eq_fe.mdp" and os.path.isfile(m):
        open(m, "a").write("pull-ngroups             = 2\npull-ncoords             = 1\n"
                           + ("pull-coord1-initB       = 1.0\n" if "unbind" in m or "seed" in m else ""))
if os.path.isfile("npt_eq_fe.mdp"):
    t = re.sub(r"(?m)^pull(\s+)= yes", r"pull\1= no", open("npt_eq_fe.mdp").read())
    open("npt_eq_fe.mdp", "w").write(t)
open("lambda_schedule.gs", "w").write(@SCHED@)
with open("boresch_analytical.gs", "w") as f:
    f.write("dG_release_kJ_mol -30.0\nref_r_bound_nm 1.2\nr0_release_nm 2.2\n"
            "k_dist_kJ_mol_nm2 4184.0000\nrelease_gap_nm 1.3500\n")
open("boresch_anchors.gs", "w").write("anchors stub\n")
print("100")
""".replace("@SCHED@", repr(SCHED_TEXT))

# fe_analysis.py: one result row where --out says, unless ANALYSIS_RC makes it fail.
ANALYSIS = r"""
if os.environ.get("ANALYSIS_RC"):
    sys.stderr.write("fe_analysis: stub refuses the ladder\n")
    sys.exit(int(os.environ["ANALYSIS_RC"]))
out = arg("--out")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write("# GroScore-FE leg estimate\n# ID repeat leg dG_mbar se_mbar note\n"
                     "%s %s %s 10.0 0.5 -\n" % (arg("--id"), arg("--repeat"), arg("--leg")))
print("stub estimate written")
"""

ASSEMBLE = r"""
if os.environ.get("ASSEMBLE_RC") == "1":
    sys.stderr.write("assemble_frame: ERROR - stub cannot assemble %s\n" % arg("-g"))
    sys.exit(1)
open(arg("-o"), "w").write("assembled from %s\n" % arg("-f"))
sys.stderr.write("assemble_frame: 0 residues moved, longest link 0.40 nm\n")
"""

MERGE = r"""
if os.environ.get("MERGE_FAIL"):
    open("ligand_failed.gs", "w").write("SO4 A 401 stub: not in topol.top\n")
"""

# The glycan fusion with nothing to fuse: fused.pdb is input.pdb and glycans.json
# defines no residue (utils/fuse_glycans.py always writes both).
FUSE = r"""
import shutil
shutil.copy(arg("-f"), arg("-o"))
open(arg("-d"), "w").write('{"residues": [], "report": {"fused": [], "not_fused": []}}\n')
if arg("--unfused"):
    open(arg("--unfused"), "w").close()
"""

# The ligand files of a run come from its renumbering (FAKE_LIGANDS, e.g. 'SO4_A'):
# the runner removes every ligand_*.pdb right before renumber_pdb.py, so a file put
# there beforehand is an earlier pass's and is gone.
RENUMBER = r"""
for lig in filter(None, os.environ.get("FAKE_LIGANDS", "").split(",")):
    open("ligand_%s.pdb" % lig, "w").write("HETATM    1  S   SO4 A 401       0.000   0.000   0.000  1.00  0.00           S\n")
"""

# PL_RC: parametrize_ligand.py exits with that status, after writing the line
# PL_REASON for its instance when that is set, without any line otherwise.
PARAM_LIG = r"""
if os.environ.get("PL_REASON"):
    open("ligand_failed.gs", "a").write("SO4 A 401 %s\n" % os.environ["PL_REASON"])
if os.environ.get("PL_RC"):
    sys.exit(int(os.environ["PL_RC"]))
"""

STUBS = {
    "check_brokenloop.py": 'print("0")\n', "check_entangledloops.py": 'print("0")\n',
    "measure_box.py": 'print("1.500")\n', "make_boresch.py": MAKE_BORESCH,
    "assemble_frame.py": ASSEMBLE, "merge_ligand.py": MERGE, "fe_analysis.py": ANALYSIS,
    "fuse_glycans.py": FUSE, "renumber_pdb.py": RENUMBER, "parametrize_ligand.py": PARAM_LIG,
}
for name in ("fix_pdb.py", "cap_termini.py", "fix_ion_protonation.py",
             "parametrize_ncaa.py", "make_cutout.py",
             "merge_crystal_waters.py", "make_ion_restraints.py", "retype_ions.py",
             "fix_topol_intermolecular.py", "make_cluster_group.py"):
    STUBS[name] = "pass\n"


FAKE_SCONTROL = r"""#!/bin/bash
case "$1 $2" in
  "show hostnames") for n in ${FAKE_SLURM_NODES:-}; do echo "$n"; done ;;
  "show config") echo "SelectTypeParameters    = ${FAKE_SLURM_SELECT:-CR_CORE_MEMORY}" ;;
  "show node") echo "NodeName=$3 CoresPerSocket=8 ThreadsPerCore=${FAKE_SLURM_TPC:-1}" ;;
  *) exit 1 ;;
esac
"""

# A fake srun: logs its options and SRUN_CPUS_PER_TASK, then runs the command after them.
FAKE_SRUN = r"""#!/bin/bash
echo "srun c=${SRUN_CPUS_PER_TASK:-unset} $*" >> "$GMXLOG"
while [[ $# -gt 0 && "$1" == -* ]]; do
  case "$1" in -n|-N|-c|-w|-m) shift 2 ;; *) shift ;; esac
done
exec "$@"
"""

# A fake taskset: logs its CPU list and runs the command (no real CPU of this host).
FAKE_TASKSET = r"""#!/bin/bash
echo "taskset $*" >> "$GMXLOG"
[[ "$1" == -c ]] && shift 2 || shift 1
exec "$@"
"""


def a40_topology(names):
    """fe_pack.py's discovery output for VSC-5 A40 nodes: 2 sockets x 8 cores x 2
    threads (CPU c and c + 16 one core), GPU 0 next to socket 0, GPU 1 to socket 1."""
    out = []
    for h in names:
        out.append("%s allowed 0-31" % h)
        out += ["%s cpu %d %d %d" % (h, c, c % 16, (c % 16) // 8) for c in range(32)]
        out += ["%s gpu 0 0-7,16-23" % h, "%s gpu 1 8-15,24-31" % h, "%s cvd 0,1" % h]
    return "\n".join(out) + "\n"


class Sandbox:
    def __init__(self, base):
        self.base = base
        self.co = os.path.join(base, "co")
        self.run = os.path.join(self.co, "run")
        u = os.path.join(self.co, "utils")
        os.makedirs(u)
        os.makedirs(self.run)
        shutil.copy(os.path.join(ROOT, "utils", "fe_protocol.py"), u)
        for name, body in STUBS.items():
            with open(os.path.join(u, name), "w") as f:
                f.write(STUB_HEAD + body)
        os.symlink(os.path.join(ROOT, "settings"), os.path.join(self.co, "settings"))
        self.bin = os.path.join(base, "bin")
        os.makedirs(self.bin)
        for name, body in (("gmx", FAKE_GMX), ("gmx_mpi", FAKE_GMX_MPI), ("mpirun", FAKE_MPIRUN)):
            with open(os.path.join(self.bin, name), "w") as f:
                f.write(body)
            os.chmod(os.path.join(self.bin, name), 0o755)
        # job_fe.run asks scontrol for the nodes of a SLURM allocation, whether SLURM
        # gives tasks whole cores, and the node's threads per core; never the real one.
        with open(os.path.join(self.bin, "scontrol"), "w") as f:
            f.write(FAKE_SCONTROL)
        os.chmod(os.path.join(self.bin, "scontrol"), 0o755)
        # Every task reports its GPUs at start and end; not this host's real ones.
        with open(os.path.join(self.bin, "nvidia-smi"), "w") as f:
            f.write('#!/bin/sh\necho "0, stub GPU, 00000000:01:00.0, 1 MiB, 2 MiB, 0 %"\n')
        os.chmod(os.path.join(self.bin, "nvidia-smi"), 0o755)
        self.gmxlog = os.path.join(base, "gmx.log")
        self.stublog = os.path.join(base, "stub.log")

    def env(self, **extra):
        # GROSCORE_GMX_MPI and GROSCORE_MPIRUN are left unset: the defaults, gmx_mpi
        # and (outside SLURM) mpirun, are the fakes on PATH.
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("SLURM_", "GROSCORE_"))}
        e.update(PATH=self.bin + ":" + os.environ["PATH"], GMXLOG=self.gmxlog,
                 STUBLOG=self.stublog, GROSCORE_NT="1", PYTHONDONTWRITEBYTECODE="1")
        e.update(extra)
        return e

    def reset_logs(self):
        for p in (self.gmxlog, self.stublog, self.gmxlog + ".cvd"):
            open(p, "w").close()

    def cvd(self):
        return open(self.gmxlog + ".cvd").read().split()

    def gmx(self):
        return open(self.gmxlog).read().splitlines()

    def stubs(self):
        return open(self.stublog).read().splitlines()

    def status(self, sid):
        p = os.path.join(self.run, "results_0.gs")
        if not os.path.isfile(p):
            return []
        return [l.split()[1] for l in open(p) if l.split()[:1] == [sid]]

    def struct(self, sid, runs="A 2 1 amber19sb_opc3 1"):
        s = os.path.join(self.run, sid)
        os.makedirs(s)
        shutil.copy(JOB, os.path.join(s, "job.run"))
        os.chmod(os.path.join(s, "job.run"), 0o755)
        with open(os.path.join(s, "run.gs"), "w") as f:
            f.write(runs + "\n")
        with open(os.path.join(s, "input.pdb"), "w") as f:
            f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
        return s

    def job(self, s, args=(), **extra):
        self.reset_logs()
        return subprocess.run(["bash", "./job.run"] + list(args), cwd=s,
                              env=self.env(**extra), capture_output=True, text=True,
                              timeout=900)


def touch(d, *names, text="dummy\n"):
    for n in names:
        p = os.path.join(d, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)


def crafted(sb, sid, proto, setup_done=True, fe15=False, restraints=True, prepared=False,
            runs="A 4 1 amber19sb_opc3 1"):
    """A structure directory as a finished setup leaves it, made by hand. proto:
    protocol_id.gs text or None; fe15: an fe-1.5 directory instead (npt_c_fe.mdp,
    cycle 1 finished, cycle 2 killed in npt_c, no ladders); restraints: the block
    mdps, lambda_schedule.gs, numpertres.gs and the Boresch files exist; prepared:
    repeat 1's preparation finished (fe_r1/prep.done, its NPT and seeding pull)."""
    s = sb.struct(sid, runs)
    touch(s, "conf.gro", "conf_cutout.gro", "conf_vacbox.gro", "emin_vac.gro",
          "emin_solv.gro", "emin_solv.tpr", "topol.top", "index.ndx", "index_probe.ndx",
          "npt_probe.gro", "npt_probe.tpr", "npt_probe_whole.gro", "npt_probe1.xtc",
          "npt_probe1.tpr", "box.gro", "chain_map.gs")
    touch(s, "boxpad.gs", text="1.500\n")
    tree = os.path.join(ROOT, "settings", "amber19sb_opc3")
    if restraints and not fe15:
        for m in P.block_mdps():
            shutil.copy(os.path.join(tree, m), s)
            if m == "npt_eq_fe.mdp":
                t = open(os.path.join(s, m)).read().replace(
                    "pull                     = yes", "pull                     = no")
                open(os.path.join(s, m), "w").write(t)
            else:
                with open(os.path.join(s, m), "a") as f:
                    f.write("pull-ngroups             = 2\n")
                    if "unbind" in m or "seed" in m:
                        f.write("pull-coord1-initB       = 1.0\n")
        touch(s, "numpertres.gs", text="100\n")
        touch(s, "boresch_anchors.gs", text="anchors\n")
        touch(s, "lambda_schedule.gs", text=SCHED_TEXT)
        touch(s, "boresch_analytical.gs", text="dG_release_kJ_mol -30.0\nref_r_bound_nm 1.2\n"
              "r0_release_nm 2.2\nk_dist_kJ_mol_nm2 4184.0000\nrelease_gap_nm 1.3500\n")
    if fe15:
        touch(s, "numpertres.gs", text="100\n")
        touch(s, "boresch_anchors.gs", text="anchors\n")
        touch(s, "boresch_analytical.gs", text="dG_release_kJ_mol -30.0\npull_rate_nm_ps 0.00005\n")
        touch(s, "npt_c_fe.mdp", "bindfwdA_fe.mdp", "boundfwd1.mdp")
        touch(s, "nvt_1_c1.tpr", "npt_c1.tpr", "npt_c1.cpt", "npt_c1.gro", "bindfwdA_1.gro",
              "results_fe_c1.done")
        for k in range(1, 6):
            touch(s, *["nvt_%d_c2.%s" % (k, e) for e in ("tpr", "cpt", "gro")])
        touch(s, "npt_c2.tpr", "npt_c2.cpt")
    if setup_done:
        touch(s, "setup.done", text="")
    if proto is not None:
        touch(s, "protocol_id.gs", text=proto + "\n")
    if prepared:
        touch(s, *["fe_r1/%s" % n for n in ("npt.tpr", "npt.cpt", "npt.gro", "seed_eq.gro",
                                           "prep.done")])
        touch(s, *["fe_r1/seed_%s.%s" % (l, e) for l in STAGES for e in ("gro", "trr")])
    return s


def ladder(s, rep, leg, finished=True):
    """The state directories of a ladder that ran (each with hremd.gro if finished)."""
    for k in range(len(LAM[leg])):
        d = "fe_r%d/%s/s%02d" % (rep, leg, k)
        touch(s, d + "/hremd.tpr", d + "/hremd.log", d + "/dhdl.xvg")
        if finished:
            touch(s, d + "/hremd.gro")


def ls(d, n=5):
    """The first n entries of d for a failure message; d may have been archived away."""
    return sorted(os.listdir(d))[:n] if os.path.isdir(d) else "%s is gone" % os.path.basename(d)


def grompps(sb, pat):
    return [l for l in sb.gmx() if l.startswith("grompp") and pat in l]


with tempfile.TemporaryDirectory() as tmp:
    sb = Sandbox(tmp)
    run = sb.run
    owner = "%s:%d:-" % (HOST, os.getpid())
    dt = 0.004
    share = {l["name"]: max(1, int(l["seed_ps"] / P.SEED_FRAMES / dt + 0.5))
             for l in P.stage_legs()}
    replex = int(P.REPLEX_PS / dt + 0.5)

    # -----------------------------------------------------------------------
    print("\n[1] a fresh --sequential --run-local start, through the real local runner")
    sb.struct("S1", "A 2 1 amber19sb_opc3 1")
    jobs = {"ngpus": 1, "slots": 1, "threads": 1,
            "jobs": [{"name": "S1", "dir": "S1", "argv": ["./job.run"],
                      "archive": "S1.tar.gz", "log": "job_local.out"}]}
    with open(os.path.join(run, "local_jobs.json"), "w") as f:
        json.dump(jobs, f)
    sb.reset_logs()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "utils", "local_runner.py"),
                        os.path.join(run, "local_jobs.json")], cwd=run, env=sb.env(),
                       capture_output=True, text=True, timeout=900)
    rlog = open(os.path.join(run, "local_runner.log")).read() \
        if os.path.isfile(os.path.join(run, "local_runner.log")) else r.stdout
    st = sb.status("S1")
    check("the job starts its setup (SETUP_RUNNING, then OK)",
          st[:1] == ["SETUP_RUNNING"] and "OK" in st, st)
    arc = os.path.join(run, "S1.tar.gz")
    names, member = [], {}
    if os.path.isfile(arc):
        with tarfile.open(arc) as t:
            names = t.getnames()
            for n in ("S1/job_local.out", "S1/protocol_id.gs", "S1/npt_probe_cluster.gro"):
                if n in names:
                    member[n] = t.extractfile(n).read().decode()
    out = member.get("S1/job_local.out", "")
    check("  and runs to the end: every leg of repeat 1 done, structure archived",
          os.path.isfile(arc) and not os.path.isdir(os.path.join(run, "S1"))
          and "S1/fe_r1/prep.done" in names
          and all("S1/fe_r1/%s.done" % l in names for l in LAM),
          (os.path.isfile(arc), names[:3], out[-300:]))
    check("  the runner logs it done, exit 0", "S1: done (exit 0)" in rlog, rlog[-300:])
    check("  and no 70-minute safety exit in its log",
          "within the last 70 minutes" not in out and "Setup complete for S1" in out,
          out[-300:])
    check("  one estimate per leg in results_fe.d",
          all(os.path.isfile(os.path.join(run, "results_fe.d", "S1_r1_%s.gs" % l))
              for l in LAM), sorted(os.listdir(os.path.join(run, "results_fe.d")))
          if os.path.isdir(os.path.join(run, "results_fe.d")) else "no results_fe.d")
    check("  protocol_id.gs records %s" % WANT_ID,
          member.get("S1/protocol_id.gs", "").strip() == WANT_ID,
          member.get("S1/protocol_id.gs"))
    check("  job_run.lock and no task lock is in the archive",
          not any(n.endswith(".lock") or ".lock/" in n for n in names),
          [n for n in names if "lock" in n])
    dh = ["S1/fe_r1/%s/s%02d/dhdl.xvg.gz" % (l, k) for l in LAM for k in range(len(LAM[l]))]
    check("  every state's dhdl.xvg is kept, gzipped",
          all(h in names for h in dh) and not any(n.endswith("dhdl.xvg") for n in names),
          [n for n in names if "dhdl" in n][:4])
    g = sb.gmx()
    mpi = [l for l in g if l.startswith("mpirun ")]
    check("  one mpirun per leg, one rank per lambda state, -multidir over the states",
          len(mpi) == len(LAM) and all(
              any(l.startswith("mpirun -n %d gmx_mpi mdrun -multidir %s " % (
                  len(LAM[leg]), " ".join("fe_r1/%s/s%02d" % (leg, k) for k in range(len(LAM[leg])))))
                  for l in mpi) for leg in LAM), mpi)
    check("  -s hremd.tpr -deffnm hremd -dhdl dhdl.xvg -replex %d (%g ps)" % (replex, P.REPLEX_PS),
          all("-s hremd.tpr -deffnm hremd -dhdl dhdl.xvg -replex %d " % replex in l for l in mpi), mpi)
    asm = [l for l in sb.stubs() if l.startswith("assemble_frame.py ")]
    check("  the reference frame is assembled by assemble_frame.py from the whole frame",
          asm == ["assemble_frame.py -f npt_probe_whole.gro -n index_probe.ndx "
                  "-g Protein_Struct -o npt_probe_cluster.tmp.gro"], asm)
    check("  and that is the frame make_boresch.py reads, with --pull-dist %g" % P.PULL_DIST,
          member.get("S1/npt_probe_cluster.gro", "").startswith(
              "assembled from npt_probe_whole.gro")
          and any(l.startswith("make_boresch.py -f npt_probe_cluster.gro")
                  and "--pull-dist %g " % P.PULL_DIST in l for l in sb.stubs()),
          [l for l in sb.stubs() if l.startswith("make_boresch")][:1])
    check("  trjconv -pbc cluster is not used",
          not [l for l in g if "-pbc cluster" in l], [l for l in g if "cluster" in l][:3])
    check("  the .pdb copy is made from the assembled frame",
          [l for l in g if l.startswith("trjconv") and "-o npt_probe_cluster.pdb" in l
           and "-f npt_probe_cluster.gro" in l] != [],
          [l for l in g if "npt_probe_cluster.pdb" in l])

    # -----------------------------------------------------------------------
    print("\n[2] one setup or legacy job per directory")
    s2 = sb.struct("S2")
    os.makedirs(os.path.join(s2, "job_run.lock"))
    owner = "%s:%d:-" % (HOST, os.getpid())
    touch(s2, "job_run.lock/owner", text=owner + "\n")
    for args, what in (((), "legacy"), (("--setup",), "--setup")):
        r = sb.job(s2, args)
        check("%s while a live job holds job_run.lock: exit 1, says so" % what,
              r.returncode == 1 and "holds job_run.lock" in r.stdout,
              (r.returncode, r.stdout[-200:]))
        check("  no status line, no gmx call, no helper run",
              sb.status("S2") == [] and sb.gmx() == [] and sb.stubs() == [],
              (sb.status("S2"), sb.gmx()[:2], sb.stubs()[:2]))
        check("  and the holder's lock is left as it was",
              open(os.path.join(s2, "job_run.lock", "owner")).read().strip() == owner)
        check("  the task's end line says exit 1",
              re.search(r"^Task end: .*, exit 1, after \d+ s$", r.stdout, re.M) is not None,
              r.stdout[-300:])

    # -----------------------------------------------------------------------
    print("\n[3] a dead job's lock is reclaimed and released on exit")
    s3 = sb.struct("S3")
    os.makedirs(os.path.join(s3, "job_run.lock"))
    touch(s3, "job_run.lock/owner", text="%s:4999999:-\n" % HOST)
    r = sb.job(s3, (), MERGE_FAIL="1", FAKE_LIGANDS="SO4_A")
    check("legacy run over a dead owner's lock goes on (reclaimed)",
          "reclaiming stale lock" in r.stdout and sb.status("S3")[:1] == ["SETUP_RUNNING"],
          (r.stdout[-200:], sb.status("S3")))
    check("  stops on its LIGAND_FAIL, exit 0, and releases the lock",
          r.returncode == 0 and sb.status("S3")[-1:] == ["LIGAND_FAIL"]
          and not os.path.exists(os.path.join(s3, "job_run.lock")),
          (r.returncode, sb.status("S3"), ls(s3)))

    # -----------------------------------------------------------------------
    print("\n[4] legacy mode in an fe-1.5 directory leaves its setup alone")
    s4 = crafted(sb, "S4", proto=None, fe15=True)
    r = sb.job(s4, (), GROSCORE_NUMCYCLES="2")
    st = sb.stubs()
    check("the setup is not re-run (no make_boresch.py, no assemble_frame.py)",
          not [l for l in st if l.startswith(("make_boresch", "assemble_frame"))],
          [l.split()[0] for l in st])
    check("  no fe-2.0 file appears, no SETUP_RUNNING line",
          not os.path.exists(os.path.join(s4, "lambda_schedule.gs"))
          and not os.path.exists(os.path.join(s4, "fe_r1")) and sb.status("S4") == [],
          (sb.status("S4"), ls(s4, 40)))
    check("  it warns that the structure belongs to another protocol", "WARNING" in r.stdout
          and "fresh directory" in r.stdout, r.stdout[-400:])
    check("  with no gmx call at all, and exit 1", sb.gmx() == [] and r.returncode == 1,
          (r.returncode, sb.gmx()[:3], r.stdout[-300:]))
    check("  and job_run.lock is released when the legacy job ends",
          os.path.isdir(s4) and not os.path.exists(os.path.join(s4, "job_run.lock")), ls(s4))

    # -----------------------------------------------------------------------
    print("\n[5] a setup never vouches for work it did not start")
    s5 = crafted(sb, "S5", proto=None, setup_done=False, fe15=True)
    r = sb.job(s5, ("--setup",))
    check("--setup after setup.done was removed over fe-1.5 cycles: refused, SETUP_FAIL",
          r.returncode == 0 and "Stage 0 refused" in r.stdout
          and sb.status("S5")[-1:] == ["SETUP_FAIL"], (r.returncode, sb.status("S5"),
                                                       r.stdout[-300:]))
    check("  nothing rebuilt: no helper, no gmx call, no setup.done, no protocol_id.gs",
          sb.stubs() == [] and sb.gmx() == []
          and not os.path.exists(os.path.join(s5, "setup.done"))
          and not os.path.exists(os.path.join(s5, "protocol_id.gs")),
          (sb.stubs()[:3], sb.gmx()[:3]))
    for args in (("--prep", "1"), ("--leg", "unbindA", "1")):
        r = sb.job(s5, args, GROSCORE_NUMCYCLES="2", GROSCORE_SETUP_POLL="1",
                   GROSCORE_SETUP_WAIT="5")
        check("  and a %s task waiting on it exits 0 on that status, no gmx call" % args[0],
              r.returncode == 0 and "failed (SETUP_FAIL)" in r.stdout
              and "has nothing to run" in r.stdout and sb.gmx() == [],
              (r.returncode, r.stdout[-200:]))
    s5c = crafted(sb, "S5c", proto=OTHER_ID, setup_done=False, prepared=True)
    r = sb.job(s5c, ("--setup",))
    check("--setup with a repeat of another protocol in fe_r1/: refused, SETUP_FAIL",
          r.returncode == 0 and "Stage 0 refused" in r.stdout
          and "protocol_id.gs: %s" % OTHER_ID in r.stdout
          and sb.status("S5c")[-1:] == ["SETUP_FAIL"] and sb.stubs() == [],
          (r.returncode, sb.status("S5c"), r.stdout[-300:]))
    s5b = crafted(sb, "S5b", proto=WANT_ID, setup_done=False, prepared=True)
    r = sb.job(s5b, ("--setup",))
    check("a directory of this protocol whose setup.done was cleared is set up again",
          r.returncode == 0 and "Setup complete for S5b" in r.stdout
          and any(l.startswith("make_boresch.py") for l in sb.stubs())
          and os.path.isfile(os.path.join(s5b, "setup.done"))
          and open(os.path.join(s5b, "protocol_id.gs")).read().strip() == WANT_ID,
          (r.returncode, r.stdout[-300:]))
    check("  and its prepared repeat is left as it was",
          os.path.isfile(os.path.join(s5b, "fe_r1", "prep.done")), ls(os.path.join(s5b, "fe_r1")))

    # -----------------------------------------------------------------------
    print("\n[6] a repeat runs only under its setup's protocol")
    for sid, proto, what in (("S6a", OTHER_ID, "set up for protocol %s" % OTHER_ID),
                             ("S6b", None, "no protocol_id.gs")):
        s6 = crafted(sb, sid, proto=proto)
        r = sb.job(s6, ("--prep", "1"), GROSCORE_NUMCYCLES="2")
        check("protocol_id.gs %s: --prep 1 stops, exit 1, no gmx call"
              % ("of another protocol" if proto else "absent"),
              r.returncode == 1 and "Repeat 1 FAILED" in r.stdout and what in r.stdout
              and sb.gmx() == [] and not os.path.isfile(os.path.join(s6, "fe_r1", "prep.done"))
              and not os.path.exists(os.path.join(s6, "fe_r1", "prep.lock")),
              (r.returncode, r.stdout[-300:], sb.gmx()[:2]))
        touch(s6, "fe_r1/prep.done", text="")
        r = sb.job(s6, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
        check("  and a --leg task on a prepared repeat too, releasing its lock",
              r.returncode == 1 and "Repeat 1 leg bound FAILED" in r.stdout and what in r.stdout
              and sb.gmx() == [] and not os.path.exists(os.path.join(s6, "fe_r1", "bound.lock")),
              (r.returncode, r.stdout[-300:], sb.gmx()[:2]))

    s6 = crafted(sb, "S6c", proto=WANT_ID)
    os.makedirs(os.path.join(s6, "job_run.lock"))
    touch(s6, "job_run.lock/owner", text=owner + "\n")
    r = sb.job(s6, ("--prep", "1"), GROSCORE_NUMCYCLES="1")
    g = sb.gmx()
    check("protocol_id.gs of this protocol: --prep 1 runs to fe_r1/prep.done",
          r.returncode == 0 and os.path.isfile(os.path.join(s6, "fe_r1", "prep.done"))
          and "Repeat 1 prepared" in r.stdout, (r.returncode, r.stdout[-300:]))
    check("  while a setup job held job_run.lock, which it left alone; no task lock left",
          open(os.path.join(s6, "job_run.lock", "owner")).read().strip() == owner
          and not os.path.exists(os.path.join(s6, "fe_r1", "prep.lock")))
    mdpdir = os.path.join(sb.co, "settings", "amber19sb_opc3")
    check("  the NVT ladder from emin_solv.gro, with new velocities",
          any("-f %s/nvt_1.mdp -c emin_solv.gro" % mdpdir in l and "-o fe_r1/nvt_1 " in l
              for l in grompps(sb, "")), grompps(sb, "nvt_1")[:1])
    check("  the NPT from ./npt_eq_fe.mdp, on the end of nvt_5",
          any("-f ./npt_eq_fe.mdp -c fe_r1/nvt_5.tpr -t fe_r1/nvt_5.cpt" in l
              and "-o fe_r1/npt " in l for l in g), grompps(sb, "npt_eq")[:1])
    chain = ["seed_eq"] + ["seed_" + l for l in STAGES]
    check("  seed_eq from ./seed_eq_fe.mdp on the NPT, then each stage's seed on the one before",
          any("-f ./seed_eq_fe.mdp -c fe_r1/npt.tpr -t fe_r1/npt.cpt" in l for l in g)
          and all(any("-f fe_r1/%s.mdp -c fe_r1/%s.tpr -t fe_r1/%s.cpt" % (b, a, a) in l
                      and "-o fe_r1/%s " % b in l for l in g)
                  for a, b in zip(chain, chain[1:])), grompps(sb, "seed")[:3])
    order = [next((k for k, l in enumerate(g) if "-o fe_r1/%s " % c in l), -1) for c in chain]
    check("  in that order", -1 not in order and order == sorted(order), order)
    bad_seed = []
    for l in P.stage_legs():
        p = os.path.join(s6, "fe_r1", "seed_%s.mdp" % l["name"])
        sp = open(p).read() if os.path.isfile(p) else ""
        sh = share[l["name"]]
        nst = sh * P.SEED_FRAMES
        if not (re.search(r"(?m)^nsteps\s+= %d$" % nst, sp) and re.search(r"(?m)^nstxout\s+= %d$" % sh, sp)
                and re.search(r"(?m)^nstvout\s+= %d$" % sh, sp)
                and re.search(r"(?m)^delta-lambda\s+= %.12e$" % (1.0 / nst), sp)
                and re.search(r"(?m)^tinit\s+= 0$", sp)
                and re.search(r"(?m)^init-lambda\s+= 0", sp)
                and re.search(r"(?m)^pull-coord1-initB", sp)):
            bad_seed.append(l["name"])
    check("  every seed: nsteps = %d shares of ~%g ps / %d, one x/v frame per share, lambda 0 -> 1, "
          "tinit 0, its stage's block" % (P.SEED_FRAMES, P.SEED_PS_PER_NM, P.SEED_FRAMES),
          not bad_seed, bad_seed)
    check("  and every seed's frames are counted (gmx check)",
          all(any(x.startswith("check -f fe_r1/seed_%s.trr" % l) for x in g) for l in STAGES),
          [x for x in g if x.startswith("check")][:3])
    r = sb.job(s6, ("--prep", "1"), GROSCORE_NUMCYCLES="1")
    check("  a second --prep 1 says it is prepared already, no gmx call",
          r.returncode == 0 and "prepared already" in r.stdout and sb.gmx() == [], r.stdout[-200:])

    r = sb.job(s6, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="1")
    g = sb.gmx()
    check("--leg unbindC 1: exit 0, its .done and its estimate",
          r.returncode == 0 and os.path.isfile(os.path.join(s6, "fe_r1", "unbindC.done"))
          and os.path.isfile(os.path.join(run, "results_fe.d", "S6c_r1_unbindC.gs")),
          (r.returncode, r.stdout[-400:]))
    ns = len(LAM["unbindC"])
    frames = [int(float(x) * P.SEED_FRAMES + 0.5) for x in LAM["unbindC"]]
    want_t = ["%.4f" % (f * share["unbindC"] * dt) for f in frames]
    got_t = []
    for k in range(ns):
        m = [l for l in g if l.startswith("grompp") and "-o fe_r1/unbindC/s%02d/hremd.tpr" % k in l]
        mm = re.search(r"-c fe_r1/seed_unbindC\.gro -t fe_r1/seed_unbindC\.trr -time (\S+)", m[0]) if m else None
        got_t.append(mm.group(1) if mm else None)
    check("  state k is grompp'd from the seed frame nearest its lambda (frames %s, -time %s)"
          % (frames, ",".join(want_t)), got_t == want_t and frames[1] not in (0, P.SEED_FRAMES), got_t)
    st_mdp = [open(os.path.join(s6, "fe_r1", "unbindC", "s%02d" % k, "hremd.mdp")).read()
              for k in range(ns)]
    check("  each state's mdp names its own init-lambda-state",
          all(re.search(r"(?m)^init-lambda-state\s+= %d$" % k, t) for k, t in enumerate(st_mdp)),
          [re.findall(r"(?m)^init-lambda-state.*$", t) for t in st_mdp])
    ana = [l for l in sb.stubs() if l.startswith("fe_analysis.py")]
    lc = P.leg("unbindC")
    check("  the analysis gets the ladder, the lengths and the stage's span of the ramp",
          len(ana) == 1 and "--leg unbindC" in ana[0] and "--repeat 1" in ana[0]
          and "--equil-ps %g --prod-ps %g" % (P.LEG_EQUIL_PS, P.LEG_PROD_PS) in ana[0]
          and "--lambdas %s" % " ".join(LAM["unbindC"]) in ana[0]
          and "--span %.6g %.6g" % (lc["lam_from"], lc["lam_to"]) in ana[0]
          and "--out ../results_fe.d/S6c_r1_unbindC.gs" in ana[0], ana)
    check("  not archived (other legs are still to run), and nothing says it was",
          os.path.isdir(s6) and "Not archived" not in r.stdout and "Archived" not in r.stdout,
          r.stdout[-300:])
    r = sb.job(s6, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1")
    g = sb.gmx()
    check("--leg bound 1: every state grompp'd from the NPT, no --span",
          r.returncode == 0
          and all(any("-c fe_r1/npt.gro -t fe_r1/npt.cpt" in l and "-o fe_r1/bound/s%02d/hremd.tpr" % k in l
                      for l in g) for k in range(len(LAM["bound"])))
          and not [l for l in sb.stubs() if l.startswith("fe_analysis.py") and "--span" in l],
          (r.returncode, grompps(sb, "bound")[:1]))
    rest = [l for l in STAGES if l != "unbindC"]
    for l in rest[:-1]:
        r = sb.job(s6, ("--leg", l, "1"), GROSCORE_NUMCYCLES="1")
    check("  every other stage but the last runs and leaves the structure a directory",
          os.path.isdir(s6) and all(os.path.isfile(os.path.join(s6, "fe_r1", "%s.done" % l))
                                    for l in rest[:-1]), ls(os.path.join(s6, "fe_r1"), 40))
    r = sb.job(s6, ("--leg", rest[-1], "1"), GROSCORE_NUMCYCLES="1")
    check("  and the task that completes the last leg archives the structure",
          r.returncode == 0 and os.path.isfile(os.path.join(run, "S6c.tar.gz"))
          and not os.path.isdir(s6) and "Archived S6c to S6c.tar.gz" in r.stdout,
          (r.returncode, r.stdout[-300:]))

    s6d = crafted(sb, "S6d", proto=WANT_ID)
    # The wait is bounded here so that a regression shows as a failed check rather
    # than a 6 h hang: with no fe_r1/ at all, take_lock cannot even create
    # fe_r1/prep.lock, so wait_prep took that for a live preparation and waited out
    # GROSCORE_SETUP_WAIT.
    r = sb.job(s6d, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1",
               GROSCORE_SETUP_POLL="1", GROSCORE_SETUP_WAIT="3")
    check("a leg without its preparation (no fe_r1/ yet): exit 1 at once, says so, "
          "no gmx call, no lock left",
          r.returncode == 1 and "Repeat 1 is not prepared" in r.stdout and sb.gmx() == []
          and not os.path.exists(os.path.join(s6d, "fe_r1", "prep.lock"))
          and not os.path.exists(os.path.join(s6d, "fe_r1", "bound.lock")),
          (r.returncode, r.stdout[-300:]))
    os.makedirs(os.path.join(s6d, "fe_r1"), exist_ok=True)
    r = sb.job(s6d, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1",
               GROSCORE_SETUP_POLL="1", GROSCORE_SETUP_WAIT="3")
    check("  with an fe_r1/ that holds no prep.done and no lock: the same, at once",
          r.returncode == 1 and "Repeat 1 is not prepared" in r.stdout and "Waiting" not in r.stdout
          and sb.gmx() == [] and not os.path.exists(os.path.join(s6d, "fe_r1", "prep.lock")),
          (r.returncode, r.stdout[-300:]))
    touch(s6d, "fe_r1/prep.lock/owner", text=owner + "\n")
    r = sb.job(s6d, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1",
               GROSCORE_SETUP_POLL="1", GROSCORE_SETUP_WAIT="2")
    check("  while a live task prepares it, the leg waits (the bound leg: for the NPT), then "
          "gives up: exit 1",
          r.returncode == 1 and "Waiting for the NPT of repeat 1" in r.stdout
          and "Timed out after" in r.stdout and sb.gmx() == []
          and open(os.path.join(s6d, "fe_r1", "prep.lock", "owner")).read().strip() == owner,
          (r.returncode, r.stdout[-300:]))
    for args, want, rc in ((("--leg", "unbind", "1"), "'unbind' is not a leg of protocol", 1),
                           (("--cycle", "3"), "--cycle belongs to the fe-1.5 protocol", 1),
                           (("--prep", "0"), "requires a positive repeat number", 1),
                           (("--prep", "3"), "Repeat 3 exceeds the 2 wanted", 0)):
        r = sb.job(s6d, args, GROSCORE_NUMCYCLES="2")
        check("%s: exit %d, '%s', no gmx call" % (" ".join(args), rc, want),
              r.returncode == rc and want in r.stdout and sb.gmx() == [],
              (r.returncode, r.stdout[-300:]))

    # -----------------------------------------------------------------------
    print("\n[7] an assembly failure stops the setup")
    s7 = crafted(sb, "S7", proto=None, setup_done=False, restraints=False)
    r = sb.job(s7, ("--setup",), ASSEMBLE_RC="1")
    check("assemble_frame.py exits 1: ASSEMBLE_FAIL, exit 0",
          r.returncode == 0 and sb.status("S7")[-1:] == ["ASSEMBLE_FAIL"]
          and "assemble_frame.py exited 1" in r.stdout, (r.returncode, sb.status("S7")))
    check("  before make_boresch.py, with no setup.done and no reference frame",
          not [l for l in sb.stubs() if l.startswith("make_boresch")]
          and not os.path.exists(os.path.join(s7, "setup.done"))
          and not os.path.exists(os.path.join(s7, "npt_probe_cluster.gro")),
          [l.split()[0] for l in sb.stubs()])

    # -----------------------------------------------------------------------
    print("\n[8] a make_boresch.py abort is reported by its reason")
    s8 = crafted(sb, "S8", proto=None, setup_done=False, restraints=False)
    r = sb.job(s8, ("--setup",), MB_ABORT="LEG_MDP_MISSING")
    check("the log names LEG_MDP_MISSING, not an anchor failure",
          "make_boresch.py stopped with LEG_MDP_MISSING" in r.stdout
          and "anchor selection failed" not in r.stdout, r.stdout[-300:])
    check("  status BORESCH_FAIL, exit 0, no setup.done",
          r.returncode == 0 and sb.status("S8")[-1:] == ["BORESCH_FAIL"]
          and not os.path.exists(os.path.join(s8, "setup.done")), sb.status("S8"))

    # -----------------------------------------------------------------------
    print("\n[9] merge_ligand.py is told why ligands are or are not parametrised")
    for sid, ff, lp, mode in (("L1", "amber19sb_opc3", 1, "on"),
                              ("L2", "amber19sb_opc3", 0, "off-user"),
                              ("L3", "charmm36", 1, "off-ff"),
                              ("L4", "gromos54a8_rf", 1, "off-ff")):
        s9 = sb.struct(sid, "A 2 1 %s %d" % (ff, lp))
        r = sb.job(s9, ("--setup",), MERGE_FAIL="1", FAKE_LIGANDS="SO4_A")
        merges = [l for l in sb.stubs() if l.startswith("merge_ligand.py")]
        params = [l for l in sb.stubs() if l.startswith("parametrize_ligand.py")]
        check("%s, ligand field %d: --ligand-param %s%s" % (ff, lp, mode,
              ", ligands parametrised" if mode == "on" else ", none parametrised"),
              len(merges) == 1 and merges[0].endswith("--ligand-param %s" % mode)
              and (len(params) == 1) == (mode == "on"), (merges, params))
        fuse = [l for l in sb.stubs() if l.startswith("fuse_glycans.py")]
        ren = [l for l in sb.stubs() if l.startswith("renumber_pdb.py")]
        check("  glycans fused only when on: fuse_glycans.py %s, renumber_pdb.py -f %s"
              % (("ran", "fused.pdb") if mode == "on" else ("did not run", "input.pdb")),
              len(fuse) == (1 if mode == "on" else 0) and len(ren) == 1
              and ren[0].startswith("renumber_pdb.py -f %s " % ("fused.pdb" if mode == "on" else "input.pdb")),
              (fuse, ren))
        check("  and its ligand_failed.gs line stops the structure (LIGAND_FAIL)",
              sb.status(sid)[-1:] == ["LIGAND_FAIL"] and r.returncode == 0,
              (r.returncode, sb.status(sid)))

    # The exit status of parametrize_ligand.py is not ignored, as in job.run: one that
    # dies before it records anything gets its line from the runner, and one that
    # recorded its own reason gets no second line.
    for sid, extra, want in (
            ("L5", dict(PL_RC="1"), ["SO4 A 401 parametrize_ligand.py exited 1 without recording a reason"]),
            ("L6", dict(PL_RC="1", PL_REASON="its own reason"), ["SO4 A 401 its own reason"])):
        s9 = sb.struct(sid, "A 2 1 amber19sb_opc3 1")
        r = sb.job(s9, ("--setup",), FAKE_LIGANDS="SO4_A", **extra)
        lf = os.path.join(s9, "ligand_failed.gs")
        got = [l.rstrip("\n") for l in open(lf) if l.strip()] if os.path.isfile(lf) else []
        check("parametrize_ligand.py exits 1%s: ligand_failed.gs is %s" % (
              " after recording its reason" if "PL_REASON" in extra else " without a reason",
              "its own line, once" if "PL_REASON" in extra else "the runner's line"),
              got == want and "failed to parametrise (exit 1)" in r.stdout, (got, r.stdout[-300:]))
        check("  and the structure stops as LIGAND_FAIL, exit 0",
              sb.status(sid)[-1:] == ["LIGAND_FAIL"] and r.returncode == 0, (r.returncode, sb.status(sid)))

    # -----------------------------------------------------------------------
    print("\n[10] a re-run after PROBE_FAIL resumes the probe, as its messages say")
    # The restart recovery (conf.gro but no emin_solv.gro) fired after every
    # PROBE_FAIL and deleted every probe replica, up to five of 20 ns, although the
    # failure messages promise a re-measurement and a resume from the checkpoint
    # (review S4).
    def replica_runs():
        return sorted({l.split("-deffnm ")[1].split()[0] for l in sb.gmx()
                       if l.startswith("mdrun") and "-deffnm npt_probe" in l})

    mb_path = os.path.join(sb.co, "utils", "measure_box.py")
    mb_orig = open(mb_path).read()
    with open(mb_path, "w") as f:          # the first answer is not a number
        f.write(STUB_HEAD + "m = 'mb_called'\nprint('nan' if not os.path.exists(m) else '1.500')\n"
                "open(m, 'a').close()\n")
    sa = sb.struct("PA")
    r = sb.job(sa, ("--setup",))
    check("an unreadable box padding: PROBE_FAIL, 'removed for re-measurement'",
          sb.status("PA")[-1:] == ["PROBE_FAIL"] and "removed for re-measurement" in r.stdout,
          (sb.status("PA"), r.stdout[-300:]))
    reps = sorted(n for n in os.listdir(sa) if re.match(r"npt_probe\d\.(gro|cpt)$", n))
    for n in reps:
        touch(sa, n, text="REPLICA OF RUN 1\n")
    r = sb.job(sa, ("--setup",))
    check("  the re-run keeps the setup: no restart recovery, no renumber_pdb.py, no pdb2gmx",
          "Restart recovery" not in r.stdout and not [l for l in sb.stubs() if l.startswith("renumber_pdb")]
          and not [l for l in sb.gmx() if l.startswith("pdb2gmx")], r.stdout[-300:])
    check("  but its topology goes through retype_ions.py (it may predate the ion retyping)",
          [l for l in sb.stubs() if l.startswith("retype_ions.py")] == ["retype_ions.py -t topol.top --water opc3"],
          [l for l in sb.stubs() if l.startswith("retype_ions")])
    check("  measures again on the %d finished replica files, simulating none of them" % len(reps),
          len(reps) == 10 and replica_runs() == [] and all("RUN 1" in open(os.path.join(sa, n)).read() for n in reps)
          and any(l.startswith("measure_box.py") for l in sb.stubs()), (len(reps), replica_runs()))
    check("  and completes the setup", "Setup complete for PA" in r.stdout and r.returncode == 0,
          (r.returncode, r.stdout[-300:]))
    with open(mb_path, "w") as f:
        f.write(mb_orig)
    gmx_path = os.path.join(sb.bin, "gmx")
    gmx_orig = open(gmx_path).read()
    with open(gmx_path, "w") as f:         # replica 3 dies twice, leaving its checkpoint
        f.write(gmx_orig.replace("  mdrun)\n", "  mdrun)\n"
                                 '    if [[ "$deffnm" == npt_probe3 && ! -f .p3_ok ]]; then\n'
                                 '      echo "fake cpt" > npt_probe3.cpt; exit 1\n'
                                 '    fi\n', 1))
    sbb = sb.struct("PB")
    r = sb.job(sbb, ("--setup",))
    check("a probe replica that dies twice: PROBE_FAIL, 'runs npt_probe3 again from step 0'",
          sb.status("PB")[-1:] == ["PROBE_FAIL"] and "runs npt_probe3 again from step 0" in r.stdout,
          (sb.status("PB"), r.stdout[-300:]))
    check("  the replicas run side by side: 1, 2, 4 and 5 finish beside the failing 3",
          all(os.path.isfile(os.path.join(sbb, "npt_probe%d.gro" % k)) for k in (1, 2, 4, 5))
          and not os.path.isfile(os.path.join(sbb, "npt_probe3.gro"))
          and "Probe replicas 1-5 side by side" in r.stdout, r.stdout[-400:])
    touch(sbb, ".p3_ok", text="")
    r = sb.job(sbb, ("--setup",))
    p3 = [l for l in sb.gmx() if l.startswith("mdrun") and "-deffnm npt_probe3" in l]
    check("  the re-run runs replica 3 again from step 0 (no -cpi), and no other",
          "Restart recovery" not in r.stdout and replica_runs() == ["npt_probe3"]
          and p3 and not [l for l in p3 if "-cpi" in l], (replica_runs(), p3))
    check("  and completes the setup", "Setup complete for PB" in r.stdout and r.returncode == 0,
          (r.returncode, r.stdout[-300:]))
    with open(gmx_path, "w") as f:
        f.write(gmx_orig)

    # -----------------------------------------------------------------------
    print("\n[11] an estimate is never skipped; a ladder without a shared checkpoint starts again")
    s11 = crafted(sb, "S11", proto=WANT_ID, prepared=True)
    ladder(s11, 1, "bound")
    r = sb.job(s11, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
    check("a finished ladder without its .done: estimated, .done written, exit 0",
          r.returncode == 0 and os.path.isfile(os.path.join(s11, "fe_r1", "bound.done"))
          and len([l for l in sb.stubs() if l.startswith("fe_analysis.py")]) == 1,
          (r.returncode, r.stdout[-300:]))
    check("  with no gmx call at all (nothing grompp'd, nothing run)", sb.gmx() == [], sb.gmx()[:3])
    check("  and its states' dhdl.xvg gzipped",
          all(os.path.isfile(os.path.join(s11, "fe_r1", "bound", "s%02d" % k, "dhdl.xvg.gz"))
              for k in range(len(LAM["bound"]))), ls(os.path.join(s11, "fe_r1", "bound", "s00")))
    r = sb.job(s11, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
    check("  a second task says it is done already, no estimate, no gmx call",
          r.returncode == 0 and "done already" in r.stdout and sb.gmx() == []
          and not [l for l in sb.stubs() if l.startswith("fe_analysis")], r.stdout[-200:])

    s11b = crafted(sb, "S11b", proto=WANT_ID, prepared=True)
    ladder(s11b, 1, "unbindC", finished=False)
    touch(s11b, "fe_r1/unbindC/s01/LEFT_BY_THE_DEAD_RUN")
    r = sb.job(s11b, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", HREMD_FAIL="1")
    g = sb.gmx()
    ns = len(LAM["unbindC"])
    check("an unfinished ladder without checkpoints: removed, run again from step 0, twice, fails",
          r.returncode == 1 and len([l for l in g if l.startswith("mpirun")]) == 2
          and len(grompps(sb, "-o fe_r1/unbindC/")) == 2 * ns
          and "running it again from step 0" in r.stdout
          and "no complete ladder after 2 attempt(s)" in r.stdout,
          (r.returncode, len([l for l in g if l.startswith("mpirun")]),
           len(grompps(sb, "-o fe_r1/unbindC/")), r.stdout[-400:]))
    check("  nothing of the dead run survives, and no .done, no estimate, no lock",
          not os.path.exists(os.path.join(s11b, "fe_r1", "unbindC", "s01", "LEFT_BY_THE_DEAD_RUN"))
          and not os.path.exists(os.path.join(s11b, "fe_r1", "unbindC.done"))
          and not [l for l in sb.stubs() if l.startswith("fe_analysis")]
          and not os.path.exists(os.path.join(s11b, "fe_r1", "unbindC.lock")), ls(os.path.join(s11b, "fe_r1"), 20))
    r = sb.job(s11b, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", GROSCORE_LEG_RETRIES="3",
               HREMD_FAIL="1")
    check("  GROSCORE_LEG_RETRIES=3 makes three attempts",
          r.returncode == 1 and len([l for l in sb.gmx() if l.startswith("mpirun")]) == 3
          and "after 3 attempt(s)" in r.stdout, (r.returncode, r.stdout[-200:]))

    s11c = crafted(sb, "S11c", proto=WANT_ID, prepared=True)
    ladder(s11c, 1, "bound")
    r = sb.job(s11c, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2", ANALYSIS_RC="1")
    check("an estimate that fails: exit 1, says so, no .done, the states kept",
          r.returncode == 1 and "could not estimate it" in r.stdout
          and not os.path.exists(os.path.join(s11c, "fe_r1", "bound.done"))
          and os.path.isfile(os.path.join(s11c, "fe_r1", "bound", "s00", "hremd.gro"))
          and os.path.isfile(os.path.join(s11c, "fe_r1", "bound", "s00", "dhdl.xvg")),
          (r.returncode, r.stdout[-300:]))

    s11d = crafted(sb, "S11d", proto=WANT_ID, prepared=True)
    touch(s11d, "lambda_schedule.gs", text=SCHED_TEXT.replace(
        "bound 3 1.0 1.0 stub 0.000000 0.300000 1.000000", "bound 1 0 0 stub 0.000000"))
    r = sb.job(s11d, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
    check("a ladder of fewer than two states is refused, no gmx call",
          r.returncode == 1 and "lambda_schedule.gs gives it 1 states" in r.stdout and sb.gmx() == [],
          (r.returncode, r.stdout[-300:]))

    s11e = crafted(sb, "S11e", proto=WANT_ID)
    r = sb.job(s11e, ("--prep", "1"), GROSCORE_NUMCYCLES="2", FAKE_FRAMES="3")
    check("a seeding pull with too few frames: --prep fails, no prep.done",
          r.returncode == 1 and "seed_unbindA.trr holds 3 frames, not %d" % NFRAMES in r.stdout
          and not os.path.exists(os.path.join(s11e, "fe_r1", "prep.done"))
          and not os.path.exists(os.path.join(s11e, "fe_r1", "seed_unbindB.tpr")),
          (r.returncode, r.stdout[-300:]))

    # -----------------------------------------------------------------------
    print("\n[12] a GROMACS without pull-coordN-initB is refused")
    s12 = crafted(sb, "S12", proto=WANT_ID)
    r = sb.job(s12, ("--prep", "1"), GROSCORE_NUMCYCLES="2", FAKE_NO_INITB="1")
    g = sb.gmx()
    check("--prep: the initB check stops it before its NVT, exit 1, naming the change",
          r.returncode == 1 and "does not read" in r.stdout and "pull-coordN-initB" in r.stdout
          and "merge_requests/6572" in r.stdout and "Repeat 1 was not started" in r.stdout,
          (r.returncode, r.stdout[-400:]))
    check("  nothing ran, no prep.done, no lock left",
          not [l for l in g if l.startswith("mdrun")]
          and not [l for l in g if l.startswith("grompp") and "fe_r1/" in l]
          and not os.path.exists(os.path.join(s12, "fe_r1", "prep.done"))
          and not os.path.exists(os.path.join(s12, "fe_r1", "prep.lock")),
          (g[:3], ls(os.path.join(s12, "fe_r1"), 40)))
    r = sb.job(s12, ("--prep", "1"), GROSCORE_NUMCYCLES="2")
    check("  on a GROMACS that reads it the same task runs, and says so",
          r.returncode == 0 and "GROMACS reads pull-coordN-initB: gmx" in r.stdout
          and os.path.isfile(os.path.join(s12, "fe_r1", "prep.done")), (r.returncode, r.stdout[-300:]))
    s12s = sb.struct("S12s")
    r = sb.job(s12s, ("--setup",), FAKE_NO_INITB="1")
    check("--setup: stopped before stage 0 (no pdb2gmx, no stub), exit 1, no status line",
          r.returncode == 1 and "The setup did not start" in r.stdout
          and not [l for l in sb.gmx() if not l.startswith("grompp -f t.mdp")]
          and sb.status("S12s") == [], (r.returncode, sb.status("S12s"), r.stdout[-300:]))
    s12b = crafted(sb, "S12b", proto=WANT_ID, prepared=True)
    r = sb.job(s12b, ("--leg", "unbindA", "1"), GROSCORE_NUMCYCLES="2", FAKE_NO_INITB="1")
    check("--leg of a stage: the initB check stops it before any state is built, no mpirun",
          r.returncode == 1 and "does not read" in r.stdout
          and "Leg unbindA of repeat 1 did not run" in r.stdout
          and not [l for l in sb.gmx() if l.startswith("mpirun")]
          and not grompps(sb, "fe_r1/unbindA/")
          and not os.path.exists(os.path.join(s12b, "fe_r1", "unbindA"))
          and not os.path.exists(os.path.join(s12b, "fe_r1", "unbindA.lock")),
          (r.returncode, r.stdout[-300:]))
    r = sb.job(s12b, ("--leg", "unbindA", "1"), GROSCORE_NUMCYCLES="2", FAKE_MPI_NO_INITB="1")
    check("--leg of a stage whose GROSCORE_GMX_MPI lacks it: the same, naming gmx_mpi",
          r.returncode == 1 and "FAILED: gmx_mpi" in r.stdout
          and "Leg unbindA of repeat 1 did not run" in r.stdout
          and not [l for l in sb.gmx() if l.startswith("mpirun")]
          and not os.path.exists(os.path.join(s12b, "fe_r1", "unbindA"))
          and not os.path.exists(os.path.join(s12b, "fe_r1", "unbindA.lock")),
          (r.returncode, r.stdout[-300:]))
    ladder(s12b, 1, "unbindC", finished=False)   # left unfinished by an earlier task
    r = sb.job(s12b, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", FAKE_NO_INITB="1")
    check("an unfinished stage ladder on such a GROMACS (poscon H, 2026-12-09): states kept,",
          r.returncode == 1 and "Leg unbindC of repeat 1 did not run" in r.stdout
          and "no set" not in r.stdout and not [l for l in sb.gmx() if l.startswith("mpirun")]
          and all(os.path.isfile(os.path.join(s12b, "fe_r1", "unbindC", "s%02d" % k, "hremd.tpr"))
                  for k in range(len(LAM["unbindC"]))), (r.returncode, r.stdout[-300:]))
    check("  its checkpoints never read with that gmx",
          not [l for l in sb.gmx() if l.startswith("dump")], [l for l in sb.gmx() if l.startswith("dump")][:2])
    r = sb.job(s12b, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2", FAKE_NO_INITB="1")
    check("  the bound leg, whose block moves no reference, runs on it",
          r.returncode == 0 and os.path.isfile(os.path.join(s12b, "fe_r1", "bound.done")),
          (r.returncode, r.stdout[-300:]))

    # -----------------------------------------------------------------------
    print("\n[13] OpenMP threads per rank: fill what the leg may use, at most 4, at least 1")
    with open(os.path.join(sb.bin, "srun"), "w") as f:
        f.write(FAKE_SRUN)
    os.chmod(os.path.join(sb.bin, "srun"), 0o755)
    s13 = crafted(sb, "S13", proto=WANT_ID, prepared=True)

    def launch(leg, **extra):
        r = sb.job(s13, ("--leg", leg, "1"), GROSCORE_NUMCYCLES="2", **extra)
        m = [l for l in sb.gmx() if l.startswith(("mpirun ", "srun "))]
        nt = re.search(r" -ntomp (\d+)\b", m[0]) if len(m) == 1 else None
        note = [l.strip() for l in r.stdout.splitlines() if "OpenMP:" in l]
        return r, (int(nt.group(1)) if nt else None), (m[0] if m else ""), (note[0] if note else "")

    def fit(cpus, ns):
        """The largest c <= 4 at which every node holds its ranks, else 1."""
        return next((c for c in (4, 3, 2) if sum(n // c for n in cpus) >= ns), 1)

    n = {l: len(LAM[l]) for l in LAM}
    r, nt, line, note = launch("unbindA", GROSCORE_JOB_THREADS="5")
    check("local runner grants 5 threads to %d ranks: -ntomp %d, and the log says so"
          % (n["unbindA"], fit([5], n["unbindA"])),
          r.returncode == 0 and nt == fit([5], n["unbindA"]) and nt > 1
          and "of the 5 CPU thread(s) the local runner granted" in note, (nt, note, r.stdout[-300:]))
    r, nt, line, note = launch("bound", GROSCORE_JOB_THREADS="48")
    check("  48 threads for %d ranks: capped at -ntomp 4" % n["bound"],
          r.returncode == 0 and nt == 4, (nt, note))
    r, nt, line, note = launch("unbindB", GROSCORE_JOB_THREADS="1")
    check("  1 thread for %d ranks: -ntomp 1, oversubscribed, and the log says so" % n["unbindB"],
          r.returncode == 0 and nt == 1 and "oversubscribed" in note, (nt, note))
    r, nt, line, note = launch("unbindC", SLURM_JOB_ID="13", SLURM_JOB_CPUS_PER_NODE="3(x2)",
                               GROSCORE_MPIRUN="srun")
    want = fit([3, 3], n["unbindC"])
    check("SLURM, 2 nodes of 3 CPUs, %d ranks: -ntomp %d, not 6 // %d = 2, since one node "
          "would hold 2 ranks of 2 threads" % (n["unbindC"], want, n["unbindC"]),
          r.returncode == 0 and nt == want == 1 and n["unbindC"] == 3
          and "the SLURM allocation holds" in note, (nt, note))
    check("  and srun is given -c %d through SRUN_CPUS_PER_TASK" % want,
          line.startswith("srun c=%d -n %d " % (want, n["unbindC"])), line)
    r, nt, line, note = launch("unbindE", GROSCORE_JOB_THREADS="8", GROSCORE_HREMD_NTOMP="3")
    check("GROSCORE_HREMD_NTOMP=3 wins over the grant", r.returncode == 0 and nt == 3
          and "(GROSCORE_HREMD_NTOMP)" in note, (nt, note))
    # groscore_fe.py --threads-per-job N: GROSCORE_MAX_NTOMP from the local runner or
    # the SLURM script lowers the cap of 4 for every simulation, and never raises it.
    r, nt, line, note = launch("unbindF", GROSCORE_JOB_THREADS="48", GROSCORE_MAX_NTOMP="2")
    check("GROSCORE_MAX_NTOMP=2: 48 threads for %d ranks run -ntomp 2" % n["unbindF"],
          r.returncode == 0 and nt == 2, (nt, note))
    r, nt, line, note = launch("unbindG", SLURM_JOB_ID="13", SLURM_JOB_CPUS_PER_NODE="64",
                               GROSCORE_MPIRUN="srun", GROSCORE_MAX_NTOMP="1")
    check("  under SLURM, GROSCORE_MAX_NTOMP=1 on a 64-CPU allocation: -ntomp 1, srun -c 1",
          r.returncode == 0 and nt == 1 and line.startswith("srun c=1 "), (nt, line, note))
    r, nt, line, note = launch("unbindH", GROSCORE_JOB_THREADS="48", GROSCORE_MAX_NTOMP="9")
    check("  GROSCORE_MAX_NTOMP=9 never raises the cap: -ntomp 4",
          r.returncode == 0 and nt == 4, (nt, note))

    # -----------------------------------------------------------------------
    print("\n[14] the probe replicas run side by side; a single simulation at most 8 threads")
    s14 = sb.struct("S14")
    r = sb.job(s14, ("--setup",), GROSCORE_JOB_THREADS="12", GROSCORE_NT="12")
    g = sb.gmx()
    npt = [l for l in g if l.startswith("mdrun") and "-deffnm npt_probe" in l]
    check("granted 12 threads for %d replicas: each NPT runs -ntmpi 1 -ntomp 2" % P.N_PROBES,
          r.returncode == 0 and len(npt) == P.N_PROBES
          and all("-ntmpi 1 -ntomp 2 " in l for l in npt), npt)
    check("  and the log says so",
          "Probe replicas 1-%d side by side, 2 OpenMP thread(s) each, 10 for %d simulation(s) "
          "of the 12 CPU thread(s) the local runner granted" % (P.N_PROBES, P.N_PROBES) in r.stdout,
          [l for l in r.stdout.splitlines() if "Probe replicas" in l])
    em = [l for l in g if l.startswith("mdrun") and "-deffnm emin" in l]
    check("  a single mdrun (the minimisations) of a job given 12 threads runs -ntomp 8 "
          "(MAX_NTOMP_SINGLE)",
          em and all("-ntmpi 1 -ntomp 8 " in l for l in em), em)
    check("  each replica's output is in its own probe<rep>.out",
          all(os.path.isfile(os.path.join(s14, "probe%d.out" % k)) for k in range(1, P.N_PROBES + 1)),
          sorted(f for f in os.listdir(s14) if f.startswith("probe")))
    s14c = sb.struct("S14c")
    r = sb.job(s14c, ("--setup",), GROSCORE_JOB_THREADS="12", GROSCORE_NT="12",
               GROSCORE_MAX_NTOMP="1")
    g = sb.gmx()
    npt = [l for l in g if l.startswith("mdrun") and "-deffnm npt_probe" in l]
    em = [l for l in g if l.startswith("mdrun") and "-deffnm emin" in l]
    check("GROSCORE_MAX_NTOMP=1 (--threads-per-job 1): each probe NPT and each "
          "minimisation runs -ntomp 1",
          r.returncode == 0 and len(npt) == P.N_PROBES and em
          and all("-ntmpi 1 -ntomp 1 " in l for l in npt + em), (npt, em))
    s14d = sb.struct("S14d")
    r = sb.job(s14d, ("--setup",), GROSCORE_JOB_THREADS="40", GROSCORE_NT="12",
               GROSCORE_MAX_NTOMP="4")
    g = sb.gmx()
    npt = [l for l in g if l.startswith("mdrun") and "-deffnm npt_probe" in l]
    em = [l for l in g if l.startswith("mdrun") and "-deffnm emin" in l]
    check("GROSCORE_MAX_NTOMP=4 (what the local runner hands every job): 40 threads for %d "
          "replicas run -ntomp 4 each, a minimisation given 12 runs -ntomp 4" % P.N_PROBES,
          r.returncode == 0 and len(npt) == P.N_PROBES and em
          and all("-ntmpi 1 -ntomp 4 " in l for l in npt + em), (npt, em))
    s14e = sb.struct("S14e")
    r = sb.job(s14e, ("--setup",), GROSCORE_JOB_THREADS="64", GROSCORE_NT="12")
    npt = [l for l in sb.gmx() if l.startswith("mdrun") and "-deffnm npt_probe" in l]
    check("  without it, 64 threads for %d replicas: -ntomp 8 each, never more" % P.N_PROBES,
          r.returncode == 0 and len(npt) == P.N_PROBES
          and all("-ntmpi 1 -ntomp 8 " in l for l in npt), npt)

    s14b = sb.struct("S14b")
    sb.reset_logs()
    p = subprocess.Popen(["bash", "./job.run", "--setup"], cwd=s14b,
                         env=sb.env(GROSCORE_JOB_THREADS="20", FAKE_PROBE_SLEEP="60"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pids = []
    for _ in range(600):
        pids = [f for f in os.listdir(s14b) if f.endswith(".fakepid")]
        if len(pids) == P.N_PROBES:
            break
        time.sleep(0.1)
    check("all %d probe NPTs run at once (%d seen)" % (P.N_PROBES, len(pids)),
          len(pids) == P.N_PROBES, pids)
    stub = [int(open(os.path.join(s14b, f)).read()) for f in pids]
    p.send_signal(signal.SIGTERM)
    try:
        out, _ = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill(); out, _ = p.communicate()
    alive = []
    for pid in stub:
        try:
            os.kill(pid, 0); alive.append(pid)
        except OSError:
            pass
    check("TERM to the setup: it exits 143 within a minute", p.returncode == 143,
          (p.returncode, out[-300:]))
    check("  every replica's mdrun has stopped", not alive, alive)
    check("  and job_run.lock is released", not os.path.exists(os.path.join(s14b, "job_run.lock")),
          os.listdir(s14b)[:20])

    # -----------------------------------------------------------------------
    print("\n[15] an unfinished ladder goes on from the checkpoints of its states")
    KEPT = "log up to the checkpoint\n"
    STALE = "written after it by the run that died\n"

    def cpt_text(step):
        # What gmx dump -cp prints of a checkpoint (the fake gmx dump prints the file).
        return ("checkpoint file version = 23\nsimulation part # = 1\nstep = %d\nt = %.6f\n"
                "number of output files = 2\noutput filename = hremd.log\n"
                "file_offset_high = 0\nfile_offset_low = %d\nfile_checksum_size = %d\n"
                "file_checksum = 0\noutput filename = dhdl.xvg\nfile_offset_high = 0\n"
                "file_offset_low = 4\n" % (step, step * 0.004, len(KEPT), len(KEPT)))

    def dead(sid, leg="unbindC", **cpts):
        """A prepared structure whose leg ran once (the runner's own state directories,
        mdp and tpr) and died; then each state's log and the checkpoint files given as
        name=[step per state] (None: no file), as a dead mdrun leaves them."""
        s = crafted(sb, sid, proto=WANT_ID, prepared=True)
        r = sb.job(s, ("--leg", leg, "1"), GROSCORE_NUMCYCLES="2", GROSCORE_LEG_RETRIES="1",
                   HREMD_FAIL="1")
        assert r.returncode == 1, r.stdout[-300:]
        past = time.time() - 600
        for f in ("fe_r1/prep.done", "topol.top"):
            os.utime(os.path.join(s, f), (past, past))
        for k in range(len(LAM[leg])):
            d = os.path.join(s, "fe_r1", leg, "s%02d" % k)
            touch(d, "hremd.log", text=KEPT + STALE)
            for name, steps in cpts.items():
                if steps[k] is not None:
                    touch(d, {"hremd_cpt": "hremd.cpt", "hremd_prev": "hremd_prev.cpt"}[name],
                          text=cpt_text(steps[k]))
        return s

    def mpiruns():
        return [l for l in sb.gmx() if l.startswith("mpirun")]

    ns15 = len(LAM["unbindC"])
    s15 = dead("S15", hremd_cpt=[2000] * ns15, hremd_prev=[1000] * ns15)
    r = sb.job(s15, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    logs = [open(os.path.join(s15, "fe_r1", "unbindC", "s%02d" % k, "hremd.log")).read()
            for k in range(ns15)]
    check("every state at one step in hremd.cpt: continued from it, no grompp, .done",
          r.returncode == 0 and len(m) == 1 and m[0].endswith("-cpi hremd.cpt")
          and not grompps(sb, "fe_r1/unbindC/")
          and "continuing it from the checkpoints of step 2000 (8.000000 ps):" in r.stdout
          and "hremd.cpt of %d state(s), hremd_prev.cpt of 0." % ns15 in r.stdout
          and "left unfinished by an earlier task" in r.stdout
          and os.path.isfile(os.path.join(s15, "fe_r1", "unbindC.done")),
          (r.returncode, m, r.stdout[-400:]))
    check("  every hremd.log cut back to the checkpoint's offset before mdrun appended",
          logs == [KEPT + "continued from hremd.cpt\n"] * ns15, logs[:1])

    # A rank of the dead run still working in a state (an mdrun whose cwd is s00) is
    # killed before the continuation; a process there that is no mdrun is left alone.
    s15r = dead("S15r", hremd_cpt=[2000] * ns15)
    d0, d1 = (os.path.join(s15r, "fe_r1", "unbindC", "s%02d" % k) for k in (0, 1))
    rank = subprocess.Popen(["gmx_mpi mdrun -multidir", "600"], executable="/bin/sleep", cwd=d0)
    other = subprocess.Popen(["sleep", "600"], cwd=d1)
    try:
        r = sb.job(s15r, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
        time.sleep(0.2)
        m = mpiruns()
        check("a rank of the dead run still in a state: killed, then continued from hremd.cpt",
              r.returncode == 0 and rank.poll() == -signal.SIGKILL
              and "1 mdrun process(es) of an earlier run still work in fe_r1/unbindC" in r.stdout
              and "(pid %d); stopping them with KILL." % rank.pid in r.stdout
              and len(m) == 1 and m[0].endswith("-cpi hremd.cpt"),
              (r.returncode, rank.poll(), m, r.stdout[-500:]))
        check("  a process in a state that is no mdrun is left alone", other.poll() is None,
              other.poll())
    finally:
        for p in (rank, other):
            if p.poll() is None:
                p.kill()
            p.wait()

    s15b = dead("S15b", hremd_cpt=[2000] + [2001] * (ns15 - 1), hremd_prev=[1000] * ns15)
    r = sb.job(s15b, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    sd = [os.path.join(s15b, "fe_r1", "unbindC", "s%02d" % k) for k in range(ns15)]
    check("hremd.cpt split, the tpr unreadable (asks for one step): from hremd_prev.cpt, no grompp",
          r.returncode == 0 and len(m) == 1 and m[0].endswith("-cpi hremd.cpt")
          and not grompps(sb, "fe_r1/unbindC/")
          and "of step 1000 (4.000000 ps):" in r.stdout
          and "hremd.cpt of 0 state(s), hremd_prev.cpt of %d." % ns15 in r.stdout,
          (r.returncode, m, r.stdout[-400:]))
    check("  each state's split hremd.cpt removed, its hremd_prev.cpt now named hremd.cpt",
          not any(os.path.exists(os.path.join(d, "hremd_prev.cpt")) for d in sd)
          and all("step = 1000\n" in open(os.path.join(d, "hremd.cpt")).read() for d in sd),
          ls(sd[0], 12))

    s15c = dead("S15c", hremd_cpt=[2000] + [2001] * (ns15 - 1), hremd_prev=[None] + [1000] * (ns15 - 1))
    r = sb.job(s15c, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    check("checkpoints, but no set that goes together: fails, nothing run, states kept",
          r.returncode == 1 and not m and not grompps(sb, "fe_r1/unbindC/")
          and "no set\n  of them mdrun could go on from together" in r.stdout
          and "remove fe_r1/unbindC/ to run it from step 0." in r.stdout
          and os.path.isfile(os.path.join(s15c, "fe_r1", "unbindC", "s01", "hremd.cpt")),
          (r.returncode, m, r.stdout[-400:]))

    # A split set as mdrun writes it (the replicas that swapped one step after the
    # exchange, the others at the next search) goes together when no exchange or
    # inter-simulation signal lies between; read from the tpr: nstglobalcomm 5
    # (nstcalcenergy 100, nsttcouple 5, nstpcouple 20), signals every 200 steps,
    # exchanges every -replex, so every collective step is a multiple of 100 here.
    TPR = ("   nstcalcenergy                  = 100\n   tcoupl                         = V-rescale\n"
           "   nsttcouple                     = 5\n   pcoupl                         = C-rescale\n"
           "   nstpcouple                     = 20\n")
    half = ns15 // 2
    s15g = dead("S15g", hremd_cpt=[3001] * half + [3050] * (ns15 - half), hremd_prev=[1000] * ns15)
    r = sb.job(s15g, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", FAKE_TPR_DUMP=TPR)
    m = mpiruns()
    logs = [open(os.path.join(s15g, "fe_r1", "unbindC", "s%02d" % k, "hremd.log")).read()
            for k in range(ns15)]
    check("a split set with no collective step between (3001, 3050): continued from it",
          r.returncode == 0 and len(m) == 1 and m[0].endswith("-cpi hremd.cpt")
          and "of step 3001-3050 (12.004000 ps):" in r.stdout and "(A split set:" in r.stdout
          and "hremd.cpt of %d state(s), hremd_prev.cpt of 0." % ns15 in r.stdout
          and logs == [KEPT + "continued from hremd.cpt\n"] * ns15,
          (r.returncode, m, r.stdout[-500:], logs[:1]))
    s15i = dead("S15i", hremd_cpt=[3000] * half + [3050] * (ns15 - half), hremd_prev=[1000] * ns15)
    r = sb.job(s15i, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", FAKE_TPR_DUMP=TPR)
    check("  but not across one (3000, 3050: the signal at 3000 runs in some only): hremd_prev.cpt",
          r.returncode == 0 and "of step 1000 (4.000000 ps):" in r.stdout
          and "hremd_prev.cpt of %d." % ns15 in r.stdout, (r.returncode, r.stdout[-400:]))

    s15h = dead("S15h")
    r = sb.job(s15h, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    check("no checkpoint yet: removed and run from step 0 (grompp of every state, no -cpi)",
          r.returncode == 0 and len(m) == 1 and "-cpi" not in m[0]
          and len(grompps(sb, "-o fe_r1/unbindC/")) == ns15
          and "before its first checkpoint; running it again from step 0." in r.stdout,
          (r.returncode, m, r.stdout[-400:]))

    s15d = dead("S15d", hremd_cpt=[2000] * ns15)
    with open(os.path.join(s15d, "fe_r1", "unbindC", "s01", "hremd.mdp"), "a") as f:
        f.write("; built from another template\n")
    r = sb.job(s15d, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    check("a state whose mdp is not the one this task would write: from step 0",
          r.returncode == 0 and len(m) == 1 and "-cpi" not in m[0]
          and len(grompps(sb, "-o fe_r1/unbindC/")) == ns15, (r.returncode, m, r.stdout[-300:]))

    s15e = dead("S15e", hremd_cpt=[2000] * ns15)
    r = sb.job(s15e, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", HREMD_FAIL="1")
    m = mpiruns()
    check("a continuation that wrote no newer checkpoint: the next attempt goes on from it again",
          r.returncode == 1 and len(m) == 2 and all(c.endswith("-cpi hremd.cpt") for c in m)
          and not grompps(sb, "fe_r1/unbindC/")
          and "wrote no checkpoint after step 2000 (it hung or stopped" in r.stdout
          and "no complete ladder after 2 attempt(s)" in r.stdout,
          (r.returncode, m, r.stdout[-500:]))
    check("  and the leg fails with its states kept, saying how to start from step 0",
          os.path.isfile(os.path.join(s15e, "fe_r1", "unbindC", "s00", "hremd.cpt"))
          and "Its states and checkpoints are kept" in r.stdout
          and "remove fe_r1/unbindC/ to run it from step 0 instead." in r.stdout,
          (ls(os.path.join(s15e, "fe_r1", "unbindC", "s00"), 12), r.stdout[-400:]))

    # WHAT IS MEASURED HERE: the watchdog's own latency, not the task's wall clock.
    # ladder_watchdog polls every second while the limit is under 5 min and reports the
    # stall it saw, so "no state wrote any output for N s" must be at least the limit
    # (it may not fire early) and barely above it. The task around it is stub grompp
    # calls and poll loops whose cost belongs to the machine: a "took < 60" bound here
    # failed at 69 s on a login node while the watchdog itself had fired at 3 s of 3
    # (2026-12-22). That the hang was cut short at all needs no clock either, since a
    # fake mdrun left to finish writes neither watchdog.stopped nor this line.
    STALL_MIN, SLACK_S = 0.05, 30
    stall_s = int(round(STALL_MIN * 60))
    s15f = crafted(sb, "S15f", proto=WANT_ID, prepared=True)
    t0 = time.time()
    r = sb.job(s15f, ("--leg", "unbindC", "1"), GROSCORE_NUMCYCLES="2", GROSCORE_LEG_RETRIES="1",
               GROSCORE_HREMD_STALL=str(STALL_MIN), FAKE_HREMD_HANG="120")
    took = time.time() - t0
    m_wd = re.search(r"WATCHDOG: leg unbindC r1 no state wrote any output for (\d+) s",
                     r.stdout)
    noticed = int(m_wd.group(1)) if m_wd else None
    pidf = os.path.join(s15f, "fe_r1", "unbindC", "s00", "fakepid")
    fake = int(open(pidf).read()) if os.path.isfile(pidf) else None
    alive = False
    if fake:
        try:
            os.kill(fake, 0); alive = True
        except OSError:
            pass
    check("a hung ladder (GROSCORE_HREMD_STALL=%s min): noticed after %s s of %d, task %.0f s"
          % (STALL_MIN, noticed, stall_s, took),
          r.returncode == 1 and noticed is not None
          and stall_s <= noticed < stall_s + SLACK_S
          and "no complete ladder after 1 attempt(s)" in r.stdout,
          (r.returncode, noticed, stall_s, round(took), r.stdout[-500:]))
    check("  and its mdrun is gone", fake is not None and not alive, (fake, alive))

    # -----------------------------------------------------------------------
    print("\n[16] one workflow on several GPU nodes: probes on every GPU, ladders over every node")
    # Two A40 nodes of VSC-5 as SLURM shows them to the batch script on the first:
    # 32 CPUs and two GPUs each, whole cores of two threads per task.
    A40X2 = dict(SLURM_JOB_ID="77", SLURM_JOB_NODELIST="n[1-2]", FAKE_SLURM_NODES="n1 n2",
                 SLURMD_NODENAME="n1", SLURM_JOB_CPUS_PER_NODE="32(x2)", CUDA_VISIBLE_DEVICES="0,1",
                 FAKE_SLURM_SELECT="CR_CORE_MEMORY,CR_ONE_TASK_PER_CORE", FAKE_SLURM_TPC="2",
                 GROSCORE_MPIRUN="srun", SLURM_MPI_TYPE="pmi2")
    s16 = crafted(sb, "S16", proto=WANT_ID, prepared=True)
    # The real stage ladders (fe_protocol.STAGE_LADDERS), so the ranks split over the
    # nodes as they will on VSC-5.
    REAL = {l["name"]: ["%.6f" % x for x in P.STAGE_LADDERS[l["stage"]]] for l in P.stage_legs()}
    touch(s16, "lambda_schedule.gs", text="# leg n L sigma source lambdas\n" + "".join(
        "%s %d 1.0 1.0 stub %s\n" % (l, len(REAL[l]), " ".join(REAL[l])) for l in REAL)
        + "bound 3 1.0 1.0 stub 0.000000 0.300000 1.000000\n")

    def ladder_launch(leg, **extra):
        r = sb.job(s16, ("--leg", leg, "1"), GROSCORE_NUMCYCLES="2", **extra)
        m = [l for l in sb.gmx() if l.startswith("srun ")]
        return r, (m[0] if len(m) == 1 else m)

    ni = len(REAL["unbindI"])
    r, line = ladder_launch("unbindI", **A40X2)
    check("%d states on 2 nodes of 16 cores: srun --nodes=2, -c 2 (9 ranks of one core each per node)" % ni,
          r.returncode == 0 and ni == 18 and isinstance(line, str)
          and line.startswith("srun c=2 --nodes=2 -n 18 bash -c ")
          and " rank_gpu gmx_mpi mdrun -multidir " in line
          and " -ntomp 2 " in line + " ", (line[-200:], r.stdout[-400:]))
    check("  each rank started through rank_gpu, which leaves it one GPU (local rank 0: GPU 0), "
          "and the log says so",
          sb.cvd() == ["0"] and "-gpu_id" not in line
          and "GPUs: each rank keeps one GPU of its node (here 0,1), its local rank modulo their "
              "count, in CUDA_VISIBLE_DEVICES (rank_gpu)." in r.stdout
          and "srun --nodes=2 -n 18 rank_gpu gmx_mpi mdrun -multidir <18 states>" in r.stdout,
          (sb.cvd(), [l for l in r.stdout.splitlines() if "GPU" in l or "rank_gpu" in l]))
    check("  the log names the spread and the allocation, and no MPI-plugin note",
          "spread over 2 of the allocation's 2 nodes (9 or fewer on each), 2 OpenMP thread(s) each" in r.stdout
          and "SLURM allocation of 2 nodes (n1 n2), this one n1" in r.stdout
          and "SLURM_MPI_TYPE is not set" not in r.stdout, r.stdout[-600:])
    r, line = ladder_launch("unbindF", **dict(A40X2, SLURM_LOCALID="1"))
    check("  local rank 1 of a node: GPU 1 of 0,1", r.returncode == 0 and sb.cvd() == ["1"], sb.cvd())
    r, line = ladder_launch("unbindH", **dict(A40X2, FAKE_SLURM_SELECT="CR_CORE_MEMORY"))
    nh = len(REAL["unbindH"])
    check("  where tasks need not take whole cores, %d states: -c 4, 4 ranks on each node" % nh,
          r.returncode == 0 and isinstance(line, str)
          and line.startswith("srun c=4 --nodes=2 -n %d " % nh), line)
    nc = len(REAL["unbindC"])
    r, line = ladder_launch("unbindC", **dict(A40X2, SLURM_MPI_TYPE=""))
    check("%d states: on both nodes at 4 threads, and a note that SLURM_MPI_TYPE is unset" % nc,
          r.returncode == 0 and isinstance(line, str)
          and line.startswith("srun c=4 --nodes=2 -n %d " % nc)
          and "SLURM_MPI_TYPE is not set" in r.stdout, (line, r.stdout[-400:]))
    ne = len(REAL["unbindE"])
    r, line = ladder_launch("unbindE", **dict(A40X2, SLURM_JOB_NODELIST="n1", FAKE_SLURM_NODES="n1",
                                              SLURM_JOB_CPUS_PER_NODE="16", CUDA_VISIBLE_DEVICES="0"))
    check("one node with one GPU: srun starts gmx_mpi itself, as before",
          r.returncode == 0 and isinstance(line, str)
          and line.startswith("srun c=2 -n %d gmx_mpi mdrun " % ne)
          and "rank_gpu" not in r.stdout and sb.cvd() == ["0"], (line, sb.cvd()))
    # --run-local: the local runner hands a leg every GPU of the run (GROSCORE_GPU_IDS).
    loc = dict(GROSCORE_GPU_IDS="0,1", GROSCORE_JOB_THREADS="12", OMPI_COMM_WORLD_LOCAL_RANK="1",
               SLURM_LOCALID="0")
    nd = len(REAL["unbindD"])
    r = sb.job(s16, ("--leg", "unbindD", "1"), GROSCORE_NUMCYCLES="2", **loc)
    mpi = [l for l in sb.gmx() if l.startswith("mpirun ")]
    check("--run-local with GPUs 0,1: each rank through rank_gpu, -pin off and no -gpu_id; "
          "mpirun's local rank 1 (not an outer SLURM_LOCALID) gets GPU 1",
          r.returncode == 0 and len(mpi) == 1
          and mpi[0].startswith("mpirun -n %d env GROSCORE_RANK_GPUS=0,1 bash -c " % nd)
          and " rank_gpu gmx_mpi mdrun -multidir " in mpi[0] and " -pin off" in mpi[0]
          and "-gpu_id" not in mpi[0] and sb.cvd() == ["1"], (mpi, sb.cvd()))
    nb = len(REAL["unbindB"])
    r = sb.job(s16, ("--leg", "unbindB", "1"), GROSCORE_NUMCYCLES="2", **dict(loc, GROSCORE_GPU_IDS="1"))
    mpi = [l for l in sb.gmx() if l.startswith("mpirun ")]
    check("--run-local with one GPU: -gpu_id 1 -pin off, as before",
          r.returncode == 0 and len(mpi) == 1
          and mpi[0].startswith("mpirun -n %d gmx_mpi mdrun -multidir " % nb)
          and " -gpu_id 1 -pin off" in mpi[0] and "rank_gpu" not in r.stdout, mpi)
    r, line = ladder_launch("unbindG", **dict(A40X2, SLURM_JOB_CPUS_PER_NODE="32,4"))
    ng = len(REAL["unbindG"])
    check("an allocation SLURM shaped for the ladder itself (32 + 4 CPUs): no --nodes, srun "
          "follows it, -c 4 in whole cores (8 + 1 ranks fit %d states)" % ng,
          r.returncode == 0 and isinstance(line, str) and line.startswith("srun c=4 -n %d bash -c " % ng),
          line)

    def probe_runs(s):
        g = sb.gmx()
        out = {}
        for k in range(1, P.N_PROBES + 1):
            mine = [i for i, l in enumerate(g) if "-deffnm npt_probe%d" % k in l
                    and l.startswith("mdrun")]
            via = [l for l in g if l.startswith("srun ") and "-deffnm npt_probe%d" % k in l]
            out[k] = (g[mine[0]] if len(mine) == 1 else None, via[0] if len(via) == 1 else None)
        return out

    s16p = sb.struct("S16p")
    r = sb.job(s16p, ("--setup",), **A40X2)
    pr = probe_runs(s16p)
    want = {1: ("n1", 0), 2: ("n2", 0), 3: ("n1", 1), 4: ("n2", 1), 5: ("n1", 0)}
    ok = r.returncode == 0
    for k, (node, gpu) in want.items():
        md, via = pr[k]
        ok = ok and md is not None and "-ntmpi 1 -ntomp 8 -gpu_id %d -pin off " % gpu in md
        if node == "n1":
            ok = ok and via is None
        else:
            ok = ok and via is not None and via.startswith(
                "srun c=unset --overlap --nodes=1 --ntasks=1 --nodelist=n2 --cpus-per-task=32 "
                "--cpu-bind=none --mpi=none timeout -s 9 600m gmx mdrun ")
    check("2 nodes x 2 GPUs: probes 1, 3, 5 here on GPU 0, 1, 0; 2 and 4 on n2 through "
          "srun --overlap with all its CPUs; 8 threads each (32 CPUs a node, unpinned: "
          "no packer here)", ok, (r.returncode, pr))
    check("  and the log says where each one runs",
          "Probe replicas side by side over the allocation's GPUs: 1 on n1 GPU 0 (8 thread(s)), "
          "2 on n2 GPU 0 (8 thread(s)), 3 on n1 GPU 1 (8 thread(s)), 4 on n2 GPU 1 (8 thread(s)), "
          "5 on n1 GPU 0 (8 thread(s))" in r.stdout
          and "on n2, 8 OpenMP thread(s), -gpu_id 0 -pin off" in open(os.path.join(s16p, "probe2.out")).read(),
          [l for l in r.stdout.splitlines() if "Probe replicas" in l])

    s16q = sb.struct("S16q")
    one = dict(A40X2, SLURM_JOB_NODELIST="n1", FAKE_SLURM_NODES="n1", SLURM_JOB_CPUS_PER_NODE="32")
    r = sb.job(s16q, ("--setup",), **one)
    pr = probe_runs(s16q)
    check("one node with 2 GPUs: the probes alternate GPU 0 and 1 here, none through srun",
          r.returncode == 0 and all(pr[k][0] is not None and pr[k][1] is None
                                    and "-gpu_id %d -pin off" % ((k - 1) % 2) in pr[k][0]
                                    for k in pr), pr)
    s16r = sb.struct("S16r")
    r = sb.job(s16r, ("--setup",), **dict(one, CUDA_VISIBLE_DEVICES="0", SLURM_JOB_CPUS_PER_NODE="16"))
    pr = probe_runs(s16r)
    check("one node with one GPU: as before (no -gpu_id, the old log line)",
          r.returncode == 0 and all(pr[k][0] is not None and "-gpu_id" not in pr[k][0] for k in pr)
          and "Probe replicas 1-%d side by side, " % P.N_PROBES in r.stdout, (pr, r.stdout[-300:]))

    # -----------------------------------------------------------------------
    print("\n[17] one allocation, many GPUs: preparations and ladders packed side by side")
    with open(os.path.join(sb.bin, "taskset"), "w") as f:
        f.write(FAKE_TASKSET)
    os.chmod(os.path.join(sb.bin, "taskset"), 0o755)
    shutil.copy(os.path.join(ROOT, "utils", "fe_pack.py"), os.path.join(sb.co, "utils"))
    sched = open(os.path.join(s16, "lambda_schedule.gs")).read()
    s17 = crafted(sb, "S17", proto=WANT_ID, prepared=True, runs="A 2 1 amber19sb_opc3 1")
    touch(s17, "lambda_schedule.gs", text=sched)
    ni = len(REAL["unbindI"])
    hosts = ["n%d" % (k % 2 + 1) for k in range(ni)]
    gpus = [str((k // 2) % 2) for k in range(ni)]
    cpus = ["%d,%d,%d,%d" % (2 * (k // 2) % 16, 2 * (k // 2) % 16 + 16, 2 * (k // 2) % 16 + 1,
                             2 * (k // 2) % 16 + 17) for k in range(ni)]
    PK = dict(A40X2, GROSCORE_PACKED="1", GROSCORE_PACK_HOSTS=" ".join(hosts),
              GROSCORE_PACK_GPUS=" ".join(gpus), GROSCORE_PACK_CPUS=" ".join(cpus),
              GROSCORE_HREMD_NTOMP="4", SLURM_PROCID="3", GROSCORE_NUMCYCLES="1")
    for l in ["bound"] + STAGES:
        if l != "unbindI":
            touch(s17, "fe_r1/%s.done" % l, text="")
    r = sb.job(s17, ("--leg", "unbindI", "1"), **PK)
    m = [l for l in sb.gmx() if l.startswith("srun ")]
    line = m[0] if len(m) == 1 else m
    check("a packed leg (%d states): srun --overlap --whole -m arbitrary, every rank through "
          "rank_gpu, -ntomp 4 -pin off, no -gpu_id" % ni,
          r.returncode == 0 and isinstance(line, str)
          and line.startswith("srun c=unset --overlap --whole -m arbitrary --cpu-bind=none -n %d "
                              "bash -c " % ni)
          and " rank_gpu gmx_mpi mdrun -multidir " in line and " -ntomp 4 -pin off " in line + " "
          and "-gpu_id" not in line, (line, r.stdout[-400:]))
    hf = os.path.join(s17, "fe_r1", "unbindI", "hosts.txt")
    check("  SLURM_HOSTFILE names each rank's node, in rank order",
          os.path.isfile(hf) and open(hf).read().split() == hosts,
          open(hf).read().split() if os.path.isfile(hf) else "no hosts.txt")
    ts = [l for l in sb.gmx() if l.startswith("taskset ")]
    check("  rank 3 (SLURM_PROCID) keeps GPU %s and is pinned to %s" % (gpus[3], cpus[3]),
          sb.cvd() == [gpus[3]] and len(ts) == 1
          and ts[0].startswith("taskset -c %s gmx_mpi mdrun -multidir " % cpus[3]), (sb.cvd(), ts))
    check("  the log says where the packing job put the ranks, and nothing about rank_gpu's "
          "local-rank rule",
          "Placed by the packing job: one rank per state, 4 OpenMP thread(s) each, on" in r.stdout
          and "n1 GPU 0 x5, n1 GPU 1 x4, n2 GPU 0 x5, n2 GPU 1 x4, each pinned to its cores."
          in r.stdout and "its local rank modulo" not in r.stdout,
          [l for l in r.stdout.splitlines() if "Placed" in l or "GPU" in l])
    check("  the last leg of the structure done, but a packed task does not archive it",
          os.path.isfile(os.path.join(s17, "fe_r1", "unbindI.done")) and os.path.isdir(s17)
          and not os.path.exists(os.path.join(run, "S17.tar.gz"))
          and "Not archived by this task: the packing job archives S17" in r.stdout,
          (ls(os.path.join(s17, "fe_r1"), 40), r.stdout[-300:]))
    nh = len(REAL["unbindH"])
    os.remove(os.path.join(s17, "fe_r1", "unbindH.done"))
    r = sb.job(s17, ("--leg", "unbindH", "1"), **dict(PK, GROSCORE_PACK_HOSTS=" ".join(hosts[:nh - 1])))
    check("  a placement of %d ranks for %d states: FAILED, exit 1, nothing launched" % (nh - 1, nh),
          r.returncode == 1 and "FAILED: the packing job placed %d rank(s) for its" % (nh - 1) in r.stdout
          and not [l for l in sb.gmx() if l.startswith("srun ")], r.stdout[-300:])

    s17p = crafted(sb, "S17p", proto=WANT_ID, runs="A 2 1 amber19sb_opc3 1")
    touch(s17p, "lambda_schedule.gs", text=sched)
    r = sb.job(s17p, ("--prep", "1"), **dict(PK, GROSCORE_PACK_HOSTS="n2", GROSCORE_PACK_GPUS="1",
                                             GROSCORE_PACK_CPUS="8,24,9,25", GROSCORE_NT="4"))
    md = [l for l in sb.gmx() if l.startswith("mdrun")]
    via = [l for l in sb.gmx() if l.startswith("srun ")]
    want = ("srun c=unset --overlap --whole --nodes=1 --ntasks=1 --nodelist=n2 --cpu-bind=none "
            "--mpi=none taskset -c 8,24,9,25 timeout -s 9 ")
    check("a packed preparation: every mdrun a one-task step on its node, pinned, -ntomp 4 "
          "-gpu_id 1 -pin off",
          r.returncode == 0 and os.path.isfile(os.path.join(s17p, "fe_r1", "prep.done"))
          and len(md) >= 3 and len(via) == len(md) and all(v.startswith(want) for v in via)
          and all("mdrun -ntmpi 1 -ntomp 4 -gpu_id 1 -pin off " in m for m in md),
          (r.returncode, via[:2], md[:2], r.stdout[-300:]))
    check("  and the log says where",
          "Placed by the packing job: on n2, GPU 1, hardware threads 8,24,9,25, 4 OpenMP thread(s)."
          in r.stdout, [l for l in r.stdout.splitlines() if "Placed" in l])
    nd = os.path.join(s17p, "fe_r1", "npt.done")
    se = os.path.join(s17p, "fe_r1", "seed_eq.gro")
    check("the preparation marks its NPT done (fe_r1/npt.done) before the seeding",
          os.path.isfile(nd) and os.path.isfile(se) and os.path.getmtime(nd) <= os.path.getmtime(se)
          and "Repeat 1: NPT done (fe_r1/npt.done); its bound leg may start." in r.stdout,
          r.stdout[-400:])
    past = time.time() - 900
    os.utime(os.path.join(s17p, "fe_r1", "npt.gro"), (past - 100, past - 100))
    os.utime(nd, (past, past))
    for f in ("prep.done", "seed_unbindI.gro"):
        os.remove(os.path.join(s17p, "fe_r1", f))
    r = sb.job(s17p, ("--prep", "1"), GROSCORE_NUMCYCLES="1")
    check("  a preparation that goes on after a failed seeding pull leaves npt.done as it was",
          r.returncode == 0 and os.path.isfile(os.path.join(s17p, "fe_r1", "prep.done"))
          and abs(os.path.getmtime(nd) - past) < 1 and "NPT done" not in r.stdout,
          (r.returncode, os.path.getmtime(nd) - past, r.stdout[-300:]))
    s17n = crafted(sb, "S17n", proto=WANT_ID, prepared=True, runs="A 2 1 amber19sb_opc3 1")
    os.remove(os.path.join(s17n, "fe_r1", "prep.done"))
    touch(s17n, "fe_r1/npt.done", text="")
    os.makedirs(os.path.join(s17n, "fe_r1", "prep.lock"))
    touch(s17n, "fe_r1/prep.lock/owner", text=owner + "\n")
    r = sb.job(s17n, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1", GROSCORE_SETUP_POLL="1",
               GROSCORE_SETUP_WAIT="2")
    check("the preparation still seeding (prep.lock held), npt.done there: the bound leg runs",
          r.returncode == 0 and os.path.isfile(os.path.join(s17n, "fe_r1", "bound.done"))
          and "Waiting" not in r.stdout
          and "Repeat 1 leg bound starts from the NPT (fe_r1/npt.done); the preparation's "
              "seeding goes on beside it." in r.stdout
          and any("-c fe_r1/npt.gro -t fe_r1/npt.cpt" in l for l in grompps(sb, "fe_r1/bound/")),
          (r.returncode, r.stdout[-400:]))
    r = sb.job(s17n, ("--leg", "unbindA", "1"), GROSCORE_NUMCYCLES="1", GROSCORE_SETUP_POLL="1",
               GROSCORE_SETUP_WAIT="2")
    check("  a stage leg waits for the whole preparation (here: times out), no gmx call",
          r.returncode == 1 and "Waiting for the preparation of repeat 1" in r.stdout
          and "Timed out after 2s waiting for the preparation of repeat 1." in r.stdout
          and not [l for l in sb.gmx() if "fe_r1/unbindA" in l], r.stdout[-300:])
    os.rename(os.path.join(s17n, "fe_r1", "npt.done"), os.path.join(s17n, "fe_r1", "npt.done.x"))
    os.remove(os.path.join(s17n, "fe_r1", "bound.done"))
    r = sb.job(s17n, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="1", GROSCORE_SETUP_POLL="1",
               GROSCORE_SETUP_WAIT="2")
    check("  without npt.done the bound leg waits for the NPT too",
          r.returncode == 1 and "Waiting for the NPT of repeat 1" in r.stdout
          and "Timed out after 2s waiting for the NPT of repeat 1." in r.stdout, r.stdout[-300:])
    nb = len(LAM["bound"])
    s17c = dead("S17c", leg="bound", hremd_cpt=[2000] * nb)
    past = time.time() - 900
    touch(s17c, "fe_r1/npt.done", text="")
    os.utime(os.path.join(s17c, "fe_r1", "npt.gro"), (past - 100, past - 100))
    os.utime(os.path.join(s17c, "fe_r1", "npt.done"), (past, past))
    touch(s17c, "fe_r1/prep.done", text="")
    r = sb.job(s17c, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
    m = mpiruns()
    check("a bound ladder built after npt.done but before prep.done goes on from its checkpoints",
          r.returncode == 0 and len(m) == 1 and m[0].endswith("-cpi hremd.cpt")
          and "continuing it from the checkpoints of step 2000" in r.stdout
          and not grompps(sb, "fe_r1/bound/"), (m, r.stdout[-400:]))
    s17d = dead("S17d", leg="bound", hremd_cpt=[2000] * nb)
    touch(s17d, "fe_r1/prep.done", text="")
    r = sb.job(s17d, ("--leg", "bound", "1"), GROSCORE_NUMCYCLES="2")
    check("  one without npt.done (prepared before it existed) is judged by prep.done, as before",
          r.returncode == 0 and "built for another preparation or template" in r.stdout
          and grompps(sb, "fe_r1/bound/"), r.stdout[-400:])

    topo = os.path.join(tmp, "a40x2.topo")
    with open(topo, "w") as f:
        f.write(a40_topology(["n1", "n2"]))
    s17l = sb.struct("S17L")
    r = sb.job(s17l, (), **dict(A40X2, GROSCORE_PACK_TOPOLOGY=topo, GROSCORE_PACK_POLL="0.1",
                                GROSCORE_NUMCYCLES="1", FAKE_SEED_SLEEP="0.4"))
    arc = os.path.join(run, "S17L.tar.gz")
    names, member = [], {}
    if os.path.isfile(arc):
        with tarfile.open(arc) as tf:
            names = tf.getnames()
            for n in ["S17L/pack_status.gs"] + ["S17L/fe_r1/%s.out" % l for l in ("prep", "bound")]:
                if n in names:
                    member[n] = tf.extractfile(n).read().decode()
    check("legacy mode on 2 A40 nodes: setup, then the preparation and every ladder packed, "
          "then archived by the job itself",
          r.returncode == 0 and os.path.isfile(arc) and not os.path.isdir(s17l)
          and "=== FE repeats 1-1 of S17L: preparations and ladders side by side ===" in r.stdout
          and "Packing %d task(s) onto 2 node(s), ranks of 2 core(s) (4 threads) next to their GPU:"
              % (1 + len(LAM)) in r.stdout
          and "Archived S17L to S17L.tar.gz" in r.stdout
          and all("S17L/fe_r1/%s.done" % l in names for l in LAM), (r.returncode, r.stdout[-800:]))
    st = [l.split() for l in member.get("S17L/pack_status.gs", "").splitlines()
          if l and not l.startswith("#")]
    check("  pack_status.gs: every task done, exit 0", len(st) == 1 + len(LAM)
          and all(x[4] == "done" and x[7] == "0" for x in st), st)
    lines = r.stdout.splitlines()
    at = lambda pat: next((i for i, l in enumerate(lines) if pat in l), -1)
    pos = [at("  start leg bound r1 (fe_r1/npt.done is there; its preparation still runs): "),
           at("  end prep r1: done")] + [at("  start leg %s r1: " % l) for l in STAGES]
    check("  the bound leg starts once the NPT is done, beside the seeding; the stages after it",
          min(pos) >= 0 and pos[0] < pos[1] < min(pos[2:])
          and "S17L/fe_r1/npt.done" in names
          and "Repeat 1 leg bound starts from the NPT (fe_r1/npt.done); the preparation's "
              "seeding goes on beside it." in member.get("S17L/fe_r1/bound.out", ""),
          [l for l in lines if l.startswith(("  start", "  end"))])
    check("  each task logged in fe_r1/<task>.out; a packed leg leaves the archive to the job",
          "Placed by the packing job: on n1, GPU 0" in member.get("S17L/fe_r1/prep.out", "")
          and "Not archived by this task" in member.get("S17L/fe_r1/bound.out", ""),
          (member.get("S17L/fe_r1/prep.out", "")[-300:], member.get("S17L/fe_r1/bound.out", "")[-300:]))
    legs = [l for l in sb.gmx() if l.startswith("srun ") and "-multidir" in l]
    check("  every ladder launched placed (--overlap --whole -m arbitrary), the preparation "
          "pinned on n1, one thread on each of the 8 cores next to GPU 0, -ntomp 8",
          len(legs) == len(LAM) and all(" --overlap --whole -m arbitrary " in l for l in legs)
          and any(l.startswith("srun c=unset --overlap --whole --nodes=1 --ntasks=1 --nodelist=n1 "
                               "--cpu-bind=none --mpi=none taskset -c 0,1,2,3,4,5,6,7 timeout -s 9 ")
                  and " -ntomp 8 -gpu_id 0 " in l for l in sb.gmx()),
          legs[:2])
    g = sb.gmx()
    probe = {k: [l for l in g if "-deffnm npt_probe%d" % k in l and l.startswith(("taskset", "srun"))]
             for k in range(1, P.N_PROBES + 1)}
    want = {1: ("n1", 0, "0,1,2,3"), 2: ("n1", 1, "8,9,10,11"), 3: ("n2", 0, "0,1,2,3"),
            4: ("n2", 1, "8,9,10,11"), 5: ("n1", 0, "4,5,6,7")}
    ok = True
    for k, (node, gpu, cp) in want.items():
        tail = "taskset -c %s timeout -s 9 600m gmx mdrun -ntmpi 1 -ntomp 4 -gpu_id %d -pin off " % (cp, gpu)
        if node == "n1":
            ok = ok and any(l.startswith(tail) for l in probe[k])
        else:
            ok = ok and any(l.startswith("srun c=unset --overlap --nodes=1 --ntasks=1 --nodelist=n2 "
                                         "--cpus-per-task=32 --cpu-bind=none --mpi=none " + tail)
                            for l in probe[k])
    check("  the setup's probe replicas placed by fe_pack.py --probes: one per GPU, the fifth "
          "beside the first, each pinned to 4 cores next to its GPU, one thread on each (5 for "
          "4 GPUs: not 8, since the setup waits for the last)",
          ok and "Probe replicas side by side over the allocation's GPUs: 1 on n1 GPU 0 (4 thread(s) "
          "on CPUs 0,1,2,3), 2 on n1 GPU 1 (4 thread(s) on CPUs 8,9,10,11), 3 on n2 GPU 0 "
          "(4 thread(s) on CPUs 0,1,2,3), 4 on n2 GPU 1 (4 thread(s) on CPUs 8,9,10,11), "
          "5 on n1 GPU 0 (4 thread(s) on CPUs 4,5,6,7)" in r.stdout
          and "Placed by utils/fe_pack.py: each on cores next to its GPU, pinned." in r.stdout,
          (probe, [l for l in r.stdout.splitlines() if "Probe replicas" in l]))
    s17m = crafted(sb, "S17M", proto=WANT_ID, prepared=True, runs="A 2 1 amber19sb_opc3 1")
    touch(s17m, "lambda_schedule.gs", text=sched)
    for l in ["bound"] + STAGES:
        if l != "unbindC":
            touch(s17m, "fe_r1/%s.done" % l, text="")
    r = sb.job(s17m, (), **dict(A40X2, GROSCORE_FE_PACK="0", GROSCORE_NUMCYCLES="1"))
    legs = [l for l in sb.gmx() if l.startswith("srun ") and "-multidir" in l]
    check("GROSCORE_FE_PACK=0: the legs one after another, over the nodes as before, archived",
          r.returncode == 0 and "side by side" not in r.stdout and len(legs) == 1
          and legs[0].startswith("srun c=4 --nodes=2 -n %d " % len(REAL["unbindC"]))
          and os.path.isfile(os.path.join(run, "S17M.tar.gz")), (legs, r.stdout[-400:]))

print()
if failures:
    print("FAILED (%d):" % len(failures))
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("all runner-guard checks passed")
