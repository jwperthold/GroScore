#!/usr/bin/env python3
#
# groscore_fe.py - GroScore-FE: absolute binding free energies from Hamiltonian
# replica exchange at discrete lambda states (protocol fe-2.0, utils/fe_protocol.py):
# fe-1.5's restraint cycle, sampled at equilibrium.
#
#   bound, unrestrained (elastic network only)
#        | +dG_intro      leg 'bound': the interface springs switched on
#   bound, springs at full strength
#        | +dG_unbind     legs 'unbindA' .. 'unbindI', the nine stages of the ramp:
#        |                springs fading on their path, the Boresch restraints
#        |                switched on, its distance reference moved out by PULL_DIST
#   separated, Boresch-restrained at r0 + PULL_DIST
#        | +dG_release    analytical Boresch standard-state term (eq. 32)
#   separated, unrestrained, 1 mol/L
#
#   dG_bind = -(dG_intro + dG_unbind + dG_release),  dG_unbind = sum of the stages
#
# Each simulated leg is a ladder of lambda states run side by side as one MPI job
# and exchanged by mdrun (job_fe.run --leg), and its free energy is MBAR over the
# whole ladder, with the sum of neighbour BAR estimates and TI beside it
# (utils/fe_analysis.py). The stages are independent ladders, so their errors add
# in quadrature. -n counts REPEATS: independent passes through every leg on one
# setup, each from its own equilibration and seeding.
#
# Inputs this script reads, all in the run directory:
#   results_fe.d/<ID>_r<R>_<leg>.gs     one row per leg and repeat (fe_analysis.py)
#   results_fe.d/<ID>_r<R>_<leg>_states.gs  one row per lambda state
#   results_analytical.d/<ID>.gs        ID dG_release_kJ_mol [release_gap_nm]
#   results_0.gs                        stage-0 status, last line per structure
# and writes scores_fe.gs, scores_fe_repeats.gs and, with matplotlib, fe_profiles.png.

import argparse
import glob
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np

#------------------------------------------------------

parser = argparse.ArgumentParser(
    description="GroScore-FE: absolute binding free energy from replica-exchange lambda ladders.")
parser.add_argument('-n', '--numruns', type=int, default=None,
                    help="Independent REPEATS per structure: each runs its own equilibration, "
                         "seeding and every leg (bound, unbindA .. unbindI) on the one "
                         "setup. Remembered in "
                         "run_config.gs (default: the remembered value, or 1 for a fresh "
                         "directory). With two or more, the interval of dG_bind is the "
                         "repeat-to-repeat t-interval. Re-run with a larger value plus "
                         "--restart to add repeats.")
parser.add_argument('--sum-k', dest='sum_k', type=float, default=None,
                    help="Total interface spring stiffness in kJ/mol/nm^2, split over the "
                         "springs (default: 12500). It sets the bound leg's thermodynamic "
                         "length and how hard the springs hold the interface during the "
                         "ramp; the stage ladders were sized at the default. Remembered in "
                         "run_config.gs.")
parser.add_argument('--sd-max', dest='sd_max', type=float, default=None,
                    help="Interface spring width ceiling in nm: a pair whose distance spreads "
                         "more over the probe frames gets no spring (default: 0.15). "
                         "Remembered in run_config.gs.")
parser.add_argument('-s', '--structparams', type=str, default="sp.gs",
                    help="Structure parameter file (default: sp.gs).")
parser.add_argument('-ff', '--forcefield', type=str, default=None,
                    choices=["gromos54a8", "gromos54a8_rf", "charmm36", "amber19sb_opc", "amber19sb_opc3"],
                    help="Force field (default: amber19sb_opc3). Remembered in run_config.gs.")
parser.add_argument('--no-cutout', dest='cutout', action='store_const', const=False,
                    default=None, help="Disable interface cutout.")
parser.add_argument('--cutout', dest='cutout', action='store_const', const=True,
                    default=None, help="Enable interface cutout (the default).")
parser.add_argument('--no-ligand-param', dest='ligand_param', action='store_const',
                    const=False, default=None,
                    help="Run without small-molecule ligands: none is parametrized or "
                         "merged, and each is named in the job log. Remembered in run_config.gs.")
parser.add_argument('--ligand-param', dest='ligand_param', action='store_const',
                    const=True, default=None,
                    help="Enable OpenFF small-molecule parametrization (the default).")
parser.add_argument('--slurm', type=str, default=None,
                    help="SLURM template name from slurm/ (default: workstation; a --restart "
                         "without it uses the template of the previous submission).")
parser.add_argument('--leg-gpus', dest='leg_gpus', type=int, default=None, metavar='N',
                    help="SLURM only: GPUs to request for each leg job, and each --sequential "
                         "job (sbatch --gres=gpu:N, per node, which overrides the template's); "
                         "the ranks of the ladder share them. A leg job also asks for one task "
                         "per lambda state. Default: the template's request.")
parser.add_argument('--run-local', dest='run_local', action='store_true',
                    help="Run on this machine instead of submitting to SLURM. Requires --ngpus.")
parser.add_argument('--ngpus', type=int, default=0, metavar='N',
                    help="Number of GPUs on this machine (mandatory with --run-local).")
parser.add_argument('--jobs-per-gpu', dest='jobs_per_gpu', type=int, default=None, metavar='N',
                    help="--run-local only: simulations per GPU that run at once (default: "
                         "the CPU threads this process may use divided by --ngpus, at least 1, "
                         "so one slot per CPU thread), so the runner has --ngpus x N slots. A preparation takes one, a setup "
                         "one per probe replica, a leg one per lambda state; a job larger than "
                         "all slots runs alone. 0: as many slots as all jobs together, so only "
                         "the CPU threads limit what runs at once.")
parser.add_argument('--threads-per-job', dest='threads_per_job', type=int, default=None,
                    metavar='N',
                    help="OpenMP threads of every simulation, at most 4: a single one (the "
                         "minimisations, a preparation's NVT, NPT and seeding), each probe "
                         "replica of a setup and each rank of a leg; under SLURM also the CPUs "
                         "a setup asks for per probe replica and a leg per rank. Not given, a "
                         "single simulation runs 1 thread, and the probe replicas and a leg's "
                         "ranks fill the CPU threads they may use, at most 4 each: with "
                         "--run-local those the runner grants, under SLURM the allocation "
                         "(there a single simulation and a probe replica at most 8). "
                         "Not remembered: each submission uses its own value.")
parser.add_argument('--restart', action='store_true',
                    help="Submit again for an existing run: re-queues missing or failed "
                         "preparations and legs and, with a larger -n, adds repeats.")
parser.add_argument('--inject-job-run', action='store_true',
                    help="Install this job_fe.run into archived (.tar.gz) structures that get "
                         "jobs submitted. Without it an archived structure is NOT submitted.")
# fe-1.5 scored its works at --temp. Every estimate is now made in the job, at the
# ref_t of the mdps (fe_analysis.py, make_boresch.py), and so is pKD here, so the
# option is accepted for old command lines and has no effect.
parser.add_argument('--temp', type=float, default=None, help=argparse.SUPPRESS)
parser.add_argument('--sequential', action='store_true',
                    help="One job per structure running the setup, then every repeat's "
                         "preparation and legs in turn (needs an allocation as large as the "
                         "largest ladder). Under SLURM it asks for one task per state of the "
                         "largest ladder, unless the template names its nodes (#SBATCH "
                         "--nodes, e.g. --slurm vsc5_fe_a40x4: two A40 nodes, four GPUs), "
                         "which is then the allocation: the probe replicas take its GPUs in "
                         "turn and the preparations and ladders are packed onto them. Such a "
                         "template runs one job per structure without this option.")
args = parser.parse_args()
if args.run_local and args.ngpus < 1:
  parser.error("--run-local needs --ngpus N: the number of GPUs the jobs are distributed over")
if args.ngpus and not args.run_local:
  parser.error("--ngpus only applies to --run-local; SLURM allocates GPUs itself")
if args.jobs_per_gpu is not None and not args.run_local:
  parser.error("--jobs-per-gpu only applies to --run-local; under SLURM every job is "
               "queued on its own")
if args.leg_gpus is not None and args.run_local:
  parser.error("--leg-gpus only applies under SLURM; with --run-local every leg and setup "
               "uses all --ngpus GPUs")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))
import fe_protocol as P
from local_runner import launch_local, print_local_status, MAX_NTOMP, cpu_threads
import slurm_settings

# No simulation runs more than MAX_NTOMP OpenMP threads (USER 2026-12-01), so neither
# a local job nor a rank under SLURM is given more.
if args.threads_per_job is not None:
  if args.threads_per_job > MAX_NTOMP:
    print("--threads-per-job %d: at most %d OpenMP threads per simulation, so %d is used."
          % (args.threads_per_job, MAX_NTOMP, MAX_NTOMP))
    args.threads_per_job = MAX_NTOMP
  args.threads_per_job = max(1, args.threads_per_job)
# One slot per CPU thread unless asked otherwise: a simulation needs at least one, and
# a leg or setup does not start without one free per simulation anyway.
if args.run_local and args.jobs_per_gpu is None:
  args.jobs_per_gpu = max(1, cpu_threads() // args.ngpus)
  print("--jobs-per-gpu %d: %d CPU threads over %d GPU(s), the default."
        % (args.jobs_per_gpu, cpu_threads(), args.ngpus))
# A single simulation's threads (GROSCORE_NT, --cpus-per-task), and the most any
# simulation of a job of several (probe replicas, a ladder's ranks) is given.
SINGLE_THREADS = args.threads_per_job or 1
SIM_THREADS_MAX = args.threads_per_job or MAX_NTOMP

RUN_CONFIG = "run_config.gs"
DEFAULT_NUMRUNS = P.DEFAULT_REPEATS
DEFAULT_SUM_K = 12500.0
DEFAULT_SD_MAX = 0.15


def read_run_config():
  cfg = {}
  if os.path.isfile(RUN_CONFIG):
    try:
      with open(RUN_CONFIG) as f:
        for line in f:
          if line.strip().startswith("#"):
            continue
          tmp = line.split()
          if len(tmp) >= 2:
            cfg[tmp[0]] = tmp[1]
    except OSError:
      pass
  return cfg


def write_run_config(**kw):
  cfg = read_run_config()
  cfg.update({k: str(v) for k, v in kw.items()})
  with open(RUN_CONFIG, "w") as f:
    f.write("# GroScore-FE run settings, remembered between invocations in this\n")
    f.write("# directory. Delete a line to fall back to the command-line default.\n")
    for key in sorted(cfg):
      f.write("%s\t%s\n" % (key, cfg[key]))


# Settings a run directory remembers: (attribute, key, parse, format, default, why).
# A value given that differs from the recorded one is used, recorded and warned
# about, except -n, which is recorded without a warning (adding repeats is normal).
REMEMBERED = [
  ("numruns",      "numruns",      int,   lambda v: "%d" % v, lambda: DEFAULT_NUMRUNS,
   "how many repeats this directory is aiming for"),
  ("sum_k",        "sum_k",        float, lambda v: "%g" % v, lambda: DEFAULT_SUM_K,
   "the stiffness of the interface springs, so the bound leg and the ramp differ"),
  ("sd_max",       "sd_max",       float, lambda v: "%g" % v, lambda: DEFAULT_SD_MAX,
   "which interface springs exist, so the bound leg and the ramp differ"),
  ("forcefield",   "forcefield",   str,   lambda v: "%s" % v, lambda: "amber19sb_opc3",
   "the force field, so the topology itself differs"),
  ("cutout",       "cutout",       lambda x: x == "1", lambda v: "1" if v else "0",
   lambda: True, "whether the interface is cut out, so the system differs"),
  ("ligand_param", "ligand_param", lambda x: x == "1", lambda v: "1" if v else "0",
   lambda: True, "whether small molecules are parametrised, so the topology differs"),
]
_cfg = read_run_config()
REMEMBERED_FROM_CFG = set()
_to_write = {}
for _attr, _key, _parse, _fmt, _default, _why in REMEMBERED:
  _given = getattr(args, _attr)
  if _given is None:
    try:
      setattr(args, _attr, _parse(_cfg[_key]))
      REMEMBERED_FROM_CFG.add(_attr)
    except (KeyError, ValueError):
      setattr(args, _attr, _default())
  elif _key in _cfg and _cfg[_key] != _fmt(_given):
    if _key == "numruns":
      print("Repeat target %s in %s, now %s; recorded." % (_cfg[_key], RUN_CONFIG, _fmt(_given)))
    else:
      print("WARNING: this directory was set up with %s = %s and you asked for %s."
            % (_key, _cfg[_key], _fmt(_given)))
      print("  That is %s." % _why)
      print("  Structures already set up keep the old value; only structures whose setup")
      print("  re-runs pick up the new one, and results from the two are not comparable.")
      print("  Use a fresh directory unless that is what you meant.")
  _now = _fmt(getattr(args, _attr))
  if _cfg.get(_key) != _now:
    _to_write[_key] = _now
if _to_write:
  write_run_config(**_to_write)
NUMRUNS_REMEMBERED = "numruns" in REMEMBERED_FROM_CFG

def mdp_temperature():
  """ref_t of the first leg's mdp in settings/<forcefield>/, read as job_fe.run reads
  it for make_boresch.py and fe_analysis.py: the first value, else 310 K with a
  warning. pKD is taken at it, the temperature every estimate was made at."""
  mdp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "settings", args.forcefield, P.legs()[0]["mdp"])
  try:
    with open(mdp) as f:
      for line in f:
        if line.split("=")[0].strip().replace("_", "-") == "ref-t":
          vals = [float(v) for v in line.split("=")[1].split(";")[0].split()]
          if len(set(vals)) > 1:
            print("WARNING: %s couples groups to different temperatures (%s); pKD is "
                  "taken at %g K." % (mdp, " ".join("%g" % v for v in vals), vals[0]))
          return vals[0]
  except (OSError, ValueError, IndexError):
    pass
  print("WARNING: could not read ref_t from %s; pKD is taken at 310 K." % mdp)
  return 310.0


TEMP = mdp_temperature()
if args.temp is not None:
  print("--temp is no longer used: every estimate is made at ref_t of the mdps, %g K."
        % TEMP)
RT = P.R_GAS * TEMP                 # kJ/mol
LN10 = math.log(10.0)


def readstructparams(filepath):
  ids, chains = [], []
  if os.path.isfile(filepath):
    with open(filepath) as f:
      for line in f:
        if not line.strip().startswith("#"):
          tmp = line.split()
          try:
            ids.append(tmp[0]); chains.append(tmp[1])
          except IndexError:
            pass
  return ids, chains


def compact_ranges(nums):
  """[1,2,3,7,9,10] -> '1-3,7,9-10'."""
  parts, start, prev = [], None, None
  for n in sorted(nums):
    if start is None:
      start = prev = n
    elif n == prev + 1:
      prev = n
    else:
      parts.append(str(start) if start == prev else "%d-%d" % (start, prev))
      start = prev = n
  if start is not None:
    parts.append(str(start) if start == prev else "%d-%d" % (start, prev))
  return ",".join(parts)


def sbatch_parsable(path, extra=()):
  """Submit a job script and return its job id (None if submission failed)."""
  try:
    out = subprocess.run(["sbatch", "--parsable"] + list(extra) + [path],
                         capture_output=True, text=True, check=True).stdout.strip()
  except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
    print("  sbatch failed for %s: %s" % (path, e))
    return None
  return out.split(";")[0] if out else None


#------------------------------------------------------
# Which protocol a directory, a setup and a result belong to.

BLOCK_MDPS = tuple(m for m in P.block_mdps() if m != "npt_eq_fe.mdp")
NPT_EQ_MDP = "npt_eq_fe.mdp"
_PULL_OFF = re.compile(r"^pull\s*=\s*no(\s|;|$)")
PROTOCOL_KEY = "protocol_id"
PROTOCOL_FILE = "protocol_id.gs"


def _protocol_token(text):
  for line in text.splitlines():
    tok = line.split()
    if tok and not tok[0].startswith("#"):
      return tok[0]
  return None


def read_protocol_id(path):
  try:
    with open(path) as f:
      return _protocol_token(f.read())
  except OSError:
    return None


def _foreign(done, pid, want):
  """Why a setup with this (setup.done present, protocol_id.gs content) is not one of
  protocol `want`, or None."""
  if pid is not None and pid != want:
    return "set up for protocol %s" % pid
  if pid is None and done:
    return "setup.done but no %s: set up before v1.5" % PROTOCOL_FILE
  return None


def foreign_setup(d, want):
  return _foreign(os.path.isfile(os.path.join(d, "setup.done")),
                  read_protocol_id(os.path.join(d, PROTOCOL_FILE)), want)


def run_dir_history():
  """What in the current directory shows that work was already submitted or run here."""
  seen = [f for f in ("struct_map.gs", "array_submit.run", "results_fe.gs",
                      "results_analytical.gs", "scores_fe.gs") if os.path.isfile(f)]
  seen += ["%s/" % d for d in ("results_fe.d", "results_analytical.d",
                               "results_qc.d", "slurm_fe")
           if os.path.isdir(d) and os.listdir(d)]
  try:
    with open("results_0.gs") as f:
      if any(l.strip() and not l.lstrip().startswith("#") for l in f):
        seen.append("results_0.gs")
  except OSError:
    pass
  return seen


def protocol_gate():
  """None if this directory may take jobs of fe_protocol.PROTOCOL_ID, else the lines of
  the refusal, the first a one-line summary. The id is recorded by the first
  submission into a directory with no history."""
  rec = read_run_config().get(PROTOCOL_KEY)
  cur = P.PROTOCOL_ID
  if rec == cur:
    return None
  if rec is None:
    hist = run_dir_history()
    if not hist:
      write_run_config(**{PROTOCOL_KEY: cur})
      print("Recorded FE protocol %s in %s: this directory takes jobs of that "
            "protocol only.\n" % (cur, RUN_CONFIG))
      return None
    return ["ERROR: nothing was submitted: this run directory predates v1.5.",
            "  It already holds work (%s), but %s records no %s, so its results"
            % (", ".join(hist), RUN_CONFIG, PROTOCOL_KEY),
            "  and setups belong to an older FE protocol. Start a fresh run directory",
            "  for this code (sp.gs and the structure inputs only)."]
  return ["ERROR: nothing was submitted: this run directory holds another FE protocol.",
          "  %s records %s %s, and this code runs %s. Results of two"
          % (RUN_CONFIG, PROTOCOL_KEY, rec, cur),
          "  protocols must never be pooled. Start a fresh run directory for this code."]


def protocol_warning():
  rec = read_run_config().get(PROTOCOL_KEY)
  if rec == P.PROTOCOL_ID:
    return []
  if rec is None:
    return ["WARNING: %s records no %s; this directory's results cannot be tied to"
            % (RUN_CONFIG, PROTOCOL_KEY),
            "  any protocol. Only rows of this code's protocol are scored."]
  return ["WARNING: this run directory holds FE protocol %s, and this code runs %s."
          % (rec, P.PROTOCOL_ID),
          "  Only rows of this code's protocol are scored."]


def setup_problems(sid):
  """What the setup in ./sid lacks of what the repeats consume, [] if nothing."""
  d = "./%s" % sid
  bad = []
  for f in ("numpertres.gs", "boresch_analytical.gs", "boresch_anchors.gs",
            "lambda_schedule.gs"):
    p = os.path.join(d, f)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
      bad.append(f)
  for m in BLOCK_MDPS:
    p = os.path.join(d, m)
    if not os.path.isfile(p):
      bad.append(m)
      continue
    with open(p) as fh:
      if not any(l.startswith("pull-ngroups") for l in fh):
        bad.append("%s (no pull block)" % m)
  p = os.path.join(d, NPT_EQ_MDP)
  if not os.path.isfile(p):
    bad.append(NPT_EQ_MDP)
  else:
    with open(p) as fh:
      if not any(l.startswith("pull-ngroups") or _PULL_OFF.match(l) for l in fh):
        bad.append("%s (no elastic-network block and not pull = no)" % NPT_EQ_MDP)
  return bad


def setup_is_complete(sid):
  """True only if setup.done is backed by what the repeats consume, and the setup is
  one of THIS protocol. A marker not backed up is cleared with the half-written
  restraints, so the setup job can run again; a setup of another protocol is never
  complete here and never cleared."""
  d = "./%s" % sid
  if not os.path.isfile(os.path.join(d, "setup.done")):
    return False
  if foreign_setup(d, P.PROTOCOL_ID):
    return False
  bad = setup_problems(sid)
  if not bad:
    return True
  print("  %s: setup.done is present but the restraints are not (%s); "
        "redoing setup." % (sid, ", ".join(bad)))
  for f in ("setup.done", "numpertres.gs", "numpertres.tmp", "lambda_schedule.gs",
            "boresch_failed.gs", NPT_EQ_MDP) + BLOCK_MDPS:
    try:
      os.remove(os.path.join(d, f))
    except OSError:
      pass
  return False


STAGE0_FINAL = ("LIGAND_FAIL", "BROKEN", "ENTANGLED")
LIGAND_CRASH = ("parametrisation started but did not finish", "without recording a reason")


def ligand_fail_is_final(sid):
  try:
    with open(os.path.join(".", sid, "ligand_failed.gs")) as f:
      lines = [l for l in f if l.strip()]
  except OSError:
    return False
  return bool(lines) and not any(t in l for l in lines for t in LIGAND_CRASH)


def hold_reason(sid, have, wants, status=None):
  """(TOKEN, detail) if the structure directory ./sid must get no job, else None.
    OTHER_PROTOCOL      its setup belongs to another protocol or predates v1.5
    STAGE0_FINAL        its setup ended in a verdict another setup would repeat
    ROWS_WITHOUT_SETUP  results_fe.d holds rows for it, but its directory holds no
                        record of any setup (a structure directory recreated inside
                        a run directory that already ran it)"""
  d = "./%s" % sid
  why = foreign_setup(d, P.PROTOCOL_ID)
  if why:
    return ("OTHER_PROTOCOL", why)
  if status in STAGE0_FINAL and (status != "LIGAND_FAIL" or ligand_fail_is_final(sid)):
    return ("STAGE0_FINAL", "last stage-0 status %s" % status)
  if (have and wants and not os.path.isfile(os.path.join(d, "setup.done"))
      and not os.path.isfile(os.path.join(d, PROTOCOL_FILE))):
    return ("ROWS_WITHOUT_SETUP", "%d leg results, but no setup.done and no %s"
            % (len(have), PROTOCOL_FILE))
  return None


def inject_job_run(sid, job_src):
  """Install job_src as job.run inside ./<sid>.tar.gz. None on success, else
  (TOKEN, detail); a foreign archive is left exactly as it was."""
  import io
  import tarfile
  arc, new = "./%s.tar.gz" % sid, "./%s_new.tar.gz" % sid
  done, pid = False, None
  def executable(ti):
    ti.mode = 0o755
    return ti
  try:
    with tarfile.open(arc, "r:gz") as old_tar, tarfile.open(new, "w:gz") as new_tar:
      for m in old_tar:
        name = m.name[2:] if m.name.startswith("./") else m.name
        if name.endswith("/job.run"):
          continue
        if name == "%s/setup.done" % sid:
          done = True
        if m.isreg() and name == "%s/%s" % (sid, PROTOCOL_FILE):
          data = old_tar.extractfile(m).read()
          pid = _protocol_token(data.decode("utf-8", "replace"))
          new_tar.addfile(m, io.BytesIO(data))
          continue
        new_tar.addfile(m, old_tar.extractfile(m) if m.isreg() else None)
      new_tar.add(job_src, arcname="./%s/job.run" % sid, filter=executable)
  except (OSError, tarfile.TarError) as e:
    try:
      os.remove(new)
    except OSError:
      pass
    return ("INJECT_FAILED", "%s.tar.gz not rewritten: %s" % (sid, e))
  why = _foreign(done, pid, P.PROTOCOL_ID)
  if why:
    os.remove(new)
    return ("OTHER_PROTOCOL", "archived, " + why)
  os.replace(new, arc)
  print("Injected job_fe.run into %s.tar.gz" % sid)
  return None


HOLD_HELP = {
  "OTHER_PROTOCOL": (
    "Their setup belongs to another FE protocol, or predates v1.5: the box, ligands,",
    "probe and restraints are that protocol's. Set them up again from their inputs, in",
    "a fresh run directory."),
  "STAGE0_FINAL": (
    "Their setup ended in a verdict on the structure itself, which a new setup would",
    "repeat; the reason is in its setup log (for LIGAND_FAIL also ligand_failed.gs).",
    "To set one up again on purpose, append the line '<ID> SETUP_RUNNING' to",
    "results_0.gs and run this again."),
  "ROWS_WITHOUT_SETUP": (
    "They have leg results in results_fe.d, but their directory holds no setup at all.",
    "Move their rows out of results_fe.d/ first, or use a fresh run directory."),
  "ARCHIVED": (
    "They are archived with legs still missing. Pass --inject-job-run to install this",
    "job_fe.run into the archive and submit what is missing."),
  "INJECT_FAILED": (
    "Their archive could not be rewritten and was left as it was.",),
}


def report_held(held):
  if not held:
    return
  print("NOT SUBMITTED: %d structure%s held back and left untouched."
        % (len(held), "" if len(held) == 1 else "s"))
  for token in HOLD_HELP:
    hits = [(s, d) for s, t, d in held if t == token]
    if not hits:
      continue
    print("  %s:" % token)
    for s, d in hits:
      print("    %-10s %s" % (s, d))
    for line in HOLD_HELP[token]:
      print("    " + line)
  print("")


#------------------------------------------------------
# What exists.

def leg_result_path(sid, rep, leg):
  return os.path.join("results_fe.d", "%s_r%d_%s.gs" % (sid, rep, leg))


def done_legs(sid):
  """{(repeat, leg)} with a result row of this protocol in results_fe.d."""
  out = set()
  for p in glob.glob(os.path.join("results_fe.d", "%s_r*_*.gs" % sid)):
    m = re.match(r"^%s_r(\d+)_([A-Za-z]+)\.gs$" % re.escape(sid), os.path.basename(p))
    if m and m.group(2) in P.leg_names():
      out.add((int(m.group(1)), m.group(2)))
  return out


def protocol_states():
  """{leg: number of states} as the protocol fixes them, the bound leg at its maximum
  (the size a job must be able to hold before the setup has measured it)."""
  return {l["name"]: (P.BOUND_MAX_STATES if l["kind"] == "bound" else len(l["ladder"]))
          for l in P.legs()}


def ladder_states(sid):
  """{leg: number of states} from ./sid/lambda_schedule.gs, or protocol_states()
  for a leg the file does not give."""
  out = protocol_states()
  try:
    with open(os.path.join(sid, "lambda_schedule.gs")) as f:
      for line in f:
        tok = line.split()
        if len(tok) >= 2 and tok[0] in out:
          out[tok[0]] = int(tok[1])
  except (OSError, ValueError):
    pass
  return out


def unarchived_complete(sid, numruns):
  """True when ./sid has every leg of every repeat 1..numruns done but is still a
  directory, with no <sid>.tar.gz beside it."""
  d = "./%s" % sid
  if not os.path.isdir(d) or os.path.exists("./%s.tar.gz" % sid) or numruns < 1:
    return False
  return all(os.path.isfile(os.path.join(d, "fe_r%d" % r, "%s.done" % l))
             for r in range(1, numruns + 1) for l in P.leg_names())


#------------------------------------------------------
# Submission.

def setup_and_submit(structids, structchains):
  """Write per-structure run.gs, install job_fe.run, build and submit the jobs: per
  structure a setup job, and per repeat a preparation and one job per leg, each leg
  after its preparation and each preparation after the setup."""
  script_dir = os.path.dirname(os.path.abspath(__file__))
  job_src = os.path.join(script_dir, "job_fe.run")
  if not os.path.isfile(job_src):
    print("Error: job_fe.run not found in %s" % script_dir); sys.exit(1)
  template = ""
  nodes_template = False
  if not args.run_local:
    args.slurm, note, err = slurm_settings.choose_template(
        args.slurm, args.restart, glob.glob(os.path.join("slurm_fe", "*.run")) + ["array_submit.run"],
        script_dir)
    if err:
      print(err); sys.exit(1)
    if note:
      print(note)
    slurm_template = os.path.join(script_dir, "slurm", args.slurm + ".sh")
    if not os.path.isfile(slurm_template):
      print("Error: SLURM template not found: %s" % slurm_template); sys.exit(1)
    template = slurm_settings.read_template(script_dir, args.slurm) + "\n" + \
        slurm_settings.marker(args.slurm).rstrip("\n")
    # A template that names its nodes (#SBATCH --nodes / -N, e.g. vsc5_fe_a40x4: two
    # whole A40 nodes) sizes the allocation of a whole workflow itself; job_fe.run
    # spreads the probe replicas and packs the preparations and ladders onto it. Every
    # other job of a structure (a preparation, a single leg) would hold all of it for a
    # fraction, so such a template runs one job per structure (--sequential), given or
    # not (USER 2026-12-20), and its jobs get no task shape here. Every other template,
    # and --run-local, keep the chain of jobs: one job per structure there runs its
    # ladders in turn on its GPU (a structure on one A40 would take 4-5 days).
    nodes_template = slurm_settings.names_nodes(template)
    if nodes_template and not args.sequential:
      args.sequential = True
      print("SLURM template %s sizes a whole allocation (#SBATCH --nodes): one job per "
            "structure runs its whole workflow on it, as with --sequential." % args.slurm)

  with open("struct_map.gs", "w") as f:
    f.write("# Array_Index Structure_ID\n")
    for i, sid in enumerate(structids):
      f.write("%d %s\n" % (i, sid))

  stage0 = read_status("results_0.gs", structids)
  live, held = [], []
  for i, sid in enumerate(structids):
    have = done_legs(sid)
    want = [(r, l) for r in range(1, args.numruns + 1) for l in P.leg_names()]
    lack = [w for w in want if w not in have]
    wants = args.sequential or bool(lack)
    if os.path.isdir("./%s" % sid):
      why = hold_reason(sid, have, wants, stage0.get(sid))
      if why:
        held.append((sid,) + why)
        continue
      print("Setting up %s." % sid)
      if os.path.exists("./%s.tar.gz" % sid):
        print("  Both %s/ and %s.tar.gz exist; the directory is used. Compare them and"
              " remove one by hand." % (sid, sid))
      if not args.restart or not os.path.isfile("./%s/run.gs" % sid):
        with open("./%s/run.gs" % sid, "w") as f:
          f.write("%s %d %d %s %d\n" % (structchains[i], args.numruns * 2,
                                        1 if args.cutout else 0, args.forcefield,
                                        1 if args.ligand_param else 0))
      dst = "./%s/job.run" % sid
      tmp = "./%s/.job.run.%d.tmp" % (sid, os.getpid())
      shutil.copy(job_src, tmp)
      os.chmod(tmp, 0o755)
      os.replace(tmp, dst)
      live.append(sid)
    elif os.path.isfile("./%s.tar.gz" % sid):
      if not lack:
        print("  %s: all %d repeat(s) complete, nothing to submit." % (sid, args.numruns))
        continue
      if not args.inject_job_run:
        held.append((sid, "ARCHIVED", "%d of %d legs missing" % (len(lack), len(want))))
        continue
      why = inject_job_run(sid, job_src)
      if why:
        held.append((sid,) + why)
        continue
      live.append(sid)
    else:
      print("Structure %s: directory doesn't exist." % sid)
      with open("results_0.gs", "a") as f:
        f.write("%s NODIR\n" % sid)
  if not live:
    print("No structures to submit.\n")
    report_held(held)
    return

  def extract_snippet(sid):
    return ("if [[ ! -d \"%s\" && -f \"%s.tar.gz\" ]]; then\n"
            "  tar -xzf \"%s.tar.gz\"\n  rm \"%s.tar.gz\"\n"
            "  rm -rf \"%s/.archive.lock\"\nfi\n" % (sid, sid, sid, sid, sid))

  env = {"GROSCORE_NUMCYCLES": str(args.numruns)}
  if not args.run_local:
    os.makedirs("slurm_fe", exist_ok=True)
  local_jobs = []
  counts = {"setup": 0, "prep": 0, "leg": 0, "archive": 0, "sequential": 0}

  # NO --job-name HERE. The template's own #SBATCH -J names every job of a submission,
  # as it does in the classic engine (USER 2026-12-22): a name appended after the
  # template would be the last directive and would win over it. Which task a script is
  # stands in its file name (all_<ID>.run, setup_<ID>.run, prep_<ID>_r<R>.run,
  # leg_<ID>_r<R>_<leg>.run) and in the job id sbatch returns; nothing reads the name,
  # every squeue call of job.run and job_fe.run asking by id.
  def slurm_job(path, body, extra=(), dep=None):
    with open(path, "w") as f:
      f.write(template + "\n\n")
      f.write("export GROSCORE_NUMCYCLES=%d\n" % args.numruns)
      if args.threads_per_job is not None:
        f.write("export GROSCORE_MAX_NTOMP=%d\n" % args.threads_per_job)
      f.write(body)
    sys.stdout.flush()
    ex = list(extra)
    if dep:
      ex.append("--dependency=afterany:%s" % dep)
    return sbatch_parsable(path, ex)

  def setup_extra():
    # One task with --threads-per-job CPUs for each probe replica, which run side by side.
    return ["--ntasks=1", "--cpus-per-task=%d" % (P.N_PROBES * SINGLE_THREADS)]

  def leg_extra(nstates):
    ex = ["--ntasks=%d" % nstates, "--cpus-per-task=%d" % SINGLE_THREADS]
    if args.leg_gpus:
      ex.append("--gres=gpu:%d" % args.leg_gpus)
    return ex

  for sid in live:
    archived = not os.path.isdir("./%s" % sid)
    have = done_legs(sid)
    if archived:
      setup_ok, prepared, legdone = True, set(), set()
    else:
      setup_ok = setup_is_complete(sid)
      prepared = {r for r in range(1, args.numruns + 1)
                  if os.path.isfile(os.path.join(sid, "fe_r%d" % r, "prep.done"))}
      legdone = {(r, l) for r in range(1, args.numruns + 1) for l in P.leg_names()
                 if os.path.isfile(os.path.join(sid, "fe_r%d" % r, "%s.done" % l))}
    # How many ranks each leg job needs. Read only after setup_is_complete, which
    # clears an incomplete setup: a setup about to run (again) may measure any bound
    # ladder up to BOUND_MAX_STATES, so that leg is sized for that and never by a
    # stale lambda_schedule.gs (srun -n 16 does not start in 7 tasks).
    sizes = ladder_states(sid) if setup_ok else protocol_states()
    # A leg counts as done with its .done or, in an archive, its result row.
    todo = [(r, l) for r in range(1, args.numruns + 1) for l in P.leg_names()
            if (r, l) not in legdone and not (archived and (r, l) in have)]

    if args.sequential:
      biggest = max(sizes.values())
      if args.run_local:
        local_jobs.append({"name": sid, "dir": sid, "argv": ["./job.run"], "env": dict(env),
                           "archive": "%s.tar.gz" % sid, "log": "job_local.out",
                           "slots": biggest,
                           "gpu_all": True})
      else:
        # A template that names its nodes is the allocation; else one task per state
        # of the largest ladder.
        if nodes_template:
          extra = ["--gres=gpu:%d" % args.leg_gpus] if args.leg_gpus else []
        else:
          extra = leg_extra(biggest)
        slurm_job(os.path.join("slurm_fe", "all_%s.run" % sid),
                  extract_snippet(sid) + "cd %s || exit 1\n./job.run\n" % sid,
                  extra=extra)
      counts["sequential"] += 1
      if nodes_template and not args.run_local:
        print("  %s: one job for the setup and %d repeat(s), on the nodes of template %s "
              "(largest ladder %d states)" % (sid, args.numruns, args.slurm, biggest))
      else:
        print("  %s: one job for the setup and %d repeat(s), %d task(s) wide"
              % (sid, args.numruns, biggest))
      continue

    if not todo:
      busy = [p for p in ("%s.tar.gz.part" % sid, "%s/.archive.lock" % sid) if os.path.exists(p)]
      if busy:
        print("  %s: all legs complete; an archive is under way or was interrupted (%s)."
              " If no task archives it, remove %s by hand."
              % (sid, " and ".join(busy), " and ".join(busy)))
        continue
      if not unarchived_complete(sid, args.numruns):
        print("  %s: all %d repeat(s) complete, nothing to submit." % (sid, args.numruns))
        continue
      if args.run_local:
        local_jobs.append({"name": "archive_%s" % sid, "dir": sid,
                           "argv": ["./job.run", "--archive"], "env": dict(env),
                           "log": "../job_local_archive_%s.out" % sid})
      else:
        slurm_job(os.path.join("slurm_fe", "archive_%s.run" % sid),
                  "cd %s || exit 1\n./job.run --archive\n" % sid, extra=["--time=08:00:00"])
      counts["archive"] += 1
      print("  %s: all %d repeat(s) complete but not archived; %s its archive."
            % (sid, args.numruns, "queueing" if args.run_local else "submitting"))
      continue

    setup_dep = None
    if not setup_ok:
      if args.run_local:
        # The setup runs its N_PROBES probe replicas side by side: as many slots and
        # a grant of CPU threads for them.
        local_jobs.append({"name": "setup_%s" % sid, "dir": sid, "argv": ["./job.run", "--setup"],
                           "archive": "%s.tar.gz" % sid, "log": "job_local.out",
                           "slots": P.N_PROBES, "gpu_all": True})
        setup_dep = "setup_%s" % sid
      else:
        setup_dep = slurm_job(os.path.join("slurm_fe", "setup_%s.run" % sid),
                              extract_snippet(sid) + "cd %s || exit 1\n./job.run --setup\n" % sid,
                              extra=setup_extra())
      counts["setup"] += 1
    reps = sorted({r for r, _ in todo})
    for r in reps:
      prep_dep = setup_dep
      if r not in prepared:
        if args.run_local:
          local_jobs.append({"name": "prep_%s_r%d" % (sid, r), "dir": sid,
                             "argv": ["./job.run", "--prep", str(r)],
                             "deps": [setup_dep] if setup_dep else [], "env": dict(env),
                             "archive": "%s.tar.gz" % sid, "log": "job_local_r%d_prep.out" % r})
          prep_dep = "prep_%s_r%d" % (sid, r)
        else:
          prep_dep = slurm_job(os.path.join("slurm_fe", "prep_%s_r%d.run" % (sid, r)),
                               extract_snippet(sid) + "cd %s || exit 1\n./job.run --prep %d\n" % (sid, r),
                               dep=setup_dep)
        counts["prep"] += 1
      for (rr, l) in todo:
        if rr != r:
          continue
        if args.run_local:
          local_jobs.append({"name": "leg_%s_r%d_%s" % (sid, r, l), "dir": sid,
                             "argv": ["./job.run", "--leg", l, str(r)],
                             "deps": [prep_dep] if prep_dep else [], "env": dict(env),
                             "archive": "%s.tar.gz" % sid,
                             "log": "job_local_r%d_%s.out" % (r, l),
                             "slots": sizes[l], "gpu_all": True})
        else:
          slurm_job(os.path.join("slurm_fe", "leg_%s_r%d_%s.run" % (sid, r, l)),
                    extract_snippet(sid) + "cd %s || exit 1\n./job.run --leg %s %d\n" % (sid, l, r),
                    extra=leg_extra(sizes[l]), dep=prep_dep)
        counts["leg"] += 1
    print("  %s: %s%d preparation(s), %d leg(s) for repeat(s) %s (states: %s)"
          % (sid, "setup, " if not setup_ok else "",
             len([r for r in reps if r not in prepared]), len(todo), compact_ranges(reps),
             " ".join("%s %d" % (l.replace("unbind", ""), sizes[l]) for l in P.leg_names())))

  if args.run_local:
    launch_local(local_jobs, args.ngpus, args.jobs_per_gpu, SINGLE_THREADS,
                 ntomp_max=SIM_THREADS_MAX)
    print("")
    report_held(held)
    return
  print("Submitted %s, target %d repeat(s)/structure.\n"
        % (", ".join("%d %s" % (v, k) for k, v in counts.items() if v) or "nothing", args.numruns))
  report_held(held)


#------------------------------------------------------
# Reading results.

def read_status(filepath, structids):
  """results_0.gs -> {struct_id: status} for the last line of each structure, unless
  it is OK or SETUP_RUNNING. The file is append-only; only the last line counts."""
  last = {}
  if os.path.isfile(filepath):
    with open(filepath) as f:
      for line in f:
        if line.strip().startswith("#"):
          continue
        tmp = line.split()
        if len(tmp) >= 2 and tmp[0] in structids:
          last[tmp[0]] = tmp[1]
  return {sid: st for sid, st in last.items() if st not in ("OK", "SETUP_RUNNING")}


def read_analytical(andir="results_analytical.d"):
  """-> {struct_id: (dG_release_kJ_mol, release_gap_nm or nan)}."""
  vals = {}
  for path in sorted(glob.glob(os.path.join(andir, "*.gs"))):
    try:
      with open(path) as f:
        for line in f:
          tmp = line.split()
          if len(tmp) >= 2 and not tmp[0].startswith("#"):
            try:
              gap = float(tmp[2]) if len(tmp) >= 3 else float("nan")
            except ValueError:
              gap = float("nan")
            try:
              vals[tmp[0]] = (float(tmp[1]), gap)
            except ValueError:
              pass
    except OSError:
      pass
  return vals


def read_table(path):
  """(header names, rows) of a .gs table whose header is the last '# name name ...'
  line before the data."""
  head, rows = None, []
  try:
    with open(path) as f:
      for line in f:
        if line.startswith("#"):
          tok = line[1:].split()
          if tok and not any(c in line for c in "=:;"):
            head = tok
          continue
        if line.strip():
          rows.append(line.split())
  except OSError:
    return None, []
  return head, rows


def fnum(x):
  try:
    return float(x)
  except (TypeError, ValueError):
    return float("nan")


def read_legs(sid):
  """{repeat: {leg: dict}} of this protocol's leg results for sid."""
  out = {}
  for (r, l) in sorted(done_legs(sid)):
    head, rows = read_table(leg_result_path(sid, r, l))
    if not head or not rows or len(rows[0]) != len(head):
      continue
    d = dict(zip(head, rows[0]))
    out.setdefault(r, {})[l] = d
  return out


#------------------------------------------------------
# Scoring.

def t975(df):
  """Two-sided 95% Student-t quantile."""
  try:
    from scipy.stats import t
    return float(t.ppf(0.975, df))
  except Exception:
    return 1.96


STAGES = [l["name"] for l in P.stage_legs()]


def score_structure(sid, legs, release):
  """The row of scores_fe.gs for one structure, and its per-repeat rows. A repeat
  counts once every leg has a result."""
  dg_rel, gap = release
  reps = []
  notes = set()
  for r in sorted(legs):
    L = legs[r]
    if not all(l in L for l in P.leg_names()):
      continue
    if any(L[l].get("complete") == "0" for l in P.leg_names()):
      notes.add("INCOMPLETE")
    v = {}
    for est in ("mbar", "bar"):
      dI, sI = fnum(L["bound"]["dG_" + est]), fnum(L["bound"]["se_" + est])
      dX = [fnum(L[l]["dG_" + est]) for l in STAGES]
      sX = [fnum(L[l]["se_" + est]) for l in STAGES]
      dU, sU = sum(dX), math.sqrt(sum(x * x for x in sX))
      v[est] = dict(dg=-(dI + dU + dg_rel), se=math.hypot(sI, sU), intro=(dI, sI),
                    unbind=(dU, sU), stages=dX)
    for l in P.leg_names():
      for tok in L[l].get("note", "-").split(","):
        if tok and tok != "-":
          notes.add(tok if l == "bound" else "%s:%s" % (l.replace("unbind", ""), tok))
    reps.append(dict(repeat=r, v=v,
                     ovl=min(fnum(L[l]["ovl_min"]) for l in P.leg_names()),
                     acc=np.nanmin([fnum(L[l]["acc_min"]) for l in P.leg_names()])))
  if not reps:
    return None, []
  out = dict(n=len(reps))
  for est in ("mbar", "bar"):
    g = np.array([x["v"][est]["dg"] for x in reps])
    se = np.array([x["v"][est]["se"] for x in reps])
    mean = float(np.mean(g))
    if len(g) >= 2:
      ci = t975(len(g) - 1) * float(np.std(g, ddof=1)) / math.sqrt(len(g))
      # Never below what the repeats' own errors already say.
      ci = max(ci, 1.96 * float(np.sqrt((se ** 2).sum())) / len(g))
    else:
      ci = 1.96 * float(se[0])
    out[est] = (mean, ci)
    out[est + "_intro"] = tuple(float(np.mean([x["v"][est]["intro"][k] for x in reps])) for k in (0, 1))
    out[est + "_unbind"] = tuple(float(np.mean([x["v"][est]["unbind"][k] for x in reps])) for k in (0, 1))
    out[est + "_stages"] = [float(np.mean([x["v"][est]["stages"][k] for x in reps]))
                            for k in range(len(STAGES))]
  if len(reps) >= 2:
    g = np.array([x["v"]["mbar"]["dg"] for x in reps])
    se = np.array([x["v"]["mbar"]["se"] for x in reps])
    # More scatter between repeats than their errors allow: what one run holds fixed
    # matters (chi^2 of the repeats about their mean, p < 0.01).
    chi2 = float((((g - g.mean()) / np.maximum(se, 1e-9)) ** 2).sum())
    try:
      from scipy.stats import chi2 as C2
      if C2.sf(chi2, len(g) - 1) < 0.01:
        notes.add("REPEATS_DISAGREE")
    except Exception:
      pass
  rvdw = rvdw_of(args.forcefield)
  if math.isfinite(gap) and rvdw and gap < rvdw:
    notes.add("RELEASE_GAP")
  out["ovl"] = min(x["ovl"] for x in reps)
  out["acc"] = float(np.nanmin([x["acc"] for x in reps])) if any(np.isfinite(x["acc"]) for x in reps) else float("nan")
  out["gap"] = gap
  out["release"] = dg_rel
  out["notes"] = sorted(notes)
  return out, reps


_RVDW = {}


def rvdw_of(ff):
  if ff in _RVDW:
    return _RVDW[ff]
  v = None
  p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings", ff, P.legs()[0]["mdp"])
  try:
    with open(p) as f:
      for line in f:
        if line.split("=")[0].strip() == "rvdw":
          v = float(line.split("=")[1].split(";")[0])
  except (OSError, ValueError, IndexError):
    pass
  _RVDW[ff] = v
  return v


def pkd(dg):
  return -dg / (RT * LN10)


SCORE_COLS = (["Structure_ID", "dGbind", "dGbind_CI", "pKD", "pKD_CI",
               "dGbind_bar", "dGbind_bar_CI", "dG_intro", "dG_intro_se",
               "dG_unbind", "dG_unbind_se", "dG_release", "Repeats",
               "Overlap_min", "Accept_min", "Release_gap_nm"]
              + ["dG_" + l for l in STAGES] + ["Note"])
REPEAT_COLS = (["Structure_ID", "repeat", "dGbind", "se", "dGbind_bar", "se_bar",
                "dG_intro", "se_intro", "dG_unbind", "se_unbind", "Overlap_min", "Accept_min"]
               + ["dG_" + l for l in STAGES])


def f2(x, p=2):
  return ("%%.%df" % p) % x if math.isfinite(x) else "nan"


def score(structids):
  for line in protocol_warning():
    print(line)
  status = read_status("results_0.gs", structids)
  analytical = read_analytical()
  rows, rep_rows, profiles = [], [], {}
  for sid in structids:
    legs = read_legs(sid)
    note = None
    if sid in status:
      note = status[sid]
    elif os.path.isdir(sid) and foreign_setup("./%s" % sid, P.PROTOCOL_ID):
      note = "PROTOCOL_MISMATCH"
    s, reps = (None, [])
    if note is None and sid in analytical and legs:
      s, reps = score_structure(sid, legs, analytical[sid])
    if s is None:
      rows.append([sid] + ["nan"] * 11 + ["0"] + ["nan"] * (len(SCORE_COLS) - 14)
                  + [note or "PENDING"])
      continue
    (g, ci), (gb, cib) = s["mbar"], s["bar"]
    (dI, sI), (dU, sU) = s["mbar_intro"], s["mbar_unbind"]
    rows.append([sid, f2(g), f2(ci), f2(pkd(g)), f2(ci / (RT * LN10)), f2(gb), f2(cib),
                 f2(dI), f2(sI), f2(dU), f2(sU), f2(s["release"]), "%d" % s["n"],
                 f2(s["ovl"], 3), f2(s["acc"], 3), f2(s["gap"], 3)]
                + [f2(x) for x in s["mbar_stages"]]
                + [",".join(s["notes"]) if s["notes"] else "-"])
    for x in reps:
      m, b = x["v"]["mbar"], x["v"]["bar"]
      rep_rows.append([sid, "%d" % x["repeat"], f2(m["dg"]), f2(m["se"]), f2(b["dg"]),
                       f2(b["se"]), f2(m["intro"][0]), f2(m["intro"][1]),
                       f2(m["unbind"][0]), f2(m["unbind"][1]), f2(x["ovl"], 3),
                       f2(x["acc"], 3)] + [f2(y) for y in m["stages"]])
      profiles.setdefault(sid, []).append(x["repeat"])
  with open("scores_fe.gs", "w") as f:
    f.write("# GroScore-FE absolute binding free energies, protocol %s (kJ/mol; pKD "
            "dimensionless, T = %.1f K)\n" % (P.PROTOCOL_ID, TEMP))
    f.write("# dGbind = -(dG_intro + dG_unbind + dG_release), MBAR per leg, dG_unbind the sum "
            "of the stage ladders dG_unbindA..I; dGbind_bar the same with the neighbour-BAR "
            "sums. CI: 95%, between repeats when there are two or more, else from the MBAR "
            "errors.\n")
    f.write("# " + "  ".join(SCORE_COLS) + "\n")
    for r in rows:
      f.write("\t".join(r) + "\n")
  with open("scores_fe_repeats.gs", "w") as f:
    f.write("# GroScore-FE per repeat, protocol %s (kJ/mol; se are the MBAR/BAR errors of the "
            "legs in quadrature)\n" % P.PROTOCOL_ID)
    f.write("# " + "  ".join(REPEAT_COLS) + "\n")
    for r in rep_rows:
      f.write("\t".join(r) + "\n")

  scored = [r for r in rows if r[1] != "nan"]
  print("Scored %d of %d structures (scores_fe.gs, scores_fe_repeats.gs)."
        % (len(scored), len(rows)))
  if scored:
    print("")
    print("  %-10s %9s %7s %6s %9s %9s %9s %4s %6s %6s  %s"
          % ("ID", "dGbind", "CI", "pKD", "intro", "unbind", "release", "rep",
             "ovl", "acc", "note"))
    for r in scored:
      print("  %-10s %9s %7s %6s %9s %9s %9s %4s %6s %6s  %s"
            % (r[0], r[1], r[2], r[3], r[7], r[9], r[11], r[12], r[13], r[14], r[-1]))
  pend = [r[0] + ("" if r[-1] == "PENDING" else " (%s)" % r[-1]) for r in rows if r[1] == "nan"]
  if pend:
    print("  not scored: %s" % ", ".join(pend[:20]) + (" and %d more" % (len(pend) - 20)
                                                       if len(pend) > 20 else ""))
  print("")
  plot_profiles(profiles)


def plot_profiles(profiles):
  """fe_profiles.png: per structure, the bound leg's f(lambda) and the free energy
  along the whole ramp, every stage's f added to the end of the one before and
  drawn against u, one line per repeat. Diagnostic only; skipped without
  matplotlib."""
  if not profiles:
    return
  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except Exception:
    return
  sids = list(profiles)[:24]
  n = len(sids)
  fig, axes = plt.subplots(n, 2, figsize=(10, 2.6 * n), squeeze=False)

  def states(sid, r, leg):
    head, rows = read_table(os.path.join("results_fe.d", "%s_r%d_%s_states.gs" % (sid, r, leg)))
    if not head or not rows:
      return None
    try:
      A = np.array([[float(x) for x in row] for row in rows])
    except ValueError:
      return None
    return {h: A[:, k] for k, h in enumerate(head)}

  for i, sid in enumerate(sids):
    for r in profiles[sid]:
      S = states(sid, r, "bound")
      if S:
        axes[i][0].errorbar(S["lambda"], S["f_kJ"], yerr=S["se_kJ"], marker="o", ms=3, lw=1,
                            label="r%d" % r)
      u, F, E, base, var = [], [], [], 0.0, 0.0
      for leg in P.stage_legs():
        S = states(sid, r, leg["name"])
        if not S:
          break
        uu = leg["u_from"] + S["lambda"] * (leg["u_to"] - leg["u_from"])
        u += list(uu)
        F += list(base + S["f_kJ"])
        E += list(np.sqrt(var + S["se_kJ"] ** 2))
        base += float(S["f_kJ"][-1])
        var += float(S["se_kJ"][-1]) ** 2
      if u:
        axes[i][1].errorbar(u, F, yerr=E, marker="o", ms=2, lw=1, label="r%d" % r)
    axes[i][0].set_xlabel("lambda (bound)")
    axes[i][0].set_ylabel("f (kJ/mol)")
    axes[i][0].set_title("%s bound: interface springs on" % sid, fontsize=9)
    axes[i][1].set_xlabel("u (nm)")
    axes[i][1].set_ylabel("F (kJ/mol)")
    axes[i][1].set_title("%s unbind: stages A-I" % sid, fontsize=9)
    for b in P.boundaries()[1:-1]:
      axes[i][1].axvline(b, color="0.85", lw=0.6, zorder=0)
    for j in range(2):
      if axes[i][j].lines:
        axes[i][j].legend(fontsize=7)
  fig.tight_layout()
  fig.savefig("fe_profiles.png", dpi=110)
  plt.close(fig)


#------------------------------------------------------

def main():
  print("")
  print("#################################")
  print("#                               #")
  print("#          GroScore-FE          #")
  print("#                               #")
  print("#################################")
  print("")
  structids, structchains = readstructparams(args.structparams)
  if not structids:
    print("Error: No valid structures found in %s" % args.structparams); sys.exit(1)
  print("GroScore-FE (%s): %d structures, %d repeat(s) each%s.\n"
        % (P.PROTOCOL_ID, len(structids), args.numruns,
           " (remembered from %s; override with -n)" % RUN_CONFIG if NUMRUNS_REMEMBERED else ""))
  refused = None
  if args.restart or not os.path.isfile("struct_map.gs"):
    refused = protocol_gate()
    if refused:
      print("\n".join(refused) + "\n")
    else:
      if not os.path.isfile("results_0.gs"):
        with open("results_0.gs", "w") as f:
          f.write("# Stage-0 setup status\n")
      setup_and_submit(structids, structchains)
  print_local_status()
  score(structids)
  if refused:
    print(refused[0])
    sys.exit(1)


if __name__ == "__main__":
  main()
