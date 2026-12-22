#!/usr/bin/env python3
"""Submission never mixes protocols: the run directory's protocol identity, the
per-structure holds, and the archived-structure rule of groscore_fe.py.

The review of 2026-10-04 reproduced four ways fe-1.5 went wrong at submission: a
pre-v1.5 directory with setup.done counted as complete and got work that all stops
(CYC-3); recreated structure directories inside an old run directory counted the
old results as done and pooled them (CYC-4); archived structures were reported
'Skipping' and submitted anyway, to run their old job.run (CYC-2a); and --sequential
ran its array over every index, held or not. fe-2.0 submits, per structure, a setup
job, per repeat a preparation (job_fe.run --prep R, after the setup) and one job per
leg (job_fe.run --leg <leg> R, after the preparation, with one SLURM task per
lambda state). What is pinned, against a fake sbatch that records every call:

  [1] A FRESH run directory records fe_protocol.PROTOCOL_ID in run_config.gs at its
      first submission and gets setup -> preparation -> legs per repeat, each after
      the one it needs; a leg asks for one task per state of its ladder (the
      protocol's largest bound ladder before a setup has measured one; a stage's
      is fixed by the protocol) and
      --leg-gpus N for N GPUs. A later scoring pass prints no protocol warning.
  [2] A directory with history and no recorded id (pass 2), with or without
      --restart, and [3] one recorded under another id: nothing is submitted,
      nothing in the directory is touched (job.run, run.gs, struct_map.gs, no
      slurm_fe/), no id is recorded, the results are still scored with a WARNING,
      the refusal is the first and the last thing printed, and the exit status is 1.
  [4] Under the directory's own id, structure by structure: a setup.done without
      protocol_id.gs, or a protocol_id.gs of another id, is held (OTHER_PROTOCOL)
      and keeps its setup.done and job.run; leg results for a directory that holds
      no setup record at all, as after recreating it, are held
      (ROWS_WITHOUT_SETUP); an archive with missing legs is held without
      --inject-job-run (ARCHIVED) and stays byte-identical; npt_eq_fe.mdp without a
      network block or 'pull = no' makes a setup incomplete. A directory whose
      protocol_id.gs names this protocol is left to job_fe.run's own guard on
      re-running a setup: with results and an incomplete setup it is cleared and
      resubmitted, protocol_id.gs kept, and so is one whose setup.done was
      removed. A complete setup gets the preparations and legs it lacks only.
  [5] --inject-job-run installs this job_fe.run (executable) into an archive of
      this protocol and submits what it lacks, each job unpacking it first; an
      archive set up before v1.5 or for another protocol is held, byte-identical,
      and leaves no directory or _new.tar.gz.
  [6] --sequential submits one job per submitted structure only, passes the total
      as GROSCORE_NUMCYCLES, on SLURM and to the local runner, so
      -n <more> --restart --sequential adds repeats, and unpacks as the others do.
  [7] setup_is_complete itself: False for a foreign setup without clearing it,
      True for a complete one, and npt_eq_fe.mdp and lambda_schedule.gs judged as
      job_fe.run's setup post-condition judges them.
  [8] A structure whose last stage-0 status is LIGAND_FAIL, BROKEN or ENTANGLED
      is held (STAGE0_FINAL) and gets no job.run. A LIGAND_FAIL counts only when
      ligand_failed.gs says why: one that records a crash or a kill, or has no line,
      is submitted. PROBE_FAIL is still submitted, and so is a structure whose last
      line is SETUP_RUNNING again.
  [9] A directory with every leg of every repeat done (fe_r<R>/<leg>.done) and no
      archive gets a job_fe.run --archive job, on SLURM (slurm_fe/archive_<ID>.run,
      a short time limit, GROSCORE_NUMCYCLES) and to the local runner (logging
      beside the directory it removes). A directory missing one leg's .done gets
      that leg only (a finished ladder is then estimated without being run again);
      one with an archive under way or killed (.archive.lock) gets nothing and is
      reported; so is one with an <ID>.tar.gz beside it.
  [S] --restart without --slurm uses the previous submission's template (its marker
      line, or the template its header starts with); an explicit --slurm wins; a
      previous script matching no template stops the restart before anything is
      installed or submitted. (fe-1.5's --array-throttle went with its arrays.)

Run:  python3 tests/test_fe_submit_protocol.py
"""
import hashlib, json, os, re, shutil, stat, subprocess, sys, tarfile, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FE = os.path.join(REPO, "groscore_fe.py")
JOB = os.path.join(REPO, "job_fe.run")
sys.path.insert(0, os.path.join(REPO, "utils"))
import fe_protocol as P

failures = []


def check(name, ok, detail=""):
    print("  %-68s %s%s" % (name, "PASS" if ok else "FAIL",
                             "" if ok or not detail else "  " + str(detail)))
    if not ok:
        failures.append(name)


CUR = P.PROTOCOL_ID
OTHER = "fe-0.0-deadbeef"
LEGS = P.leg_names()
STAGE_STATES = {l["name"]: len(l["ladder"]) for l in P.stage_legs()}
NSTATES = dict(bound=7, **STAGE_STATES)          # what the fixture's setup measured
FRESH_STATES = dict(bound=P.BOUND_MAX_STATES, **STAGE_STATES)
LAST = LEGS[-1]
OLD_JOB = "#!/bin/bash\necho 'v1.4 job.run'\n"
work = tempfile.mkdtemp(prefix="fe_submit_")

# A fake sbatch: one log line per call with its arguments, a job id for --parsable.
fakebin = os.path.join(work, "bin")
os.makedirs(fakebin)
with open(os.path.join(fakebin, "sbatch"), "w") as f:
    f.write('#!/bin/sh\necho "$*" >> "$SBATCH_LOG"\n'
            'case " $* " in *" --parsable "*) echo 4242;; esac\nexit 0\n')
os.chmod(os.path.join(fakebin, "sbatch"), 0o755)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def put(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def setup_files(d, protocol=CUR, npteq="pull                     = no\n", done=True,
                ladders=True):
    """A finished setup as job_fe.run leaves it; protocol None writes no
    protocol_id.gs (v1.4 wrote none)."""
    for name in ("numpertres.gs", "boresch_analytical.gs", "boresch_anchors.gs"):
        put(os.path.join(d, name), "x 1\n")
    if ladders:
        put(os.path.join(d, "lambda_schedule.gs"), "# ladders\n" + "".join(
            "%s %d 1.0 1.0 stub %s\n" % (l, NSTATES[l], " ".join("0.1" for _ in range(NSTATES[l])))
            for l in LEGS))
    for m in P.block_mdps():
        if m != "npt_eq_fe.mdp":
            put(os.path.join(d, m), "; block\npull-ngroups             = 3\n")
    if npteq is not None:
        put(os.path.join(d, "npt_eq_fe.mdp"), "; npt_eq\n" + npteq)
    if protocol is not None:
        put(os.path.join(d, "protocol_id.gs"), protocol + "\n")
    if done:
        put(os.path.join(d, "setup.done"), "")
    put(os.path.join(d, "job.run"), OLD_JOB)
    put(os.path.join(d, "run.gs"), "B 8 1 amber19sb_opc3 1\n")


def marks(d, reps, legs=LEGS, prep=True):
    """The markers of repeats `reps`: prep.done and every leg's .done."""
    for r in reps:
        if prep:
            put(os.path.join(d, "fe_r%d" % r, "prep.done"), "")
        for l in legs:
            put(os.path.join(d, "fe_r%d" % r, "%s.done" % l), "")


def result(run, sid, r, leg):
    put(os.path.join(run, "results_fe.d", "%s_r%d_%s.gs" % (sid, r, leg)),
        "# GroScore-FE leg estimate\n# ID repeat leg dG_mbar se_mbar note\n"
        "%s %d %s 10.0 0.5 -\n" % (sid, r, leg))


def make_archive(run, sid, protocol=CUR):
    src = os.path.join(work, "arcsrc", sid)
    setup_files(src, protocol=protocol)
    with tarfile.open(os.path.join(run, "%s.tar.gz" % sid), "w:gz") as t:
        t.add(src, arcname=sid)
    shutil.rmtree(os.path.join(work, "arcsrc"))


def new_run(name, sids, cfg, results=None, old_rows=None, history=True):
    """results: {sid: [repeat, ...]} gives every leg's results of those repeats;
    old_rows: {sid: [cycle, ...]} fe-1.5 rows (results_fe.d/<sid>_c<N>.gs)."""
    run = os.path.join(work, name)
    os.makedirs(os.path.join(run, "results_fe.d"))
    put(os.path.join(run, "sp.gs"), "# id chains\n" + "".join("%s B\n" % s for s in sids))
    put(os.path.join(run, "run_config.gs"), cfg)
    for sid, reps in (results or {}).items():
        for r in reps:
            for l in LEGS:
                result(run, sid, r, l)
    for sid, cycles in (old_rows or {}).items():
        for c in cycles:
            put(os.path.join(run, "results_fe.d", "%s_c%d.gs" % (sid, c)),
                "%s %d %s 1.50\n" % (sid, c, " ".join("1.0" for _ in range(40))))
    if history:
        put(os.path.join(run, "struct_map.gs"),
            "# Array_Index Structure_ID\n" + "".join("%d %s\n" % x for x in enumerate(sids)))
        put(os.path.join(run, "results_0.gs"),
            "# Stage-0 setup status\n" + "".join("%s OK\n" % s for s in sids))
    return run


def gs(run, *argv):
    log = os.path.join(run, "sbatch.log")
    if os.path.exists(log):
        os.remove(log)
    env = dict(os.environ, MPLBACKEND="Agg", SBATCH_LOG=log,
               PATH=fakebin + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([sys.executable, FE] + list(argv), cwd=run, capture_output=True,
                       text=True, env=env, timeout=900)
    calls = open(log).read().splitlines() if os.path.exists(log) else []
    return p, calls


def scripts(calls):
    """The job script of every sbatch call, in order, without slurm_fe/."""
    return [c.split()[-1].replace("slurm_fe/", "") for c in calls]


def call_of(calls, script):
    hits = [c for c in calls if c.split()[-1] == "slurm_fe/" + script]
    return hits[0] if len(hits) == 1 else None


def chain(sid, reps, setup=True, prepped=()):
    """The scripts a structure gets, in submission order."""
    out = ["setup_%s.run" % sid] if setup else []
    for r in reps:
        if r not in prepped:
            out.append("prep_%s_r%d.run" % (sid, r))
        out += ["leg_%s_r%d_%s.run" % (sid, r, l) for l in LEGS]
    return out


def cfg_of(run):
    out = {}
    for line in open(os.path.join(run, "run_config.gs")):
        t = line.split()
        if len(t) >= 2 and not line.startswith("#"):
            out[t[0]] = t[1]
    return out


def lines(p):
    return [l for l in p.stdout.splitlines() if l.strip()]


print("\n[1] a fresh run directory records its protocol at the first submission")
run = new_run("fresh", ["FRESH"], "", history=False)
os.makedirs(os.path.join(run, "FRESH"))
put(os.path.join(run, "FRESH", "input.pdb"), "END\n")
p, calls = gs(run, "-n", "2")
check("rc 0", p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])
check("run_config.gs records protocol_id %s" % CUR, cfg_of(run).get("protocol_id") == CUR,
      cfg_of(run))
check("and says so", "Recorded FE protocol %s" % CUR in p.stdout)
check("setup, then per repeat its preparation and its %d legs" % len(LEGS),
      scripts(calls) == chain("FRESH", (1, 2)), scripts(calls))
check("  the setup first, without a dependency, one task with a CPU per probe replica",
      call_of(calls, "setup_FRESH.run") == "--parsable --ntasks=1 --cpus-per-task=%d "
      "slurm_fe/setup_FRESH.run" % P.N_PROBES, calls[:1])
check("  each preparation after the setup, each leg after its preparation (afterany)",
      all("--dependency=afterany:4242" in call_of(calls, s) for s in scripts(calls)[1:]), calls)
leg_calls = [c for c in calls if "/leg_" in c]
check("  a leg asks for one task per state: bound %d (no ladder measured yet: the "
      "largest), the stages %s" % (FRESH_STATES["bound"], [STAGE_STATES[l] for l in LEGS[1:]]),
      all(("--ntasks=%d --cpus-per-task=1 " % FRESH_STATES[l]) in call_of(calls, "leg_FRESH_r%d_%s.run" % (r, l))
          for r in (1, 2) for l in LEGS), leg_calls)
check("  no --gres on the command line unless asked", not any("--gres" in c for c in calls), calls)
legsc = open(os.path.join(run, "slurm_fe", "leg_FRESH_r2_%s.run" % LAST)).read()
check("  the leg script: the total, then job.run --leg %s 2 in FRESH" % LAST,
      "export GROSCORE_NUMCYCLES=2\n" in legsc and legsc.endswith("cd FRESH || exit 1\n./job.run --leg %s 2\n" % LAST),
      legsc[-200:])
check("job_fe.run was installed, executable",
      open(os.path.join(run, "FRESH", "job.run")).read() == open(JOB).read()
      and os.stat(os.path.join(run, "FRESH", "job.run")).st_mode & stat.S_IXUSR)
p, calls = gs(run)
check("a later scoring pass: rc 0, no protocol WARNING, nothing submitted",
      p.returncode == 0 and not calls
      and not any(l.startswith("WARNING") and "protocol" in l for l in lines(p)),
      [l for l in lines(p) if l.startswith("WARNING")] + calls)
p, calls = gs(run, "--restart", "--leg-gpus", "2")
check("--leg-gpus 2: every leg asks for two GPUs, nothing else does",
      all("--gres=gpu:2 " in c for c in calls if "/leg_" in c)
      and not any("--gres" in c for c in calls if "/leg_" not in c)
      and len([c for c in calls if "/leg_" in c]) == 2 * len(LEGS), calls)
p, calls = gs(run, "--restart", "--jobs-per-gpu", "4")
check("--jobs-per-gpu under SLURM: refused (exit 2), nothing submitted",
      p.returncode == 2 and not calls and "--jobs-per-gpu only applies to --run-local" in p.stderr,
      (p.returncode, calls, p.stderr[-300:]))
p, calls = gs(run, "--restart", "--run-local", "--ngpus", "1", "--leg-gpus", "2")
check("--leg-gpus with --run-local: refused (exit 2), nothing started",
      p.returncode == 2 and not calls and "--leg-gpus only applies under SLURM" in p.stderr
      and not os.path.exists(os.path.join(run, "local_jobs.json")),
      (p.returncode, calls, p.stderr[-300:]))
check("  without --threads-per-job no script caps the threads (no GROSCORE_MAX_NTOMP)",
      "GROSCORE_MAX_NTOMP" not in legsc, legsc[-300:])
p, calls = gs(run, "--restart", "--threads-per-job", "2")
legsc = open(os.path.join(run, "slurm_fe", "leg_FRESH_r2_%s.run" % LAST)).read()
check("--restart --threads-per-job 2: 2 CPUs per leg rank and per probe replica",
      all("--cpus-per-task=2 " in c for c in calls if "/leg_" in c)
      and call_of(calls, "setup_FRESH.run") == "--parsable --ntasks=1 --cpus-per-task=%d "
      "slurm_fe/setup_FRESH.run" % (2 * P.N_PROBES), calls)
check("  and every script exports GROSCORE_MAX_NTOMP=2, the cap of its simulations",
      calls and all("export GROSCORE_MAX_NTOMP=2\n" in
                    open(os.path.join(run, "slurm_fe", sc)).read() for sc in scripts(calls)),
      legsc[-300:])

print("\n[2] a directory that predates v1.5 is refused and left untouched")
for label, argv, keep_map in (("--restart", ["--restart", "-n", "4"], True),
                              ("no struct_map.gs, no flag", [], False)):
    run = new_run("pre15_%d" % keep_map, ["OLD", "NEW"], "numruns\t4\n",
                  old_rows={"OLD": [1, 2]})
    if not keep_map:
        os.remove(os.path.join(run, "struct_map.gs"))
    setup_files(os.path.join(run, "OLD"), protocol=None, npteq=None, ladders=False)
    os.makedirs(os.path.join(run, "NEW"))
    before = {f: open(os.path.join(run, f)).read()
              for f in ("OLD/job.run", "OLD/run.gs", "results_0.gs")
              + (("struct_map.gs",) if keep_map else ())}
    p, calls = gs(run, *argv)
    L = lines(p)
    head = "ERROR: nothing was submitted: this run directory predates v1.5."
    check("%s: exit status 1" % label, p.returncode == 1, p.returncode)
    check("%s: nothing went to sbatch" % label, not calls, calls)
    check("%s: the refusal is printed first and last" % label,
          head in L[:15] and L[-1] == head, L[-1:])
    check("%s: no file touched, no slurm_fe/, no NEW/job.run" % label,
          all(open(os.path.join(run, f)).read() == t for f, t in before.items())
          and not os.path.exists(os.path.join(run, "slurm_fe"))
          and not os.path.exists(os.path.join(run, "NEW", "job.run"))
          and os.path.exists(os.path.join(run, "struct_map.gs")) == keep_map)
    check("%s: no protocol_id recorded" % label, "protocol_id" not in cfg_of(run),
          cfg_of(run))
    check("%s: the results are still scored, under a WARNING" % label,
          os.path.isfile(os.path.join(run, "scores_fe.gs"))
          and any(l.startswith("WARNING") and "records no protocol_id" in l for l in L))

print("\n[3] a directory recorded under another protocol is refused")
run = new_run("other", ["X"], "numruns\t4\nprotocol_id\t%s\n" % OTHER, results={"X": [1]})
os.makedirs(os.path.join(run, "X"))
p, calls = gs(run, "--restart")
L = lines(p)
check("exit status 1, nothing submitted", p.returncode == 1 and not calls, calls)
check("the refusal names both ids",
      any(OTHER in l and CUR in l for l in L) and L[-1].startswith("ERROR: nothing was"),
      L[-1:])
check("the recorded id stays", cfg_of(run).get("protocol_id") == OTHER)

print("\n[4] structure by structure, under the directory's own id")
SIDS = ["OLD", "OTHERID", "ROWS", "FRESH", "DONE", "BADNPTEQ", "BADROWS", "NODONE",
        "ARCH", "ARCHDONE"]
run = new_run("own", SIDS, "numruns\t2\nprotocol_id\t%s\n" % CUR,
              results={"ROWS": [1], "DONE": [1], "BADROWS": [1], "NODONE": [1],
                       "ARCH": [1], "ARCHDONE": [1, 2]})
setup_files(os.path.join(run, "OLD"), protocol=None)
setup_files(os.path.join(run, "OTHERID"), protocol=OTHER)
os.makedirs(os.path.join(run, "ROWS"))
os.makedirs(os.path.join(run, "FRESH"))
setup_files(os.path.join(run, "DONE"))
marks(os.path.join(run, "DONE"), (1,))
setup_files(os.path.join(run, "BADNPTEQ"), npteq="pull                     = yes\n")
setup_files(os.path.join(run, "BADROWS"), npteq="pull                     = yes\n")
setup_files(os.path.join(run, "NODONE"), done=False)
make_archive(run, "ARCH")
make_archive(run, "ARCHDONE")
arch_md5 = md5(os.path.join(run, "ARCH.tar.gz"))
p, calls = gs(run, "--restart", "-n", "2")
out = p.stdout
check("rc 0", p.returncode == 0, p.stderr[-300:])
check("submitted: FRESH, DONE (repeat 2 only, no setup), BADNPTEQ, BADROWS and NODONE",
      scripts(calls) == chain("FRESH", (1, 2)) + chain("DONE", (2,), setup=False)
      + chain("BADNPTEQ", (1, 2)) + chain("BADROWS", (1, 2)) + chain("NODONE", (1, 2)),
      scripts(calls))
check("DONE's legs ask for its measured ladders (bound %d, stage I %d tasks)"
      % (NSTATES["bound"], NSTATES[LAST]),
      all(("--ntasks=%d " % NSTATES[l]) in (call_of(calls, "leg_DONE_r2_%s.run" % l) or "")
          for l in LEGS), [c for c in calls if "DONE" in c])
# BUG (groscore_fe.py setup_and_submit): the ladder sizes are read from
# lambda_schedule.gs before setup_is_complete() clears an incomplete setup, so the
# legs of a setup that is about to be redone are sized by the OLD ladder. The new
# setup measures its bound ladder afresh (BOUND_MIN_STATES to BOUND_MAX_STATES), and a
# leg allocated fewer tasks than its ladder has states cannot start its ranks.
check("BADNPTEQ, whose setup is redone, sizes its bound legs for the largest ladder "
      "(%d), not the stale one (%d)" % (FRESH_STATES["bound"], NSTATES["bound"]),
      ("--ntasks=%d " % FRESH_STATES["bound"]) in (call_of(calls, "leg_BADNPTEQ_r1_bound.run") or ""),
      call_of(calls, "leg_BADNPTEQ_r1_bound.run"))
check("the summary: 4 structures held back",
      "NOT SUBMITTED: 4 structures held back and left untouched." in out,
      [l for l in out.splitlines() if "NOT SUBMITTED" in l])


def held(token, sid):
    """sid is listed under token in the NOT SUBMITTED block."""
    blk = out[out.find("NOT SUBMITTED"):].splitlines()
    try:
        i = blk.index("  %s:" % token)
    except ValueError:
        return False
    for l in blk[i + 1:]:
        if l.startswith("  ") and not l.startswith("    "):
            break
        if l.split()[:1] == [sid]:
            return True
    return False


for token, sid in (("OTHER_PROTOCOL", "OLD"), ("OTHER_PROTOCOL", "OTHERID"),
                   ("ROWS_WITHOUT_SETUP", "ROWS"), ("ARCHIVED", "ARCH")):
    check("%s is held as %s" % (sid, token), held(token, sid))
for token, sid in (("ROWS_WITHOUT_SETUP", "BADROWS"), ("ROWS_WITHOUT_SETUP", "NODONE")):
    check("%s, with this protocol's protocol_id.gs, is not held" % sid,
          not held(token, sid))
for sid in ("OLD", "OTHERID"):
    d = os.path.join(run, sid)
    check("%s keeps setup.done and its old job.run" % sid,
          os.path.exists(os.path.join(d, "setup.done"))
          and open(os.path.join(d, "job.run")).read() == OLD_JOB)
for sid in ("BADNPTEQ", "BADROWS"):
    d = os.path.join(run, sid)
    check("%s (npt_eq_fe.mdp without network or pull = no) cleared for a redo" % sid,
          not os.path.exists(os.path.join(d, "setup.done"))
          and not os.path.exists(os.path.join(d, "npt_eq_fe.mdp"))
          and not os.path.exists(os.path.join(d, "lambda_schedule.gs"))
          and os.path.exists(os.path.join(d, "protocol_id.gs")))
check("ARCH is byte-identical and was not unpacked",
      md5(os.path.join(run, "ARCH.tar.gz")) == arch_md5
      and not os.path.exists(os.path.join(run, "ARCH")))
check("ARCHDONE: every leg's result present, not held",
      "ARCHDONE: all 2 repeat(s) complete, nothing to submit." in out
      and not held("ARCHIVED", "ARCHDONE"))
check("the old 'Skipping ... use --inject-job-run' line is gone", "Skipping" not in out)

print("\n[5] --inject-job-run checks the archive's protocol on the way through")
run = new_run("inject", ["ARCH", "ARCHOLD", "ARCHOTHER"],
              "numruns\t2\nprotocol_id\t%s\n" % CUR,
              results={s: [1] for s in ("ARCH", "ARCHOLD", "ARCHOTHER")})
make_archive(run, "ARCH")
make_archive(run, "ARCHOLD", protocol=None)
make_archive(run, "ARCHOTHER", protocol=OTHER)
sums = {s: md5(os.path.join(run, "%s.tar.gz" % s)) for s in ("ARCHOLD", "ARCHOTHER")}
p, calls = gs(run, "--restart", "-n", "2", "--inject-job-run")
out = p.stdout
check("rc 0", p.returncode == 0, p.stderr[-300:])
with tarfile.open(os.path.join(run, "ARCH.tar.gz")) as t:
    mem = {(m.name[2:] if m.name.startswith("./") else m.name): m for m in t}
    jobs = [n for n in mem if n.endswith("/job.run")]
    body = t.extractfile(mem["ARCH/job.run"]).read() if "ARCH/job.run" in mem else b""
check("ARCH: exactly one job.run inside, this job_fe.run",
      jobs == ["ARCH/job.run"] and body == open(JOB, "rb").read(), jobs)
check("ARCH: and it is executable",
      "ARCH/job.run" in mem and mem["ARCH/job.run"].mode & stat.S_IXUSR)
check("ARCH: setup.done and protocol_id.gs survive the rewrite",
      "ARCH/setup.done" in mem and "ARCH/protocol_id.gs" in mem, sorted(mem)[:6])
check("ARCH was submitted: no setup (it has one), repeat 2's preparation and legs",
      scripts(calls) == chain("ARCH", (2,), setup=False), scripts(calls))
unpack = '  tar -xzf "ARCH.tar.gz"\n  rm "ARCH.tar.gz"\n  rm -rf "ARCH/.archive.lock"\nfi\n'
check("  and every one of its jobs unpacks it first, removing .archive.lock",
      all(unpack in open(os.path.join(run, "slurm_fe", s)).read() for s in scripts(calls)),
      scripts(calls))
for sid in ("ARCHOLD", "ARCHOTHER"):
    check("%s: held as OTHER_PROTOCOL, byte-identical, no %s/ and no _new.tar.gz"
          % (sid, sid),
          held("OTHER_PROTOCOL", sid)
          and md5(os.path.join(run, "%s.tar.gz" % sid)) == sums[sid]
          and not os.path.exists(os.path.join(run, sid))
          and not os.path.exists(os.path.join(run, "%s_new.tar.gz" % sid)))

print("\n[6] --sequential submits the submitted structures only")
run = new_run("seq", ["OLD", "A", "GONE", "B"], "numruns\t4\nprotocol_id\t%s\n" % CUR)
setup_files(os.path.join(run, "OLD"), protocol=None)
os.makedirs(os.path.join(run, "A"))
os.makedirs(os.path.join(run, "B"))
p, calls = gs(run, "--restart", "--sequential")
check("one job each for A and B, none for OLD (held) or GONE (no directory)",
      scripts(calls) == ["all_A.run", "all_B.run"]
      and "Submitted 2 sequential" in p.stdout, (calls, p.stdout[-300:]))
check("  each as large as the largest ladder",
      all("--ntasks=%d " % max(FRESH_STATES.values()) in c for c in calls), calls)
seq_script = open(os.path.join(run, "slurm_fe", "all_A.run")).read() \
    if os.path.isfile(os.path.join(run, "slurm_fe", "all_A.run")) else ""
check("  exporting the recorded total (GROSCORE_NUMCYCLES=4), running ./job.run",
      "export GROSCORE_NUMCYCLES=4\n" in seq_script and seq_script.endswith("cd A || exit 1\n./job.run\n"),
      seq_script[-300:])
check("  and its unpack removes .archive.lock, as the others do",
      '  rm "A.tar.gz"\n  rm -rf "A/.archive.lock"\nfi\n' in seq_script, seq_script[-300:])
p, calls = gs(run, "-n", "6", "--restart", "--sequential")
seq_script = open(os.path.join(run, "slurm_fe", "all_A.run")).read()
check("-n 6 --restart --sequential: the job exports GROSCORE_NUMCYCLES=6",
      "export GROSCORE_NUMCYCLES=6\n" in seq_script and scripts(calls) == ["all_A.run", "all_B.run"],
      (calls, seq_script[-300:]))
# A template that names its nodes (vsc5_fe_a40x4: two whole A40 nodes) is the
# allocation of a --sequential job: no task shape is added, and its directives,
# --nodes and the --export of the GROMACS build and SLURM_MPI_TYPE, stay in force.
p, calls = gs(run, "--restart", "--sequential", "--slurm", "vsc5_fe_a40x4")
seq_script = open(os.path.join(run, "slurm_fe", "all_A.run")).read()
check("--sequential --slurm vsc5_fe_a40x4: one job each, without --ntasks or --cpus-per-task",
      p.returncode == 0 and scripts(calls) == ["all_A.run", "all_B.run"]
      and all(c == "--parsable slurm_fe/%s" % s for c, s in zip(calls, ("all_A.run", "all_B.run"))),
      (calls, p.stdout[-300:]))
check("  the script carries the template's --nodes, --gres and --export, and names it",
      "#SBATCH --nodes=2\n" in seq_script and "#SBATCH --gres=gpu:2\n" in seq_script
      and "SLURM_MPI_TYPE=pmi2" in seq_script and "GROSCORE_GMXRC=" in seq_script
      and "# GroScore SLURM template: vsc5_fe_a40x4\n" in seq_script, seq_script[:400])
check("  and says it runs on the template's nodes", "on the nodes of template vsc5_fe_a40x4" in p.stdout,
      p.stdout[-300:])
p, calls = gs(run, "--restart", "--sequential", "--leg-gpus", "1")
check("  a --restart keeps the template; --leg-gpus 1 adds only --gres=gpu:1",
      "SLURM template vsc5_fe_a40x4, as the previous submission" in p.stdout
      and all(c.startswith("--parsable --gres=gpu:1 slurm_fe/all_") for c in calls) and len(calls) == 2,
      (calls, p.stdout[-400:]))
p, calls = gs(run, "--restart", "--slurm", "vsc5_fe_a40x4")
check("  without --sequential: one job per structure all the same, and the log says why",
      p.returncode == 0 and scripts(calls) == ["all_A.run", "all_B.run"]
      and all(c == "--parsable slurm_fe/%s" % s for c, s in zip(calls, ("all_A.run", "all_B.run")))
      and "SLURM template vsc5_fe_a40x4 sizes a whole allocation (#SBATCH --nodes): one job per "
      "structure runs its whole workflow on it, as with --sequential." in p.stdout,
      (calls, p.stdout[-400:]))
p, calls = gs(run, "--restart")
check("  a --restart that reuses the template does the same, without --sequential or --slurm",
      p.returncode == 0 and scripts(calls) == ["all_A.run", "all_B.run"]
      and "SLURM template vsc5_fe_a40x4, as the previous submission" in p.stdout
      and "as with --sequential" in p.stdout, (calls, p.stdout[-400:]))
runl = new_run("seq_local", ["A"], "numruns\t4\nprotocol_id\t%s\n" % CUR)
os.makedirs(os.path.join(runl, "A"))
put(os.path.join(work, "seq_local_driver.py"),
    "import json, sys\n"
    "sys.argv = ['groscore_fe.py', '--restart', '--sequential', '--run-local', '--ngpus', '1']\n"
    "sys.path.insert(0, %r)\n"
    "import groscore_fe as G\n"
    "got = []\n"
    "G.launch_local = lambda jobs, *a, **k: got.extend(jobs) or True\n"
    "G.setup_and_submit(['A'], ['B'])\n"
    "print('JOBS ' + json.dumps(got))\n" % REPO)
p = subprocess.run([sys.executable, os.path.join(work, "seq_local_driver.py")], cwd=runl,
                   capture_output=True, text=True, timeout=600)
jl = [json.loads(l[5:]) for l in p.stdout.splitlines() if l.startswith("JOBS ")]
check("--run-local --sequential: one local job carrying GROSCORE_NUMCYCLES=4, every GPU",
      jl and len(jl[0]) == 1 and jl[0][0].get("env", {}).get("GROSCORE_NUMCYCLES") == "4"
      and jl[0][0].get("gpu_all") is True and jl[0][0].get("argv") == ["./job.run"],
      (jl, p.stderr[-300:]))
# What the local runner is handed: a single simulation's threads (GROSCORE_NT), the
# cap per simulation of a leg or setup, the latter --threads-per-job when given (a
# --restart with it must take it), else 4, and the slots per GPU, --jobs-per-gpu when
# given, else one per CPU thread this process may use, divided by --ngpus.
NCPU = len(os.sched_getaffinity(0))
for extra, want in (([], (1, 4, NCPU)), (["--threads-per-job", "1"], (1, 1, NCPU)),
                    (["--threads-per-job", "3"], (3, 3, NCPU)),
                    (["--threads-per-job", "8"], (4, 4, NCPU)),
                    (["--jobs-per-gpu", "5"], (1, 4, 5)),
                    (["--jobs-per-gpu", "0"], (1, 4, 0)),
                    (["--ngpus", "3"], (1, 4, max(1, NCPU // 3)))):
    put(os.path.join(work, "thr_local_driver.py"),
        "import json, sys\n"
        "sys.argv = ['groscore_fe.py', '--restart', '--run-local', '--ngpus', '1'] + %r\n"
        "sys.path.insert(0, %r)\n"
        "import groscore_fe as G\n"
        "got = []\n"
        "G.launch_local = lambda jobs, ngpus, jpg, threads, **k: got.append("
        "(threads, k.get('ntomp_max'), jpg)) or True\n"
        "G.setup_and_submit(['A'], ['B'])\n"
        "print('THREADS ' + json.dumps(got))\n" % (extra, REPO))
    p = subprocess.run([sys.executable, os.path.join(work, "thr_local_driver.py")], cwd=runl,
                       capture_output=True, text=True, timeout=600)
    got = [json.loads(l[8:]) for l in p.stdout.splitlines() if l.startswith("THREADS ")]
    check("--run-local %s: GROSCORE_NT %d, at most %d per simulation, %d per GPU"
          % (" ".join(extra) or "without options", want[0], want[1], want[2]),
          got == [[list(want)]], (got, p.stdout[-300:], p.stderr[-300:]))

print("\n[7] setup_is_complete")
scratch = os.path.join(work, "inproc")
os.makedirs(scratch)
here = os.getcwd()
os.chdir(scratch)
sys.argv = [sys.argv[0]]
sys.path.insert(0, REPO)
G = None
try:
    import groscore_fe as G
except Exception as e:                                    # pragma: no cover
    check("groscore_fe imports", False, "%s: %s" % (type(e).__name__, e))
if G is not None:
    setup_files("OLD", protocol=None)
    setup_files("OTHERID", protocol=OTHER)
    setup_files("DONE")
    setup_files("NOCOMMENT", npteq="pull = no ; no network pairs\n")
    setup_files("NETWORK", npteq="pull                     = yes\npull-ngroups = 2\n")
    setup_files("TEMPLATE", npteq="pull                     = yes\n")
    setup_files("NOPE", npteq="pull = nope\n")
    setup_files("NONPTEQ", npteq=None)
    setup_files("NOLADDER", ladders=False)
    check("a v1.4 setup (setup.done, no protocol_id.gs) is not complete",
          G.setup_is_complete("OLD") is False)
    check("and is not cleared: setup.done and the mdps stay",
          os.path.exists("OLD/setup.done") and os.path.exists("OLD/" + P.block_mdps()[0]))
    check("another protocol's setup is not complete, and stays",
          G.setup_is_complete("OTHERID") is False and os.path.exists("OTHERID/setup.done"))
    check("a complete setup with 'pull = no' is complete", G.setup_is_complete("DONE"))
    check("'pull = no' followed by a comment counts", G.setup_is_complete("NOCOMMENT"))
    check("a network block (pull-ngroups) counts", G.setup_is_complete("NETWORK"))
    for sid in ("TEMPLATE", "NOPE", "NONPTEQ"):
        check("%s: not complete, and cleared for a redo" % sid,
              G.setup_is_complete(sid) is False and not os.path.exists(sid + "/setup.done")
              and not os.path.exists(sid + "/npt_eq_fe.mdp"))
    check("no lambda_schedule.gs: not complete, and cleared for a redo",
          G.setup_is_complete("NOLADDER") is False and not os.path.exists("NOLADDER/setup.done"))
os.chdir(here)

print("\n[8] a setup that ended in a verdict on the structure is not submitted again")
S0 = ["LIG", "BRK", "ENT", "PROBE", "REDO", "KILLED", "NOLINE"]
run = new_run("stage0", S0, "numruns\t1\nprotocol_id\t%s\n" % CUR)
put(os.path.join(run, "results_0.gs"),
    "# Stage-0 setup status\nLIG SETUP_RUNNING\nLIG LIGAND_FAIL\nBRK BROKEN\n"
    "ENT ENTANGLED\nPROBE PROBE_FAIL\nREDO LIGAND_FAIL\nREDO SETUP_RUNNING\n"
    "KILLED LIGAND_FAIL\nNOLINE LIGAND_FAIL\n")
for sid in S0:
    os.makedirs(os.path.join(run, sid))
put(os.path.join(run, "LIG", "ligand_failed.gs"),
    "AF3 R 169 openff-2.2.1.offxml has no parameters for Al (it types only H C), so no ligand containing it "
    "can be parametrised\n")
put(os.path.join(run, "KILLED", "ligand_failed.gs"),
    "SO4 A 401 openff-2.2.1.offxml has no parameters for Al (it types only H C), so no ligand containing it "
    "can be parametrised\nGDP A 198 parametrisation started but did not finish (crashed or killed)\n")
p, calls = gs(run, "--restart", "-n", "1")
out = p.stdout
check("rc 0", p.returncode == 0, p.stderr[-300:])
check("submitted: PROBE (retried), REDO (last line SETUP_RUNNING), and the crashed KILLED and NOLINE",
      scripts(calls) == chain("PROBE", (1,)) + chain("REDO", (1,)) + chain("KILLED", (1,))
      + chain("NOLINE", (1,)), scripts(calls))
for sid in ("LIG", "BRK", "ENT"):
    check("%s is held as STAGE0_FINAL, gets no job.run and no slurm_fe file" % sid,
          held("STAGE0_FINAL", sid)
          and not os.path.exists(os.path.join(run, sid, "job.run"))
          and not [f for f in os.listdir(os.path.join(run, "slurm_fe")) if "_%s" % sid in f])
check("the summary: 3 structures held back, with how to set one up again",
      "NOT SUBMITTED: 3 structures held back and left untouched." in out
      and "'<ID> SETUP_RUNNING'" in out,
      [l for l in out.splitlines() if "NOT SUBMITTED" in l])

print("\n[9] a finished structure that is still a directory gets an archive job")
S9 = ["COMPLETE", "NOMARK", "BOTH", "PARTIAL", "BUSY"]
run = new_run("archive", S9, "numruns\t2\nprotocol_id\t%s\n" % CUR,
              results={"COMPLETE": [1, 2], "NOMARK": [1, 2], "BOTH": [1, 2],
                       "PARTIAL": [1], "BUSY": [1, 2]})
for sid in S9:
    setup_files(os.path.join(run, sid))
marks(os.path.join(run, "COMPLETE"), (1, 2))
marks(os.path.join(run, "NOMARK"), (1,))
marks(os.path.join(run, "NOMARK"), (2,), legs=LEGS[:-1])
marks(os.path.join(run, "BOTH"), (1, 2))
marks(os.path.join(run, "PARTIAL"), (1,))
marks(os.path.join(run, "BUSY"), (1, 2))
os.makedirs(os.path.join(run, "BUSY", ".archive.lock"))
put(os.path.join(run, "BOTH.tar.gz"), "an older archive\n")
both_md5 = md5(os.path.join(run, "BOTH.tar.gz"))
p, calls = gs(run, "--restart", "-n", "2")
out = p.stdout
check("rc 0", p.returncode == 0, p.stderr[-300:])
check("submitted: COMPLETE's archive job, NOMARK's last leg of repeat 2, PARTIAL's repeat 2",
      scripts(calls) == ["archive_COMPLETE.run", "leg_NOMARK_r2_%s.run" % LAST]
      + chain("PARTIAL", (2,), setup=False), scripts(calls))
check("  the archive job with a short time limit, the leg without a preparation to wait for",
      "--time=08:00:00" in (call_of(calls, "archive_COMPLETE.run") or "")
      and "--dependency" not in (call_of(calls, "leg_NOMARK_r2_%s.run" % LAST) or "x--dependency"),
      calls)
script = open(os.path.join(run, "slurm_fe", "archive_COMPLETE.run")).read() \
    if os.path.exists(os.path.join(run, "slurm_fe", "archive_COMPLETE.run")) else ""
check("the archive job: the template, its marker, no name of its own, the total, --archive",
      script.startswith(open(os.path.join(REPO, "slurm", "workstation.sh")).read().rstrip("\n") + "\n")
      and script.rstrip("\n").split("\n\n")[0].endswith(
          "# GroScore SLURM template: workstation")
      and "--job-name" not in script
      and script.endswith("export GROSCORE_NUMCYCLES=2\ncd COMPLETE || exit 1\n./job.run --archive\n"),
      script)
check("COMPLETE says why it gets one",
      "COMPLETE: all 2 repeat(s) complete but not archived; submitting its archive." in out)
check("BOTH (directory and BOTH.tar.gz): reported, no job, the archive untouched",
      "BOTH: all 2 repeat(s) complete, nothing to submit." in out
      and "Both BOTH/ and BOTH.tar.gz exist; the directory is used. Compare them and remove one by hand."
      in out and not os.path.exists(os.path.join(run, "slurm_fe", "archive_BOTH.run"))
      and md5(os.path.join(run, "BOTH.tar.gz")) == both_md5)
check("BUSY (.archive.lock): reported as under way or interrupted, no job",
      "BUSY: all legs complete; an archive is under way or was interrupted (BUSY/.archive.lock)."
      " If no task archives it, remove BUSY/.archive.lock by hand." in out
      and not os.path.exists(os.path.join(run, "slurm_fe", "archive_BUSY.run")), out[-600:])
check("the summary counts every job",
      "Submitted 1 prep, %d leg, 1 archive, target 2 repeat(s)/structure." % (len(LEGS) + 1) in out,
      [l for l in out.splitlines() if l.startswith("Submitted")])
runl = new_run("archive_local", ["COMPLETE"], "numruns\t2\nprotocol_id\t%s\n" % CUR,
               results={"COMPLETE": [1, 2]})
setup_files(os.path.join(runl, "COMPLETE"))
marks(os.path.join(runl, "COMPLETE"), (1, 2))
put(os.path.join(work, "archive_local_driver.py"),
    "import json, sys\n"
    "sys.argv = ['groscore_fe.py', '--restart', '-n', '2', '--run-local', '--ngpus', '1']\n"
    "sys.path.insert(0, %r)\n"
    "import groscore_fe as G\n"
    "got = []\n"
    "G.launch_local = lambda jobs, *a, **k: got.extend(jobs) or True\n"
    "G.setup_and_submit(['COMPLETE'], ['B'])\n"
    "print('JOBS ' + json.dumps(got))\n" % REPO)
p = subprocess.run([sys.executable, os.path.join(work, "archive_local_driver.py")], cwd=runl,
                   capture_output=True, text=True, timeout=600)
jl = [json.loads(l[5:]) for l in p.stdout.splitlines() if l.startswith("JOBS ")]
check("--run-local: one local job, ./job.run --archive with GROSCORE_NUMCYCLES=2,"
      " logging beside the directory it removes",
      jl == [[{"name": "archive_COMPLETE", "dir": "COMPLETE", "argv": ["./job.run", "--archive"],
               "env": {"GROSCORE_NUMCYCLES": "2"}, "log": "../job_local_archive_COMPLETE.out"}]],
      (jl, p.stderr[-300:]))
# The local job list of a structure with legs to run: names, dependencies, slots.
runl = new_run("legs_local", ["L"], "numruns\t1\nprotocol_id\t%s\n" % CUR)
setup_files(os.path.join(runl, "L"))
put(os.path.join(work, "legs_local_driver.py"),
    "import json, sys\n"
    "sys.argv = ['groscore_fe.py', '--restart', '-n', '1', '--run-local', '--ngpus', '2']\n"
    "sys.path.insert(0, %r)\n"
    "import groscore_fe as G\n"
    "got = []\n"
    "G.launch_local = lambda jobs, *a, **k: got.extend(jobs) or True\n"
    "G.setup_and_submit(['L'], ['B'])\n"
    "print('JOBS ' + json.dumps(got))\n" % REPO)
p = subprocess.run([sys.executable, os.path.join(work, "legs_local_driver.py")], cwd=runl,
                   capture_output=True, text=True, timeout=600)
jl = [json.loads(l[5:]) for l in p.stdout.splitlines() if l.startswith("JOBS ")]
got = [(j["name"], j.get("deps", []), j.get("slots", 1), j.get("gpu_all", False), j["argv"])
       for j in (jl[0] if jl else [])]
check("--run-local, a complete setup: the preparation, then each leg after it, one slot per "
      "state and every GPU",
      got == [("prep_L_r1", [], 1, False, ["./job.run", "--prep", "1"])]
      + [("leg_L_r1_%s" % l, ["prep_L_r1"], NSTATES[l], True, ["./job.run", "--leg", l, "1"])
         for l in LEGS], (got, p.stderr[-300:]))

print("\n[S] --restart reuses the previous submission's SLURM template")
VSC5 = open(os.path.join(REPO, "slurm", "vsc5.sh")).read().rstrip("\n") + "\n"
WS = open(os.path.join(REPO, "slurm", "workstation.sh")).read().rstrip("\n") + "\n"


def sk_script(run, name):
    return open(os.path.join(run, "slurm_fe", name)).read()


run = new_run("slurm_keep", ["SK"], "", history=False)
put(os.path.join(run, "SK", "input.pdb"), "END\n")
p, calls = gs(run, "-n", "1", "--slurm", "vsc5")
check("first submission: vsc5 and its marker line in every script",
      calls and all(sk_script(run, s).startswith(VSC5 + "# GroScore SLURM template: vsc5\n")
                    for s in scripts(calls)), (p.stdout[-300:], scripts(calls)))
p, calls = gs(run, "--restart", "-n", "2")
check("--restart without --slurm: vsc5 again, and said so",
      calls and all(sk_script(run, s).startswith(VSC5) for s in scripts(calls))
      and "SLURM template vsc5, as the previous submission" in p.stdout,
      (p.stdout[-400:], scripts(calls)))
p, calls = gs(run, "--restart", "-n", "2", "--slurm", "workstation")
check("explicit --slurm workstation: as asked, and said so",
      calls and all(sk_script(run, s).startswith(WS + "# GroScore SLURM template: workstation\n")
                    for s in scripts(calls))
      and "as asked (the previous submission" in p.stdout, (p.stdout[-300:], scripts(calls)))

run = new_run("slurm_legacy", ["SL"], "", history=False)
put(os.path.join(run, "SL", "input.pdb"), "END\n")
p, calls = gs(run, "-n", "1")                    # a first submission, then made to look pre-marker
for name in os.listdir(os.path.join(run, "slurm_fe")):
    os.remove(os.path.join(run, "slurm_fe", name))
put(os.path.join(run, "slurm_fe", "cycles_SL.run"),
    VSC5 + "#SBATCH --job-name=fecyc_SL\n#SBATCH --array=1%3\n\nexport GROSCORE_NUMCYCLES=1\n")
put(os.path.join(run, "slurm_fe", "setup_SL.run"), VSC5 + "#SBATCH --job-name=fesetup_SL\n")
p, calls = gs(run, "--restart", "-n", "1")
check("scripts from before the marker (fe-1.5's): vsc5, recognised by its header",
      calls and all(sk_script(run, s).startswith(VSC5 + "# GroScore SLURM template: vsc5\n")
                    for s in scripts(calls)), (p.stdout[-300:], scripts(calls)))

run = new_run("slurm_unknown", ["SU"], "", history=False)
put(os.path.join(run, "SU", "input.pdb"), "END\n")
p, calls = gs(run, "-n", "1")
for name in os.listdir(os.path.join(run, "slurm_fe")):
    put(os.path.join(run, "slurm_fe", name), "#!/bin/bash\n#SBATCH --partition=gone\n")
os.remove(os.path.join(run, "SU", "job.run"))
p, calls = gs(run, "--restart", "-n", "2")
check("a previous script matching no template: exit 1, nothing submitted, job.run not installed",
      p.returncode == 1 and not calls and "names no template and starts with none in slurm/" in p.stdout
      and not os.path.isfile(os.path.join(run, "SU", "job.run")), (p.returncode, p.stdout[-300:], calls))

shutil.rmtree(work, ignore_errors=True)
print("")
if failures:
    print("FAILED (%d): %s" % (len(failures), "; ".join(failures)))
    sys.exit(1)
print("All submission protocol checks passed.")
