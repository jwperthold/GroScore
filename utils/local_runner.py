#!/usr/bin/env python3
#
# Local (non-SLURM) multi-GPU job runner for GroScore.
#
# Replaces the SLURM job array when GroScore is driven with --run-local, for the
# single fat workstations that GPU cloud providers rent out (4-8 GPUs in one box,
# no scheduler). The orchestrator writes a job list, this runner executes it in a
# bounded pool of worker slots, and every slot is pinned to one GPU through the
# GROSCORE_GPU_ID environment variable that job.run turns into `gmx mdrun -gpu_id`.
#
# Design notes:
#   * One worker thread per slot, slot k always on GPU (k % ngpus): the GPU a job
#     lands on is stable for the whole job, so nvidia-smi stays interpretable and
#     a job never migrates between devices mid-run.
#   * Jobs are pulled from a shared queue instead of being statically assigned to
#     a GPU, so one slow structure cannot leave its GPU idle while others queue.
#     With as many slots as jobs this degenerates to "start everything at once,
#     GPU = job index % ngpus".
#   * Dependencies are honoured "after any", matching the --dependency=afterany
#     the SLURM path uses for GroScore-FE: a cycle still starts when its setup
#     failed, reads the failure status and exits cleanly, rather than hanging.
#   * The runner is detached from the launching terminal (own session, output to
#     a log file), so closing the shell does not kill the simulations.
#   * A job may occupy SEVERAL slots ("slots": n). GroScore-FE's replica-exchange
#     legs are one MPI job with a rank per lambda state, and each rank is as much
#     load as a single-rank job, so a leg of 42 states counts as 42 slots. A job
#     larger than the whole pool runs alone, once nothing else runs. A job with
#     "gpu_all" sees every GPU of the run (GROSCORE_GPU_IDS), across which mdrun
#     spreads its ranks itself.
#   * CPU threads of a job of several simulations ("gpu_all": a GroScore-FE leg,
#     one rank per lambda state, or a setup, one probe replica per slot). The
#     runner keeps a budget of the machine's CPU threads (those this process may
#     run on; "cpu_threads" in the job file overrides). Every other job counts its
#     "threads" against it. A job of n simulations is granted as many of the free
#     threads as it can use, at most "ntomp_max" per simulation (MAX_NTOMP unless
#     the job file says fewer: groscore_fe.py --threads-per-job), less one thread per
#     simulation of each job that is ready now and would fit into the slots left
#     over, so the first one does not take the threads its neighbours need. The
#     grant goes to the job as GROSCORE_JOB_THREADS, and job_fe.run gives each
#     simulation the largest share of it up to that cap, at least 1. So the grant
#     is rounded down to a whole share per simulation, n x c threads, and what is
#     left over stays free for other jobs: 8 threads for 6 ranks run 1 each, and
#     counting all 8 kept 2 threads idle that a later job could have used. Every job
#     gets the cap as GROSCORE_MAX_NTOMP, which job_fe.run applies to its single
#     simulations too. Such a job starts only when at least one thread per
#     simulation is free, unless nothing else runs: only a job with more
#     simulations than the CPU has threads oversubscribes it, at one thread each.
#     Other jobs are counted but never held back by the budget, so the classic
#     engine runs as before.

import argparse, glob, json, os, shutil, signal, subprocess, sys, tarfile, threading, time

PID_FILE    = "local_runner.pid"
JOB_FILE    = "local_jobs.json"
LOG_FILE    = "local_runner.log"
STATUS_FILE = "local_status.gs"
MAX_NTOMP = 4          # OpenMP threads per simulation, at most (job_fe.run caps the same)

#------------------------------------------------------

def cpu_threads():
  """CPU threads this process may run on (its affinity set, else every CPU)."""
  try:
    return len(os.sched_getaffinity(0))
  except (AttributeError, OSError):
    return os.cpu_count() or 1

#------------------------------------------------------

def detected_gpus():
  """Number of GPUs nvidia-smi reports, or None if it cannot be asked."""
  try:
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                         timeout=30, check=True).stdout
  except (subprocess.SubprocessError, FileNotFoundError, OSError):
    return None
  return sum(1 for line in out.splitlines() if line.startswith("GPU "))

#------------------------------------------------------

def runner_pid(rundir="."):
  """PID of the runner working in `rundir`, or None if none is alive."""
  path = os.path.join(rundir, PID_FILE)
  if not os.path.isfile(path):
    return None
  try:
    with open(path) as f:
      pid = int(f.read().split()[0])
  except (ValueError, IndexError, OSError):
    return None
  try:
    os.kill(pid, 0)                       # signal 0: existence check only
  except OSError:
    return None                           # stale file from a killed runner
  return pid

#------------------------------------------------------

def launch_local(jobs, ngpus, jobs_per_gpu, threads_per_job, rundir=".", ntomp_max=MAX_NTOMP):
  """Write the job list and start a detached runner for it.

  jobs: list of dicts as documented in Job.__init__.
  threads_per_job: the threads of a job of one simulation (GROSCORE_NT).
  ntomp_max: the most OpenMP threads any simulation is given, 1 to MAX_NTOMP; a job
    of several ("gpu_all") is granted at most this many per simulation.
  Returns True if a runner was started.
  """
  ntomp_max = max(1, min(MAX_NTOMP, int(ntomp_max)))
  if not jobs:
    print("No jobs to run locally.")
    return False

  alive = runner_pid(rundir)
  if alive is not None:
    print("A local runner is already active (pid %d)." % alive)
    print("Wait for it to finish, or stop it with 'kill %d', before resubmitting." % alive)
    return False

  weight = sum(max(1, int(j.get("slots", 1))) for j in jobs)
  slots = weight if jobs_per_gpu <= 0 else ngpus * jobs_per_gpu
  slots = max(1, min(slots, weight))

  available = detected_gpus()
  if available is not None and ngpus > available:
    print("Warning: --ngpus %d was requested but nvidia-smi reports %d GPU(s)."
          % (ngpus, available))
    print("         Jobs assigned to a non-existent device will fail in mdrun.")
  if slots > 64:
    print("Warning: %d concurrent jobs. Each is a full GROMACS process with its own"
          % slots)
    print("         system in memory; lower --jobs-per-gpu if the machine swaps.")

  spec = {"ngpus": ngpus, "slots": slots, "threads": threads_per_job,
          "ntomp_max": ntomp_max, "jobs": jobs}
  job_path = os.path.join(rundir, JOB_FILE)
  with open(job_path, "w") as f:
    json.dump(spec, f, indent=1)

  runner = os.path.abspath(__file__)
  log_path = os.path.join(rundir, LOG_FILE)
  log = open(log_path, "a")
  try:
    proc = subprocess.Popen([sys.executable, runner, job_path],
                            cwd=os.path.abspath(rundir),
                            stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                            start_new_session=True)   # survives the terminal, like nohup
  except OSError as e:
    print("Error: could not start the local runner: %s" % e)
    log.close()
    return False
  log.close()

  legs = any(j.get("gpu_all") for j in jobs)
  print("Started local runner (pid %d): %d job(s) over %d GPU(s), %d concurrent, "
        "%d thread(s) each%s." % (proc.pid, len(jobs), ngpus, slots, threads_per_job,
                                  ", legs and setups sharing the %d CPU threads (at most %d per simulation)"
                                  % (cpu_threads(), ntomp_max) if legs else ""))
  print("Progress: %s and %s" % (LOG_FILE, STATUS_FILE))
  return True

#------------------------------------------------------

def incomplete_legs(rundir=".", resultsdir="results_fe.d"):
  """[(struct_id, "r<R> <leg>"), ...] of GroScore-FE leg results that were estimated
  from a shorter record than the leg was run for (fe_analysis.py's complete = 0,
  or its free energy not a number). The per-state tables (*_states.gs) are not
  leg results and are skipped."""
  out = []
  for path in sorted(glob.glob(os.path.join(rundir, resultsdir, "*.gs"))):
    if path.endswith("_states.gs"):
      continue
    head = None
    try:
      for line in open(path):
        if line.startswith("#"):
          tok = line[1:].split()
          if tok[:3] == ["ID", "repeat", "leg"]:
            head = tok
          continue
        f = line.split()
        if not head or len(f) != len(head):
          continue
        row = dict(zip(head, f))
        if row.get("complete") == "0" or row.get("dG_mbar", "nan").lower() == "nan":
          out.append((row["ID"], "r%s %s" % (row["repeat"], row["leg"])))
    except OSError:
      pass
  return out


def print_local_status(rundir="."):
  """One-line progress report for a run that is being driven locally."""
  path = os.path.join(rundir, STATUS_FILE)
  if not os.path.isfile(path):
    return
  st = {}
  with open(path) as f:
    for line in f:
      if line.strip().startswith("#"):
        continue
      tmp = line.split()
      if len(tmp) >= 2:
        st[tmp[0]] = tmp[1]
  alive = runner_pid(rundir)
  state = ("runner active (pid %d)" % alive) if alive else "runner finished"
  print("Local run: %s - %s/%s jobs done, %s running, %s queued, %s failed."
        % (state, st.get("done", "?"), st.get("total", "?"), st.get("running", "?"),
           st.get("pending", "?"), st.get("failed", "?")))

  # "done" only means the process exited 0. A leg estimated from a short record is
  # invisible in the counts above; surface it here.
  partial = incomplete_legs(rundir)
  if partial:
    shown = ", ".join("%s %s" % (sid, c) for sid, c in partial[:6])
    more = "" if len(partial) <= 6 else ", +%d more" % (len(partial) - 6)
    print("             %d leg result%s from an incomplete record (%s%s)."
          % (len(partial), "" if len(partial) == 1 else "s", shown, more))

#------------------------------------------------------

class Job:
  """One unit of work: a command run inside one structure directory.

  name:    unique id, referenced by other jobs' `deps`
  dir:     structure directory, relative to the run directory
  argv:    command to execute there (e.g. ["./job.run", "--cycle", "3"])
  deps:    names that must have finished first (success not required)
  env:     extra environment variables
  archive: tarball to unpack if `dir` does not exist
  log:     file inside `dir` that receives stdout/stderr
  slots:   how many worker slots the job occupies (default 1)
  gpu_all: a job of `slots` simulations at once (an FE leg's ranks, a setup's
           probe replicas): give it every GPU of the run (GROSCORE_GPU_IDS) and a
           grant of CPU threads (GROSCORE_JOB_THREADS) for them
  """

  def __init__(self, spec):
    self.name    = spec["name"]
    self.dir     = spec.get("dir", ".")
    self.argv    = list(spec["argv"])
    self.deps    = list(spec.get("deps", []))
    self.env     = dict(spec.get("env", {}))
    self.archive = spec.get("archive")
    self.log     = spec.get("log", "local_%s.out" % spec["name"])
    self.weight  = max(1, int(spec.get("slots", 1)))
    self.gpu_all = bool(spec.get("gpu_all", False))
    self.grant   = 0                          # CPU threads counted against the budget
    self.state   = "pending"
    self.rc      = None
    self.gpu     = None

#------------------------------------------------------

class Runner:

  def __init__(self, spec, rundir):
    self.jobs    = [Job(j) for j in spec["jobs"]]
    self.ngpus   = max(1, int(spec.get("ngpus", 1)))
    self.slots   = max(1, int(spec.get("slots", 1)))
    self.threads = max(1, int(spec.get("threads", 1)))
    # OpenMP threads per simulation, at most: what a job of several is granted per
    # simulation, and GROSCORE_MAX_NTOMP for job_fe.run.
    self.ntomp_max = max(1, min(MAX_NTOMP, int(spec.get("ntomp_max") or MAX_NTOMP)))
    self.cpus    = max(1, int(spec.get("cpu_threads") or cpu_threads()))
    self.tused   = 0                          # CPU threads granted to running jobs
    self.rundir  = rundir
    self.cond    = threading.Condition()      # guards job states, running, procs
    self.extract = threading.Lock()           # one tarball unpacked at a time
    self.status  = threading.Lock()           # one writer of the status file
    self.running = 0
    self.used    = 0                          # slots occupied by running jobs
    self.stopping = False
    self.procs   = {}
    self.started = time.time()
    # State is tracked incrementally rather than recomputed by scanning self.jobs:
    # a CAPRI-sized screen is tens of thousands of jobs, and every worker wake-up
    # would otherwise walk the whole list.
    self.fin     = set()                      # names of jobs in a terminal state
    self.counts  = {"pending": len(self.jobs), "running": 0,
                    "done": 0, "failed": 0, "skipped": 0}
    self.cursor  = 0                          # no job below this index is pending

  #----------------------------------------------------

  def say(self, msg):
    print("[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)

  #----------------------------------------------------

  def _set_state(self, job, state):
    """Move a job to a new state, keeping the counters in sync. Caller holds cond."""
    self.counts[job.state] -= 1
    job.state = state
    self.counts[state] = self.counts.get(state, 0) + 1
    if state in ("done", "failed", "skipped"):
      self.fin.add(job.name)

  def _fits(self, job):
    """Whether job's slots are free now; one larger than the pool runs alone. A leg
    also needs one free CPU thread per simulation, unless nothing else runs."""
    if not (self.used == 0 or self.used + min(job.weight, self.slots) <= self.slots):
      return False
    return not job.gpu_all or self.running == 0 or self.cpus - self.tused >= job.weight

  def _ready_need(self, room):
    """CPU threads (one per simulation, or a job's "threads") of the pending jobs that are
    ready now and fit, in queue order, into `room` free slots. Caller holds cond."""
    need = 0
    for i in range(self.cursor, len(self.jobs)):
      if room <= 0:
        break
      j = self.jobs[i]
      if j.state != "pending" or not all(d in self.fin for d in j.deps):
        continue
      w = min(j.weight, self.slots)
      if w <= room:
        room -= w
        need += j.weight if j.gpu_all else self.threads
    return need

  def _grant(self, job):
    """CPU threads to count for a job about to start (see the header). Called with
    the job already running and before its slots are counted. Caller holds cond."""
    if not job.gpu_all:
      return self.threads
    n, free = job.weight, self.cpus - self.tused
    if free < n:                  # nothing else runs (_fits): more ranks than threads
      return max(1, free)
    keep = self._ready_need(self.slots - self.used - min(n, self.slots))
    # What job_fe.run will use of it (fit_ntomp on one node): c threads for each
    # of the n simulations, c = share // n up to ntomp_max. Only that is counted.
    return n * max(1, min(self.ntomp_max, max(n, free - keep) // n))

  def _next_runnable(self):
    """First pending job whose dependencies have all finished and whose slots are
    free. Caller holds cond."""
    # Jobs only ever leave "pending", so everything below the cursor can be skipped
    # for good; the scan past it is only long while dependencies block the queue.
    while self.cursor < len(self.jobs) and self.jobs[self.cursor].state != "pending":
      self.cursor += 1
    for i in range(self.cursor, len(self.jobs)):
      job = self.jobs[i]
      if job.state == "pending" and all(d in self.fin for d in job.deps) and self._fits(job):
        return job
    return None

  def _pending(self):
    return self.counts["pending"]

  #----------------------------------------------------

  def _extract(self, job, workdir):
    """Unpack an archived structure. Serialised: several cycles of the same
    structure can become runnable at the same instant.

    Unpacked into a private directory and renamed into place, so the structure
    directory appears complete or not at all. Unpacked in place, a failed
    extraction (a damaged tarball, a full disk) left a partial directory, which the
    next start took for the structure and ran job.run on, and a job of the same
    structure started meanwhile found the directory half written. On failure the
    archive is kept, nothing is left behind, and the job fails with the reason."""
    with self.extract:
      if os.path.isdir(workdir):
        return
      arc = os.path.join(self.rundir, job.archive)
      if not os.path.isfile(arc):
        return
      self.say("%s: unpacking %s" % (job.name, job.archive))
      stage = os.path.join(self.rundir, ".unpack_%s.%d" % (os.path.basename(workdir), os.getpid()))
      shutil.rmtree(stage, ignore_errors=True)
      try:
        os.makedirs(stage)
        with tarfile.open(arc, "r:gz") as tar:
          try:
            tar.extractall(stage, filter="data")   # Python >= 3.12
          except TypeError:
            tar.extractall(stage)
        unpacked = os.path.join(stage, os.path.relpath(workdir, self.rundir))
        if not os.path.isdir(unpacked):
          raise OSError("%s holds no %s/" % (job.archive, os.path.relpath(workdir, self.rundir)))
        os.rename(unpacked, workdir)
      except (OSError, EOFError, tarfile.TarError) as e:
        self.say("%s: could not unpack %s (%s); the archive is kept and nothing is run"
                 % (job.name, job.archive, e))
        return
      finally:
        shutil.rmtree(stage, ignore_errors=True)
      os.remove(arc)
      # .archive.lock is the election marker job.run uses to decide who archives
      # the structure; it lives inside the tarball, so a re-opened structure must
      # lose it or it could never be archived again.
      lock = os.path.join(workdir, ".archive.lock")
      if os.path.isdir(lock):
        shutil.rmtree(lock, ignore_errors=True)

  #----------------------------------------------------

  def _run(self, job, gpu):
    workdir = os.path.join(self.rundir, job.dir)
    if job.archive and not os.path.isdir(workdir):
      self._extract(job, workdir)
    if not os.path.isdir(workdir):
      self.say("%s: directory %s does not exist, skipped" % (job.name, job.dir))
      return 127

    env = dict(os.environ)
    env["GROSCORE_GPU_ID"] = str(gpu)      # -> gmx mdrun -gpu_id in job.run
    env["GROSCORE_NT"]     = str(self.threads)
    env["GROSCORE_MAX_NTOMP"] = str(self.ntomp_max)
    if job.gpu_all:
      # Every GPU of the run, for the ranks of a replica-exchange leg to spread over.
      env["GROSCORE_GPU_IDS"] = ",".join(str(g) for g in range(self.ngpus))
      # The CPU threads its simulations share; job_fe.run turns them into -ntomp.
      env["GROSCORE_JOB_THREADS"] = str(job.grant)
    env.update(job.env)

    try:
      out = open(os.path.join(workdir, job.log), "a")
    except OSError as e:
      self.say("%s: cannot open log: %s" % (job.name, e))
      return 126
    try:
      out.write("\n===== %s on GPU %d, %s =====\n"
                % (job.name, gpu, time.strftime("%Y-%m-%d %H:%M:%S")))
      out.flush()
      try:
        proc = subprocess.Popen(job.argv, cwd=workdir, env=env, stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
      except OSError as e:
        self.say("%s: cannot start %s: %s" % (job.name, " ".join(job.argv), e))
        return 126
      with self.cond:
        self.procs[job.name] = proc
      rc = proc.wait()
    finally:
      out.close()
      with self.cond:
        self.procs.pop(job.name, None)
    return rc

  #----------------------------------------------------

  def _worker(self, slot):
    gpu = slot % self.ngpus
    while True:
      with self.cond:
        while True:
          if self.stopping:
            return
          job = self._next_runnable()
          if job is not None:
            break
          if self._pending() == 0:
            return
          if self.running == 0:
            # Pending jobs, nothing running, nothing runnable: the remaining
            # dependencies can never be satisfied (unknown or circular name).
            for j in self.jobs:
              if j.state == "pending":
                self._set_state(j, "skipped")
                self.say("%s: skipped, dependencies %s can never run"
                         % (j.name, ",".join(j.deps)))
            self.cond.notify_all()
            return
          self.cond.wait()
        self._set_state(job, "running")
        job.gpu = gpu
        job.grant = self._grant(job)
        self.running += 1
        self.used += min(job.weight, self.slots)
        self.tused += job.grant
      self.say("%s: started on GPU %d (slot %d)%s"
               % (job.name, gpu, slot,
                  ", %d CPU thread(s) for %d simulation(s)" % (job.grant, job.weight)
                  if job.gpu_all else ""))

      # Whatever happens, the job must reach a terminal state and the slot must be
      # released: an exception escaping here would kill the worker thread and leave
      # the job "running" forever, silently shrinking the pool.
      rc = 125
      try:
        self._write_status()
        rc = self._run(job, gpu)
      except Exception as e:
        self.say("%s: runner error: %r" % (job.name, e))
      finally:
        with self.cond:
          job.rc = rc
          self._set_state(job, "done" if rc == 0 else "failed")
          self.running -= 1
          self.used -= min(job.weight, self.slots)
          self.tused -= job.grant
          self.cond.notify_all()
        self.say("%s: %s (exit %s)" % (job.name, job.state, rc))
        try:
          self._write_status()
        except Exception as e:
          self.say("could not write %s: %r" % (STATUS_FILE, e))

  #----------------------------------------------------

  def _write_status(self):
    with self.cond:
      counts = dict(self.counts)
      body = ("# GroScore local runner status\n"
              "pid\t%d\n"
              "started\t%s\n"
              "gpus\t%d\n"
              "slots\t%d\n"
              "threads\t%d\n"
              "ntomp_max\t%d\n"
              "cpu_threads\t%d\n"
              "cpu_threads_used\t%d\n"
              "total\t%d\n"
              "done\t%d\n"
              "failed\t%d\n"
              "skipped\t%d\n"
              "running\t%d\n"
              "pending\t%d\n"
              % (os.getpid(), time.strftime("%Y-%m-%d %H:%M:%S",
                                            time.localtime(self.started)),
                 self.ngpus, self.slots, self.threads, self.ntomp_max, self.cpus,
                 self.tused, len(self.jobs),
                 counts["done"], counts["failed"], counts["skipped"],
                 counts["running"], counts["pending"]))
    # Written through a private temp file so a reader never sees a half-written
    # status, and serialised because every slot writes this on every transition:
    # two threads sharing one temp name would have the first os.replace pull the
    # file out from under the second.
    path = os.path.join(self.rundir, STATUS_FILE)
    with self.status:
      tmp = "%s.%d.tmp" % (path, threading.get_ident())
      with open(tmp, "w") as f:
        f.write(body)
      os.replace(tmp, path)

  #----------------------------------------------------

  def shutdown(self, signum, frame):
    with self.cond:
      if self.stopping:
        return
      self.stopping = True
      procs = list(self.procs.values())
      self.cond.notify_all()
    self.say("Received signal %d, terminating %d running job(s)." % (signum, len(procs)))
    for p in procs:
      try:
        p.terminate()
      except OSError:
        pass

  #----------------------------------------------------

  def run(self):
    signal.signal(signal.SIGTERM, self.shutdown)
    signal.signal(signal.SIGINT, self.shutdown)
    self.say("GroScore local runner: %d job(s), %d slot(s) over %d GPU(s), "
             "%d thread(s) per job, at most %d per simulation, %d CPU thread(s) in all."
             % (len(self.jobs), self.slots, self.ngpus, self.threads, self.ntomp_max,
                self.cpus))
    self._write_status()

    workers = [threading.Thread(target=self._worker, args=(k,), daemon=True)
               for k in range(self.slots)]
    for w in workers:
      w.start()
    for w in workers:
      w.join()

    self._write_status()
    ok = [j for j in self.jobs if j.state == "done"]
    bad = [j for j in self.jobs if j.state in ("failed", "skipped")]
    self.say("Finished in %.1f h: %d succeeded, %d failed or skipped."
             % ((time.time() - self.started) / 3600.0, len(ok), len(bad)))
    for j in bad:
      self.say("  %-30s %s (exit %s)" % (j.name, j.state, j.rc))
    return 0 if not bad else 1

#------------------------------------------------------

def main():
  ap = argparse.ArgumentParser(
    description="Run GroScore jobs on the local machine, distributed over GPUs.")
  ap.add_argument("jobfile", nargs="?", default=JOB_FILE,
                  help="Job list written by groscore.py --run-local (default: %s)" % JOB_FILE)
  a = ap.parse_args()

  if not os.path.isfile(a.jobfile):
    print("Error: job file %s not found." % a.jobfile)
    return 1
  with open(a.jobfile) as f:
    spec = json.load(f)
  rundir = os.path.dirname(os.path.abspath(a.jobfile))

  pid_path = os.path.join(rundir, PID_FILE)
  with open(pid_path, "w") as f:
    f.write("%d\n" % os.getpid())
  try:
    rc = Runner(spec, rundir).run()
  finally:
    try:
      os.remove(pid_path)
    except OSError:
      pass
  return rc

if __name__ == "__main__":
  sys.exit(main())
