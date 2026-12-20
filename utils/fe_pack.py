#!/usr/bin/env python3
"""GroScore-FE: run a structure's preparations and ladders side by side in one SLURM
allocation of GPU nodes, every rank placed by this script on a node, on cores next to
its GPU, and on that GPU.

job_fe.run runs it in legacy mode (no arguments: groscore_fe.py --sequential, one job
per structure) after the setup, when the allocation holds more than one GPU, instead
of running every repeat's preparation and legs one after another. Each task is a
child `bash job.run --prep R` or `bash job.run --leg NAME R` in the structure
directory, logging to fe_r<R>/prep.out or fe_r<R>/<NAME>.out, so every task keeps
its locks, retries, watchdog and analysis. The parent job archives the structure
once all of them are done (a packed task never does, GROSCORE_PACKED).
pack_status.gs in the structure directory lists every task, where and when it ran.

RANKS OF TWO CORES, AT MOST FOUR PER A40. A ladder's replicas exchange every few
ps, so a ladder moves at the pace of its slowest replica; one repeat's ten ladders
(60 stage states and the bound ladder's 6-32) can share the GPUs at once. Measured
on VSC-5 (2026-12-19, an A100 node, a 143k-atom GroScore system with the update on
the CPU, as under replica exchange, each simulation pinned to cores next to its
GPU), one GPU's total throughput was 143 ns/day for 1 simulation of 4 threads, 237
for 2, 309 for 3 and 318 for 4 (8 cores), against 256 for 4 of 2 threads, 268 for 8
of 2 and 259 for 16 of 1. So every rank gets ceil(MAX_NTOMP / threads per core)
whole cores (2 cores, 4 threads, on VSC-5), next to its GPU where the node has them,
and a GPU takes ranks of at most as many cores together as are next to it: 4 ranks
per A40, whose node has 8 cores per GPU (an A100 node 16, so 8 ranks). A ladder
that does not fit the allocation at that size even when nothing else runs gets 1
core per rank; one with more ranks than the allocation has cores runs alone, one
hardware thread per rank. Ladders are never squeezed in at 1 core beside others:
in a simulation of one repeat's schedule on 2 to 12 A40 nodes with the throughputs
above, starting ladders at 1 core rather than waiting, or running everything at
once at 1 core, was up to a tenth faster in a few cases and up to a quarter slower
in others, since a ladder in lockstep moves at its slowest rank and 2-thread ranks
give the GPU less; this rule rests on the 4-thread figures alone.

ORDER. Preparations first, then the legs, largest ladder first, each started as soon
as it fits (first fit), a leg once its repeat is prepared; a leg whose preparation
failed is not run. A leg given as leg:NAME:R:STATES:FILE may start before that, once
fe_r<R>/FILE exists: job_fe.run gives the bound leg npt.done, which the preparation
writes after its NPT (the bound ladder starts from the NPT; the seeding, 4.5 of the
preparation's 10.6 ns, then runs beside it), and such a leg also runs when the
preparation fails after the file. Placement: each rank goes to the GPU with the fewest ranks among
those that take another, on free cores next to it (else other free cores of its
node), so the ranks of a ladder spread over the nodes, and no GPU waits for another.

WHY THIS SCRIPT PLACES THEM, NOT SLURM. Measured on VSC-5 (SLURM 22.05, 2026-12-19):
a job step that asks for no GRES gets every GPU and the counting GRES
(cpu_zen2_0256_a40x2) of its nodes, so a second step waits until the first ends; a
--gres=none step runs beside others on its own cores but cannot open a GPU (the
device cgroup); --gres=gpu:1 steps run side by side but each owns its GPU; --overlap
steps share the GPUs, but SLURM binds them all to the same lowest cores, and their
cgroup holds only those. A task of an --overlap --whole step may run on every CPU
of its node. So job_fe.run starts a placed ladder as
  srun --overlap --whole -m arbitrary --cpu-bind=none -n N rank_gpu gmx_mpi mdrun ...
with SLURM_HOSTFILE naming the node of each rank, and rank_gpu (job_fe.run) leaves
each rank its GPU in CUDA_VISIBLE_DEVICES and pins it (taskset) to its cores; a
preparation's mdruns are one-task --overlap --whole steps on its node, pinned the
same way, with -gpu_id. Checked on two A100 nodes (2026-12-19): a preparation, then
seven ladders of 5 and 6 states, five at once (29 ranks; the other two waited for
free cores and started as the first ones ended), every rank on the GPU and the
cores it was given, across both nodes, with MPI between them; every OpenMP thread
stayed on its cores (one mostly idle helper thread per process does not).

TOPOLOGY. Read once, at start, by one --overlap --whole step with a task per node:
the CPUs the job may use, lscpu's core and socket of each, every GPU's local CPUs
(nvidia-smi's PCI bus id, then /sys/bus/pci/devices/<id>/local_cpulist) and
CUDA_VISIBLE_DEVICES. GPUs are numbered in that order, and every task runs with
CUDA_DEVICE_ORDER=PCI_BUS_ID, so CUDA numbers them as nvidia-smi does. A node the
step cannot describe is counted from SLURM (CPUs, threads per core, GPUs) and its
ranks are not pinned; the log says so. GROSCORE_PACK_TOPOLOGY names a file of that
output instead (tests). --reserve N (GROSCORE_PACK_RESERVE) keeps the last N cores
of the first node for the job's own processes (grompp, analysis); default 0, as
those run niced and briefly.

Exit status: 0 when every task succeeded, 1 otherwise; 143 / 130 after TERM / INT,
which are passed on to every running task first. Standard library only.
"""

import argparse, os, signal, subprocess, sys, time

POLL_S = 5.0
STOP_WAIT_S = 900
STATUS_FILE = "pack_status.gs"

DISCOVER_SH = r'''
h=${SLURMD_NODENAME:-$(hostname -s)}
echo "$h allowed $(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)"
lscpu -p=CPU,CORE,SOCKET 2>/dev/null | grep -v '^#' | tr ',' ' ' | sed "s/^/$h cpu /"
nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null \
  | while IFS=', ' read -r i b; do
      b=$(echo "$b" | tr 'A-Z' 'a-z'); b=${b: -12}
      echo "$h gpu $i $(cat /sys/bus/pci/devices/$b/local_cpulist 2>/dev/null || echo -)"
    done
echo "$h cvd ${CUDA_VISIBLE_DEVICES:-}"
'''


def cpulist(text):
  """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]; [] for '' or '-'."""
  out = []
  for part in (text or "").split(","):
    part = part.strip()
    if not part or part == "-":
      continue
    if "-" in part:
      a, b = part.split("-", 1)
      out.extend(range(int(a), int(b) + 1))
    else:
      out.append(int(part))
  return out


def ranges(ids):
  """[0, 1, 2, 5, 16, 17] -> '0-2,5,16-17'."""
  ids = sorted(set(ids))
  out, i = [], 0
  while i < len(ids):
    j = i
    while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
      j += 1
    out.append(str(ids[i]) if i == j else "%d-%d" % (ids[i], ids[j]))
    i = j + 1
  return ",".join(out)


def hms(s):
  s = int(s)
  return "%dh%02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm%02ds" % (s // 60, s % 60)


class Node:
  """One node: its cores (each a list of hardware thread ids, [] when unknown), its
  GPUs (positions in its CUDA_VISIBLE_DEVICES), the GPUs next to each core, and what
  is in use: free cores, and per GPU its ranks (load) and their cores (cload). A GPU
  takes ranks of at most cap[g] cores together, the cores next to it (an even share
  of the node's where none is known to be)."""

  def __init__(self, name, index, cores, ngpu, near, tpc, known, reserve=0):
    self.name, self.index = name, index
    self.cores, self.ngpu, self.near, self.tpc, self.known = cores, ngpu, near, tpc, known
    self.free = set(range(len(cores)))
    # Reserved: the last cores, left to the job's own processes (grompp, analysis).
    self.reserved = set(range(len(cores) - min(reserve, len(cores) - 1), len(cores)))
    self.free -= self.reserved
    self.load = [0] * ngpu
    self.cload = [0] * ngpu
    self.cap = []
    for g in range(ngpu):
      n_near = sum(1 for k in self.free if g in near[k])
      self.cap.append(n_near if n_near else max(1, len(self.free) // max(1, ngpu)))
    self.thread_used = {}            # core -> hardware threads given to one-thread ranks

  def describe(self):
    res = (", %d kept for the job itself" % len(self.reserved)) if self.reserved else ""
    if not self.ngpu:
      return "%s: %d cores%s, no GPU" % (self.name, len(self.cores), res)
    gp = []
    for g in range(self.ngpu):
      ks = [k for k in range(len(self.cores)) if g in self.near[k] and k not in self.reserved]
      gp.append("GPU %d%s" % (g, " next to cores %s" % ranges(ks) if self.known and ks else ""))
    return "%s: %d cores of %d thread(s)%s, %s" % (self.name, len(self.cores), self.tpc, res,
                                                  ", ".join(gp))


def build_nodes(names, topo_text, cpus, grain, gpus, reserve=0):
  """Nodes from the discovery output, each one it does not describe counted from SLURM
  (cpus: CPUs per node, grain: threads per core, gpus: GPUs per node); reserve cores
  of the first node are left to the job itself."""
  per = {n: {"cpu": {}, "gpu": {}, "allowed": None, "cvd": None} for n in names}
  for line in (topo_text or "").splitlines():
    f = line.split()
    if len(f) < 2 or f[0] not in per:
      continue
    d = per[f[0]]
    try:
      if f[1] == "cpu" and len(f) >= 5:
        d["cpu"][int(f[2])] = (int(f[4]), int(f[3]))          # cpu -> (socket, core)
      elif f[1] == "gpu" and len(f) >= 3:
        d["gpu"][int(f[2])] = cpulist(f[3]) if len(f) > 3 else []
      elif f[1] == "allowed" and len(f) >= 3:
        d["allowed"] = set(cpulist(f[2]))
      elif f[1] == "cvd":
        d["cvd"] = [x for x in (f[2].split(",") if len(f) > 2 else []) if x]
    except ValueError:
      continue
  nodes = []
  for i, name in enumerate(names):
    d = per[name]
    cpu = {c: sc for c, sc in d["cpu"].items() if d["allowed"] is None or c in d["allowed"]}
    if cpu:
      by_core = {}
      for c, sc in cpu.items():
        by_core.setdefault(sc, []).append(c)
      cores = [sorted(v) for _, v in sorted(by_core.items(), key=lambda kv: min(kv[1]))]
      tpc = max(len(c) for c in cores)
      if d["cvd"]:
        order = [int(x) if x.isdigit() else x for x in d["cvd"]]
      else:
        order = sorted(d["gpu"])
      local = [set(d["gpu"].get(g, [])) for g in order]
      near = [{g for g in range(len(order)) if local[g] & set(core)} for core in cores]
      nodes.append(Node(name, i, cores, len(order), near, tpc, True, reserve if i == 0 else 0))
    else:
      ncpu = cpus[i] if i < len(cpus) else (cpus[-1] if cpus else 1)
      ncore = max(1, ncpu // max(1, grain))
      ng = gpus
      near = [{k * ng // ncore} if ng else set() for k in range(ncore)]
      nodes.append(Node(name, i, [[] for _ in range(ncore)], ng, near, max(1, grain), False,
                        reserve if i == 0 else 0))
  return nodes


def place(nodes, n, c, caps=True):
  """Place n ranks of c cores each; [(node, gpu, [core])] or None (nothing taken)."""
  taken = []
  for _ in range(n):
    best = None
    for node in nodes:
      if len(node.free) < c:
        continue
      for g in range(node.ngpu):
        if caps and node.cload[g] + c > node.cap[g]:
          continue
        near = sorted(k for k in node.free if g in node.near[k])
        key = (node.load[g], 0 if len(near) >= c else 1, -len(near), node.index, g)
        if best is None or key < best[0]:
          best = (key, node, g, near)
    if best is None:
      release(taken)
      return None
    _, node, g, near = best
    pick = near[:c]
    if len(pick) < c:
      pick += sorted(k for k in node.free if k not in pick)[:c - len(pick)]
    node.free -= set(pick)
    node.load[g] += 1
    node.cload[g] += c
    taken.append((node, g, pick))
  return taken


def place_threads(nodes, n):
  """n ranks of one hardware thread each, on an allocation nothing else uses; None
  when it has fewer hardware threads than n."""
  if sum((len(nd.cores) - len(nd.reserved)) * nd.tpc for nd in nodes) < n \
     or not any(nd.ngpu for nd in nodes):
    return None
  taken = []
  for _ in range(n):
    best = None
    for node in nodes:
      for g in range(node.ngpu):
        cand = [k for k in range(len(node.cores))
                if k not in node.reserved and node.thread_used.get(k, 0) < node.tpc]
        if not cand:
          continue
        near = [k for k in cand if g in node.near[k]]
        key = (node.load[g], 0 if near else 1, node.index, g)
        if best is None or key < best[0]:
          best = (key, node, g, (near or cand))
    if best is None:
      release(taken)
      return None
    _, node, g, cand = best
    k = min(cand, key=lambda k: (node.thread_used.get(k, 0), k))
    node.thread_used[k] = node.thread_used.get(k, 0) + 1
    node.free.discard(k)
    node.load[g] += 1
    taken.append((node, g, ("thread", k, node.thread_used[k] - 1)))
  return taken


def release(taken):
  for node, g, pick in taken:
    node.load[g] -= 1
    if isinstance(pick, tuple):                      # a one-thread rank
      k = pick[1]
      node.thread_used[k] -= 1
      if not node.thread_used[k]:
        del node.thread_used[k]
        node.free.add(k)
    else:
      node.free |= set(pick)
      node.cload[g] -= len(pick)


def rank_cpus(node, pick):
  """The hardware threads of a rank, comma-separated; '-' when they are unknown."""
  if isinstance(pick, tuple):
    _, k, h = pick
    core = node.cores[k]
    return str(core[h]) if node.known and h < len(core) else "-"
  ids = [t for k in pick for t in node.cores[k]]
  return ",".join(str(t) for t in ids) if node.known and ids else "-"


class Task:
  def __init__(self, spec):
    f = spec.split(":")
    if f[0] == "prep" and len(f) == 2:
      self.kind, self.name, self.repeat, self.n = "prep", "prep", int(f[1]), 1
    elif f[0] == "leg" and len(f) in (4, 5):
      self.kind, self.name, self.repeat, self.n = "leg", f[1], int(f[2]), int(f[3])
    else:
      raise ValueError("bad --task %r (prep:R or leg:NAME:R:STATES[:FILE])" % spec)
    # FILE in fe_r<R>/ that lets the leg start before its preparation ends (npt.done)
    self.after = f[4] if f[0] == "leg" and len(f) == 5 and f[4] else None
    if self.repeat < 1 or self.n < 1:
      raise ValueError("bad --task %r" % spec)
    self.state, self.proc, self.placed, self.rc = "waiting", None, None, None
    self.start = self.end = None
    self.size = None                     # cores per rank, or "thread"

  @property
  def label(self):
    return ("prep r%d" % self.repeat) if self.kind == "prep" else ("leg %s r%d" % (self.name, self.repeat))

  @property
  def log(self):
    return os.path.join("fe_r%d" % self.repeat, "%s.out" % self.name)


class Packer:
  def __init__(self, nodes, tasks, runner, max_ntomp, out=sys.stdout, poll=POLL_S):
    self.nodes, self.tasks, self.runner = nodes, tasks, runner
    self.max_ntomp, self.out, self.poll = max_ntomp, out, poll
    self.tpc = max(nd.tpc for nd in nodes)
    self.pref = max(1, -(-max_ntomp // self.tpc))             # cores per rank
    self.total_cores = sum(len(nd.cores) - len(nd.reserved) for nd in nodes)
    self.stopping = None

  def say(self, msg):
    print(msg, file=self.out, flush=True)

  def prep_of(self, t):
    prep = [p for p in self.tasks if p.kind == "prep" and p.repeat == t.repeat]
    return prep[0] if prep else None

  def after_ready(self, t):
    """The file that lets leg t start before its preparation ends is there."""
    return bool(t.after) and os.path.isfile(os.path.join("fe_r%d" % t.repeat, t.after))

  def ready(self, t):
    if t.state != "waiting":
      return False
    if t.kind == "leg":
      prep = self.prep_of(t)
      if prep and prep.state != "done":
        return self.after_ready(t)
    return True

  def blocked(self, t):
    """A leg whose preparation failed or was never run, and which may not start
    without it: not run."""
    prep = self.prep_of(t)
    return (t.kind == "leg" and prep is not None and prep.state in ("failed", "skipped")
            and not self.after_ready(t))

  def size_for(self, t):
    """Cores per rank this task starts at: the preferred size where it could fit the
    allocation at all, else 1 core, else one hardware thread ('thread')."""
    if t.n * self.pref <= self.total_cores:
      return self.pref
    if t.n <= self.total_cores:
      return 1
    return "thread"

  def threads(self, size):
    return 1 if size == "thread" else min(self.max_ntomp, size * self.tpc)

  def try_place(self, t, running):
    size = self.size_for(t)
    if size == "thread":
      if running:
        return None
      pl = place_threads(self.nodes, t.n)
    else:
      pl = place(self.nodes, t.n, size)
      if not pl and not running:
        pl = place(self.nodes, t.n, size, caps=False)
    if pl:
      t.size = size
    return pl

  def placement_text(self, t):
    by = {}
    for node, g, pick in t.placed:
      by.setdefault((node.index, node.name, g), []).append(pick)
    parts = []
    for (_, name, g), picks in sorted(by.items()):
      parts.append("%s GPU %d x%d" % (name, g, len(picks)))
    return ", ".join(parts)

  def env_for(self, t):
    e = dict(os.environ)
    e.update(GROSCORE_PACKED="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
             GROSCORE_PACK_HOSTS=" ".join(nd.name for nd, _, _ in t.placed),
             GROSCORE_PACK_GPUS=" ".join(str(g) for _, g, _ in t.placed),
             GROSCORE_PACK_CPUS=" ".join(rank_cpus(nd, p) for nd, _, p in t.placed))
    nt = str(self.threads(t.size))
    if t.kind == "leg":
      e["GROSCORE_HREMD_NTOMP"] = nt
    else:
      e["GROSCORE_NT"] = nt
    return e

  def launch(self, t):
    os.makedirs(os.path.dirname(t.log), exist_ok=True)
    args = ["--prep", str(t.repeat)] if t.kind == "prep" else ["--leg", t.name, str(t.repeat)]
    with open(t.log, "a") as log:
      t.proc = subprocess.Popen(["nice", "-n", "5", "bash", self.runner] + args,
                                env=self.env_for(t), stdout=log, stderr=subprocess.STDOUT)
    t.state, t.start = "running", time.time()
    size = "1 hardware thread" if t.size == "thread" else "%d core(s)" % t.size
    prep = self.prep_of(t) if t.kind == "leg" else None
    early = (" (fe_r%d/%s is there; its preparation %s)"
             % (t.repeat, t.after, "still runs" if prep.state == "running" else prep.state)
             if prep is not None and prep.state != "done" else "")
    self.say("  start %s%s: %d rank(s) of %s, %d thread(s) each: %s -> %s"
             % (t.label, early, t.n, size, self.threads(t.size), self.placement_text(t), t.log))

  def finish(self, t, rc):
    t.rc, t.end = rc, time.time()
    t.state = "done" if rc == 0 else "failed"
    release(t.placed)
    took = hms(t.end - t.start)
    if rc == 0:
      self.say("  end %s: done after %s" % (t.label, took))
    else:
      self.say("  end %s: FAILED (exit %d) after %s; last lines of %s:" % (t.label, rc, took, t.log))
      try:
        with open(t.log) as f:
          for line in f.readlines()[-12:]:
            self.say("    " + line.rstrip())
      except OSError:
        pass

  def write_status(self):
    try:
      with open(STATUS_FILE + ".tmp", "w") as f:
        f.write("# task repeat ranks threads state start end exit placement\n")
        for t in self.tasks:
          f.write("%s %d %d %s %s %s %s %s %s\n" % (
            t.name, t.repeat, t.n, self.threads(t.size) if t.size else "-", t.state,
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t.start)) if t.start else "-",
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t.end)) if t.end else "-",
            "-" if t.rc is None else t.rc,
            self.placement_text(t).replace(" ", "") if t.placed else "-"))
      os.replace(STATUS_FILE + ".tmp", STATUS_FILE)
    except OSError:
      pass

  def start_ready(self):
    running = [t for t in self.tasks if t.state == "running"]
    for t in self.tasks:
      if t.state == "waiting" and self.blocked(t):
        t.state = "skipped"
        self.say("  skip %s: its preparation did not finish" % t.label)
    for t in sorted((t for t in self.tasks if self.ready(t)),
                    key=lambda t: (t.kind != "prep", -t.n, t.repeat)):
      pl = self.try_place(t, running)
      if pl:
        t.placed = pl
        self.launch(t)
        running.append(t)

  def stop(self, signum, frame):
    self.stopping = signum

  def run(self):
    for sig in (signal.SIGTERM, signal.SIGINT):
      signal.signal(sig, self.stop)
    while True:
      if self.stopping is None:
        self.start_ready()
      self.write_status()
      running = [t for t in self.tasks if t.state == "running"]
      if self.stopping is not None:
        break
      if not running:
        left = [t for t in self.tasks if t.state == "waiting"]
        if not left:
          break
        # Ready but placed nowhere with nothing running: they never will be. Then the
        # legs that waited for them are skipped (start_ready, next pass).
        stuck = [t for t in left if self.ready(t)]
        for t in stuck or left:
          t.state = "failed"
          self.say("  %s FAILED: %s" % (t.label, "%d rank(s) fit nowhere in this allocation" % t.n
                                       if t in stuck else "it cannot start"))
        continue
      time.sleep(self.poll)
      for t in running:
        rc = t.proc.poll()
        if rc is not None:
          self.finish(t, rc)
    if self.stopping is not None:
      name = "TERM" if self.stopping == signal.SIGTERM else "INT"
      running = [t for t in self.tasks if t.state == "running"]
      self.say("  %s: stopping %d running task(s)" % (name, len(running)))
      for t in running:
        try:
          t.proc.send_signal(signal.SIGTERM)
        except OSError:
          pass
      t0 = time.time()
      while any(t.proc.poll() is None for t in running) and time.time() - t0 < STOP_WAIT_S:
        time.sleep(0.5)
      for t in running:
        if t.proc.poll() is None:
          t.proc.kill()
        self.finish(t, t.proc.wait())
      self.write_status()
      return 143 if self.stopping == signal.SIGTERM else 130
    bad = [t for t in self.tasks if t.state != "done"]
    if bad:
      self.say("  not done: %s" % ", ".join("%s (%s)" % (t.label, t.state) for t in bad))
    return 1 if bad else 0


def discover(names):
  try:
    # -n as well: without it srun took 256 tasks from the exclusive allocation (VSC-5).
    r = subprocess.run(["srun", "--overlap", "--whole", "--nodes=%d" % len(names),
                        "--ntasks=%d" % len(names), "--nodelist=" + ",".join(names),
                        "--ntasks-per-node=1",
                        "--cpu-bind=none", "--mpi=none", "bash", "-c", DISCOVER_SH],
                       capture_output=True, text=True, timeout=300)
    return r.stdout
  except (OSError, subprocess.SubprocessError):
    return ""


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--runner", default="./job.run", help="the structure's job.run (job_fe.run)")
  ap.add_argument("--nodes", required=True, help="the allocation's nodes, the first being this one")
  ap.add_argument("--cpus", default="", help="CPUs per node, as SLURM counts them (fallback)")
  ap.add_argument("--grain", type=int, default=1, help="threads per core (fallback)")
  ap.add_argument("--gpus", type=int, default=1, help="GPUs per node (fallback)")
  ap.add_argument("--max-ntomp", type=int, default=4)
  ap.add_argument("--reserve", type=int, default=int(os.environ.get("GROSCORE_PACK_RESERVE", 0)),
                  help="cores of the first node left to the job itself (default 0)")
  ap.add_argument("--task", action="append", default=[],
                  help="prep:R or leg:NAME:R:STATES[:FILE] (FILE in fe_r<R>/: may start once it exists)")
  ap.add_argument("--plan", action="store_true",
                  help="print where the tasks would start if all were ready now; run nothing")
  ap.add_argument("--poll", type=float, default=float(os.environ.get("GROSCORE_PACK_POLL", POLL_S)))
  a = ap.parse_args(argv)
  names = [x for x in a.nodes.replace(",", " ").split() if x]
  cpus = [int(x) for x in a.cpus.replace(",", " ").split() if x.isdigit()]
  try:
    tasks = [Task(s) for s in a.task]
  except ValueError as e:
    print("fe_pack.py: %s" % e, file=sys.stderr)
    return 1
  path = os.environ.get("GROSCORE_PACK_TOPOLOGY")
  if path:
    with open(path) as f:
      topo = f.read()
  else:
    topo = discover(names)
  nodes = build_nodes(names, topo, cpus, a.grain, a.gpus, max(0, a.reserve))
  if not any(nd.ngpu for nd in nodes):
    print("fe_pack.py: no GPU in the allocation", file=sys.stderr)
    return 1
  pk = Packer(nodes, tasks, a.runner, max(1, a.max_ntomp), poll=a.poll)
  pk.say("Packing %d task(s) onto %d node(s), ranks of %d core(s) (%d threads) next to their GPU:"
         % (len(tasks), len(nodes), pk.pref, pk.threads(pk.pref)))
  for nd in nodes:
    pk.say("  " + nd.describe() + ("" if nd.known else
           "; not described by the node itself, counted from SLURM: its ranks are not pinned"))
  if a.plan:
    # The preparations and the legs that may start beside them (their file there), as
    # they start; then the other legs as they start once the preparations are done.
    early = [t for t in tasks if t.kind == "prep" or t.after]
    placed = []
    for phase in (early, [t for t in tasks if t not in early]):
      for t in sorted(phase, key=lambda t: (t.kind != "prep", -t.n, t.repeat)):
        t.placed = pk.try_place(t, placed)
        if t.placed:
          placed.append(t)
          pk.say("  %s%s: %d rank(s), %d thread(s) each: %s"
                 % (t.label, " (beside the preparation)" if t.after else "", t.n,
                    pk.threads(t.size), pk.placement_text(t)))
        else:
          pk.say("  %s: %d rank(s), waits" % (t.label, t.n))
      for t in [x for x in placed if x.kind == "prep"]:
        release(t.placed)
        placed.remove(t)
    return 0
  return pk.run()


if __name__ == "__main__":
  sys.exit(main())
