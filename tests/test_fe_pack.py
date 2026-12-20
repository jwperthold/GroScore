#!/usr/bin/env python3
"""utils/fe_pack.py: placement of a structure's preparations and ladders on the GPU
nodes of one allocation, and the packing run itself with a stand-in runner.

  [1] the topology: discovery output parsed into cores, their GPUs and caps; a node
      the discovery missed is counted from SLURM and left unpinned; the discovery
      script run on this machine parses
  [2] placement: ranks of 2 cores next to their GPU, spread evenly, at most 4 per
      A40; caps, release, the 1-core and one-thread sizes, the reserved core
  [2b] --probes: where the setup's probe replicas run
  [3] a packing run: preparation first, legs after it, largest first, each with its
      placement in the environment and its log in fe_r<R>/; legs wait for free
      cores; a failed preparation skips its legs; exit status and pack_status.gs
  [3b] a leg given a file (the bound leg, npt.done) starts beside the preparation
      once the file exists, and runs when the preparation fails after it
  [4] TERM reaches every running task, and the packer exits 143
  [5] --plan
Standard library only.
"""
import os, signal, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "utils"))
import fe_pack as fp  # noqa: E402

PACK = os.path.join(ROOT, "utils", "fe_pack.py")
failures = []


def check(name, ok, detail=""):
    print("  %-72s %s" % (name, "pass" if ok else "FAIL  %s" % str(detail)[:400]))
    if not ok:
        failures.append(name)


def a40_topology(names):
    """Discovery output of VSC-5 zen2_0256_a40x2 nodes: 2 sockets x 8 cores x 2
    threads (CPU c and c + 16 one core), GPU 0 next to socket 0, GPU 1 to socket 1."""
    out = []
    for h in names:
        out.append("%s allowed 0-31" % h)
        for c in range(32):
            core = c % 16
            out.append("%s cpu %d %d %d" % (h, c, core, core // 8))
        out += ["%s gpu 0 0-7,16-23" % h, "%s gpu 1 8-15,24-31" % h, "%s cvd 0,1" % h]
    return "\n".join(out) + "\n"


def a40_l3(names):
    """The same with lscpu's CACHE column (L1d:L1i:L2:L3) as the discovery reads it on
    those nodes (EPYC 7252): an L3 per two cores, cores 0-1, 2-3, ... of each socket."""
    out = []
    for line in a40_topology(names).splitlines():
        f = line.split()
        if f[1] == "cpu":
            core = int(f[3])
            line += " %d:%d:%d:%d" % (core, core, core, core // 2)
        out.append(line)
    return "\n".join(out) + "\n"


def nodes_of(names, reserve=0, topo=None):
    return fp.build_nodes(names, a40_topology(names) if topo is None else topo,
                          [32] * len(names), 2, 2, reserve)


def cpus_of(node, pick):
    return [int(x) for x in fp.rank_cpus(node, pick).split(",")]


print("\n[1] topology")
check("cpulist and ranges", fp.cpulist("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
      and fp.cpulist("-") == [] and fp.ranges([0, 1, 2, 5, 16, 17]) == "0-2,5,16-17")
n1, n2 = nodes_of(["n1", "n2"])
check("an A40 node: 16 cores of 2 threads, 8 next to each GPU, cap 8 cores each",
      len(n1.cores) == 16 and n1.tpc == 2 and n1.ngpu == 2 and n1.known
      and n1.cores[0] == [0, 16] and n1.cores[9] == [9, 25]
      and n1.near[3] == {0} and n1.near[12] == {1} and n1.cap == [8, 8], (n1.cores[:2], n1.cap))
check("  described as such", n1.describe() ==
      "n1: 16 cores of 2 thread(s), GPU 0 next to cores 0-7, GPU 1 next to cores 8-15",
      n1.describe())
(c1,) = nodes_of(["n1"], topo=a40_l3(["n1"]))
check("lscpu's CACHE column: an L3 per two cores, said in the description",
      c1.l3known and c1.group[0] == c1.group[1] != c1.group[2] and c1.group[7] != c1.group[8]
      and c1.describe() == "n1: 16 cores of 2 thread(s), an L3 cache per 2 core(s), "
                           "GPU 0 next to cores 0-7, GPU 1 next to cores 8-15", c1.describe())
check("  without it each socket counts as one, and nothing is said",
      not n1.l3known and n1.group[0] == n1.group[7] != n1.group[8] and "L3" not in n1.describe())
# CUDA_VISIBLE_DEVICES 1,0: position 0 is nvidia-smi's GPU 1, next to socket 1.
swapped = a40_topology(["n1"]).replace("n1 cvd 0,1", "n1 cvd 1,0")
(sw,) = nodes_of(["n1"], topo=swapped)
check("GPUs numbered in CUDA_VISIBLE_DEVICES order (1,0: position 0 is next to socket 1)",
      sw.near[12] == {0} and sw.near[3] == {1}, (sw.near[3], sw.near[12]))
part = a40_topology(["n1"]).replace("n1 allowed 0-31", "n1 allowed 0-7,16-23")
(pn,) = nodes_of(["n1"], topo=part)
check("only the CPUs the job may use count (half a node: 8 cores, all next to GPU 0; "
      "GPU 1, next to none, an even share)",
      len(pn.cores) == 8 and pn.cap == [8, 4], (len(pn.cores), pn.cap))
m1, m2 = fp.build_nodes(["n1", "n2"], a40_topology(["n1"]), [32, 32], 2, 2)
check("a node the discovery missed: counted from SLURM (16 cores, 2 GPUs), not pinned",
      m1.known and not m2.known and len(m2.cores) == 16 and m2.ngpu == 2
      and m2.cap == [8, 8] and fp.rank_cpus(m2, [0, 1]) == "-"
      and "not" not in m2.describe() and "16 cores" in m2.describe(), m2.describe())
r1, = nodes_of(["n1"], reserve=1)
check("--reserve 1: the last core of the first node is kept, GPU 1 then takes 7 cores",
      r1.reserved == {15} and 15 not in r1.free and r1.cap == [8, 7]
      and "1 kept for the job itself" in r1.describe(), (r1.reserved, r1.cap))
# The discovery script itself, run here (lscpu; no GPU needed).
if subprocess.run(["bash", "-c", "command -v lscpu"], capture_output=True).returncode == 0:
    out = subprocess.run(["bash", "-c", fp.DISCOVER_SH], capture_output=True, text=True,
                         env=dict(os.environ, SLURMD_NODENAME="here",
                                  CUDA_VISIBLE_DEVICES="")).stdout
    (h,) = fp.build_nodes(["here"], out, [1], 1, 1)
    ncpu = len(os.sched_getaffinity(0))
    check("the discovery script on this machine: every CPU this process may use, in cores",
          h.known and sum(len(c) for c in h.cores) == ncpu and len(h.cores) >= 1,
          (sum(len(c) for c in h.cores), ncpu, out[:200]))
else:
    print("  (no lscpu here: the discovery script is not run)")

print("\n[2] placement")
nodes = nodes_of(["n1", "n2"])
pl = fp.place(nodes, 6, 2)
per = {}
for nd, g, pick in pl:
    per[(nd.name, g)] = per.get((nd.name, g), 0) + 1
used = [c for nd, g, pick in pl for c in cpus_of(nd, pick)]
check("6 ranks on 2 A40 nodes: every GPU 1 or 2, two whole cores each, next to the GPU",
      sorted(per.values()) == [1, 1, 2, 2]
      and all(len(p) == 2 and all(g in nd.near[k] for k in p) for nd, g, p in pl), per)
check("  no hardware thread given twice on a node",
      all(len(set(c for nd2, g2, p in pl if nd2 is nd for c in cpus_of(nd2, p)))
          == 4 * sum(1 for nd2, _, _ in pl if nd2 is nd) for nd in nodes), used)
check("  a rank's threads are a core's two siblings: 4 threads",
      all(len(cpus_of(nd, p)) == 4 and cpus_of(nd, p)[1] == cpus_of(nd, p)[0] + 16
          for nd, g, p in pl), [fp.rank_cpus(nd, p) for nd, g, p in pl])
more = fp.place(nodes, 10, 2)
check("  10 more fit (16 ranks: 4 per GPU), a 17th does not", more is not None
      and fp.place(nodes, 1, 2) is None and all(nd.load == [4, 4] for nd in nodes),
      [nd.load for nd in nodes])
check("  and without caps it still finds no free core", fp.place(nodes, 1, 2, caps=False) is None)
fp.release(more)
check("released: 6 ranks again", sum(sum(nd.load) for nd in nodes) == 6
      and sum(len(nd.free) for nd in nodes) == 32 - 12, [nd.load for nd in nodes])
fp.release(pl)
check("  and none", all(nd.load == [0, 0] and nd.cload == [0, 0] and len(nd.free) == 16
                        for nd in nodes))
pk = fp.Packer(nodes, [], "x", 4)
check("sizes: 2 cores (4 threads) per rank; 18 ranks on 32 cores 1 core; 40 one thread",
      pk.pref == 2 and pk.threads(2) == 4 and pk.size_for(fp.Task("leg:a:1:8")) == 2
      and pk.size_for(fp.Task("leg:a:1:18")) == 1 and pk.threads(1) == 2
      and pk.size_for(fp.Task("leg:a:1:40")) == "thread" and pk.threads("thread") == 1)
check("  a lower MAX_NTOMP: 2 threads, 1 core", fp.Packer(nodes, [], "x", 2).pref == 1)
big = fp.place(nodes, 18, 1)
check("18 ranks of one core on 2 nodes: 4 or 5 per GPU, every core used at most once",
      big is not None and sorted(nd.load[g] for nd in nodes for g in (0, 1)) == [4, 4, 5, 5]
      and len({(nd.name, k) for nd, g, p in big for k in p}) == 18, [nd.load for nd in nodes])
fp.release(big)
(one,) = nodes_of(["n1"])
th = fp.place_threads([one], 20)
check("20 ranks of one thread on one node (32 threads): distinct threads, 10 per GPU",
      th is not None and len({fp.rank_cpus(one, p) for _, _, p in th}) == 20
      and one.load == [10, 10] and fp.place_threads([one], 13) is None, one.load)
fp.release(th)
check("  released", one.load == [0, 0] and len(one.free) == 16 and not one.thread_used)

(c1,) = nodes_of(["n1"], topo=a40_l3(["n1"]))
one_core = fp.place([c1], 1, 1)
two = fp.place([c1], 3, 2)
check("a rank keeps to one L3: after a 1-core rank on core 0, a 2-core rank on GPU 0 takes "
      "2-3 (not 1-2); GPU 1's take 8-9, 10-11", one_core[0][2] == [0]
      and [p for nd, g, p in two if g == 0] == [[2, 3]]
      and [p for nd, g, p in two if g == 1] == [[8, 9], [10, 11]], [(g, p) for _, g, p in two])
nxt = fp.place([c1], 1, 1)
check("  and a further 1-core rank takes core 1, the half-used cache, not a whole one",
      nxt[0][1] == 0 and nxt[0][2] == [1], nxt[0][1:])
for x in (one_core, two, nxt):
    fp.release(x)
(c1,) = nodes_of(["n1"], topo=a40_l3(["n1"]))
pk = fp.Packer([c1], [], "x", 4)
lone = pk.place_lone(fp.Task("prep:1"))
check("a single simulation (a preparation): 4 cores next to its GPU, one thread on each",
      lone and len(lone) == 1 and lone[0][2] == [0, 1, 2, 3]
      and fp.rank_cpus(c1, lone[0][2], True) == "0,1,2,3" and c1.cload[0] == 4,
      lone and (lone[0][2], c1.cload))
rest = fp.place([c1], 6, 2)
check("  its GPU then takes two 2-core ranks more (4-5, 6-7), the other GPU four; no more",
      rest and sorted(p for _, g, p in rest if g == 0) == [[4, 5], [6, 7]]
      and sum(1 for _, g, _ in rest if g == 1) == 4 and fp.place([c1], 1, 2) is None,
      rest and [(g, p) for _, g, p in rest])
fp.release(rest)
fp.release(lone)
c1.free -= {0, 1, 2, 3, 4}
check("  where no GPU has 4 free cores next to it: none (it then runs as a rank)",
      pk.place_lone(fp.Task("prep:1")) is not None)
c1.free -= {8, 9, 10, 11, 12}
check("  (here GPU 1 still had 4; with 3 left on each, none)",
      pk.place_lone(fp.Task("prep:1")) is None)
(c1,) = nodes_of(["n1"], topo=a40_l3(["n1"]))
pk = fp.Packer([c1], [], "x", 4, max_single=8)
t8 = fp.Task("prep:1")
lone = pk.place_lone(t8)
check("max_single 8 (job_fe.run's MAX_NTOMP_SINGLE): a preparation takes all 8 cores next "
      "to its GPU, one thread on each; the GPU takes no rank beside it",
      lone and lone[0][1] == 0 and lone[0][2] == list(range(8)) and t8.size == 8 and t8.spread
      and pk.threads_of(t8) == 8 and fp.rank_cpus(c1, lone[0][2], True) == "0,1,2,3,4,5,6,7"
      and c1.cload[0] == 8 and all(g == 1 for _, g, _ in (fp.place([c1], 4, 2) or [(0, 0, 0)])),
      lone and (lone[0][1:], c1.cload))
fp.release(lone)
c1.free -= {0, 8}
t4 = fp.Task("prep:1")
lone = pk.place_lone(t4)
check("  with 7 free next to each GPU: 4 cores, one thread on each (the next size down)",
      lone and len(lone[0][2]) == 4 and t4.size == 4 and pk.threads_of(t4) == 4, lone and lone[0][1:])

print("\n[2b] --probes: the setup's probe replicas")
with tempfile.TemporaryDirectory() as tmp:
    def probes(names, n, topo=None, **kw):
        p = os.path.join(tmp, "topo.txt")
        with open(p, "w") as f:
            f.write(topo or a40_l3(names))
        return subprocess.run([sys.executable, PACK, "--nodes", ",".join(names), "--probes", str(n)]
                              + [x for k, v in kw.items() for x in ("--" + k.replace("_", "-"), str(v))],
                              env=dict(os.environ, GROSCORE_PACK_TOPOLOGY=p),
                              capture_output=True, text=True, timeout=60)
    r = probes(["n1", "n2"], 5)
    lines = [l.split() for l in r.stdout.splitlines()]
    check("5 replicas on 2 A40 nodes: one per GPU, the fifth beside the first, 4 threads on "
          "4 cores next to its GPU each",
          r.returncode == 0 and len(lines) == 5
          and [(l[0], l[1]) for l in lines] == [("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1"),
                                                ("n1", "0")]
          and [l[2] for l in lines] == ["4"] * 5
          and [l[3] for l in lines] == ["0,1,2,3", "8,9,10,11", "0,1,2,3", "8,9,10,11", "4,5,6,7"],
          (r.returncode, r.stdout, r.stderr))
    r = probes(["n1"], 5)
    lines = [l.split() for l in r.stdout.splitlines()]
    check("  on one node (16 cores): all at 2 cores of 2 threads, each on one L3, 3 + 2 per GPU",
          r.returncode == 0 and len(lines) == 5 and all(l[2] == "4" for l in lines)
          and sorted(l[3] for l in lines) == ["0,16,1,17", "10,26,11,27", "2,18,3,19",
                                               "4,20,5,21", "8,24,9,25"], r.stdout)
    r = probes(["n1"], 20)
    check("  20 on one node: no line, exit 1 (job_fe.run then places them as before)",
          r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout))
    r = probes(["n1", "n2"], 5, max_single=8)
    lines = [l.split() for l in r.stdout.splitlines()]
    check("  max_single 8 on 2 nodes (4 GPUs for 5): all of them at 4 threads on 4 cores, "
          "as without, since the setup waits for the last",
          r.returncode == 0 and len(lines) == 5 and all(l[2] == "4" for l in lines)
          and [l[3] for l in lines] == ["0,1,2,3", "8,9,10,11", "0,1,2,3", "8,9,10,11", "4,5,6,7"],
          r.stdout)
    r = probes(["n1", "n2", "n3"], 5, max_single=8)
    lines = [l.split() for l in r.stdout.splitlines()]
    check("  max_single 8 on 3 nodes: one per GPU, 8 threads on its 8 cores each",
          r.returncode == 0 and len(lines) == 5 and all(l[2] == "8" for l in lines)
          and [(l[0], l[1]) for l in lines] == [("n1", "0"), ("n1", "1"), ("n2", "0"),
                                                ("n2", "1"), ("n3", "0")]
          and [l[3] for l in lines] == ["0,1,2,3,4,5,6,7", "8,9,10,11,12,13,14,15"] * 2
          + ["0,1,2,3,4,5,6,7"], r.stdout)
    r = probes(["n1", "n2"], 5, max_ntomp=2)
    lines = [l.split() for l in r.stdout.splitlines()]
    check("  MAX_NTOMP 2: 2 threads on 2 cores each", r.returncode == 0
          and all(l[2] == "2" and len(l[3].split(",")) == 2 for l in lines), r.stdout)

print("\n[3] a packing run with a stand-in runner")
RUNNER = r"""#!/bin/bash
# Stand-in for job_fe.run --prep R / --leg NAME R: records what it was given. A
# preparation writes fe_r<R>/npt.done after NPT_AT seconds when that is set.
name=${2}; [[ $1 == --prep ]] && name=prep
echo "$(date +%s.%N) start $name" >> ../events.log
if [[ $name == prep && -n "${NPT_AT:-}" ]]; then
  sleep $NPT_AT; touch fe_r$2/npt.done; echo "$(date +%s.%N) npt $name" >> ../events.log
fi
echo "args=$* PACKED=$GROSCORE_PACKED order=$CUDA_DEVICE_ORDER NT=${GROSCORE_NT:-} HNT=${GROSCORE_HREMD_NTOMP:-}"
echo "hosts=$GROSCORE_PACK_HOSTS"
echo "gpus=$GROSCORE_PACK_GPUS"
echo "cpus=$GROSCORE_PACK_CPUS"
trap 'echo "$(date +%s.%N) term $name" >> ../events.log; exit 143' TERM
sleep ${SLEEP:-0.6} & wait $!
echo "$(date +%s.%N) end $name" >> ../events.log
[[ " ${FAIL:-} " == *" $name "* ]] && exit 3
exit 0
"""


def pack_run(tmp, tasks, nodes=("n1", "n2"), wait=True, **env):
    s = os.path.join(tmp, "S")
    os.makedirs(s)
    runner = os.path.join(tmp, "runner.sh")
    with open(runner, "w") as f:
        f.write(RUNNER)
    os.chmod(runner, 0o755)
    topo = os.path.join(tmp, "topo.txt")
    with open(topo, "w") as f:
        f.write(a40_topology(list(nodes)))
    e = dict(os.environ, GROSCORE_PACK_TOPOLOGY=topo, **env)
    args = [sys.executable, PACK, "--runner", runner, "--nodes", " ".join(nodes),
            "--cpus", " ".join(["32"] * len(nodes)), "--grain", "2", "--gpus", "2",
            "--poll", "0.05"] + [x for t in tasks for x in ("--task", t)]
    if not wait:
        return s, subprocess.Popen(args, cwd=s, env=e, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
    r = subprocess.run(args, cwd=s, env=e, capture_output=True, text=True, timeout=120)
    return s, r


def events(tmp):
    out = []
    for line in open(os.path.join(tmp, "events.log")):
        t, what, name = line.split()
        out.append((float(t), what, name))
    return out


def env_of(s, rep, name):
    d = {}
    for line in open(os.path.join(s, "fe_r%d" % rep, "%s.out" % name)):
        k, _, v = line.rstrip("\n").partition("=")
        d[k] = v
    return d


with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["prep:1", "leg:bound:1:6", "leg:unbindA:1:5", "leg:unbindC:1:3",
                          "leg:unbindI:1:12"])
    ev = events(tmp)
    first = {n: t for t, w, n in ev if w == "start"}
    prep_end = [t for t, w, n in ev if w == "end" and n == "prep"]
    check("exit 0, every task run once", r.returncode == 0 and len(first) == 5
          and sum(1 for _, w, _ in ev if w == "start") == 5, (r.returncode, r.stdout[-500:]))
    check("  legs start only after the preparation ended",
          prep_end and all(first[n] >= prep_end[0] for n in first if n != "prep"), ev)
    check("  the log: the nodes, then where each task starts and that it ended",
          "Packing 5 task(s) onto 2 node(s), ranks of 2 core(s) (4 threads) next to their GPU:"
          in r.stdout and "  n1: 16 cores of 2 thread(s), GPU 0 next to cores 0-7" in r.stdout
          and "  start prep r1: 1 rank(s) of 4 core(s), one thread on each, 4 thread(s) each: "
              "n1 GPU 0 x1 -> "
              "fe_r1/prep.out" in r.stdout
          and "  start leg unbindI r1: 12 rank(s) of 2 core(s), 4 thread(s) each: n1 GPU 0 x3, "
              "n1 GPU 1 x3, n2 GPU 0 x3, n2 GPU 1 x3 -> fe_r1/unbindI.out" in r.stdout
          and "  end leg bound r1: done after " in r.stdout, r.stdout)
    starts = [l.split(":")[0].split()[-2] for l in r.stdout.splitlines() if l.startswith("  start leg")]
    i_end = [t for t, w, n in ev if w == "end" and n == "unbindI"]
    check("  largest first, first fit: 12 states, the 3 beside them (16 ranks hold 15), then "
          "the 6 and the 5 once the 12 ended", starts == ["unbindI", "unbindC", "bound", "unbindA"]
          and first["unbindC"] < i_end[0] <= min(first["bound"], first["unbindA"]), (starts, ev))
    e = env_of(s, 1, "unbindI")
    hosts, gpus, cpus = e["hosts"].split(), e["gpus"].split(), e["cpus"].split()
    check("  a leg's environment: GROSCORE_PACKED=1, PCI_BUS_ID, 4 threads per rank, one "
          "host, GPU and CPU set per rank",
          e["args"].startswith("--leg unbindI 1 PACKED=1 order=PCI_BUS_ID NT= HNT=4")
          and len(hosts) == len(gpus) == len(cpus) == 12 and set(hosts) == {"n1", "n2"}
          and set(gpus) == {"0", "1"}
          and all(len(c.split(",")) == 4 for c in cpus)
          and len({(h, c) for h, c in zip(hosts, cpus)}) == 12, e)
    p = env_of(s, 1, "prep")
    check("  the preparation's: GROSCORE_NT=4, one host, GPU, one thread on each of 4 cores",
          p["args"].startswith("--prep 1 PACKED=1 order=PCI_BUS_ID NT=4 HNT=")
          and p["hosts"] == "n1" and p["gpus"] == "0" and p["cpus"] == "0,1,2,3", p)
    st = [l.split() for l in open(os.path.join(s, "pack_status.gs")) if not l.startswith("#")]
    check("pack_status.gs: every task done, exit 0, with its placement",
          len(st) == 5 and all(x[4] == "done" and x[7] == "0" for x in st)
          and [x for x in st if x[0] == "unbindI"][0][8]
          == "n1GPU0x3,n1GPU1x3,n2GPU0x3,n2GPU1x3", st)

with tempfile.TemporaryDirectory() as tmp:
    # One A40 node holds 8 ranks of 2 cores: a 6-state and a 5-state ladder cannot
    # run together; a 2-state one fits beside the 6-state one.
    s, r = pack_run(tmp, ["leg:bound:1:6", "leg:unbindA:1:5", "leg:unbindC:1:2"],
                    nodes=("n1",), SLEEP="0.8")
    ev = events(tmp)
    t = {(w, n): x for x, w, n in ev}
    check("one A40 node (8 ranks): the 5-state ladder waits for the 6-state one, the "
          "2-state one does not", r.returncode == 0
          and t[("start", "unbindA")] >= t[("end", "bound")]
          and t[("start", "unbindC")] < t[("end", "bound")], (ev, r.stdout[-400:]))

with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["prep:1", "prep:2", "leg:bound:1:4", "leg:bound:2:4"], FAIL="prep")
    names = [n for _, w, n in events(tmp) if w == "start"]
    check("both preparations fail: no leg runs, both skipped, exit 1",
          r.returncode == 1 and names == ["prep", "prep"]
          and "  skip leg bound r1: its preparation did not finish" in r.stdout
          and "  end prep r1: FAILED (exit 3) after " in r.stdout
          and "  not done: prep r1 (failed), prep r2 (failed), leg bound r1 (skipped), "
              "leg bound r2 (skipped)" in r.stdout, (names, r.stdout[-600:]))
    check("  and the end of a failed task's log is shown", "    hosts=n1" in r.stdout
          or "    hosts=n2" in r.stdout, r.stdout[-400:])

with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["leg:bound:1:40"], nodes=("n1",))
    check("a ladder of more ranks than the allocation has threads: FAILED, nothing run, exit 1",
          r.returncode == 1 and not os.path.exists(os.path.join(tmp, "events.log"))
          and "  leg bound r1 FAILED: 40 rank(s) fit nowhere in this allocation" in r.stdout,
          r.stdout[-300:])

with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["leg:bound:1:20"], nodes=("n1",))
    e = env_of(s, 1, "bound")
    check("20 ranks on one A40 node (16 cores): one hardware thread each, alone",
          r.returncode == 0 and e["args"].endswith("HNT=1")
          and len(set(e["cpus"].split())) == 20
          and all("," not in c for c in e["cpus"].split()), (e, r.stdout[-300:]))

print("\n[3b] the bound leg beside the preparation, once fe_r<R>/npt.done exists")
with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["prep:1", "leg:bound:1:3:npt.done", "leg:unbindA:1:4"],
                    NPT_AT="0.4", SLEEP="1.0")
    ev = events(tmp)
    t3 = {(w, n): x for x, w, n in ev}
    check("bound starts after npt.done, before the preparation ends; a stage after it ends",
          r.returncode == 0 and t3[("npt", "prep")] <= t3[("start", "bound")] < t3[("end", "prep")]
          <= t3[("start", "unbindA")], (ev, r.stdout[-400:]))
    check("  the log says so", "  start leg bound r1 (fe_r1/npt.done is there; its preparation "
          "still runs): 3 rank(s) of 2 core(s)" in r.stdout
          and "  start leg unbindA r1: 4 rank(s)" in r.stdout, r.stdout)
    check("  its 3 ranks on the 3 GPUs the preparation leaves free",
          "n1 GPU 0" not in [l for l in r.stdout.splitlines() if "start leg bound" in l][0],
          r.stdout)
with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["prep:1", "leg:bound:1:4:npt.done", "leg:unbindA:1:4"],
                    NPT_AT="0.2", SLEEP="0.6", FAIL="prep")
    names = [n for _, w, n in events(tmp) if w == "start"]
    check("the preparation fails after npt.done: bound still runs, the stage is skipped, exit 1",
          r.returncode == 1 and sorted(names) == ["bound", "prep"]
          and "  skip leg unbindA r1: its preparation did not finish" in r.stdout
          and "  end leg bound r1: done" in r.stdout, (names, r.stdout[-500:]))
with tempfile.TemporaryDirectory() as tmp:
    s, r = pack_run(tmp, ["prep:1", "leg:bound:1:4:npt.done", "leg:unbindA:1:4"], FAIL="prep")
    names = [n for _, w, n in events(tmp) if w == "start"]
    check("  it fails before npt.done: neither leg runs",
          r.returncode == 1 and names == ["prep"]
          and "  skip leg bound r1: its preparation did not finish" in r.stdout, r.stdout[-400:])
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, "S", "fe_r1"))
    open(os.path.join(tmp, "S", "fe_r1", "npt.done"), "w").close()
    s = os.path.join(tmp, "S")
    runner = os.path.join(tmp, "runner.sh")
    with open(runner, "w") as f:
        f.write(RUNNER)
    os.chmod(runner, 0o755)
    topo = os.path.join(tmp, "topo.txt")
    with open(topo, "w") as f:
        f.write(a40_topology(["n1"]))
    r = subprocess.run([sys.executable, PACK, "--runner", runner, "--nodes", "n1", "--poll", "0.05",
                        "--task", "leg:bound:1:2:npt.done", "--task", "leg:unbindA:1:2"],
                       cwd=s, env=dict(os.environ, GROSCORE_PACK_TOPOLOGY=topo),
                       capture_output=True, text=True, timeout=60)
    check("no preparation to run (prep.done there): every leg starts at once, no note",
          r.returncode == 0 and "  start leg bound r1: 2 rank(s)" in r.stdout
          and "  start leg unbindA r1: 2 rank(s)" in r.stdout, r.stdout)

print("\n[4] TERM")
with tempfile.TemporaryDirectory() as tmp:
    s, proc = pack_run(tmp, ["leg:bound:1:4", "leg:unbindA:1:4"], wait=False, SLEEP="60")
    t0 = time.time()
    while time.time() - t0 < 20:
        if os.path.isfile(os.path.join(tmp, "events.log")) and \
                sum(1 for _ in open(os.path.join(tmp, "events.log"))) >= 2:
            break
        time.sleep(0.1)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=60)
    ev = events(tmp)
    check("TERM: both running tasks get TERM, the packer exits 143 at once",
          proc.returncode == 143 and sorted(n for _, w, n in ev if w == "term") == ["bound", "unbindA"]
          and time.time() - t0 < 30 and "  TERM: stopping 2 running task(s)" in out,
          (proc.returncode, ev, out[-300:]))

print("\n[5] --plan")
with tempfile.TemporaryDirectory() as tmp:
    topo = os.path.join(tmp, "topo.txt")
    with open(topo, "w") as f:
        f.write(a40_topology(["n1", "n2"]))
    r = subprocess.run([sys.executable, PACK, "--nodes", "n1,n2", "--plan", "--task", "prep:1",
                        "--task", "leg:unbindI:1:18", "--task", "leg:unbindA:1:8",
                        "--task", "leg:bound:1:6:npt.done"],
                       env=dict(os.environ, GROSCORE_PACK_TOPOLOGY=topo), capture_output=True,
                       text=True, cwd=tmp)
    check("--plan prints where each would start, the bound leg beside the preparation, runs nothing",
          r.returncode == 0 and "  prep r1: 1 rank(s), 4 thread(s) each: n1 GPU 0 x1" in r.stdout
          and "  leg bound r1 (beside the preparation): 6 rank(s), 4 thread(s) each:" in r.stdout
          and "  leg unbindI r1: 18 rank(s), 2 thread(s) each:" in r.stdout
          and "  leg unbindA r1: 8 rank(s), waits" in r.stdout
          and not os.path.exists(os.path.join(tmp, "fe_r1")), r.stdout)
    r = subprocess.run([sys.executable, PACK, "--nodes", "n1", "--task", "leg:x:1"],
                       env=dict(os.environ, GROSCORE_PACK_TOPOLOGY=topo), capture_output=True,
                       text=True, cwd=tmp)
    check("a malformed --task: exit 1, says so", r.returncode == 1 and "bad --task" in r.stderr,
          r.stderr)

print()
if failures:
    print("FAILED (%d):" % len(failures))
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("all fe_pack checks passed")
