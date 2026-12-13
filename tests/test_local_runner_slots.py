#!/usr/bin/env python3
"""utils/local_runner.py runs multi-slot jobs (GroScore-FE's replica-exchange legs).

A leg is one MPI job with a rank per lambda state, so it is as much load as that
many single-rank jobs and counts as that many slots ("slots": n). Pinned, with the
real runner on job lists of jobs that record when they start and end:

  [1] the pool is never over-committed: with 4 slots, a 3-slot job never runs
      beside two single jobs, and every job runs.
  [2] a job larger than the pool runs ALONE, once nothing else runs, and does not
      deadlock the queue.
  [3] "gpu_all" hands the job every GPU of the run (GROSCORE_GPU_IDS) and its grant
      of CPU threads (GROSCORE_JOB_THREADS); an ordinary job gets neither.
  [4] launch_local sizes the pool by the jobs' slots, not their number: one 5-slot
      job on 1 GPU x 8 is a pool of 5, not of 1.
  [5] the CPU-thread budget of the legs: a leg alone gets up to 4 threads per rank
      of the free threads, less one per rank of the jobs ready beside it that fit
      the slots left over, rounded down to whole threads per rank (what job_fe.run
      uses), the rest left free; a leg waits for one free thread per rank while
      anything runs, and one with more ranks than threads runs alone,
      oversubscribing.
  [6] groscore_fe.py --threads-per-job N ("ntomp_max": N in the job file) caps the
      grant at N per rank, and every job is told the cap (GROSCORE_MAX_NTOMP);
      launch_local writes it into the job file, 4 when not given.

Run:  python3 tests/test_local_runner_slots.py
"""
import json, os, shutil, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO, "utils", "local_runner.py")
sys.path.insert(0, os.path.join(REPO, "utils"))
failures = []


def check(name, ok, detail=""):
    print("  %-70s %s%s" % (name, "PASS" if ok else "FAIL", "" if ok else "  " + str(detail)[:300]))
    if not ok:
        failures.append(name)


JOB = """#!/bin/bash
echo "start $1 $(date +%s.%N)" >> ../events.txt
echo "env $1 ${GROSCORE_GPU_IDS:-none} ${GROSCORE_JOB_THREADS:-none} ${GROSCORE_MAX_NTOMP:-none}" >> ../events.txt
sleep $2
echo "end $1 $(date +%s.%N)" >> ../events.txt
"""


def run_jobs(run, jobs, slots, ngpus=1, threads=1, cpus=64, ntomp_max=None):
    os.makedirs(run)
    os.makedirs(os.path.join(run, "S"))
    with open(os.path.join(run, "S", "job.sh"), "w") as f:
        f.write(JOB)
    os.chmod(os.path.join(run, "S", "job.sh"), 0o755)
    spec = {"ngpus": ngpus, "slots": slots, "threads": threads, "cpu_threads": cpus,
            "jobs": [dict({"dir": "S", "argv": ["./job.sh", j["name"], str(j.get("t", 0.4))],
                           "log": "job_local.out"}, **{k: v for k, v in j.items() if k != "t"})
                     for j in jobs]}
    if ntomp_max is not None:
        spec["ntomp_max"] = ntomp_max
    with open(os.path.join(run, "local_jobs.json"), "w") as f:
        json.dump(spec, f)
    p = subprocess.run([sys.executable, RUNNER, os.path.join(run, "local_jobs.json")], cwd=run,
                       capture_output=True, text=True, timeout=300)
    ev = [l.split() for l in open(os.path.join(run, "events.txt"))] \
        if os.path.isfile(os.path.join(run, "events.txt")) else []
    return p, ev


def intervals(ev):
    st = {e[1]: float(e[2]) for e in ev if e[0] == "start"}
    en = {e[1]: float(e[2]) for e in ev if e[0] == "end"}
    return {n: (st[n], en[n]) for n in st if n in en}


def peak_load(iv, weight):
    """The largest sum of weights running at one instant."""
    pts = sorted([(a, 1, n) for n, (a, b) in iv.items()] + [(b, -1, n) for n, (a, b) in iv.items()],
                 key=lambda x: (x[0], x[1]))
    load = peak = 0
    for t, d, n in pts:
        load += d * weight[n]
        peak = max(peak, load)
    return peak


work = tempfile.mkdtemp(prefix="local_runner_slots_")
try:
    print("\n[1] the pool is never over-committed")
    jobs = [{"name": "a1"}, {"name": "big", "slots": 3, "t": 0.8}, {"name": "a2"},
            {"name": "a3"}, {"name": "a4"}]
    p, ev = run_jobs(os.path.join(work, "one"), jobs, slots=4)
    iv = intervals(ev)
    w = {j["name"]: j.get("slots", 1) for j in jobs}
    check("every job ran", set(iv) == set(w), sorted(iv))
    check("  the runner exited 0", p.returncode == 0, p.stderr[-300:])
    check("  at most 4 slots in use at any instant (peak %s)" % peak_load(iv, w),
          peak_load(iv, w) <= 4, iv)

    print("\n[2] a job larger than the pool runs alone")
    jobs = [{"name": "s1"}, {"name": "huge", "slots": 42, "t": 0.6}, {"name": "s2"}, {"name": "s3"}]
    p, ev = run_jobs(os.path.join(work, "two"), jobs, slots=2)
    iv = intervals(ev)
    check("every job ran, none skipped", set(iv) == {"s1", "huge", "s2", "s3"}, sorted(iv))
    a, b = iv.get("huge", (0, 0))
    overlap = [n for n, (x, y) in iv.items() if n != "huge" and x < b and y > a]
    check("  nothing ran beside it", not overlap, overlap)

    print("\n[3] gpu_all")
    jobs = [{"name": "leg", "slots": 2, "gpu_all": True}, {"name": "plain"}]
    p, ev = run_jobs(os.path.join(work, "three"), jobs, slots=4, ngpus=3, threads=2)
    env = {e[1]: e[2:4] for e in ev if e[0] == "env"}
    check("the gpu_all job sees GPUs 0,1,2 and is granted 8 CPU threads (4 per rank)",
          env.get("leg") == ["0,1,2", "8"], env)
    check("  an ordinary job sees neither", env.get("plain") == ["none", "none"], env)

    print("\n[4] launch_local sizes the pool by slots")
    import local_runner as LR
    run = os.path.join(work, "four")
    os.makedirs(os.path.join(run, "S"))
    started = []
    real_popen = subprocess.Popen

    class FakePopen(object):
        def __init__(self, *a, **k):
            started.append(a)
            self.pid = 0
    LR.subprocess.Popen = FakePopen
    real_gpus = LR.detected_gpus
    LR.detected_gpus = lambda: None
    try:
        LR.launch_local([{"name": "leg", "dir": "S", "argv": ["true"], "slots": 5}], 1, 8, 1,
                        rundir=run)
    finally:
        LR.subprocess.Popen = real_popen
        LR.detected_gpus = real_gpus
    spec = json.load(open(os.path.join(run, "local_jobs.json")))
    check("one 5-slot job gets a pool of 5 (was min(8, number of jobs) = 1)",
          spec["slots"] == 5, spec["slots"])

    print("\n[5] the CPU-thread budget of the legs")

    def grants(ev):
        return {e[1]: e[3] for e in ev if e[0] == "env"}

    def overlap(iv, a, b):
        return iv[a][0] < iv[b][1] and iv[b][0] < iv[a][1]

    p, ev = run_jobs(os.path.join(work, "five_a"), [{"name": "leg6", "slots": 6, "gpu_all": True}],
                     slots=8, cpus=24)
    check("a 6-rank leg alone on 24 threads is granted 24 (4 per rank)",
          grants(ev).get("leg6") == "24", grants(ev))
    p, ev = run_jobs(os.path.join(work, "five_b"), [{"name": "leg3", "slots": 3, "gpu_all": True}],
                     slots=8, cpus=24)
    check("  a 3-rank leg alone is granted 12, the cap of 4 per rank",
          grants(ev).get("leg3") == "12", grants(ev))
    p, ev = run_jobs(os.path.join(work, "five_c"),
                     [{"name": "legA", "slots": 3, "gpu_all": True, "t": 0.8},
                      {"name": "legB", "slots": 5, "gpu_all": True, "t": 0.8}], slots=8, cpus=12)
    iv = intervals(ev)
    check("legs of 3 and 5 ranks on 12 threads: the first keeps 5 for the second and "
          "is granted the 6 its 3 ranks use of 7 (6, 5)",
          grants(ev) == {"legA": "6", "legB": "5"}, grants(ev))
    check("  and they run side by side", set(iv) == {"legA", "legB"} and overlap(iv, "legA", "legB"), iv)
    p, ev = run_jobs(os.path.join(work, "five_d"),
                     [{"name": "legA", "slots": 4, "gpu_all": True, "t": 0.8},
                      {"name": "legB", "slots": 4, "gpu_all": True, "t": 0.4}], slots=8, cpus=6)
    iv = intervals(ev)
    check("two 4-rank legs on 6 threads: the second waits for 4 free threads (4, then "
          "the 4 its ranks use of 6)",
          grants(ev) == {"legA": "4", "legB": "4"}, grants(ev))
    check("  so they never overlap", set(iv) == {"legA", "legB"} and not overlap(iv, "legA", "legB"), iv)
    p, ev = run_jobs(os.path.join(work, "five_e"),
                     [{"name": "p1", "t": 0.6}, {"name": "big", "slots": 6, "gpu_all": True},
                      {"name": "p2", "t": 0.6}], slots=8, cpus=4)
    iv = intervals(ev)
    check("a 6-rank leg on 4 threads runs alone, granted all 4 (oversubscribed)",
          grants(ev).get("big") == "4" and set(iv) == {"p1", "big", "p2"}
          and not overlap(iv, "big", "p1") and not overlap(iv, "big", "p2"), (grants(ev), iv))
    check("  the runner exited 0", p.returncode == 0, p.stderr[-300:])
    # 12 threads: the 4-rank leg would be granted 11 less the 1 of the single job
    # ready beside it, of which its ranks use 8 (2 each). Counting all 11 left 1
    # free once the single job ended, and the 3-rank leg waited for the first leg
    # to end; counting 8 leaves 4, and it starts beside it.
    p, ev = run_jobs(os.path.join(work, "five_f"),
                     [{"name": "legA", "slots": 4, "gpu_all": True, "t": 1.5},
                      {"name": "single", "t": 0.1},
                      {"name": "legB", "slots": 3, "gpu_all": True, "deps": ["single"]}],
                     slots=16, cpus=12)
    iv = intervals(ev)
    check("a 4-rank leg with a grant of 11 is granted the 8 it uses (2 per rank)",
          grants(ev).get("legA") == "8", grants(ev))
    check("  so a 3-rank leg ready later starts beside it, on 3 of the 4 left",
          grants(ev).get("legB") == "3" and set(iv) >= {"legA", "legB"}
          and overlap(iv, "legA", "legB"), (grants(ev), iv))

    print("\n[6] --threads-per-job caps the threads per rank")

    def caps(ev):
        return {e[1]: e[4] for e in ev if e[0] == "env"}

    p, ev = run_jobs(os.path.join(work, "six_a"),
                     [{"name": "leg6", "slots": 6, "gpu_all": True}, {"name": "single"}],
                     slots=8, cpus=24, ntomp_max=1)
    check("a 6-rank leg on 24 threads with ntomp_max 1 is granted 6 (1 per rank)",
          grants(ev).get("leg6") == "6", grants(ev))
    check("  and the leg and a single job both get GROSCORE_MAX_NTOMP=1",
          caps(ev) == {"leg6": "1", "single": "1"}, caps(ev))
    p, ev = run_jobs(os.path.join(work, "six_b"), [{"name": "leg6", "slots": 6, "gpu_all": True}],
                     slots=8, cpus=24, ntomp_max=2)
    check("  with ntomp_max 2 it is granted 12 (2 per rank)",
          grants(ev).get("leg6") == "12", grants(ev))
    p, ev = run_jobs(os.path.join(work, "six_c"), [{"name": "leg6", "slots": 6, "gpu_all": True}],
                     slots=8, cpus=24, ntomp_max=9)
    check("  ntomp_max above 4 is held at 4 (granted 24, told 4)",
          grants(ev).get("leg6") == "24" and caps(ev).get("leg6") == "4", (grants(ev), caps(ev)))
    p, ev = run_jobs(os.path.join(work, "six_d"), [{"name": "leg6", "slots": 6, "gpu_all": True}],
                     slots=8, cpus=24)
    check("  a job file without ntomp_max (an older one) caps at 4",
          grants(ev).get("leg6") == "24" and caps(ev).get("leg6") == "4", (grants(ev), caps(ev)))
    for given, want in ((None, 4), (2, 2)):
        run = os.path.join(work, "six_launch_%s" % given)
        os.makedirs(run)
        LR.subprocess.Popen = lambda *a, **k: type("P", (), {"pid": 0})()
        LR.detected_gpus = lambda: 1
        try:
            kw = {} if given is None else {"ntomp_max": given}
            LR.launch_local([{"name": "leg", "dir": "S", "argv": ["true"], "slots": 5,
                              "gpu_all": True}], 1, 8, 1, rundir=run, **kw)
        finally:
            LR.subprocess.Popen = real_popen
            LR.detected_gpus = real_gpus
        spec = json.load(open(os.path.join(run, "local_jobs.json")))
        check("launch_local with ntomp_max %s writes ntomp_max %d" % (given, want),
              spec.get("ntomp_max") == want, spec.get("ntomp_max"))
finally:
    shutil.rmtree(work, ignore_errors=True)

print()
if failures:
    print("FAILED (%d):" % len(failures))
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("all local runner slot checks passed")
