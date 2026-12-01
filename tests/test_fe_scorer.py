#!/usr/bin/env python3
"""groscore_fe.py's scoring of fe-2.0 leg results, end to end.

A run directory with leg results written in fe_analysis.py's layout and a
struct_map.gs (so groscore_fe.py only scores) must give, in scores_fe.gs:

  [1] THE CYCLE: dGbind = -(dG_intro + dG_unbind + dG_release), dG_unbind the sum of
      the nine stage ladders, per repeat and averaged, under MBAR (dGbind) and BAR
      (dGbind_bar), pKD = -dG / (RT ln 10); every stage is reported.
  [2] THE INTERVAL: with two or more repeats the 95 % t-interval of the repeats
      (never narrower than their own errors allow); with one, 1.96 times the legs'
      MBAR errors in quadrature, every stage's among them.
  [3] THE NOTES: every leg's note reaches the structure's Note (a stage's prefixed
      with its letter), RELEASE_GAP when the release gap is inside rvdw,
      REPEATS_DISAGREE when the repeats scatter more than their errors allow; a
      structure without results is PENDING, one with a failed setup shows its
      status, and an unfinished repeat (a stage missing) is not scored.
  [4] scores_fe_repeats.gs has one row per scored repeat.

Run:  python3 tests/test_fe_scorer.py
"""
import math, os, shutil, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "utils"))
import fe_protocol as P

failures = []


def check(name, ok, detail=""):
    print("  %-72s %s" % (name, "pass" if ok else "FAIL  %s" % str(detail)[:300]))
    if not ok:
        failures.append(name)


FIELDS = ["ID", "repeat", "leg", "n_states", "n_samples", "complete", "dG_mbar", "se_mbar",
          "dG_bar", "se_bar", "dG_ti", "se_ti", "dG_half1", "se_half1", "dG_half2", "se_half2",
          "ovl_min", "acc_min", "acc_mean", "round_trips", "g_max", "note"]
STAGES = [l["name"] for l in P.stage_legs()]
# A repeat's nine stage values (kJ/mol) and errors, summing to 80.0 and 0.9 in quadrature.
STAGE_DG = [6.0, 3.0, 2.0, 4.0, 5.0, 6.0, 10.0, 12.0, 32.0]
STAGE_SE = [0.3] * 9


def leg(d, sid, r, l, dg, se, dgb=None, note="-", ovl=0.2, acc=0.4):
    row = dict(ID=sid, repeat=r, leg=l, n_states=6, n_samples=1000,
               complete=1, dG_mbar=dg, se_mbar=se, dG_bar=dg if dgb is None else dgb,
               se_bar=se, dG_ti=dg, se_ti=se, dG_half1=dg, se_half1=se, dG_half2=dg,
               se_half2=se, ovl_min=ovl, acc_min=acc, acc_mean=acc, round_trips=3, g_max=4,
               note=note)
    with open(os.path.join(d, "results_fe.d", "%s_r%d_%s.gs" % (sid, r, l)), "w") as f:
        f.write("# GroScore-FE leg estimate (kJ/mol)\n# " + "  ".join(FIELDS) + "\n")
        f.write("  ".join(str(row[k]) for k in FIELDS) + "\n")


def repeat(d, sid, r, intro, intro_se, shift=0.0, bar_off=0.0, notes=None, skip=()):
    """Every leg of one repeat: the bound leg at intro, the stages at STAGE_DG with
    `shift` added to stage I, stage I's BAR value bar_off off its MBAR one; notes
    {leg: note}; legs in skip are left out."""
    notes = notes or {}
    if "bound" not in skip:
        leg(d, sid, r, "bound", intro, intro_se, note=notes.get("bound", "-"))
    for k, l in enumerate(STAGES):
        if l in skip:
            continue
        v = STAGE_DG[k] + (shift if l == "unbindI" else 0.0)
        leg(d, sid, r, l, v, STAGE_SE[k], dgb=v + (bar_off if l == "unbindI" else 0.0),
            note=notes.get(l, "-"))


def main():
    d = tempfile.mkdtemp(prefix="fe_scorer_")
    try:
        os.makedirs(os.path.join(d, "results_fe.d"))
        os.makedirs(os.path.join(d, "results_analytical.d"))
        ids = ["A", "B", "C", "D", "E", "F"]
        with open(os.path.join(d, "sp.gs"), "w") as f:
            f.write("# Structure_ID Chains\n" + "".join("%s B\n" % s for s in ids))
        with open(os.path.join(d, "struct_map.gs"), "w") as f:
            f.write("# Array_Index Structure_ID\n" + "".join("%d %s\n" % (i, s) for i, s in enumerate(ids)))
        with open(os.path.join(d, "results_0.gs"), "w") as f:
            f.write("A OK\nB OK\nC OK\nD SETUP_RUNNING\nD LIGAND_FAIL\nE OK\nF OK\n")
        with open(os.path.join(d, "run_config.gs"), "w") as f:
            f.write("numruns\t2\nprotocol_id\t%s\nforcefield\tamber19sb_opc3\ntemp\t310\n" % P.PROTOCOL_ID)
        for sid, rel, gap in (("A", -35.0, 1.36), ("B", -30.0, 0.85), ("D", -30.0, 1.4),
                              ("E", -32.0, 1.4), ("F", -33.0, 1.5)):
            with open(os.path.join(d, "results_analytical.d", "%s.gs" % sid), "w") as f:
                f.write("%s %g %g\n" % (sid, rel, gap))
        # A: two repeats, close together
        repeat(d, "A", 1, 10.0, 0.5, bar_off=-1.0)
        repeat(d, "A", 2, 11.0, 0.5, shift=2.0, bar_off=-1.0, notes={"unbindI": "LOW_ACCEPTANCE"})
        # B: one repeat, release gap inside rvdw (1.0 nm under amber19sb)
        repeat(d, "B", 1, 9.0, 0.3, shift=-10.0, notes={"bound": "HALVES_DIFFER"})
        # C: nothing; D: setup failed; E: its repeat lacks stage I
        repeat(d, "E", 1, 9.0, 0.3, skip=("unbindI",))
        # F: two repeats far apart for their errors
        repeat(d, "F", 1, 10.0, 0.2, shift=-20.0)
        repeat(d, "F", 2, 10.0, 0.2, shift=-5.0)
        r = subprocess.run([sys.executable, os.path.join(REPO, "groscore_fe.py")], cwd=d,
                           capture_output=True, text=True, timeout=300)
        check("groscore_fe.py scores and exits 0", r.returncode == 0, r.stdout[-400:] + r.stderr[-400:])
        rows = {}
        head = None
        for line in open(os.path.join(d, "scores_fe.gs")):
            if line.startswith("# Structure_ID"):
                head = line[1:].split()
            elif not line.startswith("#") and line.strip():
                f = line.split()
                rows[f[0]] = dict(zip(head, f))
        check("one row per structure, in sp.gs order", list(rows) == ids, list(rows))
        RT = P.R_GAS * 310.0

        print("\n[1] the cycle")
        a = rows["A"]
        U = sum(STAGE_DG)
        g1, g2 = -(10 + U - 35), -(11 + U + 2 - 35)
        check("A dGbind = mean of -(intro + sum of stages + release) = %.2f" % ((g1 + g2) / 2),
              abs(float(a["dGbind"]) - (g1 + g2) / 2) < 0.006, a["dGbind"])
        check("  and dGbind_bar from the BAR values = %.2f" % ((g1 + g2) / 2 + 1.0),
              abs(float(a["dGbind_bar"]) - ((g1 + g2) / 2 + 1.0)) < 0.006, a["dGbind_bar"])
        check("  pKD = -dG / (RT ln 10)",
              abs(float(a["pKD"]) + float(a["dGbind"]) / (RT * math.log(10))) < 0.006, a["pKD"])
        check("  dG_intro, dG_unbind and the release are reported",
              a["dG_intro"] == "10.50" and a["dG_unbind"] == "%.2f" % (U + 1.0)
              and a["dG_release"] == "-35.00" and a["Repeats"] == "2", a)
        check("  dG_unbind's error is the stages' in quadrature (%.2f)" % math.sqrt(9 * 0.3 ** 2),
              a["dG_unbind_se"] == "%.2f" % math.sqrt(9 * 0.3 ** 2), a["dG_unbind_se"])
        want = ["%.2f" % (v + (1.0 if l == "unbindI" else 0.0)) for l, v in zip(STAGES, STAGE_DG)]
        check("  and every stage, averaged over the repeats",
              [a.get("dG_" + l) for l in STAGES] == want, [a.get("dG_" + l) for l in STAGES])

        print("\n[2] the interval")
        from scipy.stats import t
        sd = abs(g1 - g2) / math.sqrt(2)
        want = t.ppf(0.975, 1) * sd / math.sqrt(2)
        se_rep = math.sqrt(0.5 ** 2 + 9 * 0.3 ** 2)
        floor = 1.96 * math.sqrt(2 * se_rep ** 2) / 2
        check("A (2 repeats): t-interval of the repeats, %.2f" % max(want, floor),
              abs(float(a["dGbind_CI"]) - max(want, floor)) < 0.006, a["dGbind_CI"])
        b = rows["B"]
        wb = 1.96 * math.sqrt(0.3 ** 2 + 9 * 0.3 ** 2)
        check("B (1 repeat): 1.96 x every leg's error in quadrature, %.2f" % wb,
              abs(float(b["dGbind_CI"]) - wb) < 0.006, b["dGbind_CI"])

        print("\n[3] the notes")
        check("A carries stage I's LOW_ACCEPTANCE as I:LOW_ACCEPTANCE",
              "I:LOW_ACCEPTANCE" in a["Note"].split(","), a["Note"])
        check("B carries the bound leg's HALVES_DIFFER unprefixed, and RELEASE_GAP (0.85 nm "
              "inside rvdw 1.0)", "HALVES_DIFFER" in b["Note"].split(",")
              and "RELEASE_GAP" in b["Note"], b["Note"])
        check("  A, whose gap is 1.36 nm, carries no RELEASE_GAP", "RELEASE_GAP" not in a["Note"], a["Note"])
        check("C (no results) is PENDING", rows["C"]["Note"] == "PENDING" and rows["C"]["dGbind"] == "nan",
              rows["C"])
        check("D shows its last stage-0 status, LIGAND_FAIL", rows["D"]["Note"] == "LIGAND_FAIL", rows["D"])
        check("E (its repeat lacks stage I) is not scored", rows["E"]["dGbind"] == "nan", rows["E"])
        check("F (repeats 15 kJ/mol apart at se 1.0) carries REPEATS_DISAGREE",
              "REPEATS_DISAGREE" in rows["F"]["Note"], rows["F"]["Note"])
        check("  A (3 apart at se 1.0) does not", "REPEATS_DISAGREE" not in a["Note"], a["Note"])

        print("\n[4] scores_fe_repeats.gs")
        reps = [l.split() for l in open(os.path.join(d, "scores_fe_repeats.gs"))
                if l.strip() and not l.startswith("#")]
        check("one row per scored repeat (A 2, B 1, F 2)",
              sorted((x[0], x[1]) for x in reps) == [("A", "1"), ("A", "2"), ("B", "1"), ("F", "1"), ("F", "2")],
              reps)
        check("  each with every stage", all(len(x) == 12 + len(STAGES) for x in reps),
              [len(x) for x in reps])
        a2 = [x for x in reps if x[:2] == ["A", "2"]][0]
        check("  A's second repeat: dGbind %.2f, stage I %.2f" % (g2, STAGE_DG[-1] + 2.0),
              a2[2] == "%.2f" % g2 and a2[-1] == "%.2f" % (STAGE_DG[-1] + 2.0), a2)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print()
    if failures:
        print("FAILED (%d):" % len(failures))
        for f in failures:
            print("  -", f)
        return 1
    print("all scorer checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
