#!/usr/bin/env python3
"""Free energy of one GroScore-FE leg from its replica-exchange lambda ladder.

    fe_analysis.py --dir fe_r1/unbindC --leg unbindC -T 310 --equil-ps 2000 \
                   --id 2KTF --repeat 1 --lambdas 0 0.491 1 --span 0.166 0.2 \
                   --out ../results_fe.d/2KTF_r1_unbindC.gs

--dir holds one directory per lambda state, s00, s01, ..., each with the dhdl.xvg
(or dhdl.xvg.gz) and hremd.log mdrun wrote there. Every dhdl.xvg must carry the
energy difference to EVERY state of the ladder (calc-lambda-neighbors = -1), which
is what MBAR uses. Writes two files:

  --out                 one row: the leg's free energy under MBAR (the headline),
                        the sum of neighbour BAR and TI, their standard errors, the
                        two halves of production estimated apart, the smallest
                        neighbour overlap and exchange acceptance, round trips
  <out minus .gs>_states.gs
                        one row per state: lambda, samples kept, statistical
                        inefficiency, free energy, <dH/dl>, overlap and acceptance
                        to the next state, and with --span the state's lambda
                        on the whole ramp (fe_protocol.py: a stage's ladder runs
                        its own lambda 0 -> 1 between two points of the ramp)

All free energies in kJ/mol. Exit 0 with the rows written; exit 1, with the reason
on stderr and nothing written, when the ladder is unusable (a state missing, a
dhdl.xvg without the energies of every state, no production samples).

WHAT EACH NUMBER ASSUMES.
  * Equilibration: the first --equil-ps of every state is dropped. Exchanges run
    from the start, so the drop is the same time in every state.
  * Correlation: each state is subsampled at its own statistical inefficiency of
    dH/dl, counted back from the end (estimators.subsample). Exchanges shorten the
    correlation; they do not remove it.
  * MBAR and BAR errors are asymptotic (Shirts & Chodera 2008, Bennett 1976) on the
    subsampled data. They cover the sampling noise of this one repeat. What a
    single run holds fixed (its equilibration, its seeding pull) shows only between
    repeats, which is why groscore_fe.py prefers the repeat-to-repeat interval
    when there are two or more.
  * HALVES_DIFFER: the two halves of production disagree by more than three
    combined standard errors. A ladder still drifting shows here first.
  * Overlap (ovl_next, ovl_min, LOW_OVERLAP): the neighbour elements of MBAR's
    overlap matrix over EVERY production sample of every state, not over the
    subsampled ones. The matrix weights each state by its sample count, and
    subsampling leaves a slowly decorrelating state few samples, so on the
    subsampled data such a state seemed hardly to overlap its neighbour although
    their energy distributions did (2KTF stage A, 2026-12-02: 0.018 subsampled,
    0.29 on all samples, exchange acceptance 0.58).
"""
import argparse
import gzip
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as est

R_GAS = 0.00831446261815324

LOW_OVERLAP = 0.03        # neighbour overlap below which BAR/MBAR are extrapolating
LOW_ACCEPT = 0.05         # neighbour exchange acceptance below which the ladder is not mixing

SUMMARY_FIELDS = ["ID", "repeat", "leg", "n_states", "n_samples", "complete",
                  "dG_mbar", "se_mbar", "dG_bar", "se_bar", "dG_ti", "se_ti",
                  "dG_half1", "se_half1", "dG_half2", "se_half2",
                  "ovl_min", "acc_min", "acc_mean", "round_trips", "g_max", "note"]


def die(msg):
    sys.stderr.write("fe_analysis: %s\n" % msg)
    sys.exit(1)


def open_text(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def read_dhdl(path):
    """(time, dhdl, dH (rows, K)) from a GROMACS dhdl.xvg written with
    calc-lambda-neighbors = -1. dhdl is the summed dH/dl of every lambda component
    printed; dH[:, k] is H_k - H_own for every state k, in kJ/mol."""
    legends = {}
    rows = []
    with open_text(path) as f:
        for line in f:
            if line.startswith("@"):
                m = re.match(r'@\s+s(\d+)\s+legend\s+"(.*)"', line)
                if m:
                    legends[int(m.group(1))] = m.group(2)
                continue
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line)
    if not rows:
        raise ValueError("%s has no data rows" % path)
    # A row cut by a killed writer is shorter than the rest; drop it (only the last
    # can be), never pad it.
    ncol = len(rows[0].split())
    if len(rows[-1].split()) != ncol:
        rows = rows[:-1]
    data = np.array([[float(x) for x in r.split()] for r in rows])
    dcols = [i for i, s in legends.items() if s.startswith("dH/d")]
    hcols = [i for i, s in sorted(legends.items()) if re.search(r"H \\xl\\f\{\} to", s)]
    if not dcols or not hcols:
        raise ValueError("%s carries no dH/dl or no foreign-state energies (legends: %s)"
                         % (path, "; ".join(legends[i] for i in sorted(legends))))
    t = data[:, 0]
    dhdl = data[:, [1 + i for i in dcols]].sum(1)
    dH = data[:, [1 + i for i in hcols]]
    return t, dhdl, dH


def repl_stats(logpath, K):
    """(acceptance per neighbour pair, round trips) from an mdrun -replex log.

    The acceptance is GROMACS's own end-of-run 'average probabilities'. Round trips
    are counted from the 'Repl ex' line written at every attempt, where 'a x b' is a
    swap of the configurations in states a and b: a configuration completes one
    round trip each time it reaches state K-1 and then state 0 again (or the
    reverse)."""
    acc = [float("nan")] * (K - 1)
    trips = 0
    try:
        with open(logpath, errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return acc, float("nan")
    conf = list(range(K))                 # conf[state] = configuration label
    last_end = [None] * K                 # last end (0 or K-1) each configuration touched
    last_end[0], last_end[K - 1] = 0, K - 1
    seen_ex = False
    for i, line in enumerate(lines):
        if line.startswith("Repl ex"):
            seen_ex = True
            toks = line.split()[2:]
            j = 0
            while j < len(toks):
                if j + 2 < len(toks) and toks[j + 1] == "x":
                    a, b = int(toks[j]), int(toks[j + 2])
                    conf[a], conf[b] = conf[b], conf[a]
                    j += 3
                else:
                    j += 1
            # Half a round trip each time a configuration arrives at the end it did
            # not touch last.
            for end in (0, K - 1):
                c = conf[end]
                if last_end[c] is not None and last_end[c] != end:
                    trips += 0.5
                last_end[c] = end
        if line.startswith("Repl  average probabilities"):
            vals = []
            for nxt in lines[i + 2:i + 3]:
                vals = [float(x) for x in re.findall(r"\d*\.\d+|\d+", nxt[len("Repl "):])]
            if len(vals) == K - 1:
                acc = vals
    return acc, (trips if seen_ex else float("nan"))


def ladder(dirpath):
    states = sorted(d for d in os.listdir(dirpath)
                    if re.match(r"^s\d+$", d) and os.path.isdir(os.path.join(dirpath, d)))
    return [os.path.join(dirpath, s) for s in states]


def dhdl_path(sdir):
    for n in ("dhdl.xvg", "dhdl.xvg.gz"):
        p = os.path.join(sdir, n)
        if os.path.isfile(p):
            return p
    return None


def estimate(series, beta, lams, cut):
    """MBAR, BAR and TI on the samples of each state with time >= cut[0] and < cut[1].
    series: per state (t, dhdl, dH). Returns a dict, or None without samples."""
    K = len(series)
    blocks, Nk, gs, dmean, dse, kept = [], [], [], [], [], []
    for (t, dhdl, dH) in series:
        sel = (t >= cut[0]) & (t < cut[1])
        if sel.sum() < 2:
            return None
        x = dhdl[sel]
        g = est.statistical_inefficiency(x, fast=False)
        idx = est.subsample(int(sel.sum()), g)
        blocks.append(beta * dH[sel][idx].T)          # (K, n_i)
        Nk.append(len(idx))
        gs.append(g)
        dmean.append(float(x.mean()))
        dse.append(float(x.std(ddof=1) * math.sqrt(g / len(x))) if len(x) > 1 else float("nan"))
        kept.append(int(sel.sum()))
    u = np.concatenate(blocks, axis=1)
    f, dF, W, O = est.mbar(u, Nk)
    off = np.concatenate([[0], np.cumsum(Nk)])
    bar, bvar = [], 0.0
    for i in range(K - 1):
        wf = u[i + 1, off[i]:off[i + 1]] - u[i, off[i]:off[i + 1]]
        wr = u[i, off[i + 1]:off[i + 2]] - u[i + 1, off[i + 1]:off[i + 2]]
        d, s = est.bar_pair(wf, wr)
        bar.append(d)
        bvar += s * s
    lam = np.asarray(lams)
    dm = np.asarray(dmean)
    ti = float(np.trapezoid(dm, lam)) if hasattr(np, "trapezoid") else float(np.trapz(dm, lam))
    wts = np.zeros(K)
    dl = np.diff(lam)
    wts[:-1] += 0.5 * dl
    wts[1:] += 0.5 * dl
    ti_se = float(math.sqrt(np.nansum((wts * np.asarray(dse)) ** 2)))
    return dict(f=f, dF=dF, O=O, Nk=Nk, g=gs, dmean=dmean, dse=dse, kept=kept,
                bar_steps=bar, bar=float(np.sum(bar)), bar_se=math.sqrt(bvar),
                ti=ti, ti_se=ti_se)


def neighbour_overlap(series, beta, cut):
    """[O(k, k+1)] of MBAR's overlap matrix over every sample of each state with time
    >= cut[0] and < cut[1], the smaller of the two elements where the counts differ
    (the module docstring, Overlap)."""
    blocks, Nk = [], []
    for (t, dhdl, dH) in series:
        sel = (t >= cut[0]) & (t < cut[1])
        blocks.append(beta * dH[sel].T)
        Nk.append(int(sel.sum()))
    _, _, _, O = est.mbar(np.concatenate(blocks, axis=1), Nk)
    return [float(min(O[i, i + 1], O[i + 1, i])) for i in range(len(series) - 1)]


def fmt(x, p=4):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "nan"
    if isinstance(x, (int, np.integer)):
        return "%d" % x
    return "%.*f" % (p, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--leg", required=True)
    ap.add_argument("-T", "--temp", type=float, default=310.0)
    ap.add_argument("--equil-ps", type=float, default=0.0)
    ap.add_argument("--prod-ps", type=float, default=None,
                    help="Production length the leg was run for; a shorter record is analysed "
                         "and marked INCOMPLETE.")
    ap.add_argument("--id", default=os.path.basename(os.path.abspath(".")))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lambdas", type=float, nargs="+", required=True,
                    help="The restraint-lambdas of the ladder, in state order.")
    ap.add_argument("--span", type=float, nargs=2, metavar=("FROM", "TO"), default=None,
                    help="The ramp lambdas this ladder's 0 and 1 stand for; adds a "
                         "lambda_ramp column to the states file.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    kT = R_GAS * a.temp
    beta = 1.0 / kT
    sdirs = ladder(a.dir)
    K = len(a.lambdas)
    if len(sdirs) != K:
        die("%s holds %d state directories and the ladder has %d lambdas"
            % (a.dir, len(sdirs), K))
    series = []
    for k, s in enumerate(sdirs):
        p = dhdl_path(s)
        if p is None:
            die("%s has no dhdl.xvg" % s)
        try:
            t, dhdl, dH = read_dhdl(p)
        except (OSError, ValueError) as e:
            die(str(e))
        if dH.shape[1] != K:
            die("%s carries energies for %d states, the ladder has %d (calc-lambda-neighbors "
                "must be -1)" % (p, dH.shape[1], K))
        own = float(np.abs(dH[:, k]).max())
        if own > 1e-3:
            die("%s: the energy difference to its own state %d is %.3g, not 0; the state "
                "directories are not in lambda order" % (p, k, own))
        series.append((t, dhdl, dH))
    tend = min(float(s[0][-1]) for s in series)
    if a.equil_ps >= tend:
        die("no production samples: the shortest state ends at %g ps, equilibration is %g ps"
            % (tend, a.equil_ps))
    dt = float(np.median(np.diff(series[0][0]))) if len(series[0][0]) > 1 else 0.0
    complete = 1
    if a.prod_ps is not None and tend + 0.5 * dt < a.equil_ps + a.prod_ps - dt:
        complete = 0

    full = estimate(series, beta, a.lambdas, (a.equil_ps, tend + 1.0))
    mid = a.equil_ps + 0.5 * (tend - a.equil_ps)
    h1 = estimate(series, beta, a.lambdas, (a.equil_ps, mid))
    h2 = estimate(series, beta, a.lambdas, (mid, tend + 1.0))
    if full is None:
        die("too few production samples per state")

    acc, trips = repl_stats(os.path.join(sdirs[0], "hremd.log"), K)
    acc_arr = np.array(acc, float)
    ovl_next = neighbour_overlap(series, beta, (a.equil_ps, tend + 1.0))

    dG = float(full["f"][-1] * kT)
    se = float(full["dF"][0, -1] * kT)
    bar = full["bar"] * kT
    bar_se = full["bar_se"] * kT

    def half(h):
        return (float(h["f"][-1] * kT), float(h["dF"][0, -1] * kT)) if h else (float("nan"),) * 2
    g1, s1 = half(h1)
    g2, s2 = half(h2)

    notes = []
    if not complete:
        notes.append("INCOMPLETE")
    if min(ovl_next) < LOW_OVERLAP:
        notes.append("LOW_OVERLAP")
    if np.isfinite(acc_arr).any() and np.nanmin(acc_arr) < LOW_ACCEPT:
        notes.append("LOW_ACCEPTANCE")
    if math.isfinite(g1) and math.isfinite(g2) and abs(g1 - g2) > 3.0 * math.hypot(s1, s2):
        notes.append("HALVES_DIFFER")
    if math.isfinite(bar) and abs(bar - dG) > 3.0 * math.hypot(se, bar_se) + 0.1:
        notes.append("BAR_MBAR_DIFFER")

    row = dict(ID=a.id, repeat=a.repeat, leg=a.leg, n_states=K,
               n_samples=int(sum(full["Nk"])), complete=complete,
               dG_mbar=dG, se_mbar=se, dG_bar=bar, se_bar=bar_se,
               dG_ti=full["ti"], se_ti=full["ti_se"],
               dG_half1=g1, se_half1=s1, dG_half2=g2, se_half2=s2,
               ovl_min=min(ovl_next), acc_min=float(np.nanmin(acc_arr)) if np.isfinite(acc_arr).any() else float("nan"),
               acc_mean=float(np.nanmean(acc_arr)) if np.isfinite(acc_arr).any() else float("nan"),
               round_trips=trips, g_max=float(max(full["g"])),
               note=",".join(notes) if notes else "-")

    out = a.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("# GroScore-FE leg estimate (kJ/mol), utils/fe_analysis.py; T = %g K, "
                "equilibration %g ps dropped, production to %g ps\n" % (a.temp, a.equil_ps, tend))
        f.write("# " + "  ".join(SUMMARY_FIELDS) + "\n")
        f.write("  ".join(fmt(row[k]) for k in SUMMARY_FIELDS) + "\n")
    os.replace(tmp, out)

    sout = re.sub(r"\.gs$", "", out) + "_states.gs"
    cols = ["k", "lambda", "n_prod", "n_kept", "g", "f_kJ", "se_kJ", "dhdl_mean", "dhdl_se",
            "ovl_next", "acc_next"]
    if a.span:
        cols.insert(2, "lambda_ramp")
    with open(sout + ".tmp", "w") as f:
        f.write("# GroScore-FE leg %s of %s, repeat %d: one row per lambda state\n"
                % (a.leg, a.id, a.repeat))
        if a.span:
            f.write("# lambda is the ladder's own (restraint-lambdas), lambda_ramp the same state on "
                    "the whole ramp, %g -> %g\n" % tuple(a.span))
        f.write("# " + "  ".join(cols) + "\n")
        for k in range(K):
            vals = [k, a.lambdas[k], full["kept"][k], full["Nk"][k], full["g"][k],
                    full["f"][k] * kT, full["dF"][0, k] * kT, full["dmean"][k], full["dse"][k],
                    ovl_next[k] if k < K - 1 else float("nan"),
                    acc[k] if k < K - 1 else float("nan")]
            if a.span:
                vals.insert(2, a.span[0] + a.lambdas[k] * (a.span[1] - a.span[0]))
            f.write("  ".join(fmt(v, 5 if cols[i].startswith("lambda") else 4)
                              for i, v in enumerate(vals)) + "\n")
    os.replace(sout + ".tmp", sout)

    print("%s %s r%d: dG %s %.2f +- %.2f (MBAR), %.2f +- %.2f (BAR), %.2f (TI) kJ/mol; "
          "halves %.2f / %.2f; min overlap %.3f, min acceptance %s; %s"
          % (a.id, a.leg, a.repeat, "", dG, se, bar, bar_se, full["ti"], g1, g2,
             min(ovl_next), fmt(row["acc_min"], 3), row["note"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
