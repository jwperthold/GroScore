#!/usr/bin/env python3
#
# check_entangledloops.py - stage-0 gate of job.run and job_fe.run on emin_vac.gro.
# Prints 1 when one protein's chain passes through a closed loop of the other,
# else 0. Prints 2 and exits 1 when the check cannot be made: a missing or
# unreadable frame, a side without CA atoms, any internal error. A missing frame
# used to give empty CA lists and the verdict 0, i.e. a pass.
#
# THE MEASURE. Each protein's CA trace is cut into fragments wherever two
# consecutive CA atoms are more than BOND_MAX apart (a chain end, a gap, the edge
# of the interface cutout). A loop is a stretch CA i .. CA j of one fragment, at
# least MIN_LOOP steps long, whose ends are within LOOP_CLOSE (its mouth) and no
# further apart than MOUTH_REACH times how far the stretch gets from CA i, closed
# by the bond j -> i. The second condition keeps an arc closed by a chord as long
# as the arc itself out of the count: a ring has a mouth small against its reach
# (0.25 to 0.4 on the structures here), a C or a hairpin does not. For every loop of either protein the Gauss linking
# number with every fragment of the other protein is summed, exactly for straight
# segments (the signed solid angle of each segment pair / 4 pi, Klenin and
# Langowski 2000, J Comput Chem 21:1015). A chain that runs through the loop and
# out well beyond it on both sides gives |G| close to 1, one that passes beside it
# close to 0, and one that stops in the loop's plane about 0.5. The verdict is 1
# when the largest |G| exceeds THRESHOLD; stderr names that loop and its value.
#
# WHY THESE NUMBERS (2026-12-21). Measured on the emin_vac.gro frames of 48
# structures of two run directories. A threading scores 0.82 to 1.05, a structure
# without one at most 0.27, so THRESHOLD sits between; every threading found is a
# loop of 24 to 154 CA steps with a mouth of 0.85 to 1.49 nm and a reach of 2.7 to
# 4.6 nm, the partner's chain straight through it.
#
# LOOP_CLOSE is a judgement, not a measurement: the mouth is what the threaded
# chain would have to pass to get out, and a CA-CA mouth of 1.0 nm admits nothing,
# 1.5 nm leaves about 0.5 nm of free space between the flanking side chains, and
# 1.8 nm or more a backbone can pass. It was raised from 0.9 to 1.5 nm (USER
# 2026-12-21) to refuse wide-mouthed rings as well: of 40 structures that had
# passed, none is flagged at 0.9 nm, three at 1.2 and seven at 1.5 (|G| 0.95-1.04,
# mouths 1.15-1.49 nm, rings of 24-118 steps), and beyond that the count keeps
# climbing (11 at 1.8 nm, 16 at 2.2, 20 at 2.6) because the closing chord is
# fictitious: a chain in a channel between two long arms counts as linked although
# it can slide out along the channel. MOUTH_REACH only removes arcs, not channels,
# so 1.5 nm is the end of what the mouth argument supports.
#
# WHAT IT REPLACED. Until 2026-12-21 this gate summed, segment by segment along a
# 5-20 CA thread of one protein whose ends were within 1 nm, the largest partial
# Gauss sum over any 5-20 CA thread of the other within 1 nm of its centre, and
# called a sum above 1 entangled. That is not the linking number of any two curves:
# pieces of different threads were added up. It scored 0.11-0.59 on the 40 clean
# structures, up to 1.58 on four in which no loop of either protein is threaded
# (0.04 to 0.15, and no more at a 1.5 nm closure), and
# missed a 30-step loop that an open chain of the partner runs through, 0.18 nm
# from its centre (1.05 here): the loop is longer than 20 CA steps, and the
# threading chain is no closed loop of its own.

import os, sys, argparse
import numpy as np

import pbc_tools as pbc

BOND_MAX = 0.45     # nm: consecutive CA atoms farther apart are not bonded
LOOP_CLOSE = 1.5    # nm: a loop's end CA atoms are within this (its mouth)
MOUTH_REACH = 0.5   # the mouth is at most this times the loop's reach from its end
MIN_LOOP = 10       # CA steps from one end of a loop to the other, at least
THRESHOLD = 0.6     # |G| above this: the other protein's chain runs through the loop
CHUNK = 256         # segments of one side per block of the segment-pair matrix

#------------------------------------------------------

parser = argparse.ArgumentParser(description="Check whether one protein's chain runs through a loop of the other.")
parser.add_argument('-f','--confile', type=str, default="conf.gro", required=True, help="GROMACS coordinate file.")
parser.add_argument('-m','--chainmap', type=str, required=True, help="Chain map file containing residue numbers for protein B.")
args=parser.parse_args()

def fail(msg):
  print("2")
  sys.stderr.write("check_entangledloops: ERROR - %s\n" % msg)
  sys.exit(1)

#------------------------------------------------------

def read_chain_map(filepath):
  """Read chain_map.gs file and return set of residue numbers belonging to protein B."""
  residues_b = set()
  if os.path.isfile(filepath):
    with open(filepath, "r") as f:
      for line in f:
        if not line.strip().startswith("#"):
          try:
            residues_b.add(int(line.strip()))
          except (ValueError, IndexError):
            pass
  return residues_b

residues_b = read_chain_map(args.chainmap)

#------------------------------------------------------

# Read coordinate file - only CAs of protein residues, fixed .gro columns by
# position (pbc_tools). The str.split() parse lost every atom numbered 10000 or
# more and read Ca2+ ions (residue CA, atom CA) as chain CAs (audit SH6).
if not os.path.isfile(args.confile):
  fail("coordinate file %s does not exist" % args.confile)
try:
  frame = pbc.read_gro(args.confile)
  ca = {"A": [], "B": []}
  num = {"A": [], "B": []}
  for s, e in pbc.residue_blocks(frame.head):
    names = [h[10:15].strip() for h in frame.head[s:e]]
    if not {"N", "CA", "C"} <= set(names):
      continue
    resnum = int(frame.head[s][0:5])
    side = "B" if resnum in residues_b else "A"
    ca[side].append(frame.xyz[s + names.index("CA")])
    num[side].append(resnum)
except (OSError, ValueError) as e:
  fail("cannot read %s: %s" % (args.confile, e))

xyz = {k: np.array(v, dtype=np.float64).reshape(-1, 3) for k, v in ca.items()}
if len(xyz["A"]) == 0 or len(xyz["B"]) == 0:
  fail("%s has %d receptor and %d ligand CA atoms (check chain_map.gs)"
       % (args.confile, len(xyz["A"]), len(xyz["B"])))

#------------------------------------------------------

def solid_angle(p1, p2, p3, p4):
  """Gauss linking of segment p1-p2 with segment p3-p4 (broadcast over leading
  axes): the signed solid angle / 4 pi, exact for straight segments (Klenin and
  Langowski 2000). 0 for touching or collinear segments."""
  r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2
  def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.0)
  n1 = unit(np.cross(r13, r14))
  n2 = unit(np.cross(r14, r24))
  n3 = unit(np.cross(r24, r23))
  n4 = unit(np.cross(r23, r13))
  dot = lambda a, b: np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
  om = np.arcsin(dot(n1, n2)) + np.arcsin(dot(n2, n3)) + np.arcsin(dot(n3, n4)) + np.arcsin(dot(n4, n1))
  sign = np.sign(np.sum(np.cross(p4 - p3, p2 - p1) * r13, axis=-1))
  return om * sign / (4.0 * np.pi)


def fragments(x):
  """[(start, end)] of the CA runs bonded throughout (end exclusive)."""
  if len(x) == 0:
    return []
  gaps = np.nonzero(np.linalg.norm(x[1:] - x[:-1], axis=1) > BOND_MAX)[0]
  starts = [0] + [int(g) + 1 for g in gaps]
  ends = [int(g) + 1 for g in gaps] + [len(x)]
  return list(zip(starts, ends))


def bonds(x, frags):
  """CA index k of every bond k -> k+1 inside a fragment."""
  return np.array([k for s, e in frags for k in range(s, e - 1)], dtype=int)


def loops_threaded(x, frags, bond_idx, bond_sum, ox, obonds):
  """(|G|, G, i, j, mouth, reach) of the loop of x most threaded by the other side,
  or None; mouth is d(i, j) and reach how far the loop gets from its end i.
  bond_sum[b]: linking of bond bond_idx[b] with every bond of the other side."""
  per_bond = np.zeros(len(x))
  per_bond[bond_idx] = bond_sum
  op, oq = ox[obonds], ox[obonds + 1]
  best = None
  for s, e in frags:
    n = e - s
    if n <= MIN_LOOP:
      continue
    seg = x[s:e]
    d = np.linalg.norm(seg[:, None, :] - seg[None, :, :], axis=2)
    # reach[i, j]: how far the stretch i .. j gets from its own end i. A loop whose
    # mouth is wide against its reach is an arc closed by a chord, not a ring.
    reach = np.maximum.accumulate(d, axis=1)
    ii, jj = np.nonzero(np.triu((d < LOOP_CLOSE) & (d <= MOUTH_REACH * reach), k=MIN_LOOP))
    if len(ii) == 0:
      continue
    cum = np.concatenate([[0.0], np.cumsum(per_bond[s:e - 1])])
    g = cum[jj] - cum[ii]                       # the loop's bonds i .. j-1
    for c in range(0, len(ii), CHUNK):          # and its closing bond j -> i
      a, b = seg[jj[c:c + CHUNK]][:, None, :], seg[ii[c:c + CHUNK]][:, None, :]
      g[c:c + CHUNK] += solid_angle(a, b, op[None, :, :], oq[None, :, :]).sum(axis=1)
    k = int(np.argmax(np.abs(g)))
    if best is None or abs(g[k]) > best[0]:
      best = (abs(g[k]), g[k], s + int(ii[k]), s + int(jj[k]), d[ii[k], jj[k]], reach[ii[k], jj[k]])
  return best


def entanglement():
  """(verdict, report) for the largest |G| of any loop of either side."""
  fa, fb = fragments(xyz["A"]), fragments(xyz["B"])
  ba, bb = bonds(xyz["A"], fa), bonds(xyz["B"], fb)
  if len(ba) == 0 or len(bb) == 0:
    return "0", "no bonded CA pair on one side"
  pa, qa, pb, qb = xyz["A"][ba], xyz["A"][ba + 1], xyz["B"][bb], xyz["B"][bb + 1]
  sum_a, sum_b = np.zeros(len(ba)), np.zeros(len(bb))
  for c in range(0, len(ba), CHUNK):
    w = solid_angle(pa[c:c + CHUNK, None, :], qa[c:c + CHUNK, None, :], pb[None, :, :], qb[None, :, :])
    sum_a[c:c + CHUNK] = w.sum(axis=1)
    sum_b += w.sum(axis=0)
  found = []
  for side, other, frags, bidx, bsum, obidx in (("A", "B", fa, ba, sum_a, bb), ("B", "A", fb, bb, sum_b, ba)):
    hit = loops_threaded(xyz[side], frags, bidx, bsum, xyz[other], obidx)
    if hit:
      found.append((hit[0], hit[1], side, other, num[side][hit[2]], num[side][hit[3]], hit[3] - hit[2], hit[4], hit[5]))
  if not found:
    return "0", ("no closed loop (%d or more CA steps, mouth under %.1f nm and at most "
                 "%.2f of the loop's reach)" % (MIN_LOOP, LOOP_CLOSE, MOUTH_REACH))
  a, g, side, other, r1, r2, steps, mouth, reach = max(found)
  verdict = "1" if a > THRESHOLD else "0"
  return verdict, ("largest linking %.2f (G %+.2f): loop of %s, residues %d-%d (%d CA steps, "
                   "mouth %.2f nm, reach %.2f nm), with the chain of %s; entangled above %.2f"
                   % (a, g, side, r1, r2, steps, mouth, reach, other, THRESHOLD))

try:
  verdict, report = entanglement()
except Exception as e:        # an internal error must never read as a verdict
  fail("%s: %s" % (type(e).__name__, e))
sys.stderr.write("check_entangledloops: %s\n" % report)
print(verdict)
