"""
Greedy constructive algorithm (+ Trim) for the machine ON/OFF scheduling problem.

Usage:
    python Greedy.py <instance.dat> [<output.sol>]

Candidates: a segment [s, e] of OFF periods that we turn ON. It merges with the
ON runs right before s and right after e; the merged run must have length in [L, U].
This covers: opening a new run, extending a run, joining two runs.

Greedy cost (minimized), with R = T - profit the profit still needed:
    q(s, e) = E(s, e) / min(P(s, e), R)
Segments with P(s, e) = 0 are never candidates.

Trim (after profit >= T): while possible, turn OFF the part with the largest
energy among: a whole run, or k periods at the left / right end of a run
(the run keeps length >= L), as long as profit stays >= T.

The same construction is used by GRASP (GRASP.py), which only changes how the
candidate is chosen (random element of the RCL instead of the minimum).
"""

import argparse
import re
from math import inf
from time import perf_counter

import numpy as np


# ---------------------------------------------------------------------------
# Instance and solutions
# ---------------------------------------------------------------------------
def read_instance(path):
    """Reads a .dat file. P and E are 0-based lists (P[i - 1] is the profit of period i)."""
    text = open(path, encoding="utf-8").read()

    def scalar(name):
        return int(re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", text).group(1))

    def vector(name):
        body = re.search(rf"\b{name}\s*=\s*\[(.*?)\]\s*;", text, re.S).group(1)
        return [int(v) for v in re.findall(r"-?\d+", body)]

    inst = {
        "N": scalar("N"),
        "L": scalar("L"),
        "U": scalar("U"),
        "T": scalar("T"),
        "P": vector("P"),
        "E": vector("E"),
    }
    if len(inst["P"]) != inst["N"] or len(inst["E"]) != inst["N"]:
        raise ValueError("P and E must have N values")
    return prepare(inst)


def prepare(inst):
    """Adds prefix sums: profit of periods s..e = cP[e] - cP[s - 1] (same for energy)."""
    N = inst["N"]
    cP = [0] * (N + 1)
    cE = [0] * (N + 1)
    for i in range(1, N + 1):
        cP[i] = cP[i - 1] + inst["P"][i - 1]
        cE[i] = cE[i - 1] + inst["E"][i - 1]
    inst["cP"] = cP
    inst["cE"] = cE
    return inst


def seg_profit(inst, s, e):
    return inst["cP"][e] - inst["cP"][s - 1]


def seg_energy(inst, s, e):
    return inst["cE"][e] - inst["cE"][s - 1]


def total_profit(inst, S):
    return sum(seg_profit(inst, a, b) for a, b in S)


def total_energy(inst, S):
    return sum(seg_energy(inst, a, b) for a, b in S)


def is_feasible(inst, S):
    """Run lengths in [L, U], at least one OFF period between runs, profit >= T."""
    runs = sorted(S)
    for k, (a, b) in enumerate(runs):
        if a < 1 or b > inst["N"] or not inst["L"] <= b - a + 1 <= inst["U"]:
            return False
        if k > 0 and a < runs[k - 1][1] + 2:
            return False
    return total_profit(inst, runs) >= inst["T"]


def runs_of(x, N):
    """Maximal ON runs of x[1..N], as a sorted list of (a, b)."""
    runs = []
    i = 1
    while i <= N:
        if x[i]:
            a = i
            while i + 1 <= N and x[i + 1]:
                i += 1
            runs.append((a, i))
        i += 1
    return runs


def write_solution(path, S):
    with open(path, "w", encoding="utf-8") as f:
        for a, b in sorted(S):
            f.write(f"{a} {b}\n")


# ---------------------------------------------------------------------------
# Candidates
# Every segment [s, e] with length 1..U has an index i = (s - 1) * U + (e - s).
# Its profit, energy and E/P are computed once (numpy); a boolean mask `valid`
# says which segments are candidates in the current state x.
# ---------------------------------------------------------------------------
def candidate_data(inst):
    """Data of all segments, computed once per instance (shared by all constructions)."""
    N, L, U = inst["N"], inst["L"], inst["U"]
    s = np.repeat(np.arange(1, N + 1), U)
    length = np.tile(np.arange(1, U + 1), N)
    e = s + length - 1
    inside = e <= N
    e = np.minimum(e, N)
    cP = np.array(inst["cP"], dtype=np.int64)
    cE = np.array(inst["cE"], dtype=np.int64)
    Pseg = (cP[e] - cP[s - 1]).astype(float)
    Eseg = (cE[e] - cE[s - 1]).astype(float)
    ok = inside & (Pseg > 0)                     # never a candidate otherwise
    ratio = np.full(N * U, inf)
    ratio[ok] = Eseg[ok] / Pseg[ok]              # E/P (= q while P <= R)
    return {
        "P": Pseg,
        "E": Eseg,
        "ratio": ratio,
        "ok": ok,
        "init_valid": ok & (length >= L),        # at the start every run is a new block
        "Pmax": float(Pseg[ok].max()) if ok.any() else 0.0,
    }


def left_len(x, i):
    """Length of the ON run ending at period i (0 if x[i] is OFF)."""
    n = 0
    while i >= 1 and x[i]:
        n += 1
        i -= 1
    return n


def right_len(x, i, N):
    """Length of the ON run starting at period i (0 if x[i] is OFF)."""
    n = 0
    while i <= N and x[i]:
        n += 1
        i += 1
    return n


def recheck(inst, data, x, valid, lo, hi):
    """Recompute `valid` for every segment starting in [lo, hi]."""
    N, L, U = inst["N"], inst["L"], inst["U"]
    ok = data["ok"]
    for s in range(max(lo, 1), min(hi, N) + 1):
        base = (s - 1) * U
        valid[base:base + U] = False
        if x[s]:
            continue
        left = left_len(x, s - 1)
        e = s
        while e <= N and e - s + 1 <= U and not x[e]:
            right = right_len(x, e + 1, N) if e < N and x[e + 1] else 0
            if L <= left + (e - s + 1) + right <= U and ok[base + e - s]:
                valid[base + e - s] = True
            e += 1


def costs(data, valid, R):
    """q of every segment: E / min(P, R) for candidates, inf for the others."""
    if R >= data["Pmax"]:
        q = data["ratio"]                        # min(P, R) = P for every segment
    else:
        q = np.maximum(data["ratio"], data["E"] / R)
    return np.where(valid, q, inf)


def greedy_choice(q, data):
    """Index of the candidate with minimum q (ties: less energy, then more profit,
    then smaller s, then shorter). None if there is no candidate."""
    q_min = q.min()
    if q_min == inf:
        return None
    best = np.flatnonzero(q == q_min)
    if len(best) > 1:
        order = np.lexsort((best, -data["P"][best], data["E"][best]))
        return int(best[order[0]])
    return int(best[0])


# ---------------------------------------------------------------------------
# Construction and Trim
# ---------------------------------------------------------------------------
def construction(inst, data, choose, deadline=None):
    """Adds the segment chosen by choose(q, data) until profit >= T, then Trim.
    Returns the list of runs, or None (construction failure or time out)."""
    N, U, T = inst["N"], inst["U"], inst["T"]
    x = [0] * (N + 2)                            # x[0] = x[N + 1] = 0 (OFF)
    valid = data["init_valid"].copy()
    profit = 0

    while profit < T:
        if deadline is not None and perf_counter() >= deadline:
            return None
        q = costs(data, valid, T - profit)
        i = choose(q, data)
        if i is None:
            return None                          # no candidate: construction failure
        s = i // U + 1
        e = s + i % U
        for t in range(s, e + 1):
            x[t] = 1
        profit += seg_profit(inst, s, e)
        # merged run [ra, rb]: only segments starting near it can change
        ra = s - left_len(x, s - 1)
        rb = e + right_len(x, e + 1, N)
        recheck(inst, data, x, valid, ra - U, rb + 1)

    trim(inst, x, profit)
    return runs_of(x, N)


def trim(inst, x, profit):
    """Turns OFF the part with the largest energy (whole run, or a left / right end of
    a run) while profit stays >= T. Returns the new profit."""
    N, L, T = inst["N"], inst["L"], inst["T"]
    while True:
        best = None                              # (energy saved, s, e)
        for a, b in runs_of(x, N):
            options = [(a, b)]                                   # remove the run
            for k in range(1, b - a + 1 - L + 1):
                options.append((a, a + k - 1))                   # shrink left
                options.append((b - k + 1, b))                   # shrink right
            for s, e in options:
                if profit - seg_profit(inst, s, e) >= T:
                    saved = seg_energy(inst, s, e)
                    if saved > 0 and (best is None or saved > best[0]):
                        best = (saved, s, e)
        if best is None:
            return profit
        _, s, e = best
        for t in range(s, e + 1):
            x[t] = 0
        profit -= seg_profit(inst, s, e)


def greedy_construction(inst, data=None):
    """Greedy constructive algorithm: returns the list of runs, or None."""
    if data is None:
        data = candidate_data(inst)
    return construction(inst, data, greedy_choice)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Greedy constructive (+ Trim)")
    parser.add_argument("instance")
    parser.add_argument("solution", nargs="?", default=None)
    args = parser.parse_args()

    inst = read_instance(args.instance)
    start = perf_counter()
    S = greedy_construction(inst)
    elapsed = perf_counter() - start

    if S is None:
        print(f"Greedy: construction failure, time {elapsed:.4f} s")
        return
    print(f"Greedy: energy {total_energy(inst, S)}, profit {total_profit(inst, S)} "
          f"(T = {inst['T']}), {len(S)} runs, feasible {is_feasible(inst, S)}, "
          f"time {elapsed:.4f} s")
    if args.solution:
        write_solution(args.solution, S)


if __name__ == "__main__":
    main()
