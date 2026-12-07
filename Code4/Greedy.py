"""
AMMM Course Project
Greedy constructive algorithm (+ Trim) for the machine ON/OFF scheduling problem.

Usage:
    python Greedy.py <instance.dat> [<output.sol>] [--verbose]

The code follows the structure of the AMMM Lab Heuristics template:
    Instance        problem data (N, L, U, T, P, E) and prefix sums        (problem/instance.py)
    Candidate       a segment [s, e] of OFF periods that can be turned ON   (Assignment in problem/solution.py)
    CandidateTable  data of ALL possible segments, computed once (numpy)
    Solution        x[1..N], profit, energy, runs; feasibility checks       (problem/solution.py)
    _Solver         time measure and log lines                              (solver.py)
    Solver_Greedy   construction(): take the best candidate until profit >= T, then Trim
                                                                            (solvers/solver_Greedy.py)
The same Instance / Solution / trim are used by LocalSearch.py and GRASP.py.

Problem
-------
x[i] = 1 if the machine is ON in period i. Every maximal ON run has length in [L, U],
the machine is OFF before period 1 and after period N, total profit >= T,
minimise total energy.

Candidates
----------
A candidate is a segment [s, e] of OFF periods that we turn ON. It merges with the
ON run that ends at s-1 and with the ON run that starts at e+1. It is feasible iff
the merged run has length in [L, U]. One rule covers: opening a new run, extending
a run to the left / right, and joining two runs.

Greedy cost (minimised), with R = T - profit the profit still needed:
    q(s, e) = E(s, e) / min(P(s, e), R)
Segments with P(s, e) = 0 are never candidates.

Why numpy: in the lab template findFeasibleAssignments() builds a Python list of
Assignment objects. Here there are N * U possible segments (more than 10^6 for the
large instances), so the costs of all segments are kept in numpy arrays and
findFeasibleCandidates() returns a vector q (q = inf for segments that are not
candidates). Only the chosen candidate becomes a Candidate object.

Trim (after profit >= T): while possible, turn OFF the part with the largest
energy among: a whole run, or k periods at the left / right end of a run
(the run keeps length >= L), as long as profit stays >= T.
"""

import argparse
import re
import sys
from bisect import bisect_left, insort
from math import inf
from time import perf_counter
from types import SimpleNamespace

import numpy as np


# ---------------------------------------------------------------------------
# Instance  (like problem/instance.py)
# ---------------------------------------------------------------------------
class Instance(object):
    def __init__(self, N, L, U, T, P, E):
        if len(P) != N or len(E) != N:
            raise ValueError("P and E must have N values")
        self.N, self.L, self.U, self.T = N, L, U, T
        self.P = list(P)                         # 0-based: P[i - 1] is the profit of period i
        self.E = list(E)
        # Prefix sums: profit of periods s..e = cP[e] - cP[s - 1] (O(1) per segment)
        self.cP = [0] * (N + 1)
        self.cE = [0] * (N + 1)
        for i in range(1, N + 1):
            self.cP[i] = self.cP[i - 1] + self.P[i - 1]
            self.cE[i] = self.cE[i - 1] + self.E[i - 1]
        self.candidateTable = None               # built the first time it is needed

    @staticmethod
    def fromFile(path):
        """Reads a .dat file in the same format as the OPL model."""
        text = open(path, encoding="utf-8").read()

        def scalar(name):
            return int(re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", text).group(1))

        def vector(name):
            body = re.search(rf"\b{name}\s*=\s*\[(.*?)\]\s*;", text, re.S).group(1)
            return [int(v) for v in re.findall(r"-?\d+", body)]

        return Instance(scalar("N"), scalar("L"), scalar("U"), scalar("T"), vector("P"), vector("E"))

    def getProfit(self, s, e):
        """Total profit of periods s..e (both included)."""
        return self.cP[e] - self.cP[s - 1]

    def getEnergy(self, s, e):
        """Total energy of periods s..e (both included)."""
        return self.cE[e] - self.cE[s - 1]

    def getCandidateTable(self):
        if self.candidateTable is None:
            self.candidateTable = CandidateTable(self)
        return self.candidateTable

    def createSolution(self):
        return Solution(self)


# ---------------------------------------------------------------------------
# Candidate  (like the Assignment class of the lab template)
# ---------------------------------------------------------------------------
class Candidate(object):
    def __init__(self, s, e, profit, energy, cost):
        self.s = s                               # first period turned ON
        self.e = e                               # last period turned ON
        self.profit = profit
        self.energy = energy
        self.cost = cost                         # q(s, e)

    def __str__(self):
        return "<[%d, %d]>: profit %d, energy %d, cost %.4f" % (self.s, self.e, self.profit, self.energy, self.cost)


# ---------------------------------------------------------------------------
# CandidateTable: profit, energy and E/P of every segment [s, e] with length 1..U.
# Segment [s, e] has index i = (s - 1) * U + (e - s).
# ---------------------------------------------------------------------------
class CandidateTable(object):
    def __init__(self, instance):
        N, L, U = instance.N, instance.L, instance.U
        self.U = U
        s = np.repeat(np.arange(1, N + 1), U)
        length = np.tile(np.arange(1, U + 1), N)
        e = s + length - 1
        inside = e <= N
        e = np.minimum(e, N)
        cP = np.array(instance.cP, dtype=np.int64)
        cE = np.array(instance.cE, dtype=np.int64)
        self.P = (cP[e] - cP[s - 1]).astype(float)
        self.E = (cE[e] - cE[s - 1]).astype(float)
        self.ok = inside & (self.P > 0)              # otherwise never a candidate
        self.ratio = np.full(N * U, inf)
        self.ratio[self.ok] = self.E[self.ok] / self.P[self.ok]   # E/P (= q while P <= R)
        self.initValid = self.ok & (length >= L)     # empty solution: every candidate is a new run
        self.Pmax = float(self.P[self.ok].max()) if self.ok.any() else 0.0

    def getSegment(self, i):
        s = i // self.U + 1
        return s, s + i % self.U

    def getCandidate(self, i, cost):
        s, e = self.getSegment(i)
        return Candidate(s, e, int(self.P[i]), int(self.E[i]), float(cost))

    def costs(self, valid, R):
        """q of every segment: E / min(P, R) for candidates, inf for the others."""
        if R >= self.Pmax:
            q = self.ratio                           # min(P, R) = P for every segment
        else:
            q = np.maximum(self.ratio, self.E / R)
        return np.where(valid, q, inf)


# ---------------------------------------------------------------------------
# Solution  (like problem/solution.py)
#   x[0..N+1]  ON/OFF state (x[0] = x[N+1] = 0)
#   runs       sorted list of maximal ON runs (a, b)
#   validCandidates  numpy mask of the feasible candidates (used by the constructions)
# Period level methods (turnOn / turnOff) are used by the constructions and Trim;
# run level methods (insertRun / removeRun / replaceRun) are used by the local search.
# ---------------------------------------------------------------------------
class Solution(object):
    def __init__(self, instance):
        self.instance = instance
        self.x = [0] * (instance.N + 2)
        self.profit = 0
        self.energy = 0
        self.runs = []
        self.feasible = True
        self.validCandidates = None

    # ----- state -----
    def getFitness(self):
        return self.energy if self.feasible else inf

    def makeInfeasible(self):
        self.feasible = False

    def isFeasible(self):
        """Full check: run lengths in [L, U], one OFF period between runs, profit >= T."""
        if not self.feasible:
            return False
        inst = self.instance
        runs = sorted(self.getRuns())
        for k, (a, b) in enumerate(runs):
            if a < 1 or b > inst.N or not inst.L <= b - a + 1 <= inst.U:
                return False
            if k > 0 and a < runs[k - 1][1] + 2:
                return False
        return sum(inst.getProfit(a, b) for a, b in runs) >= inst.T

    def getRuns(self):
        """Maximal ON runs of x[1..N], as a sorted list of (a, b)."""
        N = self.instance.N
        runs = []
        i = 1
        while i <= N:
            if self.x[i]:
                a = i
                while i + 1 <= N and self.x[i + 1]:
                    i += 1
                runs.append((a, i))
            i += 1
        return runs

    def updateRuns(self):
        self.runs = self.getRuns()

    def copy(self):
        new = Solution(self.instance)
        new.x = list(self.x)
        new.profit, new.energy = self.profit, self.energy
        new.runs = list(self.runs)
        new.feasible = self.feasible
        return new

    # ----- period level (constructions, Trim) -----
    def leftRunLength(self, i):
        """Length of the ON run ending at period i (0 if x[i] is OFF)."""
        n = 0
        while i >= 1 and self.x[i]:
            n += 1
            i -= 1
        return n

    def rightRunLength(self, i):
        """Length of the ON run starting at period i (0 if x[i] is OFF)."""
        N = self.instance.N
        n = 0
        while i <= N and self.x[i]:
            n += 1
            i += 1
        return n

    def initCandidates(self):
        """Empty solution: every segment of length L..U with profit > 0 is a candidate."""
        self.validCandidates = self.instance.getCandidateTable().initValid.copy()

    def findFeasibleCandidates(self):
        """Cost q of every segment (inf if it is not a feasible candidate)."""
        table = self.instance.getCandidateTable()
        return table.costs(self.validCandidates, self.instance.T - self.profit)

    def updateCandidates(self, lo, hi):
        """Recompute which segments starting in [lo, hi] are feasible candidates."""
        inst = self.instance
        N, L, U = inst.N, inst.L, inst.U
        ok = inst.getCandidateTable().ok
        x, valid = self.x, self.validCandidates
        for s in range(max(lo, 1), min(hi, N) + 1):
            base = (s - 1) * U
            valid[base:base + U] = False
            if x[s]:
                continue
            left = self.leftRunLength(s - 1)
            e = s
            while e <= N and e - s + 1 <= U and not x[e]:
                right = self.rightRunLength(e + 1) if e < N and x[e + 1] else 0
                if L <= left + (e - s + 1) + right <= U and ok[base + e - s]:
                    valid[base + e - s] = True
                e += 1

    def turnOn(self, s, e):
        """Turns ON periods s..e (a candidate) and updates the candidates near the merged run."""
        for t in range(s, e + 1):
            self.x[t] = 1
        self.profit += self.instance.getProfit(s, e)
        self.energy += self.instance.getEnergy(s, e)
        if self.validCandidates is not None:
            # merged run [ra, rb]: only segments starting near it can change
            ra = s - self.leftRunLength(s - 1)
            rb = e + self.rightRunLength(e + 1)
            self.updateCandidates(ra - self.instance.U, rb + 1)

    def turnOff(self, s, e):
        """Turns OFF periods s..e (used by Trim, after the construction)."""
        for t in range(s, e + 1):
            self.x[t] = 0
        self.profit -= self.instance.getProfit(s, e)
        self.energy -= self.instance.getEnergy(s, e)

    # ----- run level (local search); self.runs must be up to date -----
    def indexOfRun(self, run):
        k = bisect_left(self.runs, run)
        return k if k < len(self.runs) and self.runs[k] == run else -1

    def zone(self, k):
        """[lo, hi]: where run k can be without touching its neighbours."""
        lo = self.runs[k - 1][1] + 2 if k > 0 else 1
        hi = self.runs[k + 1][0] - 2 if k + 1 < len(self.runs) else self.instance.N
        return lo, hi

    def _setPeriods(self, s, e, value):
        for i in range(s, e + 1):
            self.x[i] = value
        sign = 1 if value else -1
        self.profit += sign * self.instance.getProfit(s, e)
        self.energy += sign * self.instance.getEnergy(s, e)

    def insertRun(self, run):
        insort(self.runs, run)
        self._setPeriods(run[0], run[1], 1)

    def removeRun(self, k):
        a, b = self.runs.pop(k)
        self._setPeriods(a, b, 0)

    def replaceRun(self, k, new):
        """Replace run k by `new` (inside the zone of run k, so the order is kept)."""
        a, b = self.runs[k]
        self._setPeriods(a, b, 0)
        self.runs[k] = new
        self._setPeriods(new[0], new[1], 1)

    # ----- output -----
    def __str__(self):
        return "".join(f"{a} {b}\n" for a, b in self.getRuns())

    def saveToFile(self, filePath):
        with open(filePath, "w", encoding="utf-8") as f:
            f.write(self.__str__())


# ---------------------------------------------------------------------------
# Trim (used by Greedy and GRASP after the construction)
# ---------------------------------------------------------------------------
def trim(solution):
    """Turns OFF the part with the largest energy (whole run, or a left / right end of
    a run) while profit stays >= T."""
    inst = solution.instance
    L, T = inst.L, inst.T
    while True:
        best = None                              # (energy saved, s, e)
        for a, b in solution.getRuns():
            options = [(a, b)]                                   # remove the run
            for k in range(1, b - a + 1 - L + 1):
                options.append((a, a + k - 1))                   # shrink left
                options.append((b - k + 1, b))                   # shrink right
            for s, e in options:
                if solution.profit - inst.getProfit(s, e) >= T:
                    saved = inst.getEnergy(s, e)
                    if saved > 0 and (best is None or saved > best[0]):
                        best = (saved, s, e)
        if best is None:
            return
        _, s, e = best
        solution.turnOff(s, e)


# ---------------------------------------------------------------------------
# _Solver  (like Heuristics/solver.py): time measure and log lines
# ---------------------------------------------------------------------------
class _Solver(object):
    def __init__(self, config, instance):
        self.config = config
        self.instance = instance
        self.startTime = 0
        self.elapsedEvalTime = 0
        self.numSolutionsConstructed = 0
        if instance is not None and getattr(config, "verbose", False):
            print("{:>14s}   {:>12s}   {:>12s}".format("Elap. Time (s)", "Obj. Value", "Iterations"))

    def startTimeMeasure(self):
        self.startTime = perf_counter()

    def writeLogLine(self, objValue, iterations):
        if not getattr(self.config, "verbose", False):
            return
        print("{:>14.4f}   {:>12}   {:>12d}".format(perf_counter() - self.startTime, objValue, iterations))
        sys.stdout.flush()

    def solve(self, **kwargs):
        raise NotImplementedError("Abstract method cannot be called")

    def printPerformance(self):
        if not getattr(self.config, "verbose", False):
            return
        avg = 0.0
        if self.numSolutionsConstructed != 0:
            avg = 1000.0 * self.elapsedEvalTime / float(self.numSolutionsConstructed)
        print("Evaluation Performance:")
        print("  Num. solutions constructed", self.numSolutionsConstructed)
        print("  Total Eval. Time     ", self.elapsedEvalTime, "s")
        print("  Avg. Time / solution", avg, "ms")


# ---------------------------------------------------------------------------
# Solver_Greedy  (like solvers/solver_Greedy.py)
# ---------------------------------------------------------------------------
class Solver_Greedy(_Solver):

    def _selectCandidate(self, q):
        """Candidate with minimum cost q (ties: less energy, then more profit, then
        smaller s, then shorter). None if there is no candidate."""
        q_min = q.min()
        if q_min == inf:
            return None
        table = self.instance.getCandidateTable()
        best = np.flatnonzero(q == q_min)
        if len(best) > 1:
            order = np.lexsort((best, -table.P[best], table.E[best]))
            i = int(best[order[0]])
        else:
            i = int(best[0])
        return table.getCandidate(i, q_min)

    def construction(self):
        # get an empty solution for the problem
        solution = self.instance.createSolution()
        solution.initCandidates()

        # add candidates until the profit threshold is reached
        while solution.profit < self.instance.T:
            # compute the cost of every feasible candidate
            q = solution.findFeasibleCandidates()

            # select the candidate with minimum cost
            candidate = self._selectCandidate(q)

            # no candidate => no feasible solution found
            if candidate is None:
                solution.makeInfeasible()
                return solution

            # turn ON the periods of the candidate
            solution.turnOn(candidate.s, candidate.e)

        trim(solution)
        solution.updateRuns()
        return solution

    def solve(self, **kwargs):
        self.startTimeMeasure()
        self.writeLogLine(inf, 0)

        solution = self.construction()

        self.elapsedEvalTime = perf_counter() - self.startTime
        self.writeLogLine(solution.getFitness(), 1)
        self.numSolutionsConstructed = 1
        self.printPerformance()
        return solution


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Greedy constructive (+ Trim)")
    parser.add_argument("instance")
    parser.add_argument("solution", nargs="?", default=None)
    parser.add_argument("--verbose", action="store_true", help="print log lines")
    args = parser.parse_args()

    config = SimpleNamespace(verbose=args.verbose)
    instance = Instance.fromFile(args.instance)
    solver = Solver_Greedy(config, instance)
    start = perf_counter()
    solution = solver.solve()
    elapsed = perf_counter() - start

    if not solution.isFeasible():
        print(f"Greedy: construction failure, time {elapsed:.4f} s")
        return
    print(f"Greedy: energy {solution.energy}, profit {solution.profit} "
          f"(T = {instance.T}), {len(solution.getRuns())} runs, feasible {solution.isFeasible()}, "
          f"time {elapsed:.4f} s")
    if args.solution:
        solution.saveToFile(args.solution)


if __name__ == "__main__":
    main()
