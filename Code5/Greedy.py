"""
Greedy constructive algorithm for the machine ON/OFF scheduling problem.
Turns ON, step by step, the cheapest candidate until the profit reaches T.

Usage: python Greedy.py <instance.dat> [<output.sol>] [--verbose]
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
# Instance: problem data
# ---------------------------------------------------------------------------
class Instance(object):
    def __init__(self, N, L, U, T, P, E):
        if len(P) != N or len(E) != N:
            raise ValueError("P and E must have N values")
        self.N, self.L, self.U, self.T = N, L, U, T
        self.P = list(P)                         # P[i - 1] is the profit of period i
        self.E = list(E)
        # Prefix sums, so the profit or energy of any segment costs one subtraction
        self.cP = [0] * (N + 1)
        self.cE = [0] * (N + 1)
        for i in range(1, N + 1):
            self.cP[i] = self.cP[i - 1] + self.P[i - 1]
            self.cE[i] = self.cE[i - 1] + self.E[i - 1]
        self.candidateTable = None               # built the first time it is needed

    @staticmethod
    def fromFile(path):
        """Reads a .dat file (same format as the OPL model)."""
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
# Candidate: a segment of OFF periods [s, e] that the greedy can turn ON.
# It may open a new run, extend a run, or join two runs.
# ---------------------------------------------------------------------------
class Candidate(object):
    def __init__(self, s, e, profit, energy, cost):
        self.s = s                               # first period turned ON
        self.e = e                               # last period turned ON
        self.profit = profit
        self.energy = energy
        self.cost = cost                         # greedy cost q(s, e)

    def __str__(self):
        return "<[%d, %d]>: profit %d, energy %d, cost %.4f" % (self.s, self.e, self.profit, self.energy, self.cost)


# ---------------------------------------------------------------------------
# CandidateTable: pre-computes, once, the profit and energy of every segment
# [s, e] up to U long, so the greedy never sums them again.
# Stored in numpy arrays; segment [s, e] is at index (s - 1) * U + (e - s).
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
        self.ok = inside & (self.P > 0)              # segments outside 1..N or without profit are never used
        self.ratio = np.full(N * U, inf)
        self.ratio[self.ok] = self.E[self.ok] / self.P[self.ok]   # energy per unit of profit
        self.initValid = self.ok & (length >= L)     # at the start, a candidate must be a whole new run
        self.Pmax = float(self.P[self.ok].max()) if self.ok.any() else 0.0

    def getSegment(self, i):
        """Periods (s, e) of the segment at index i."""
        s = i // self.U + 1
        return s, s + i % self.U

    def getCandidate(self, i, cost):
        s, e = self.getSegment(i)
        return Candidate(s, e, int(self.P[i]), int(self.E[i]), float(cost))

    def costs(self, valid, R):
        """Cost of every candidate: energy per unit of useful profit, E / min(P, R).
        Profit beyond what is still missing (R) is not counted. Non-candidates get inf."""
        if R >= self.Pmax:
            q = self.ratio                           # no segment exceeds R: cost is just E/P
        else:
            q = np.maximum(self.ratio, self.E / R)
        return np.where(valid, q, inf)


# ---------------------------------------------------------------------------
# Solution: ON/OFF state of every period, profit, energy and the list of runs.
#   x[0..N+1]        1 = ON (x[0] and x[N+1] are always OFF)
#   runs             sorted list of ON runs (a, b)
#   validCandidates  which segments are candidates now (used by the constructions)
# The constructions work period by period (turnOn / turnOff);
# the local search works run by run (insertRun / removeRun / replaceRun).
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
        """Full check: run lengths between L and U, one OFF period between runs, profit >= T."""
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
        """ON runs read from x, as a sorted list of (a, b)."""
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

    # ----- period level (used by the constructions) -----
    def leftRunLength(self, i):
        """Length of the ON run that ends at period i (0 if period i is OFF)."""
        n = 0
        while i >= 1 and self.x[i]:
            n += 1
            i -= 1
        return n

    def rightRunLength(self, i):
        """Length of the ON run that starts at period i (0 if period i is OFF)."""
        N = self.instance.N
        n = 0
        while i <= N and self.x[i]:
            n += 1
            i += 1
        return n

    def initCandidates(self):
        """Empty solution: every segment of L..U periods with some profit is a candidate."""
        self.validCandidates = self.instance.getCandidateTable().initValid.copy()

    def findFeasibleCandidates(self):
        """Cost of every segment (inf if it is not a candidate now)."""
        table = self.instance.getCandidateTable()
        return table.costs(self.validCandidates, self.instance.T - self.profit)

    def updateCandidates(self, lo, hi):
        """After turning ON some periods, only the candidates near them can change:
        recheck the segments that start between lo and hi."""
        inst = self.instance
        N, L, U = inst.N, inst.L, inst.U
        ok = inst.getCandidateTable().ok
        x, valid = self.x, self.validCandidates
        for s in range(max(lo, 1), min(hi, N) + 1):
            base = (s - 1) * U
            valid[base:base + U] = False
            if x[s]:
                continue
            left = self.leftRunLength(s - 1)                 # ON run just before s
            e = s
            while e <= N and e - s + 1 <= U and not x[e]:
                right = self.rightRunLength(e + 1) if e < N and x[e + 1] else 0   # ON run just after e
                # turning ON [s, e] merges it with the runs on both sides: the merged run must be L..U long
                if L <= left + (e - s + 1) + right <= U and ok[base + e - s]:
                    valid[base + e - s] = True
                e += 1

    def turnOn(self, s, e):
        """Turns ON periods s..e and updates the candidates around them."""
        for t in range(s, e + 1):
            self.x[t] = 1
        self.profit += self.instance.getProfit(s, e)
        self.energy += self.instance.getEnergy(s, e)
        if self.validCandidates is not None:
            # the new run (merged with the runs next to it) is [ra, rb]: only segments near it can change
            ra = s - self.leftRunLength(s - 1)
            rb = e + self.rightRunLength(e + 1)
            self.updateCandidates(ra - self.instance.U, rb + 1)

    def turnOff(self, s, e):
        """Turns OFF periods s..e."""
        for t in range(s, e + 1):
            self.x[t] = 0
        self.profit -= self.instance.getProfit(s, e)
        self.energy -= self.instance.getEnergy(s, e)

    # ----- run level (used by the local search; self.runs must be up to date) -----
    def indexOfRun(self, run):
        """Position of run in self.runs, or -1 if it is not there."""
        k = bisect_left(self.runs, run)
        return k if k < len(self.runs) and self.runs[k] == run else -1

    def zone(self, k):
        """[lo, hi]: where run k can move or grow while keeping one OFF period from the runs next to it."""
        lo = self.runs[k - 1][1] + 2 if k > 0 else 1
        hi = self.runs[k + 1][0] - 2 if k + 1 < len(self.runs) else self.instance.N
        return lo, hi

    def _setPeriods(self, s, e, value):
        """Turns periods s..e ON (value 1) or OFF (value 0) and updates profit and energy."""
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
        """Replaces run k by `new` (new stays inside the zone of run k, so the list stays sorted)."""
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
# _Solver: common base of all solvers (time measure and log lines)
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
# Solver_Greedy: greedy construction
# ---------------------------------------------------------------------------
class Solver_Greedy(_Solver):

    def _selectCandidate(self, q):
        """Takes the cheapest candidate; on a tie, prefers less energy, then more profit.
        Returns None if there is no candidate."""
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
        """Turns ON the cheapest candidate until the profit reaches T.
        Profit in excess is removed later by the local search (Trim)."""
        # start from an empty solution
        solution = self.instance.createSolution()
        solution.initCandidates()

        # add candidates until the profit threshold is reached
        while solution.profit < self.instance.T:
            # cost of every candidate
            q = solution.findFeasibleCandidates()

            # cheapest candidate
            candidate = self._selectCandidate(q)

            # no candidate left: the construction fails
            if candidate is None:
                solution.makeInfeasible()
                return solution

            # turn ON its periods
            solution.turnOn(candidate.s, candidate.e)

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
    parser = argparse.ArgumentParser(description="Greedy constructive")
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
