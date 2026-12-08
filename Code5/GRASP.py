"""
AMMM Course Project
GRASP for the machine ON/OFF scheduling problem.

Usage:
    python GRASP.py <instance.dat> [<output.sol>] [--alpha A] [--time SEC] [--seed S]
                    [--k K] [--no-ls] [--verbose]

The code follows the structure of solvers/solver_GRASP.py of the AMMM Lab Heuristics template:
    Solver_GRASP._selectCandidate(q, alpha)       builds the RCL and picks a candidate at random
    Solver_GRASP._greedyRandomizedConstruction()   same loop as Solver_Greedy.construction()
    Solver_GRASP.stopCriteria()                    time limit
    Solver_GRASP.solve()                           main loop: construction + local search

Each iteration (until the time limit):
    1. randomized construction: same candidates and cost q as Greedy.py,
       but the candidate is chosen at random from the RCL;
    2. local search (VND of LocalSearch.py, N0 Trim ... N4 Exchange);
and the best solution (least energy, then most profit) is kept.

RCL (log scale), over the candidates C of the current step:
    q_min = min q(c),  q_max = max q(c)
    RCL = { c in C : ln q(c) <= ln q_min + alpha * (ln q_max - ln q_min) }
        = { c in C : q(c) <= q_min * (q_max / q_min) ** alpha }
alpha = 0: greedy (random among the ties), alpha = 1: random construction.
If q_min = 0 (a candidate with no energy), RCL = { c : q(c) = 0 }.
The template uses q_min + alpha * (q_max - q_min); the log scale keeps alpha
meaningful when a few candidates have a very large q.
(The template also forces alpha = 0 in the first iteration; this version does not.)
"""

import argparse
from math import inf
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from Greedy import Instance, _Solver
from LocalSearch import LocalSearch


# Inherits from the parent abstract solver.
class Solver_GRASP(_Solver):
    def __init__(self, config, instance):
        super().__init__(config, instance)
        self.rng = Random(getattr(config, "seed", None))
        self.iterations = 0
        self.failures = 0
        self.timeToBest = None

    def _selectCandidate(self, q, alpha):
        # candidates = segments with a finite cost
        cand = np.flatnonzero(q < inf)
        if len(cand) == 0:
            return None
        qc = q[cand]

        # compute the boundary cost as a function of the minimum and maximum costs and alpha
        qMin, qMax = qc.min(), qc.max()
        if alpha == 1:
            rcl = cand
        elif qMin == 0:
            rcl = cand[qc == 0]
        else:
            boundary = qMin * (qMax / qMin) ** alpha
            rcl = cand[qc <= boundary * (1 + 1e-12)]        # tolerance for rounding of the power

        # pick an element of the RCL at random
        if len(rcl) == 0:
            return None
        i = int(rcl[self.rng.randrange(len(rcl))])
        return self.instance.getCandidateTable().getCandidate(i, q[i])

    def _greedyRandomizedConstruction(self, alpha):
        """Returns the solution (infeasible if the construction fails),
        or None if the time limit is reached during the construction."""
        # get an empty solution for the problem
        solution = self.instance.createSolution()
        solution.initCandidates()

        # add candidates until the profit threshold is reached
        while solution.profit < self.instance.T:
            if self.stopCriteria():
                return None

            # compute the cost of every feasible candidate
            q = solution.findFeasibleCandidates()

            # select a candidate from the RCL
            candidate = self._selectCandidate(q, alpha)

            # no candidate => no feasible solution found
            if candidate is None:
                solution.makeInfeasible()
                return solution

            # turn ON the periods of the candidate
            solution.turnOn(candidate.s, candidate.e)

        solution.updateRuns()
        return solution

    def stopCriteria(self):
        self.elapsedEvalTime = perf_counter() - self.startTime
        return perf_counter() >= self.startTime + self.config.maxExecTime

    def solve(self, **kwargs):
        self.startTimeMeasure()
        endTime = self.startTime + self.config.maxExecTime
        alpha = self.config.alpha
        incumbent, incumbentKey = None, None
        self.writeLogLine(inf, 0)

        while not self.stopCriteria():
            solution = self._greedyRandomizedConstruction(alpha)

            if solution is None or not solution.isFeasible():
                if self.stopCriteria():                  # cut by the time limit: not counted
                    break
                self.iterations += 1
                self.failures += 1
                continue
            self.iterations += 1

            if self.config.localSearch:
                localSearch = LocalSearch(self.config, self.instance)
                solution = localSearch.solve(solution=solution, endTime=endTime, rng=self.rng)

            key = (solution.energy, -solution.profit)
            if incumbent is None or key < incumbentKey:
                incumbent, incumbentKey = solution, key
                self.timeToBest = perf_counter() - self.startTime
                self.writeLogLine(solution.energy, self.iterations)

        self.elapsedEvalTime = perf_counter() - self.startTime
        self.writeLogLine(incumbent.energy if incumbent else inf, self.iterations)
        self.numSolutionsConstructed = self.iterations
        self.printPerformance()
        return incumbent


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="GRASP (randomized greedy + local search)")
    parser.add_argument("instance")
    parser.add_argument("solution", nargs="?", default=None)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--time", type=float, default=60.0, help="total time limit (s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=3, help="max distance |i - j| in Exchange")
    parser.add_argument("--no-ls", action="store_true", help="GRASP without local search")
    parser.add_argument("--verbose", action="store_true", help="print log lines")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    config = SimpleNamespace(alpha=args.alpha, maxExecTime=args.time, seed=args.seed, k=args.k,
                             localSearch=not args.no_ls, verbose=args.verbose)
    instance = Instance.fromFile(args.instance)
    solver = Solver_GRASP(config, instance)
    solution = solver.solve()

    if solution is None:
        print(f"GRASP: no solution found ({solver.iterations} iterations, "
              f"{solver.failures} failures)")
        return
    print(f"GRASP (alpha = {args.alpha}): energy {solution.energy}, "
          f"profit {solution.profit} (T = {instance.T}), {len(solution.runs)} runs, "
          f"feasible {solution.isFeasible()}")
    print(f"{solver.iterations} iterations, {solver.failures} failures, "
          f"best found at {solver.timeToBest:.2f} s, time {solver.elapsedEvalTime:.2f} s")
    if args.solution:
        solution.saveToFile(args.solution)


if __name__ == "__main__":
    main()
