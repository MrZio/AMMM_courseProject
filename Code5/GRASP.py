"""
GRASP for the machine ON/OFF scheduling problem.
Repeats, until the time limit: a randomized greedy construction, then the local search
(VND of LocalSearch.py). Keeps the best solution (least energy, then most profit).

Usage: python GRASP.py <instance.dat> [<output.sol>] [--alpha A] [--time SEC] [--seed S]
                       [--k K] [--no-ls] [--verbose]
The default alpha is 0.1; the tuned value is 0.002, so pass --alpha 0.002.
"""

import argparse
from math import inf
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from Greedy import Instance, _Solver
from LocalSearch import LocalSearch


class Solver_GRASP(_Solver):
    def __init__(self, config, instance):
        super().__init__(config, instance)
        self.rng = Random(getattr(config, "seed", None))
        self.iterations = 0
        self.failures = 0                                # constructions that found no feasible solution
        self.timeToBest = None

    def _selectCandidate(self, q, alpha):
        """Builds the RCL on a log scale: keeps the candidates at most (q_max / q_min)^alpha
        times more expensive than the cheapest one, then picks one of them at random.
        alpha = 0: greedy (random among ties); alpha = 1: any candidate.
        The log scale keeps alpha meaningful when a few candidates are very expensive.
        Unlike the lab template, the first iteration does not force alpha = 0."""
        # candidates = segments with a finite cost
        cand = np.flatnonzero(q < inf)
        if len(cand) == 0:
            return None
        qc = q[cand]

        qMin, qMax = qc.min(), qc.max()
        if alpha == 1:
            rcl = cand
        elif qMin == 0:
            rcl = cand[qc == 0]                          # candidates with no energy are always the best
        else:
            boundary = qMin * (qMax / qMin) ** alpha
            rcl = cand[qc <= boundary * (1 + 1e-12)]     # tiny tolerance: the power may round down

        # pick one element of the RCL at random
        if len(rcl) == 0:
            return None
        i = int(rcl[self.rng.randrange(len(rcl))])
        return self.instance.getCandidateTable().getCandidate(i, q[i])

    def _greedyRandomizedConstruction(self, alpha):
        """Same loop as the greedy, but the candidate is drawn from the RCL.
        Returns the solution (infeasible if the construction fails),
        or None if the time limit is reached during the construction."""
        # start from an empty solution
        solution = self.instance.createSolution()
        solution.initCandidates()

        # add candidates until the profit threshold is reached
        while solution.profit < self.instance.T:
            if self.stopCriteria():
                return None

            # cost of every candidate
            q = solution.findFeasibleCandidates()

            # random candidate from the RCL
            candidate = self._selectCandidate(q, alpha)

            # no candidate left: the construction fails
            if candidate is None:
                solution.makeInfeasible()
                return solution

            # turn ON its periods
            solution.turnOn(candidate.s, candidate.e)

        solution.updateRuns()
        return solution

    def stopCriteria(self):
        """True when the time limit is reached."""
        self.elapsedEvalTime = perf_counter() - self.startTime
        return perf_counter() >= self.startTime + self.config.maxExecTime

    def solve(self, **kwargs):
        """Main GRASP loop: construction + local search, keep the best, until the time limit."""
        self.startTimeMeasure()
        endTime = self.startTime + self.config.maxExecTime
        alpha = self.config.alpha
        incumbent, incumbentKey = None, None             # best solution so far
        self.writeLogLine(inf, 0)

        while not self.stopCriteria():
            solution = self._greedyRandomizedConstruction(alpha)

            if solution is None or not solution.isFeasible():
                if self.stopCriteria():                  # cut by the time limit: not counted as a failure
                    break
                self.iterations += 1
                self.failures += 1
                continue
            self.iterations += 1

            if self.config.localSearch:
                localSearch = LocalSearch(self.config, self.instance)
                solution = localSearch.solve(solution=solution, endTime=endTime, rng=self.rng)

            # better = less energy; on a tie, more profit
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
    # NOTE: the alpha chosen by the tuning (part C.ii) is 0.002: remember to run with --alpha 0.002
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
