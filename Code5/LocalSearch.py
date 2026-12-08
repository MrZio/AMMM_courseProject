"""
AMMM Course Project
Local search (VND) for the machine ON/OFF scheduling problem.

Usage:
    python LocalSearch.py <instance.dat> [<output.sol>] [--time SEC] [--seed S] [--k K] [--verbose]

Runs the greedy constructive algorithm (Greedy.py), then improves it with local search.
The code follows the structure of solvers/localSearch.py of the AMMM Lab Heuristics template:
    Move                a change of one run: old run -> new run (None = removed)
    LocalSearch         evaluateNeighbor(), exploreXxx() for every neighbourhood,
                        exploreNeighborhood(), solve(solution=..., startTime=..., endTime=...)

Solution (see Greedy.py): sorted list of runs (a, b) with L <= b - a + 1 <= U and
a_{k+1} >= b_k + 2. Zone of run k: [lo_k, hi_k] with lo_k = b_{k-1} + 2 (or 1) and
hi_k = a_{k+1} - 2 (or N); a run that stays inside its zone keeps one OFF period
from its neighbours.

A neighbour with energy change dE and profit change dP is improving iff
    profit + dP >= T  and  (dE < 0  or  (dE == 0 and dP > 0)).

Neighbourhoods (VND order), in the notation of the slides (remove a set A of
elements of the solution, add a set B of elements not in the solution):
    N0 Trim    : |A| = 1, |B| = 0 (remove run k) or a run is replaced by a shorter part
                 of itself: [a, b] -> [a + d, b] or [a, b - d] (length >= L).
                 Best improvement over all runs: the move that saves the most energy.
    N1 Shift   : [a, b] -> [a + d, b + d] inside its zone.
    N2 Resize  : [a, b] -> [a', b'] inside its zone, a - U <= a', b' <= b + U, L <= b' - a' + 1 <= U.
    N3 Relocate: remove run r and insert the block [s, e] (L..U long) with minimum energy
                 such that P(s, e) >= T - (profit - P_r); just remove r if profit - P_r >= T.
    N4 Exchange: shrink (or remove) run i and extend run j (|i - j| <= K) at the same time.

N0 follows the template: one exploration returns the best neighbour of the whole
neighbourhood (best improvement). For N1..N4 one exploration is a sweep: the runs are
visited in random order and, for each run, its best improving move is applied to the
solution. exploreXxx() returns True if the solution improved.
VND: if N_k improves, go back to N0, otherwise go to N_{k+1}.
Stop when N4 does not improve or when the time limit is reached.
"""

import argparse
from bisect import bisect_left
from random import Random
from time import perf_counter
from types import SimpleNamespace

from Greedy import Instance, Solver_Greedy, _Solver


# ---------------------------------------------------------------------------
# Move: replace run `old` by run `new` (new = None: the run is removed)
# ---------------------------------------------------------------------------
class Move(object):
    def __init__(self, old, new):
        self.old = old
        self.new = new

    def __str__(self):
        return "Move: %s -> %s" % (str(self.old), str(self.new))


# ---------------------------------------------------------------------------
# LocalSearch  (like solvers/localSearch.py)
# ---------------------------------------------------------------------------
class LocalSearch(_Solver):
    def __init__(self, config, instance):
        self.K = getattr(config, "k", 3)                 # max distance |i - j| in Exchange
        super().__init__(config, None)                   # no log header for the local search
        self.instance = instance
        self.rng = Random(0)
        self.endTime = None
        self.stats = {}

    # ----- evaluation -----
    def evaluateNeighbor(self, moves):
        """(dE, dP) of applying the moves."""
        inst = self.instance
        dE = dP = 0
        for move in moves:
            dP -= inst.getProfit(*move.old)
            dE -= inst.getEnergy(*move.old)
            if move.new is not None:
                dP += inst.getProfit(*move.new)
                dE += inst.getEnergy(*move.new)
        return dE, dP

    @staticmethod
    def isImproving(dE, dP, slack):
        return dP >= -slack and (dE < 0 or (dE == 0 and dP > 0))

    def timeOut(self):
        return perf_counter() >= self.endTime

    # ----- moves of one run k -----
    def shiftMoves(self, solution, k):
        a, b = solution.runs[k]
        lo, hi = solution.zone(k)
        n = b - a + 1
        for s in range(lo, hi - n + 2):
            if s != a:
                yield (s, s + n - 1)

    def resizeMoves(self, solution, k):
        L, U = self.instance.L, self.instance.U
        a, b = solution.runs[k]
        lo, hi = solution.zone(k)
        lo, hi = max(lo, a - U), min(hi, b + U)
        for s in range(lo, hi - L + 2):
            for e in range(s + L - 1, min(s + U - 1, hi) + 1):
                if (s, e) != (a, b):
                    yield (s, e)

    def shrinkMoves(self, solution, k):
        """Sub-runs of run k (length >= L), and None (= remove run k)."""
        L = self.instance.L
        a, b = solution.runs[k]
        yield None
        for s in range(a, b - L + 2):
            for e in range(s + L - 1, b + 1):
                if (s, e) != (a, b):
                    yield (s, e)

    def growMoves(self, solution, k):
        """Longer versions of run k inside its zone (length <= U)."""
        U = self.instance.U
        a, b = solution.runs[k]
        lo, hi = solution.zone(k)
        for s in range(max(lo, b - U + 1), a + 1):
            for e in range(b, min(hi, s + U - 1) + 1):
                if (s, e) != (a, b):
                    yield (s, e)

    def trimMoves(self, solution, k):
        """None (= remove run k), and run k without d periods at its left / right end
        (length stays >= L)."""
        L = self.instance.L
        a, b = solution.runs[k]
        yield None
        for d in range(1, b - a + 1 - L + 1):
            yield (a + d, b)
            yield (a, b - d)

    # ----- N0: trim (best improvement over the whole neighbourhood) -----
    def exploreTrim(self, solution):
        slack = solution.profit - self.instance.T
        best, bestKey = None, None                        # (k, new)
        for k, run in enumerate(solution.runs):
            for new in self.trimMoves(solution, k):
                dE, dP = self.evaluateNeighbor([Move(run, new)])
                if self.isImproving(dE, dP, slack) and (bestKey is None or (dE, -dP) < bestKey):
                    best, bestKey = (k, new), (dE, -dP)
        if best is None:
            return False
        k, new = best
        if new is None:
            solution.removeRun(k)
        else:
            solution.replaceRun(k, new)
        return True

    # ----- N1 / N2: change one run -----
    def exploreOneRun(self, solution, moves):
        improved = False
        order = list(solution.runs)
        self.rng.shuffle(order)
        for run in order:
            if self.timeOut():
                break
            k = solution.indexOfRun(run)
            if k < 0:
                continue
            slack = solution.profit - self.instance.T
            best, bestKey = None, None
            for new in moves(solution, k):
                dE, dP = self.evaluateNeighbor([Move(run, new)])
                if self.isImproving(dE, dP, slack) and (bestKey is None or (dE, -dP) < bestKey):
                    best, bestKey = new, (dE, -dP)
            if best is not None:
                solution.replaceRun(k, best)
                improved = True
        return improved

    def exploreShift(self, solution):
        return self.exploreOneRun(solution, self.shiftMoves)

    def exploreResize(self, solution):
        return self.exploreOneRun(solution, self.resizeMoves)

    # ----- N3: relocate -----
    def getFreeBlocks(self, solution):
        """All blocks [s, e] (L..U long, P > 0) inside the free zones, sorted by profit,
        and suf[i] = index of the block with minimum energy among blocks[i:]."""
        inst = self.instance
        L, U = inst.L, inst.U
        runs = solution.runs
        blocks = []
        for k in range(len(runs) + 1):
            lo = runs[k - 1][1] + 2 if k > 0 else 1
            hi = runs[k][0] - 2 if k < len(runs) else inst.N
            for s in range(lo, hi - L + 2):
                for e in range(s + L - 1, min(s + U - 1, hi) + 1):
                    p = inst.getProfit(s, e)
                    if p > 0:
                        blocks.append((p, inst.getEnergy(s, e), s, e))
        blocks.sort()
        keys = [blk[0] for blk in blocks]
        suf = [0] * len(blocks)
        best = -1
        for i in range(len(blocks) - 1, -1, -1):
            if best < 0 or blocks[i][1] < blocks[best][1]:
                best = i
            suf[i] = best
        return blocks, keys, suf

    def blockFits(self, solution, s, e, ignore=None):
        """True if periods s-1 .. e+1 are OFF (periods of run `ignore` count as OFF)."""
        x = solution.x
        for i in range(max(s - 1, 1), min(e + 1, self.instance.N) + 1):
            if x[i] and not (ignore and ignore[0] <= i <= ignore[1]):
                return False
        return True

    def exploreRelocate(self, solution):
        inst = self.instance
        L, U, T = inst.L, inst.U, inst.T
        blocks, keys, suf = self.getFreeBlocks(solution)
        improved = False
        order = list(solution.runs)
        self.rng.shuffle(order)
        for run in order:
            if self.timeOut():
                break
            k = solution.indexOfRun(run)
            if k < 0:
                continue
            a, b = run
            Pr, Er = inst.getProfit(a, b), inst.getEnergy(a, b)
            need = T - (solution.profit - Pr)
            if need <= 0:                            # removing the run is enough
                if Er > 0:
                    solution.removeRun(k)
                    improved = True
                continue

            cand = None                              # (E, -P, s, e)
            # (a) cheapest free block with P >= need (blocks computed at the start of the sweep)
            i = bisect_left(keys, need)
            if i < len(blocks):
                p, en, s, e = blocks[suf[i]]
                if self.blockFits(solution, s, e, ignore=run):
                    cand = (en, -p, s, e)
            # (b) blocks in the zone freed by the run (overlapping [a - 1, b + 1])
            lo, hi = solution.zone(k)
            for s in range(max(lo, a - U), min(b + 1, hi) + 1):
                for e in range(max(s + L - 1, a - 1), min(s + U - 1, hi) + 1):
                    p = inst.getProfit(s, e)
                    if p >= need and (s, e) != run:
                        c = (inst.getEnergy(s, e), -p, s, e)
                        if cand is None or c < cand:
                            cand = c
            if cand is None:
                continue

            en, minusP, s, e = cand
            dE, dP = en - Er, -minusP - Pr
            if self.isImproving(dE, dP, solution.profit - T):
                solution.removeRun(k)
                solution.insertRun((s, e))
                improved = True
        return improved

    # ----- N4: exchange -----
    def exploreExchange(self, solution):
        """Extensions of run j are sorted by dP with suffix minima of (dE, -dP), so the
        best partner of each shrink of run i is found with a binary search."""
        improved = False
        order = list(solution.runs)
        self.rng.shuffle(order)
        for run in order:
            if self.timeOut():
                break
            i = solution.indexOfRun(run)
            if i < 0:
                continue
            shrinks = []
            for new in self.shrinkMoves(solution, i):
                dE, dP = self.evaluateNeighbor([Move(run, new)])
                shrinks.append((new, dE, dP))
            slack = solution.profit - self.instance.T
            best = None                              # (dE, -dP, j, new_i, new_j)
            for j in range(max(0, i - self.K), min(len(solution.runs), i + self.K + 1)):
                if j == i:
                    continue
                rj = solution.runs[j]
                grows = []
                for new in self.growMoves(solution, j):
                    dE, dP = self.evaluateNeighbor([Move(rj, new)])
                    grows.append((dP, dE, new))
                if not grows:
                    continue
                grows.sort()
                gkeys = [g[0] for g in grows]
                suf = [0] * len(grows)
                m = -1
                for t in range(len(grows) - 1, -1, -1):
                    if m < 0 or (grows[t][1], -grows[t][0]) < (grows[m][1], -grows[m][0]):
                        m = t
                    suf[t] = m
                for newI, dEi, dPi in shrinks:
                    t = bisect_left(gkeys, -slack - dPi)        # need dPi + dPj >= -slack
                    if t == len(grows):
                        continue
                    dPj, dEj, newJ = grows[suf[t]]
                    dE, dP = dEi + dEj, dPi + dPj
                    if self.isImproving(dE, dP, slack) and (best is None or (dE, -dP) < best[:2]):
                        best = (dE, -dP, j, newI, newJ)
            if best is not None:
                _, _, j, newI, newJ = best
                solution.replaceRun(j, newJ)                    # index i is not changed by this
                if newI is None:
                    solution.removeRun(i)
                else:
                    solution.replaceRun(i, newI)
                improved = True
        return improved

    # ----- VND -----
    def exploreNeighborhood(self, solution, k):
        if k == 0: return self.exploreTrim(solution)
        elif k == 1: return self.exploreShift(solution)
        elif k == 2: return self.exploreResize(solution)
        elif k == 3: return self.exploreRelocate(solution)
        else: return self.exploreExchange(solution)

    def solve(self, **kwargs):
        """kwargs: solution (from a construction), endTime (perf_counter time),
        rng (random.Random, shared with GRASP). Returns the improved solution."""
        initialSolution = kwargs.get("solution", None)
        if initialSolution is None or not initialSolution.isFeasible():
            return initialSolution
        self.endTime = kwargs.get("endTime")
        self.rng = kwargs.get("rng", None) or Random(0)

        incumbent = initialSolution.copy()
        incumbent.updateRuns()
        names = ["trim", "shift", "resize", "relocate", "exchange"]
        k = 0
        while k < len(names) and not self.timeOut():
            if self.exploreNeighborhood(incumbent, k):
                self.stats[names[k]] = self.stats.get(names[k], 0) + 1
                k = 0                                            # improved: back to N0
            else:
                k += 1                                           # next neighbourhood
        return incumbent


# ---------------------------------------------------------------------------
# Main: greedy + local search
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Greedy + local search (VND)")
    parser.add_argument("instance")
    parser.add_argument("solution", nargs="?", default=None)
    parser.add_argument("--time", type=float, default=60.0, help="time limit of the local search (s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random sweep order")
    parser.add_argument("--k", type=int, default=3, help="max distance |i - j| in Exchange")
    parser.add_argument("--verbose", action="store_true", help="print log lines")
    args = parser.parse_args()

    config = SimpleNamespace(verbose=args.verbose, k=args.k)
    instance = Instance.fromFile(args.instance)
    start = perf_counter()
    initial = Solver_Greedy(config, instance).solve()
    tGreedy = perf_counter() - start
    if not initial.isFeasible():
        print(f"Greedy: construction failure, time {tGreedy:.4f} s")
        return

    localSearch = LocalSearch(config, instance)
    solution = localSearch.solve(solution=initial, endTime=perf_counter() + args.time,
                                 rng=Random(args.seed))
    tTotal = perf_counter() - start

    print(f"Greedy: energy {initial.energy}, time {tGreedy:.4f} s")
    print(f"Greedy + LS: energy {solution.energy}, profit {solution.profit} "
          f"(T = {instance.T}), {len(solution.runs)} runs, feasible {solution.isFeasible()}, "
          f"time {tTotal:.4f} s, improving sweeps {localSearch.stats}")
    if args.solution:
        solution.saveToFile(args.solution)


if __name__ == "__main__":
    main()
