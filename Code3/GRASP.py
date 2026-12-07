"""
GRASP for the machine ON/OFF scheduling problem.

Usage:
    python GRASP.py <instance.dat> [<output.sol>] [--alpha A] [--time SEC] [--seed S]
                    [--k K] [--no-ls]

Each iteration (until the time limit):
    1. randomized construction: same candidates and cost q as Greedy.py,
       but the segment is chosen at random from the RCL; then Trim;
    2. local search (VND of LocalSearch.py);
and the best solution (least energy, then most profit) is kept.

RCL (log scale), over the candidates C of the current step:
    q_min = min q(c),  q_max = max q(c)
    RCL = { c in C : ln q(c) <= ln q_min + alpha * (ln q_max - ln q_min) }
        = { c in C : q(c) <= q_min * (q_max / q_min) ** alpha }
alpha = 0: greedy (random among the ties), alpha = 1: random construction.
If q_min = 0 (a candidate with no energy), RCL = { c : q(c) = 0 }.
The log scale keeps alpha meaningful when a few candidates have a very large q.
"""

import argparse
from math import inf
from random import Random
from time import perf_counter

import numpy as np

from Greedy import (read_instance, total_energy, total_profit, is_feasible,
                    write_solution, candidate_data, construction)
from LocalSearch import local_search


def make_rcl(q, alpha):
    """Indices of the RCL (q = inf for segments that are not candidates)."""
    cand = np.flatnonzero(q < inf)
    if len(cand) == 0:
        return cand
    qc = q[cand]
    q_min, q_max = qc.min(), qc.max()
    if alpha == 1:
        return cand
    if q_min == 0:
        return cand[qc == 0]
    threshold = q_min * (q_max / q_min) ** alpha
    return cand[qc <= threshold * (1 + 1e-12)]        # tolerance for rounding of the power


def grasp_construction(inst, data, alpha, rng, deadline):
    """Returns the list of runs, or None (construction failure or time out)."""
    def choose(q, data):
        rcl = make_rcl(q, alpha)
        if len(rcl) == 0:
            return None
        return int(rcl[rng.randrange(len(rcl))])

    return construction(inst, data, choose, deadline)


def grasp(inst, alpha, max_time, use_ls=True, seed=None, K=3):
    """Returns (best list of runs or None, stats)."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    rng = Random(seed)
    start = perf_counter()
    deadline = start + max_time
    data = candidate_data(inst)                       # computed once for all iterations

    best, best_key = None, None
    stats = {"iterations": 0, "failures": 0, "time_to_best": None}

    while perf_counter() < deadline:
        S = grasp_construction(inst, data, alpha, rng, deadline)
        if S is None:
            if perf_counter() >= deadline:            # cut by the time limit: not counted
                break
            stats["iterations"] += 1
            stats["failures"] += 1
            continue
        stats["iterations"] += 1
        if use_ls:
            S = local_search(inst, S, deadline - perf_counter(), rng, K)
        key = (total_energy(inst, S), -total_profit(inst, S))
        if best is None or key < best_key:
            best, best_key = S, key
            stats["time_to_best"] = perf_counter() - start

    stats["time"] = perf_counter() - start
    return best, stats


def main():
    parser = argparse.ArgumentParser(description="GRASP (randomized greedy + local search)")
    parser.add_argument("instance")
    parser.add_argument("solution", nargs="?", default=None)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--time", type=float, default=60.0, help="total time limit (s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=3, help="max distance |i - j| in Exchange")
    parser.add_argument("--no-ls", action="store_true", help="GRASP without local search")
    args = parser.parse_args()

    inst = read_instance(args.instance)
    S, stats = grasp(inst, args.alpha, args.time, not args.no_ls, args.seed, args.k)
    if S is None:
        print(f"GRASP: no solution found ({stats['iterations']} iterations, "
              f"{stats['failures']} failures)")
        return
    print(f"GRASP (alpha = {args.alpha}): energy {total_energy(inst, S)}, "
          f"profit {total_profit(inst, S)} (T = {inst['T']}), {len(S)} runs, "
          f"feasible {is_feasible(inst, S)}")
    print(f"{stats['iterations']} iterations, {stats['failures']} failures, "
          f"best found at {stats['time_to_best']:.2f} s, time {stats['time']:.2f} s")
    if args.solution:
        write_solution(args.solution, S)


if __name__ == "__main__":
    main()
