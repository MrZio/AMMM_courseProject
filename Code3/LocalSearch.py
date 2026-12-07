"""
Local search (VND) for the machine ON/OFF scheduling problem.

Usage:
    python LocalSearch.py <instance.dat> [<output.sol>] [--time SEC] [--seed S] [--k K]

Runs the greedy constructive algorithm (Greedy.py), then improves it with local search.

A solution is a dict:
    runs   : sorted list of runs (a, b), L <= b - a + 1 <= U, a_{k+1} >= b_k + 2
    x      : x[1..N] in {0, 1} (x[0] = x[N + 1] = 0)
    profit, energy
Zone of run k: [lo_k, hi_k] with lo_k = b_{k-1} + 2 (or 1), hi_k = a_{k+1} - 2 (or N).
A run that stays inside its zone keeps one OFF period from its neighbours.

A move with energy change dE and profit change dP is improving iff
    profit + dP >= T  and  (dE < 0  or  (dE == 0 and dP > 0)).

Neighbourhoods (VND order):
    N1 Shift   : [a, b] -> [a + d, b + d] inside its zone.
    N2 Resize  : [a, b] -> [a', b'] inside its zone, a - U <= a', b' <= b + U, L <= b' - a' + 1 <= U.
    N3 Relocate: remove run r and insert the block [s, e] (L..U long) with minimum energy
                 such that P(s, e) >= T - (profit - P_r); just remove r if profit - P_r >= T.
    N4 Exchange: shrink (or remove) run i and extend run j (|i - j| <= K) at the same time.

Sweep: runs in random order; for each run, apply its best improving move of the
neighbourhood. If a sweep of N_k improves, go back to N1, otherwise go to N_{k+1}.
Stop when N4 does not improve or when the time limit is reached.
"""

import argparse
import bisect
from random import Random
from time import perf_counter

from Greedy import (read_instance, seg_profit, seg_energy, total_energy, total_profit,
                    is_feasible, write_solution, greedy_construction)


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------
def new_solution(inst, runs):
    sol = {"runs": [], "x": [0] * (inst["N"] + 2), "profit": 0, "energy": 0}
    for run in runs:
        insert_run(inst, sol, run)
    return sol


def set_periods(inst, sol, s, e, value):
    for i in range(s, e + 1):
        sol["x"][i] = value
    sign = 1 if value else -1
    sol["profit"] += sign * seg_profit(inst, s, e)
    sol["energy"] += sign * seg_energy(inst, s, e)


def insert_run(inst, sol, run):
    bisect.insort(sol["runs"], run)
    set_periods(inst, sol, run[0], run[1], 1)


def remove_run(inst, sol, k):
    a, b = sol["runs"].pop(k)
    set_periods(inst, sol, a, b, 0)


def replace_run(inst, sol, k, new):
    """Replace run k by `new` (inside the zone of run k, so the order is kept)."""
    a, b = sol["runs"][k]
    set_periods(inst, sol, a, b, 0)
    sol["runs"][k] = new
    set_periods(inst, sol, new[0], new[1], 1)


def index_of(sol, run):
    k = bisect.bisect_left(sol["runs"], run)
    return k if k < len(sol["runs"]) and sol["runs"][k] == run else -1


def zone(inst, sol, k):
    runs = sol["runs"]
    lo = runs[k - 1][1] + 2 if k > 0 else 1
    hi = runs[k + 1][0] - 2 if k + 1 < len(runs) else inst["N"]
    return lo, hi


def delta(inst, old, new):
    """(dE, dP) of replacing run `old` by run `new` (None = removed)."""
    dP = (seg_profit(inst, *new) if new else 0) - seg_profit(inst, *old)
    dE = (seg_energy(inst, *new) if new else 0) - seg_energy(inst, *old)
    return dE, dP


def improving(dE, dP, slack):
    return dP >= -slack and (dE < 0 or (dE == 0 and dP > 0))


# ---------------------------------------------------------------------------
# Moves of one run k
# ---------------------------------------------------------------------------
def shift_moves(inst, sol, k):
    a, b = sol["runs"][k]
    lo, hi = zone(inst, sol, k)
    n = b - a + 1
    for s in range(lo, hi - n + 2):
        if s != a:
            yield (s, s + n - 1)


def resize_moves(inst, sol, k):
    L, U = inst["L"], inst["U"]
    a, b = sol["runs"][k]
    lo, hi = zone(inst, sol, k)
    lo, hi = max(lo, a - U), min(hi, b + U)
    for s in range(lo, hi - L + 2):
        for e in range(s + L - 1, min(s + U - 1, hi) + 1):
            if (s, e) != (a, b):
                yield (s, e)


def shrink_moves(inst, sol, k):
    """Sub-runs of run k (length >= L), and None (= remove run k)."""
    L = inst["L"]
    a, b = sol["runs"][k]
    yield None
    for s in range(a, b - L + 2):
        for e in range(s + L - 1, b + 1):
            if (s, e) != (a, b):
                yield (s, e)


def grow_moves(inst, sol, k):
    """Longer versions of run k inside its zone (length <= U)."""
    U = inst["U"]
    a, b = sol["runs"][k]
    lo, hi = zone(inst, sol, k)
    for s in range(max(lo, b - U + 1), a + 1):
        for e in range(b, min(hi, s + U - 1) + 1):
            if (s, e) != (a, b):
                yield (s, e)


# ---------------------------------------------------------------------------
# Neighbourhoods: one sweep over the runs, returns True if the solution improved
# ---------------------------------------------------------------------------
def single_run_sweep(inst, sol, rng, moves, deadline):
    """N1 (moves = shift_moves) / N2 (moves = resize_moves)."""
    improved = False
    order = list(sol["runs"])
    rng.shuffle(order)
    for run in order:
        if perf_counter() >= deadline:
            break
        k = index_of(sol, run)
        if k < 0:
            continue
        slack = sol["profit"] - inst["T"]
        best, best_key = None, None
        for new in moves(inst, sol, k):
            dE, dP = delta(inst, run, new)
            if improving(dE, dP, slack) and (best_key is None or (dE, -dP) < best_key):
                best, best_key = new, (dE, -dP)
        if best is not None:
            replace_run(inst, sol, k, best)
            improved = True
    return improved


def free_blocks(inst, sol):
    """All blocks [s, e] (L..U long, P > 0) inside the free zones, sorted by profit,
    and suf[i] = index of the block with minimum energy among blocks[i:]."""
    L, U = inst["L"], inst["U"]
    runs = sol["runs"]
    blocks = []
    for k in range(len(runs) + 1):
        lo = runs[k - 1][1] + 2 if k > 0 else 1
        hi = runs[k][0] - 2 if k < len(runs) else inst["N"]
        for s in range(lo, hi - L + 2):
            for e in range(s + L - 1, min(s + U - 1, hi) + 1):
                p = seg_profit(inst, s, e)
                if p > 0:
                    blocks.append((p, seg_energy(inst, s, e), s, e))
    blocks.sort()
    keys = [blk[0] for blk in blocks]
    suf = [0] * len(blocks)
    best = -1
    for i in range(len(blocks) - 1, -1, -1):
        if best < 0 or blocks[i][1] < blocks[best][1]:
            best = i
        suf[i] = best
    return blocks, keys, suf


def block_fits(inst, sol, s, e, ignore=None):
    """True if periods s-1 .. e+1 are OFF (periods of run `ignore` count as OFF)."""
    x = sol["x"]
    for i in range(max(s - 1, 1), min(e + 1, inst["N"]) + 1):
        if x[i] and not (ignore and ignore[0] <= i <= ignore[1]):
            return False
    return True


def relocate_sweep(inst, sol, rng, deadline):
    """N3: remove a run and insert the cheapest block that keeps profit >= T."""
    L, U, T = inst["L"], inst["U"], inst["T"]
    blocks, keys, suf = free_blocks(inst, sol)
    improved = False
    order = list(sol["runs"])
    rng.shuffle(order)
    for run in order:
        if perf_counter() >= deadline:
            break
        k = index_of(sol, run)
        if k < 0:
            continue
        a, b = run
        Pr, Er = seg_profit(inst, a, b), seg_energy(inst, a, b)
        need = T - (sol["profit"] - Pr)
        if need <= 0:                            # removing the run is enough
            if Er > 0:
                remove_run(inst, sol, k)
                improved = True
            continue

        cand = None                              # (E, -P, s, e)
        # (a) cheapest free block with P >= need (blocks computed at the start of the sweep)
        i = bisect.bisect_left(keys, need)
        if i < len(blocks):
            p, en, s, e = blocks[suf[i]]
            if block_fits(inst, sol, s, e, ignore=run):
                cand = (en, -p, s, e)
        # (b) blocks in the zone freed by the run (overlapping [a - 1, b + 1])
        lo, hi = zone(inst, sol, k)
        for s in range(max(lo, a - U), min(b + 1, hi) + 1):
            for e in range(max(s + L - 1, a - 1), min(s + U - 1, hi) + 1):
                p = seg_profit(inst, s, e)
                if p >= need and (s, e) != run:
                    c = (seg_energy(inst, s, e), -p, s, e)
                    if cand is None or c < cand:
                        cand = c
        if cand is None:
            continue

        en, minus_p, s, e = cand
        dE, dP = en - Er, -minus_p - Pr
        if improving(dE, dP, sol["profit"] - T):
            remove_run(inst, sol, k)
            insert_run(inst, sol, (s, e))
            improved = True
    return improved


def exchange_sweep(inst, sol, rng, K, deadline):
    """N4: shrink / remove run i and extend run j (|i - j| <= K) at the same time.
    Extensions of j are sorted by dP with suffix minima of (dE, -dP), so the best
    partner of each shrink is found with a binary search."""
    improved = False
    order = list(sol["runs"])
    rng.shuffle(order)
    for run in order:
        if perf_counter() >= deadline:
            break
        i = index_of(sol, run)
        if i < 0:
            continue
        shrinks = [(new,) + delta(inst, run, new) for new in shrink_moves(inst, sol, i)]
        slack = sol["profit"] - inst["T"]
        best = None                              # (dE, -dP, j, new_i, new_j)
        for j in range(max(0, i - K), min(len(sol["runs"]), i + K + 1)):
            if j == i:
                continue
            rj = sol["runs"][j]
            grows = []
            for new in grow_moves(inst, sol, j):
                dE, dP = delta(inst, rj, new)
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
            for new_i, dEi, dPi in shrinks:
                t = bisect.bisect_left(gkeys, -slack - dPi)   # need dPi + dPj >= -slack
                if t == len(grows):
                    continue
                dPj, dEj, new_j = grows[suf[t]]
                dE, dP = dEi + dEj, dPi + dPj
                if improving(dE, dP, slack) and (best is None or (dE, -dP) < best[:2]):
                    best = (dE, -dP, j, new_i, new_j)
        if best is not None:
            _, _, j, new_i, new_j = best
            replace_run(inst, sol, j, new_j)                 # index i is not changed by this
            if new_i is None:
                remove_run(inst, sol, i)
            else:
                replace_run(inst, sol, i, new_i)
            improved = True
    return improved


# ---------------------------------------------------------------------------
# VND
# ---------------------------------------------------------------------------
def local_search(inst, S, max_time, rng=None, K=3, stats=None):
    """Improves the list of runs S; returns the new list of runs."""
    rng = rng or Random(0)
    deadline = perf_counter() + max_time
    sol = new_solution(inst, S)
    neighbourhoods = [
        ("shift", lambda: single_run_sweep(inst, sol, rng, shift_moves, deadline)),
        ("resize", lambda: single_run_sweep(inst, sol, rng, resize_moves, deadline)),
        ("relocate", lambda: relocate_sweep(inst, sol, rng, deadline)),
        ("exchange", lambda: exchange_sweep(inst, sol, rng, K, deadline)),
    ]
    k = 0
    while k < len(neighbourhoods) and perf_counter() < deadline:
        name, sweep = neighbourhoods[k]
        if sweep():
            if stats is not None:
                stats[name] = stats.get(name, 0) + 1
            k = 0                                            # improved: back to N1
        else:
            k += 1                                           # next neighbourhood
    return list(sol["runs"])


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
    args = parser.parse_args()

    inst = read_instance(args.instance)
    start = perf_counter()
    S0 = greedy_construction(inst)
    t_greedy = perf_counter() - start
    if S0 is None:
        print(f"Greedy: construction failure, time {t_greedy:.4f} s")
        return

    stats = {}
    S = local_search(inst, S0, args.time, Random(args.seed), args.k, stats)
    t_total = perf_counter() - start

    print(f"Greedy: energy {total_energy(inst, S0)}, time {t_greedy:.4f} s")
    print(f"Greedy + LS: energy {total_energy(inst, S)}, profit {total_profit(inst, S)} "
          f"(T = {inst['T']}), {len(S)} runs, feasible {is_feasible(inst, S)}, "
          f"time {t_total:.4f} s, improving sweeps {stats}")
    if args.solution:
        write_solution(args.solution, S)


if __name__ == "__main__":
    main()
