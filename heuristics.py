"""
AMMM course project - Greedy and Greedy + Local Search.

Usage:
    python heuristics.py <instance.dat> <output.sol> [--ls Remove|ExtendRemove] [--policy First|Best]

Blocks (runs) are tuples (a, b) with 1 <= a <= b <= N, both included.
"""

import argparse
import re
import time


# ---------------------------------------------------------------------------
# Instance: reading the .dat file (same format as the OPL model)
# ---------------------------------------------------------------------------
class Instance:
    def __init__(self, path):
        text = open(path, encoding="utf-8").read()
        self.N = self._int(text, "N")
        self.L = self._int(text, "L")
        self.U = self._int(text, "U")
        self.T = self._int(text, "T")
        P = self._list(text, "P")
        E = self._list(text, "E")
        # 1-based lists: P[1..N], E[1..N] (index 0 unused), like in the pseudocode
        self.P = [0] + P
        self.E = [0] + E
        # Prefix sums: sum of P[a..b] = prefP[b] - prefP[a-1]  (O(1) per block)
        self.prefP = [0] * (self.N + 1)
        self.prefE = [0] * (self.N + 1)
        for i in range(1, self.N + 1):
            self.prefP[i] = self.prefP[i - 1] + self.P[i]
            self.prefE[i] = self.prefE[i - 1] + self.E[i]

    @staticmethod
    def _int(text, name):
        return int(re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", text).group(1))

    @staticmethod
    def _list(text, name):
        body = re.search(rf"\b{name}\s*=\s*\[(.*?)\]\s*;", text, re.S).group(1)
        return [int(v) for v in re.findall(r"-?\d+", body)]

    def profit(self, a, b):
        """Total profit of periods a..b (both included)."""
        return self.prefP[b] - self.prefP[a - 1]

    def energy(self, a, b):
        """Total energy of periods a..b (both included)."""
        return self.prefE[b] - self.prefE[a - 1]


# ---------------------------------------------------------------------------
# Helpers on solutions (a solution is a list of blocks)
# ---------------------------------------------------------------------------
def compatible(block, other):
    """True if the two blocks keep at least one OFF period between them."""
    a, b = block
    c, d = other
    return b <= c - 2 or a >= d + 2


def total_profit(inst, S):
    return sum(inst.profit(a, b) for a, b in S)


def total_energy(inst, S):
    return sum(inst.energy(a, b) for a, b in S)


def is_feasible(inst, S):
    """Full check, useful for testing: lengths, separation, profit."""
    blocks = sorted(S)
    for a, b in blocks:
        if not (inst.L <= b - a + 1 <= inst.U) or a < 1 or b > inst.N:
            return False
    for k in range(len(blocks) - 1):
        if not compatible(blocks[k], blocks[k + 1]):
            return False
    return total_profit(inst, S) >= inst.T


def write_solution(path, S):
    with open(path, "w", encoding="utf-8") as f:
        for a, b in sorted(S):
            f.write(f"{a} {b}\n")


# ---------------------------------------------------------------------------
# Greedy constructive (pseudocode: Greedy_Construction in the notebook)
# ---------------------------------------------------------------------------
def ratio(dP, dE):
    """Greedy function: profit gained per unit of energy spent (to be maximized).
    A move that costs no energy is the best possible (if it brings profit)."""
    if dE == 0:
        return float("inf") if dP > 0 else 0.0
    return dP / dE


def greedy_value(inst, a, b):
    """q(a, b) = profit / energy of a whole block."""
    return ratio(inst.profit(a, b), inst.energy(a, b))


def all_blocks(inst):
    """All blocks [a, b] with L <= length <= U."""
    blocks = []
    for a in range(1, inst.N + 1):
        for length in range(inst.L, inst.U + 1):
            b = a + length - 1
            if b <= inst.N:
                blocks.append((a, b))
    return blocks


def construction_candidates(inst, S, blocks):
    """All candidate moves of one construction step, as tuples (dP, dE, new_S):
       - ADD a new block that keeps one OFF period from every block of S;
       - EXTEND a block of S to a longer one (length <= U), still separated from the others.
    Used by the greedy (best candidate) and later by GRASP (random candidate from the RCL)."""
    candidates = []

    # 'busy' periods: ON in S, or right next to a block of S (a new block cannot touch them)
    busy = [0] * (inst.N + 2)
    for (c, d) in S:
        for i in range(max(1, c - 1), min(inst.N, d + 1) + 1):
            busy[i] = 1
    pref_busy = [0] * (inst.N + 1)
    for i in range(1, inst.N + 1):
        pref_busy[i] = pref_busy[i - 1] + busy[i]

    # ADD: a new block is compatible with S if none of its periods is busy
    for (a, b) in blocks:
        if pref_busy[b] - pref_busy[a - 1] == 0:
            candidates.append((inst.profit(a, b), inst.energy(a, b), S + [(a, b)]))

    # EXTEND: grow a block towards its neighbours, keeping one OFF period from them
    ordered = sorted(S)
    for k, (a, b) in enumerate(ordered):
        lo = ordered[k - 1][1] + 2 if k > 0 else 1                 # previous block ends at d: start >= d + 2
        hi = ordered[k + 1][0] - 2 if k + 1 < len(ordered) else inst.N  # next block starts at c: end <= c - 2
        others = ordered[:k] + ordered[k + 1:]
        for a2 in range(max(lo, b - inst.U + 1), a + 1):
            for b2 in range(b, min(hi, a2 + inst.U - 1) + 1):
                if (a2, b2) == (a, b):
                    continue
                dP = inst.profit(a2, b2) - inst.profit(a, b)      # profit of the added periods
                dE = inst.energy(a2, b2) - inst.energy(a, b)      # energy of the added periods
                candidates.append((dP, dE, others + [(a2, b2)]))
    return candidates


def greedy_construction(inst):
    """Returns a list of blocks, or None if the construction fails.
    At each step: take the candidate (add a block or extend one) with the highest dP/dE."""
    S = []
    profit = 0
    blocks = all_blocks(inst)
    while profit < inst.T:
        candidates = construction_candidates(inst, S, blocks)
        if not candidates:
            return None                                            # construction failure
        dP, dE, new_S = max(candidates, key=lambda m: ratio(m[0], m[1]))
        S = new_S
        profit += dP
    return S


# ---------------------------------------------------------------------------
# Local search (pseudocode: GenerateRemove, GenerateExtendRemove, LocalSearch)
# A move is a tuple (deltaE, new_solution).
# ---------------------------------------------------------------------------
def generate_remove(inst, S):
    moves = []
    profit = total_profit(inst, S)
    for (c, d) in S:
        if profit - inst.profit(c, d) >= inst.T:
            deltaE = -inst.energy(c, d)
            new_S = [other for other in S if other != (c, d)]
            moves.append((deltaE, new_S))
    return moves


def generate_extend_remove(inst, S):
    moves = []
    profit = total_profit(inst, S)

    # Loop 1: the block we extend
    for (a, b) in S:

        # Loop 2: every longer version (a2, b2) of it: a2 goes back from a, b2 goes forward from b
        for a2 in range(max(1, b - inst.U + 1), a + 1):
            for b2 in range(b, min(inst.N, a2 + inst.U - 1) + 1):
                if (a2, b2) == (a, b) or b2 - a2 + 1 < inst.L:
                    continue                  # not an extension, or too short

                # Loop 3: the (other) block we remove
                for (c, d) in S:
                    if (c, d) == (a, b):
                        continue
                    rest = [o for o in S if o != (a, b) and o != (c, d)]

                    # Check 1: the extended block keeps one OFF period from every remaining block
                    if not all(compatible((a2, b2), o) for o in rest):
                        continue

                    # Check 2: the new profit still reaches T
                    new_profit = profit + inst.profit(a2, b2) - inst.profit(a, b) - inst.profit(c, d)
                    if new_profit < inst.T:
                        continue

                    # Energy change and new solution
                    deltaE = inst.energy(a2, b2) - inst.energy(a, b) - inst.energy(c, d)
                    new_S = rest + [(a2, b2)]
                    moves.append((deltaE, new_S))
    return moves


def local_search(inst, S, neighborhood, policy, max_time):
    start = time.time()
    while time.time() - start < max_time:
        # 1. Generate all feasible moves of the chosen neighborhood
        if neighborhood == "Remove":
            moves = generate_remove(inst, S)
        elif neighborhood == "ExtendRemove":
            moves = generate_extend_remove(inst, S)
        else:                                   # "Both": moves of both neighborhoods in one list
            moves = generate_remove(inst, S) + generate_extend_remove(inst, S)

        # 2. Keep only the moves that lower the energy
        improving = [m for m in moves if m[0] < 0]

        # 3. No improving move: S is a local optimum
        if not improving:
            return S

        # 4. Choose the move according to the policy
        if policy == "First":
            chosen = improving[0]                              # first one found
        else:
            chosen = min(improving, key=lambda m: m[0])        # lowest deltaE

        # 5. Apply it: chosen = (deltaE, new_S)
        S = chosen[1]
    return S


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance")
    parser.add_argument("solution")
    parser.add_argument("--ls", choices=["Remove", "ExtendRemove", "Both"], default=None)
    parser.add_argument("--policy", choices=["First", "Best"], default="First")
    parser.add_argument("--time", type=float, default=60.0)
    args = parser.parse_args()

    inst = Instance(args.instance)
    t0 = time.time()
    S = greedy_construction(inst)
    if S is None:
        print("Greedy: construction failure")
        return
    print(f"Greedy: blocks {sorted(S)}, energy {total_energy(inst, S)}")

    if args.ls:
        S = local_search(inst, S, args.ls, args.policy, args.time)
        print(f"Greedy + LS ({args.ls}, {args.policy}): blocks {sorted(S)}, "
              f"energy {total_energy(inst, S)}")

    print(f"Feasible: {is_feasible(inst, S)}, time {time.time() - t0:.4f} s")
    write_solution(args.solution, S)


if __name__ == "__main__":
    main()
