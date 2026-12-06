from math import inf
from random import Random
from time import perf_counter

from LocalSearch import local_search


def grasp_construction(inst, alpha, rng, deadline):
    N, L, U, T = inst["N"], inst["L"], inst["U"], inst["T"]
    P, E = inst["P"], inst["E"]
    S = []
    profit = 0

    while profit < T:
        candidates = []

        for a in range(1, N - L + 2):
            last_end = min(N, a + U - 1)

            for b in range(a + L - 1, last_end + 1):
                if perf_counter() >= deadline:
                    return None

                compatible = True
                for c, d in S:
                    if not (b <= c - 2 or a >= d + 2):
                        compatible = False
                        break

                if not compatible:
                    continue

                block_profit = sum(P[a - 1:b])
                block_energy = sum(E[a - 1:b])

                if block_energy > 0:
                    score = block_profit / block_energy
                elif block_profit > 0:
                    score = inf
                else:
                    score = 0

                candidates.append((a, b, block_profit, score))

        if not candidates or perf_counter() >= deadline:
            return None

        q_max = max(candidate[3] for candidate in candidates)

        if alpha == 1:
            rcl = candidates
        elif q_max == inf:
            rcl = [candidate for candidate in candidates if candidate[3] == inf]
        else:
            q_min = min(candidate[3] for candidate in candidates)
            threshold = q_max - alpha * (q_max - q_min)
            rcl = [
                candidate for candidate in candidates
                if candidate[3] >= threshold
            ]

        a, b, block_profit, _ = rng.choice(rcl)
        S.append((a, b))
        profit += block_profit

    return S


def grasp(inst, alpha, use_ls, max_time, neighborhood="Both",
          policy="Best", seed=None):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    rng = Random(seed)
    deadline = perf_counter() + max_time
    best = None
    best_energy = inf
    iteration = 0

    while perf_counter() < deadline:
        iteration += 1
        alpha_it = 0 if iteration == 1 else alpha
        S = grasp_construction(inst, alpha_it, rng, deadline)

        if S is None:
            continue

        remaining = deadline - perf_counter()
        if use_ls and remaining > 0:
            S = local_search(inst, S, neighborhood, policy, remaining)

        energy = sum(sum(inst["E"][a - 1:b]) for a, b in S)
        if energy < best_energy:
            best = S
            best_energy = energy

    return best, iteration

inst = {
    "N": 6,
    "L": 2,
    "U": 5,
    "T": 14,
    "P": [1, 9, 1, 3, 4, 5],
    "E": [1, 2, 2, 3, 3, 3],
}

best, iterations = grasp(
    inst, alpha=0.25, use_ls=True, max_time=10,
    neighborhood="Both", policy="Best", seed=42,
)


print("Best solution:", best)
print("Iterations:", iterations)