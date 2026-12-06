from time import perf_counter
from Greedy import Greedy_Construction

def generate_remove(inst, S):
    P, E, T = inst["P"], inst["E"], inst["T"]
    total_profit = sum(sum(P[a - 1:b]) for a, b in S)
    moves = []

    for index, (c, d) in enumerate(S):
        block_profit = sum(P[c - 1:d])

        if total_profit - block_profit >= T:
            delta_energy = -sum(E[c - 1:d])
            new_S = S[:index] + S[index + 1:]
            moves.append((delta_energy, new_S))

    return moves


def generate_extend_remove(inst, S):
    N, U = inst["N"], inst["U"]
    P, E, T = inst["P"], inst["E"], inst["T"]
    total_profit = sum(sum(P[a - 1:b]) for a, b in S)
    moves = []

    for extend_index, (a, b) in enumerate(S):
        for left in range(max(1, b - U + 1), a + 1):
            for right in range(b, min(N, left + U - 1) + 1):
                if (left, right) == (a, b):
                    continue

                added_profit = sum(P[left - 1:a - 1]) + sum(P[b:right])
                added_energy = sum(E[left - 1:a - 1]) + sum(E[b:right])

                for remove_index, (c, d) in enumerate(S):
                    if remove_index == extend_index:
                        continue

                    compatible = True
                    for index, (start, end) in enumerate(S):
                        if index == extend_index or index == remove_index:
                            continue
                        if not (right <= start - 2 or left >= end + 2):
                            compatible = False
                            break

                    if not compatible:
                        continue

                    removed_profit = sum(P[c - 1:d])
                    if total_profit + added_profit - removed_profit < T:
                        continue

                    delta_energy = added_energy - sum(E[c - 1:d])

                    new_S = S.copy()
                    new_S[extend_index] = (left, right)
                    del new_S[remove_index]
                    moves.append((delta_energy, new_S))

    return moves


def local_search(inst, S, neighborhood, policy, max_time):
    if neighborhood not in ("Remove", "ExtendRemove", "Both"):
        raise ValueError(f"Unknown neighborhood: {neighborhood}")
    if policy not in ("First", "Best"):
        raise ValueError(f"Unknown policy: {policy}")

    S = list(S)
    start = perf_counter()

    while perf_counter() - start < max_time:
        if neighborhood == "Remove":
            moves = generate_remove(inst, S)
        elif neighborhood == "ExtendRemove":
            moves = generate_extend_remove(inst, S)
        else:
            moves = generate_remove(inst, S) + generate_extend_remove(inst, S)

        improving = [move for move in moves if move[0] < 0]
        if not improving:
            return S

        if policy == "First":
            chosen = improving[0]
        else:
            chosen = min(improving, key=lambda move: move[0])

        _, S = chosen

    return S

inst = {
    "N": 6,
    "L": 2,
    "U": 5,
    "T": 14,
    "P": [1, 9, 1, 3, 4, 5],
    "E": [1, 2, 2, 3, 3, 3],
}

S0 = Greedy_Construction(
    inst["N"], inst["L"], inst["U"], inst["T"], inst["P"], inst["E"]
)

if S0 is None:
    print("Greedy fail")
else:
    result = local_search(inst, S0, "Both", "Best", max_time=1)
    print("Greedy initial:", S0)
    print("Local search result:", result)