def Greedy_Construction(N, L, U, T, P, E):
    S = []
    profit = 0

    def compatible(a, b, skip_index=None):
        for index, (c, d) in enumerate(S):
            if index == skip_index:
                continue
            if not (b <= c - 2 or a >= d + 2):
                return False
        return True

    while profit < T:
        candidates = []

        for a in range(1, N + 1):
            for b in range(a + L - 1, min(N, a + U - 1) + 1):
                if compatible(a, b):
                    delta_profit = sum(P[a - 1:b])
                    delta_energy = sum(E[a - 1:b])
                    candidates.append((None, (a, b), delta_profit, delta_energy))

        for index, (a, b) in enumerate(S):
            old_profit = sum(P[a - 1:b])
            old_energy = sum(E[a - 1:b])

            for left in range(max(1, b - U + 1), a + 1):
                for right in range(b, min(N, left + U - 1) + 1):
                    if (left, right) == (a, b):
                        continue
                    if not compatible(left, right, skip_index=index):
                        continue

                    delta_profit = sum(P[left - 1:right]) - old_profit
                    delta_energy = sum(E[left - 1:right]) - old_energy
                    candidates.append(
                        (index, (left, right), delta_profit, delta_energy)
                    )

        if not candidates:
            return None

        best_score = float("-inf")
        for index, block, delta_profit, delta_energy in candidates:
            if delta_energy > 0:
                score = delta_profit / delta_energy
            elif delta_profit > 0:
                score = float("inf")
            else:
                score = 0

            if score > best_score:
                best_score = score
                chosen = (index, block, delta_profit)

        index, block, delta_profit = chosen
        if index is None:
            S.append(block)
        else:
            S[index] = block

        profit += delta_profit

    return S