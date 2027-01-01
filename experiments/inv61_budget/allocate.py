"""One program per task. Solve the multiple-choice knapsack exactly."""
import numpy as np


def select(groups, limit):
    dp = np.full(limit+1, -np.inf)
    dp[0] = 0.
    history = []
    for group in groups:
        new = np.full_like(dp, -np.inf)
        chosen = np.full(len(dp), -1, dtype=int)
        for i, (cost, score) in enumerate(group):
            if cost > limit:
                continue
            values = dp[:len(dp)-cost] + score
            better = values > new[cost:]
            new[cost:][better] = values[better]
            chosen[cost:][better] = i
        history.append(chosen)
        dp = new
    j = int(dp.argmax())
    assert np.isfinite(dp[j])
    result = []
    for group, chosen in zip(reversed(groups), reversed(history)):
        i = int(chosen[j])
        assert i >= 0
        result.append(i)
        j -= group[i][0]
    assert j == 0
    return result[::-1]


if __name__ == '__main__':
    from itertools import product
    rng = np.random.default_rng(42)
    for _ in range(100):
        groups = [[(1, 0)] + [(int(rng.integers(1, 18)), int(rng.integers(-2, 8))) for _ in range(4)] for _ in range(4)]
        got = [g[i] for g, i in zip(groups, select(groups, 20))]
        def rank(combo):
            return sum(v for c, v in combo), -sum(c for c, v in combo)
        assert rank(got) == max(rank(c) for c in product(*groups) if rank(c)[1] >= -20)
    print('100 exhaustive checks OK')
