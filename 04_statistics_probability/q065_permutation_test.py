"""Q065: Implement a permutation test."""

import random
from typing import Sequence


def permutation_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    n_permutations: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided permutation test p-value for difference in means."""
    if not group_a or not group_b or n_permutations <= 0:
        raise ValueError("groups must be non-empty and n_permutations positive")

    n_a = len(group_a)
    obs_diff = abs(sum(group_a) / n_a - sum(group_b) / len(group_b))
    combined = list(group_a) + list(group_b)
    rng = random.Random(seed)

    extreme = 0
    for _ in range(n_permutations):
        rng.shuffle(combined)
        perm_a = combined[:n_a]
        perm_b = combined[n_a:]
        diff = abs(sum(perm_a) / n_a - sum(perm_b) / len(perm_b))
        if diff >= obs_diff - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_permutations + 1)


if __name__ == "__main__":
    p_sig = permutation_test([1, 2, 3, 2, 1], [10, 11, 12, 11, 10], seed=42)
    assert p_sig < 0.05
    p_null = permutation_test([1, 2, 3, 4], [1.1, 2.1, 2.9, 4.0], seed=42)
    assert p_null > 0.5
