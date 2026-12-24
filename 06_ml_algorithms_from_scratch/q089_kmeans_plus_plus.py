"""Q089: Implement K-Means++ initialization."""

import random
from typing import Sequence


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((ai - bi) ** 2 for ai, bi in zip(a, b))


def kmeans_plus_plus_init(
    X: Sequence[Sequence[float]], k: int, seed: int = 42
) -> list[list[float]]:
    """Select k initial centroids with probability proportional to D(x)^2."""
    n = len(X)
    if k < 1 or k > n:
        raise ValueError("k must satisfy 1 <= k <= len(X)")

    rng = random.Random(seed)
    centroids: list[list[float]] = [list(X[rng.randrange(n)])]

    for _ in range(1, k):
        sq_dists = [min(_sq_dist(row, c) for c in centroids) for row in X]
        total = sum(sq_dists)
        if total == 0.0:
            centroids.append(list(X[rng.randrange(n)]))
            continue
        target = rng.random() * total
        running = 0.0
        for row, d2 in zip(X, sq_dists):
            running += d2
            if running >= target:
                centroids.append(list(row))
                break
    return centroids


if __name__ == "__main__":
    # Three well-separated clusters
    X = [
        [0.0, 0.0], [0.1, 0.1],
        [10.0, 0.0], [10.1, 0.1],
        [0.0, 10.0], [0.1, 10.1],
    ]
    cents = kmeans_plus_plus_init(X, k=3, seed=42)
    assert len(cents) == 3
    # Centroids should come from distinct clusters (pairwise distance > 5)
    for i in range(3):
        for j in range(i + 1, 3):
            assert _sq_dist(cents[i], cents[j]) > 25.0
