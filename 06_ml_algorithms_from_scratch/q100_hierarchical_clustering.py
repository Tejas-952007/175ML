"""Q100: Implement Hierarchical Clustering."""

import math
from typing import Sequence


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def agglomerative_clustering(
    X: Sequence[Sequence[float]], n_clusters: int = 2
) -> list[int]:
    """Bottom-up agglomerative clustering using single-linkage distance."""
    n = len(X)
    if not 1 <= n_clusters <= n:
        raise ValueError("n_clusters must satisfy 1 <= n_clusters <= len(X)")

    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > n_clusters:
        best_dist = float("inf")
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = min(_euclidean(X[a], X[b]) for a in clusters[i] for b in clusters[j])
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    labels = [0] * n
    for cid, members in enumerate(clusters):
        for idx in members:
            labels[idx] = cid
    return labels


if __name__ == "__main__":
    pts = [[0.0, 0.0], [0.1, 0.2], [10.0, 10.0], [10.2, 9.9]]
    labels = agglomerative_clustering(pts, n_clusters=2)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
