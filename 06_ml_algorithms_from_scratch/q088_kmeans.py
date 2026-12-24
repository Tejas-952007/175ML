"""Q088: Implement K-Means Clustering."""

import random
from typing import Sequence


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((ai - bi) ** 2 for ai, bi in zip(a, b))


class KMeans:
    """Lloyd's K-Means clustering algorithm."""

    def __init__(
        self, n_clusters: int = 2, max_iters: int = 100, seed: int = 42
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.seed = seed
        self.centroids_: list[list[float]] = []
        self.labels_: list[int] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "KMeans":
        n = len(X)
        if n < self.n_clusters:
            raise ValueError("number of samples must be >= n_clusters")
        rng = random.Random(self.seed)
        init_idxs = rng.sample(range(n), self.n_clusters)
        self.centroids_ = [list(X[i]) for i in init_idxs]
        dims = len(X[0])

        for _ in range(self.max_iters):
            labels = [
                min(range(self.n_clusters), key=lambda c: _sq_dist(row, self.centroids_[c]))
                for row in X
            ]
            new_centroids: list[list[float]] = []
            for c in range(self.n_clusters):
                members = [X[i] for i, lbl in enumerate(labels) if lbl == c]
                if not members:
                    new_centroids.append(self.centroids_[c][:])
                else:
                    new_centroids.append(
                        [sum(r[d] for r in members) / len(members) for d in range(dims)]
                    )
            if new_centroids == self.centroids_:
                self.labels_ = labels
                break
            self.centroids_ = new_centroids
            self.labels_ = labels
        return self


if __name__ == "__main__":
    pts = [[0.0, 0.0], [0.2, 0.1], [10.0, 10.0], [10.1, 9.9]]
    km = KMeans(n_clusters=2, seed=42).fit(pts)
    assert km.labels_[0] == km.labels_[1]
    assert km.labels_[2] == km.labels_[3]
    assert km.labels_[0] != km.labels_[2]
