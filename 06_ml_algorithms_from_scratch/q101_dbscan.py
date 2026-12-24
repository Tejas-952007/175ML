"""Q101: Implement DBSCAN basics."""

import math
from typing import Sequence


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def dbscan(
    X: Sequence[Sequence[float]], eps: float = 1.0, min_samples: int = 2
) -> list[int]:
    """Density-based clustering; noise points are labeled -1."""
    n = len(X)
    labels = [-2] * n  # -2 = unvisited, -1 = noise

    def region_query(idx: int) -> list[int]:
        return [j for j in range(n) if _dist(X[idx], X[j]) <= eps]

    cluster_id = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        neighbors = region_query(i)
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        queue = list(neighbors)
        k = 0
        while k < len(queue):
            q = queue[k]
            k += 1
            if labels[q] == -1:
                labels[q] = cluster_id
            elif labels[q] == -2:
                labels[q] = cluster_id
                q_neighbors = region_query(q)
                if len(q_neighbors) >= min_samples:
                    queue.extend(nb for nb in q_neighbors if nb not in queue)
        cluster_id += 1
    return labels


if __name__ == "__main__":
    pts = [
        [0.0, 0.0], [0.2, 0.1], [0.1, 0.3],
        [5.0, 5.0], [5.1, 5.2], [5.2, 4.9],
        [20.0, 20.0],
    ]
    labels = dbscan(pts, eps=0.5, min_samples=2)
    assert labels[0] == labels[1] == labels[2] >= 0
    assert labels[3] == labels[4] == labels[5] >= 0
    assert labels[0] != labels[3]
    assert labels[6] == -1
