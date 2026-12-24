"""Q078: Implement feature selection using correlation."""

import math
from typing import Sequence


def _abs_pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    dx = [xi - mx for xi in x]
    dy = [yi - my for yi in y]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return 0.0 if denom == 0.0 else abs(sum(a * b for a, b in zip(dx, dy)) / denom)


def select_features_by_correlation(
    X: Sequence[Sequence[float]], y: Sequence[float], threshold: float = 0.5
) -> list[int]:
    """Return indices of features whose |Pearson r| with y is >= threshold."""
    if not X or len(X) != len(y):
        raise ValueError("X and y must be non-empty and have equal length")
    n_features = len(X[0])
    selected: list[int] = []
    for j in range(n_features):
        col = [row[j] for row in X]
        if _abs_pearson(col, y) >= threshold:
            selected.append(j)
    return selected


if __name__ == "__main__":
    # f0: perfectly correlated with y, f1: uncorrelated, f2: negatively correlated
    X = [
        [1.0, 5.0, 10.0],
        [2.0, 1.0, 8.0],
        [3.0, 5.0, 6.0],
        [4.0, 1.0, 4.0],
    ]
    y = [2.0, 4.0, 6.0, 8.0]
    assert select_features_by_correlation(X, y, threshold=0.8) == [0, 2]
