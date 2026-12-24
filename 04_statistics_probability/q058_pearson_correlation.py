"""Q058: Calculate Pearson correlation coefficient."""

import math
from typing import Sequence


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Return the Pearson correlation coefficient r in [-1, 1]."""
    n = len(x)
    if n != len(y) or n == 0:
        raise ValueError("x and y must be non-empty and have the same length")

    mean_x = sum(x) / n
    mean_y = sum(y) / n
    dx = [xi - mean_x for xi in x]
    dy = [yi - mean_y for yi in y]

    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom == 0.0:
        raise ValueError("standard deviation of x and y must be non-zero")
    return sum(a * b for a, b in zip(dx, dy)) / denom


if __name__ == "__main__":
    assert abs(pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-9
    assert abs(pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]) - (-1.0)) < 1e-9
    assert abs(pearson_correlation([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4])) < 1e-9
