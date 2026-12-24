"""Q057: Calculate covariance between two variables."""

from typing import Sequence


def covariance(x: Sequence[float], y: Sequence[float], ddof: int = 1) -> float:
    """Return covariance between two equal-length sequences."""
    n = len(x)
    if n != len(y):
        raise ValueError("x and y must have the same length")
    if n - ddof <= 0:
        raise ValueError("len(x) must be greater than ddof")

    mean_x = sum(x) / n
    mean_y = sum(y) / n
    return sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / (n - ddof)


if __name__ == "__main__":
    assert abs(covariance([1, 2, 3], [2, 4, 6], ddof=1) - 2.0) < 1e-9
    assert abs(covariance([1, 2, 3], [6, 4, 2], ddof=0) - (-4.0 / 3.0)) < 1e-9
    assert covariance([1, 2, 3], [5, 5, 5]) == 0.0
