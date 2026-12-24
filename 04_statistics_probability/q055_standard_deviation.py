"""Q055: Calculate standard deviation."""

import math
from typing import Sequence


def standard_deviation(values: Sequence[float], ddof: int = 0) -> float:
    """Return population (ddof=0) or sample (ddof=1) standard deviation."""
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("len(values) must be greater than ddof")
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - ddof)
    return math.sqrt(var)


if __name__ == "__main__":
    assert abs(standard_deviation([2, 4, 4, 4, 5, 5, 7, 9], ddof=0) - 2.0) < 1e-9
    assert abs(standard_deviation([10, 10, 10]) - 0.0) < 1e-9
    assert abs(standard_deviation([1, 3], ddof=1) - math.sqrt(2.0)) < 1e-9
