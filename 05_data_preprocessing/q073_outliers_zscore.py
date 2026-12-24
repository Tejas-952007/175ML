"""Q073: Detect outliers using Z-score."""

import math
from typing import Sequence


def detect_outliers_zscore(
    values: Sequence[float], threshold: float = 3.0
) -> list[int]:
    """Return indices of values whose |z-score| exceeds threshold."""
    n = len(values)
    if n < 2:
        return []
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / n)
    if std == 0.0:
        return []
    return [i for i, x in enumerate(values) if abs((x - mean) / std) > threshold]


if __name__ == "__main__":
    data = [10.0, 11.0, 10.5, 9.5, 10.2, 10.8, 10.1, 9.9, 10.3, 100.0]
    assert detect_outliers_zscore(data, threshold=2.5) == [9]
    assert detect_outliers_zscore([5.0, 5.0, 5.0]) == []
