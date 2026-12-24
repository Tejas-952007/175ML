"""Q074: Detect outliers using IQR."""

from typing import Sequence


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def detect_outliers_iqr(
    values: Sequence[float], k: float = 1.5
) -> list[int]:
    """Return indices of values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    if len(values) < 4:
        return []
    s = sorted(values)
    q1 = _percentile(s, 25.0)
    q3 = _percentile(s, 75.0)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return [i for i, x in enumerate(values) if x < lower or x > upper]


if __name__ == "__main__":
    data = [10, 12, 11, 13, 12, 11, 14, 10, 50, -20]
    assert detect_outliers_iqr(data) == [8, 9]
    assert detect_outliers_iqr([1, 2, 3, 4, 5]) == []
