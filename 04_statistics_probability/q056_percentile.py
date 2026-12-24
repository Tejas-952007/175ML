"""Q056: Implement percentile calculation."""

from typing import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Compute the q-th percentile (0 <= q <= 100) using linear interpolation."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be between 0 and 100")

    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])

    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


if __name__ == "__main__":
    data = [10, 20, 30, 40, 50]
    assert percentile(data, 0) == 10.0
    assert percentile(data, 50) == 30.0
    assert percentile(data, 100) == 50.0
    assert abs(percentile(data, 25) - 20.0) < 1e-9
    assert abs(percentile([1, 2, 3, 4], 50) - 2.5) < 1e-9
