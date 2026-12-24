"""Q015: Calculate mean, median and standard deviation."""

import numpy as np


def summary_stats(arr: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, median, std) for a numeric NumPy array."""
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    return float(np.mean(arr)), float(np.median(arr)), float(np.std(arr))


if __name__ == "__main__":
    data = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
    mean, median, std = summary_stats(data)
    assert np.isclose(mean, 5.0)
    assert np.isclose(median, 4.5)
    assert np.isclose(std, 2.0)
