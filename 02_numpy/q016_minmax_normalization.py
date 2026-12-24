"""Q016: Normalize an array using Min-Max normalization."""

import numpy as np


def minmax_normalize(arr: np.ndarray) -> np.ndarray:
    """Scale array values into [0, 1]; return zeros if all values are equal."""
    arr_f = np.asarray(arr, dtype=float)
    min_val = np.min(arr_f)
    max_val = np.max(arr_f)
    span = max_val - min_val
    if span == 0.0:
        return np.zeros_like(arr_f)
    return (arr_f - min_val) / span


if __name__ == "__main__":
    norm = minmax_normalize(np.array([10, 20, 30, 40, 50]))
    assert np.allclose(norm, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))

    const = minmax_normalize(np.array([5, 5, 5]))
    assert np.allclose(const, np.array([0.0, 0.0, 0.0]))
