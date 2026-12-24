"""Q017: Standardize an array using Z-score normalization."""

import numpy as np


def zscore_standardize(arr: np.ndarray) -> np.ndarray:
    """Standardize array to zero mean and unit variance; return zeros if std is 0."""
    arr_f = np.asarray(arr, dtype=float)
    mean = np.mean(arr_f)
    std = np.std(arr_f)
    if std == 0.0:
        return np.zeros_like(arr_f)
    return (arr_f - mean) / std


if __name__ == "__main__":
    z = zscore_standardize(np.array([2, 4, 4, 4, 5, 5, 7, 9]))
    assert np.isclose(np.mean(z), 0.0)
    assert np.isclose(np.std(z), 1.0)

    const = zscore_standardize(np.array([3, 3, 3]))
    assert np.allclose(const, np.array([0.0, 0.0, 0.0]))
