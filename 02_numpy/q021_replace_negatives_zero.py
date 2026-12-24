"""Q021: Replace all negative values with zero."""

import numpy as np


def replace_negatives_with_zero(arr: np.ndarray) -> np.ndarray:
    """Return a copy of the array with all negative entries replaced by 0."""
    return np.where(arr < 0, 0, arr)


if __name__ == "__main__":
    x = np.array([-3, -1, 0, 2, -5, 4])
    res = replace_negatives_with_zero(x)
    assert np.array_equal(res, np.array([0, 0, 0, 2, 0, 4]))
    assert np.array_equal(x, np.array([-3, -1, 0, 2, -5, 4]))
