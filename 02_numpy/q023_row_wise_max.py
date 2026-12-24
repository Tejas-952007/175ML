"""Q023: Find the maximum value in every row."""

import numpy as np


def row_wise_max(matrix: np.ndarray) -> np.ndarray:
    """Return a 1D array containing the maximum value of each row."""
    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")
    return np.max(matrix, axis=1)


if __name__ == "__main__":
    m = np.array([[1, 7, 3], [9, 2, 5], [-4, -1, -8]])
    assert np.array_equal(row_wise_max(m), np.array([7, 9, -1]))
