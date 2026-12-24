"""Q024: Calculate column-wise mean."""

import numpy as np


def column_wise_mean(matrix: np.ndarray) -> np.ndarray:
    """Return a 1D array containing the mean of each column."""
    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")
    return np.mean(matrix, axis=0)


if __name__ == "__main__":
    m = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 9.0]])
    assert np.allclose(column_wise_mean(m), np.array([2.0, 3.0, 6.0]))
