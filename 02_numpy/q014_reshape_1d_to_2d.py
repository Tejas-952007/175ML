"""Q014: Reshape a 1D array into a 2D matrix."""

import numpy as np


def reshape_to_2d(arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Reshape a 1D NumPy array into a 2D matrix of shape (rows, cols)."""
    if arr.ndim != 1:
        raise ValueError("Input array must be 1D.")
    if arr.size != rows * cols:
        raise ValueError(f"Cannot reshape array of size {arr.size} into ({rows}, {cols}).")
    return arr.reshape((rows, cols))


if __name__ == "__main__":
    mat = reshape_to_2d(np.arange(6), 2, 3)
    assert mat.shape == (2, 3)
    assert np.array_equal(mat, np.array([[0, 1, 2], [3, 4, 5]]))

    try:
        reshape_to_2d(np.arange(5), 2, 3)
        assert False, "Expected ValueError"
    except ValueError:
        pass
