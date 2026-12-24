"""Q018: Implement matrix multiplication without loops."""

import numpy as np


def matrix_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two 2D matrices using vectorized NumPy operations."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Both inputs must be 2D matrices.")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes {a.shape} and {b.shape}.")
    return a @ b


if __name__ == "__main__":
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])
    assert np.array_equal(matrix_multiply(a, b), np.array([[19, 22], [43, 50]]))

    c = np.array([[1, 2, 3]])
    d = np.array([[4], [5], [6]])
    assert np.array_equal(matrix_multiply(c, d), np.array([[32]]))
