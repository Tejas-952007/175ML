"""Q020: Implement vectorized addition of two matrices."""

import numpy as np


def add_matrices(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Perform element-wise vectorized addition of two same-shape matrices."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")
    return a + b


if __name__ == "__main__":
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[10, 20], [30, 40]])
    assert np.array_equal(add_matrices(a, b), np.array([[11, 22], [33, 44]]))
