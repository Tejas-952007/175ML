"""Q019: Calculate dot product of two vectors."""

import numpy as np


def dot_product(u: np.ndarray, v: np.ndarray) -> float:
    """Return the scalar dot product of two 1D vectors."""
    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        raise ValueError("Inputs must be 1D vectors of the same length.")
    return float(np.dot(u, v))


if __name__ == "__main__":
    assert np.isclose(dot_product(np.array([1, 2, 3]), np.array([4, 5, 6])), 32.0)
    assert np.isclose(dot_product(np.array([1, 0]), np.array([0, 1])), 0.0)
