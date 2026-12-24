"""Q026: Calculate Euclidean distance between two vectors."""

import numpy as np


def euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Return the L2 (Euclidean) distance between two 1D vectors."""
    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        raise ValueError("Inputs must be 1D vectors of the same length.")
    return float(np.linalg.norm(u - v))


if __name__ == "__main__":
    assert np.isclose(euclidean_distance(np.array([0, 0]), np.array([3, 4])), 5.0)
    assert np.isclose(euclidean_distance(np.array([1, 2, 3]), np.array([1, 2, 3])), 0.0)
