"""Q030: Implement pairwise Euclidean distance between two matrices."""

import numpy as np


def pairwise_euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return (N, M) matrix of Euclidean distances between rows of A (N, D) and B (M, D)."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Inputs must be 2D matrices with matching feature dimensions.")
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=2)


if __name__ == "__main__":
    a = np.array([[0.0, 0.0], [3.0, 0.0]])
    b = np.array([[0.0, 4.0], [3.0, 4.0]])
    expected = np.array([[4.0, 5.0], [5.0, 4.0]])
    assert np.allclose(pairwise_euclidean_distance(a, b), expected)
