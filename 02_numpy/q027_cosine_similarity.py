"""Q027: Calculate cosine similarity between two vectors."""

import numpy as np


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Return cosine similarity between two 1D vectors in [-1, 1]."""
    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        raise ValueError("Inputs must be 1D vectors of the same length.")
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    return float(np.dot(u, v) / (norm_u * norm_v))


if __name__ == "__main__":
    assert np.isclose(cosine_similarity(np.array([1, 0]), np.array([1, 0])), 1.0)
    assert np.isclose(cosine_similarity(np.array([1, 0]), np.array([0, 1])), 0.0)
    assert np.isclose(cosine_similarity(np.array([1, 2]), np.array([-1, -2])), -1.0)
