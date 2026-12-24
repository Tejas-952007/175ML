"""Implement Categorical Cross-Entropy loss for one-hot targets."""

import numpy as np
from numpy.typing import NDArray


def categorical_cross_entropy(
    y_true: NDArray[np.float64], y_pred: NDArray[np.float64], eps: float = 1e-12
) -> float:
    """Compute mean categorical cross-entropy over a batch of one-hot distributions."""
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with matching shapes.")
    p = np.clip(y_pred, eps, 1.0)
    return float(-np.mean(np.sum(y_true * np.log(p), axis=-1)))


if __name__ == "__main__":
    yt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    yp = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    expected = -0.5 * (np.log(0.7) + np.log(0.8))
    assert abs(categorical_cross_entropy(yt, yp) - expected) < 1e-12
    print("q142_categorical_cross_entropy.py: all assertions passed.")
