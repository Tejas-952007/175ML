"""Implement Binary Cross-Entropy (BCE) loss and its gradient."""

import numpy as np
from numpy.typing import NDArray


def binary_cross_entropy(
    y_true: NDArray[np.float64], y_pred: NDArray[np.float64], eps: float = 1e-12
) -> tuple[float, NDArray[np.float64]]:
    """Return (bce_loss, d_loss/d_y_pred) with probability clipping for stability."""
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with matching shapes.")
    p = np.clip(y_pred, eps, 1.0 - eps)
    loss = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    grad = (-(y_true / p) + (1.0 - y_true) / (1.0 - p)) / y_true.size
    return loss, grad


if __name__ == "__main__":
    yt = np.array([1.0, 0.0])
    yp = np.array([0.9, 0.1])
    loss, grad = binary_cross_entropy(yt, yp)
    assert abs(loss - (-np.log(0.9))) < 1e-12
    assert np.allclose(grad, [-1.0 / 1.8, 1.0 / 1.8])
    print("q141_binary_cross_entropy.py: all assertions passed.")
