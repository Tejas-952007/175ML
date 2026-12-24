"""Implement Mean Squared Error (MSE) loss and its gradient."""

import numpy as np
from numpy.typing import NDArray


def mse_loss(
    y_true: NDArray[np.float64], y_pred: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Return (loss, d_loss/d_y_pred) for Mean Squared Error."""
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with matching shapes.")
    diff = y_pred - y_true
    loss = float(np.mean(diff ** 2))
    grad = (2.0 / y_true.size) * diff
    return loss, grad


if __name__ == "__main__":
    yt = np.array([1.0, 2.0, 3.0])
    yp = np.array([1.0, 2.5, 2.5])
    loss, grad = mse_loss(yt, yp)
    assert abs(loss - (0.5 / 3.0)) < 1e-12
    assert np.allclose(grad, [0.0, 1.0 / 3.0, -1.0 / 3.0])
    print("q140_mse_loss.py: all assertions passed.")
