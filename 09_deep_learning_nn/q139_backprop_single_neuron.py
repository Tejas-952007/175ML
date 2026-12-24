"""Implement backpropagation for a single sigmoid neuron with MSE loss."""

import numpy as np
from numpy.typing import NDArray


def single_neuron_backprop(
    x: NDArray[np.float64],
    y_true: float,
    w: NDArray[np.float64],
    b: float,
) -> tuple[float, NDArray[np.float64], float]:
    """Return (loss, dw, db) for L = 0.5 * (sigmoid(w.x + b) - y_true)^2."""
    z = float(np.dot(w, x) + b)
    y_pred = 1.0 / (1.0 + float(np.exp(-np.clip(z, -500.0, 500.0))))
    loss = 0.5 * (y_pred - y_true) ** 2
    dz = (y_pred - y_true) * y_pred * (1.0 - y_pred)
    dw = dz * x
    db = dz
    return loss, dw, db


if __name__ == "__main__":
    x = np.array([1.0, -2.0])
    w = np.array([0.5, 0.25])
    b = 0.1
    y_true = 1.0
    loss, dw, db = single_neuron_backprop(x, y_true, w, b)

    # Verify gradients numerically with finite differences
    eps = 1e-6
    for i in range(len(w)):
        w_plus, w_minus = w.copy(), w.copy()
        w_plus[i] += eps
        w_minus[i] -= eps
        l_plus, _, _ = single_neuron_backprop(x, y_true, w_plus, b)
        l_minus, _, _ = single_neuron_backprop(x, y_true, w_minus, b)
        assert abs(dw[i] - (l_plus - l_minus) / (2 * eps)) < 1e-7
    lb_plus, _, _ = single_neuron_backprop(x, y_true, w, b + eps)
    lb_minus, _, _ = single_neuron_backprop(x, y_true, w, b - eps)
    assert abs(db - (lb_plus - lb_minus) / (2 * eps)) < 1e-7
    assert loss > 0.0
    print("q139_backprop_single_neuron.py: all assertions passed.")
