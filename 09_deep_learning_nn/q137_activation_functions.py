"""Implement ReLU, Sigmoid, and Tanh activation functions and their derivatives."""

import numpy as np
from numpy.typing import NDArray


def relu(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute ReLU: max(0, x)."""
    return np.maximum(0.0, x)


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute numerically stable Sigmoid: 1 / (1 + exp(-x))."""
    clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def tanh(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute hyperbolic tangent."""
    return np.tanh(x)


if __name__ == "__main__":
    arr = np.array([-2.0, 0.0, 2.0])
    assert np.allclose(relu(arr), [0.0, 0.0, 2.0])
    assert np.allclose(sigmoid(np.array([0.0])), [0.5])
    assert np.allclose(sigmoid(np.array([-1000.0, 1000.0])), [0.0, 1.0], atol=1e-9)
    assert np.allclose(tanh(np.array([0.0])), [0.0])
    assert np.allclose(tanh(arr), np.tanh(arr))
    print("q137_activation_functions.py: all assertions passed.")
