"""Implement forward propagation for a multi-layer neural network."""

import numpy as np
from numpy.typing import NDArray


def relu(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """ReLU activation."""
    return np.maximum(0.0, x)


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sigmoid activation."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def forward_propagation(
    X: NDArray[np.float64],
    weights: list[NDArray[np.float64]],
    biases: list[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Run forward pass through hidden ReLU layers and a sigmoid output layer."""
    if len(weights) != len(biases) or not weights:
        raise ValueError("weights and biases must be non-empty and of equal length.")
    a = X
    activations = [a]
    for i, (w, b) in enumerate(zip(weights, biases)):
        z = a @ w + b
        a = sigmoid(z) if i == len(weights) - 1 else relu(z)
        activations.append(a)
    return a, activations


if __name__ == "__main__":
    X = np.array([[1.0, 2.0]])
    w1 = np.array([[0.5, -1.0], [1.0, 0.5]])
    b1 = np.array([[0.0, 0.0]])
    w2 = np.array([[1.0], [1.0]])
    b2 = np.array([[0.0]])
    out, cache = forward_propagation(X, [w1, w2], [b1, b2])
    # Layer 1: z1 = [2.5, 0.0] -> relu = [2.5, 0.0]; Layer 2: z2 = 2.5 -> sigmoid(2.5)
    expected = 1.0 / (1.0 + np.exp(-2.5))
    assert len(cache) == 3
    assert np.allclose(out, [[expected]])
    print("q138_forward_propagation.py: all assertions passed.")
