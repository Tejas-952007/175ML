"""Stochastic Gradient Descent (SGD) from scratch for linear regression."""

from __future__ import annotations

import numpy as np


def sgd_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    epochs: int = 80,
    seed: int = 42,
) -> tuple[np.ndarray, float, list[float]]:
    """Fit linear regression y = X @ w + b via single-sample SGD."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    losses: list[float] = [float(np.mean((X @ w + b - y) ** 2))]

    for _ in range(epochs):
        indices = rng.permutation(n_samples)
        for idx in indices:
            xi = X[idx]
            err = float(xi @ w + b - y[idx])
            w -= lr * (2.0 * err * xi)
            b -= lr * (2.0 * err)
        mse = float(np.mean((X @ w + b - y) ** 2))
        losses.append(mse)

    return w, b, losses


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    true_w = np.array([2.5, -1.5, 0.8])
    true_b = 1.2
    y = X @ true_w + true_b + rng.normal(0, 0.05, size=200)

    w, b, losses = sgd_linear_regression(X, y, lr=0.02, epochs=50)
    assert losses[-1] < losses[0] * 0.1
    assert np.allclose(w, true_w, atol=0.1), f"Expected w near {true_w}, got {w}"
    assert abs(b - true_b) < 0.1, f"Expected b near {true_b}, got {b}"
    print(f"Q153 passed | Final MSE={losses[-1]:.5f}, w={np.round(w, 3)}, b={b:.3f}")
