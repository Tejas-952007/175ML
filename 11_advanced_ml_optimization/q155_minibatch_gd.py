"""Mini-Batch Gradient Descent from scratch for linear regression."""

from __future__ import annotations

import numpy as np


def minibatch_gd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    batch_size: int = 32,
    epochs: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, float, list[float]]:
    """Train linear regression using mini-batch gradient descent."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    history: list[float] = []

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            Xb, yb = X[batch_idx], y[batch_idx]
            err = Xb @ w + b - yb
            w -= lr * (2.0 / len(Xb)) * (Xb.T @ err)
            b -= lr * (2.0 / len(Xb)) * float(np.sum(err))
        history.append(float(np.mean((X @ w + b - y) ** 2)))

    return w, b, history


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(256, 4))
    true_w = np.array([1.5, -2.0, 0.5, 3.0])
    true_b = -0.7
    y = X @ true_w + true_b + rng.normal(0, 0.05, size=256)

    w, b, losses = minibatch_gd(X, y, lr=0.05, batch_size=32, epochs=60)
    assert losses[-1] < 0.01
    assert np.allclose(w, true_w, atol=0.05)
    assert abs(b - true_b) < 0.05
    print(f"Q155 passed | Final MSE={losses[-1]:.5f}, w={np.round(w, 3)}")
