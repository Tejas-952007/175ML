"""Implement a mini-batch gradient descent training loop."""

import numpy as np
from numpy.typing import NDArray


def train_minibatch_linear(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    batch_size: int = 16,
    lr: float = 0.05,
    epochs: int = 100,
    seed: int = 42,
) -> tuple[NDArray[np.float64], float, list[float]]:
    """Train linear regression via mini-batch SGD and return (weights, bias, loss_history)."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    history: list[float] = []

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        X_shuf, y_shuf = X[perm], y[perm]
        for start in range(0, n_samples, batch_size):
            xb = X_shuf[start : start + batch_size]
            yb = y_shuf[start : start + batch_size]
            preds = xb @ w + b
            err = preds - yb
            w -= lr * (2.0 / len(xb)) * (xb.T @ err)
            b -= lr * (2.0 / len(xb)) * float(np.sum(err))
        epoch_loss = float(np.mean((X @ w + b - y) ** 2))
        history.append(epoch_loss)

    return w, b, history


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 1.0, size=(64, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 1.5
    w, b, hist = train_minibatch_linear(X, y, batch_size=16, lr=0.1, epochs=120)
    assert hist[-1] < 1e-8
    assert np.allclose(w, [3.0, -2.0], atol=1e-4)
    assert abs(b - 1.5) < 1e-4
    print("q144_minibatch_training_loop.py: all assertions passed.")
