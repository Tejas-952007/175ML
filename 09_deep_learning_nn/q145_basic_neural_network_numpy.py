"""Build and train a 2-layer neural network from scratch using NumPy."""

import numpy as np
from numpy.typing import NDArray


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class TwoLayerNN:
    """Two-layer MLP (tanh hidden, sigmoid output) trained with binary cross-entropy."""

    def __init__(self, in_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.5, size=(in_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.5, size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1), dtype=np.float64)

    def forward(self, X: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute hidden activation and output probabilities."""
        h = np.tanh(X @ self.w1 + self.b1)
        out = _sigmoid(h @ self.w2 + self.b2)
        return h, out

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64], lr: float = 0.5, epochs: int = 1000) -> None:
        """Train network using full-batch gradient descent."""
        n = len(X)
        y_col = y.reshape(-1, 1)
        for _ in range(epochs):
            h, out = self.forward(X)
            dz2 = (out - y_col) / n
            dw2 = h.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)

            dh = dz2 @ self.w2.T
            dz1 = dh * (1.0 - h ** 2)
            dw1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            self.w2 -= lr * dw2
            self.b2 -= lr * db2
            self.w1 -= lr * dw1
            self.b1 -= lr * db1

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return binary predictions {0, 1}."""
        _, probs = self.forward(X)
        return (probs.ravel() >= 0.5).astype(np.int64)


if __name__ == "__main__":
    # Solve non-linearly separable XOR problem
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0, 1, 1, 0])
    nn = TwoLayerNN(in_dim=2, hidden_dim=4, seed=7)
    nn.fit(X_xor, y_xor, lr=0.5, epochs=1500)
    assert np.array_equal(nn.predict(X_xor), y_xor)
    print("q145_basic_neural_network_numpy.py: all assertions passed.")
