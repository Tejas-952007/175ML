"""Implement a Perceptron classifier from scratch using NumPy."""

import numpy as np
from numpy.typing import NDArray


class Perceptron:
    """Single-layer binary Perceptron with step activation."""

    def __init__(self, lr: float = 0.1, epochs: int = 20) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: NDArray[np.float64] | None = None
        self.bias: float = 0.0

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> "Perceptron":
        """Train perceptron weights using the perceptron learning rule."""
        n_features = X.shape[1]
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0

        for _ in range(self.epochs):
            for xi, target in zip(X, y):
                pred = int(np.dot(xi, self.weights) + self.bias >= 0.0)
                update = self.lr * (int(target) - pred)
                self.weights += update * xi
                self.bias += update
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Predict binary labels {0, 1}."""
        if self.weights is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        return (X @ self.weights + self.bias >= 0.0).astype(np.int64)


if __name__ == "__main__":
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_and = np.array([0, 0, 0, 1])
    model = Perceptron(lr=0.1, epochs=15).fit(X, y_and)
    assert np.array_equal(model.predict(X), y_and)
    print("q136_perceptron_dl.py: all assertions passed.")
