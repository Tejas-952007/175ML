"""Q098: Implement Perceptron algorithm."""

from typing import Sequence


class Perceptron:
    """Binary Rosenblatt Perceptron classifier for labels in {0, 1}."""

    def __init__(self, lr: float = 0.1, n_iters: int = 100) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "Perceptron":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            errors = 0
            for row, yi in zip(X, y):
                pred = 1 if (sum(w * x for w, x in zip(self.weights_, row)) + self.bias_) >= 0 else 0
                update = self.lr * (yi - pred)
                if update != 0.0:
                    self.weights_ = [w + update * x for w, x in zip(self.weights_, row)]
                    self.bias_ += update
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [
            1 if (sum(w * x for w, x in zip(self.weights_, row)) + self.bias_) >= 0 else 0
            for row in X
        ]


if __name__ == "__main__":
    # Linearly separable AND gate
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 0, 0, 1]
    p = Perceptron(lr=0.1, n_iters=50).fit(X, y)
    assert p.predict(X) == y
