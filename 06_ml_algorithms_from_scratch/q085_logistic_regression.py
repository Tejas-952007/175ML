"""Q085: Implement Logistic Regression."""

import math
from typing import Sequence


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticRegression:
    """Binary logistic regression trained with gradient descent."""

    def __init__(self, lr: float = 0.1, n_iters: int = 2000) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(
        self, X: Sequence[Sequence[float]], y: Sequence[int]
    ) -> "LogisticRegression":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            probs = self.predict_proba(X)
            errors = [p - yi for p, yi in zip(probs, y)]
            db = sum(errors) / n
            dw = [sum(errors[i] * X[i][j] for i in range(n)) / n for j in range(m)]
            self.bias_ -= self.lr * db
            self.weights_ = [w - self.lr * g for w, g in zip(self.weights_, dw)]
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            _sigmoid(self.bias_ + sum(w * x for w, x in zip(self.weights_, row)))
            for row in X
        ]

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


if __name__ == "__main__":
    X = [[-2.0], [-1.0], [1.0], [2.0]]
    y = [0, 0, 1, 1]
    clf = LogisticRegression(lr=0.5, n_iters=1000).fit(X, y)
    assert clf.predict([[-3.0], [3.0]]) == [0, 1]
    probs = clf.predict_proba([[-3.0], [3.0]])
    assert probs[0] < 0.05 and probs[1] > 0.95
