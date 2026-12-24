"""Q097: Implement Support Vector Machine basics."""

from typing import Sequence


class LinearSVM:
    """Linear SVM trained with hinge loss subgradient descent."""

    def __init__(
        self, lr: float = 0.01, c: float = 1.0, n_iters: int = 1000
    ) -> None:
        self.lr = lr
        self.c = c
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LinearSVM":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        y_signed = [1 if yi > 0 else -1 for yi in y]
        m = len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            for row, yi in zip(X, y_signed):
                margin = yi * (sum(w * x for w, x in zip(self.weights_, row)) + self.bias_)
                if margin >= 1.0:
                    self.weights_ = [w - self.lr * (2.0 / self.n_iters) * w for w in self.weights_]
                else:
                    self.weights_ = [
                        w - self.lr * ((2.0 / self.n_iters) * w - self.c * yi * x)
                        for w, x in zip(self.weights_, row)
                    ]
                    self.bias_ += self.lr * self.c * yi
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [
            1 if (sum(w * x for w, x in zip(self.weights_, row)) + self.bias_) >= 0 else 0
            for row in X
        ]


if __name__ == "__main__":
    X_tr = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [4.0, 4.0], [5.0, 4.0], [4.0, 5.0]]
    y_tr = [0, 0, 0, 1, 1, 1]
    svm = LinearSVM(lr=0.01, c=1.0, n_iters=500).fit(X_tr, y_tr)
    assert svm.predict([[0.2, 0.2], [4.5, 4.5]]) == [0, 1]
