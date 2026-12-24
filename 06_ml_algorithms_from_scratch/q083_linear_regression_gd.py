"""Q083: Implement Linear Regression using Gradient Descent."""

from typing import Sequence


class LinearRegressionGD:
    """Linear regression trained with batch gradient descent on MSE."""

    def __init__(self, lr: float = 0.05, n_iters: int = 2000) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(
        self, X: Sequence[Sequence[float]], y: Sequence[float]
    ) -> "LinearRegressionGD":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            preds = self.predict(X)
            errors = [p - yi for p, yi in zip(preds, y)]
            db = (2.0 / n) * sum(errors)
            dw = [
                (2.0 / n) * sum(errors[i] * X[i][j] for i in range(n))
                for j in range(m)
            ]
            self.bias_ -= self.lr * db
            self.weights_ = [w - self.lr * g for w, g in zip(self.weights_, dw)]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.bias_ + sum(w * x for w, x in zip(self.weights_, row))
            for row in X
        ]


if __name__ == "__main__":
    X = [[1.0], [2.0], [3.0], [4.0]]
    y = [3.0, 5.0, 7.0, 9.0]
    model = LinearRegressionGD(lr=0.05, n_iters=2000).fit(X, y)
    assert abs(model.weights_[0] - 2.0) < 1e-4
    assert abs(model.bias_ - 1.0) < 1e-4
    assert abs(model.predict([[5.0]])[0] - 11.0) < 1e-3
