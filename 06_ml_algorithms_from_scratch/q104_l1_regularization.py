"""Q104: Implement L1 Regularization."""

from typing import Sequence


def _soft_threshold(val: float, lam: float) -> float:
    if val > lam:
        return val - lam
    if val < -lam:
        return val + lam
    return 0.0


class LassoRegression:
    """Linear regression with L1 regularization via proximal gradient descent."""

    def __init__(self, alpha: float = 0.1, lr: float = 0.05, n_iters: int = 1000) -> None:
        self.alpha = alpha
        self.lr = lr
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LassoRegression":
        n, m = len(X), len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            preds = self.predict(X)
            errors = [p - yi for p, yi in zip(preds, y)]
            self.bias_ -= self.lr * (2.0 / n) * sum(errors)
            for j in range(m):
                grad = (2.0 / n) * sum(errors[i] * X[i][j] for i in range(n))
                self.weights_[j] = _soft_threshold(
                    self.weights_[j] - self.lr * grad, self.lr * self.alpha
                )
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.bias_ + sum(w * x for w, x in zip(self.weights_, row))
            for row in X
        ]


if __name__ == "__main__":
    # Feature 0 drives y = 3*x0; feature 1 is irrelevant noise
    X_tr = [[1.0, 0.5], [2.0, -0.5], [3.0, 0.2], [4.0, -0.2]]
    y_tr = [3.0, 6.0, 9.0, 12.0]
    lasso = LassoRegression(alpha=0.5, lr=0.05, n_iters=1500).fit(X_tr, y_tr)
    assert abs(lasso.weights_[1]) < 1e-3
    assert lasso.weights_[0] > 2.5
