"""Q105: Implement L2 Regularization."""

from typing import Sequence


class RidgeRegression:
    """Linear regression with L2 regularization trained via gradient descent."""

    def __init__(self, alpha: float = 1.0, lr: float = 0.05, n_iters: int = 1000) -> None:
        self.alpha = alpha
        self.lr = lr
        self.n_iters = n_iters
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "RidgeRegression":
        n, m = len(X), len(X[0])
        self.weights_ = [0.0] * m
        self.bias_ = 0.0

        for _ in range(self.n_iters):
            preds = self.predict(X)
            errors = [p - yi for p, yi in zip(preds, y)]
            self.bias_ -= self.lr * (2.0 / n) * sum(errors)
            for j in range(m):
                grad = (2.0 / n) * sum(errors[i] * X[i][j] for i in range(n)) + (
                    2.0 * self.alpha / n
                ) * self.weights_[j]
                self.weights_[j] -= self.lr * grad
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.bias_ + sum(w * x for w, x in zip(self.weights_, row))
            for row in X
        ]


if __name__ == "__main__":
    X_tr = [[1.0], [2.0], [3.0], [4.0]]
    y_tr = [2.0, 4.0, 6.0, 8.0]
    unreg = RidgeRegression(alpha=0.0, lr=0.05, n_iters=1500).fit(X_tr, y_tr)
    reg = RidgeRegression(alpha=5.0, lr=0.05, n_iters=1500).fit(X_tr, y_tr)
    # L2 penalty shrinks weight magnitude compared to unregularized fit
    assert abs(unreg.weights_[0] - 2.0) < 1e-3
    assert 0.0 < reg.weights_[0] < unreg.weights_[0]
