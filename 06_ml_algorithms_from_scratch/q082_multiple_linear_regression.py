"""Q082: Implement Multiple Linear Regression."""

from typing import Sequence


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-12:
            raise ValueError("singular matrix in normal equations")
        for r in range(col + 1, n):
            factor = aug[r][col] / aug[col][col]
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        rhs = aug[r][n] - sum(aug[r][c] * x[c] for c in range(r + 1, n))
        x[r] = rhs / aug[r][r]
    return x


class MultipleLinearRegression:
    """OLS multiple linear regression solved via normal equations."""

    def __init__(self) -> None:
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(
        self, X: Sequence[Sequence[float]], y: Sequence[float]
    ) -> "MultipleLinearRegression":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        Xb = [[1.0] + list(row) for row in X]
        d = m + 1
        xtx = [
            [sum(Xb[i][r] * Xb[i][c] for i in range(n)) for c in range(d)]
            for r in range(d)
        ]
        xty = [sum(Xb[i][r] * y[i] for i in range(n)) for r in range(d)]
        theta = _solve_linear_system(xtx, xty)
        self.bias_ = theta[0]
        self.weights_ = theta[1:]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.bias_ + sum(w * x for w, x in zip(self.weights_, row))
            for row in X
        ]


if __name__ == "__main__":
    # y = 1 + 2*x1 - 3*x2
    X = [[1, 0], [0, 1], [1, 1], [2, 1], [3, 2]]
    y = [1 + 2 * r[0] - 3 * r[1] for r in X]
    reg = MultipleLinearRegression().fit(X, y)
    assert abs(reg.bias_ - 1.0) < 1e-7
    assert abs(reg.weights_[0] - 2.0) < 1e-7
    assert abs(reg.weights_[1] - (-3.0)) < 1e-7
    assert abs(reg.predict([[4, 1]])[0] - 6.0) < 1e-7
