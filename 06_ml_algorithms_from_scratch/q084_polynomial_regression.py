"""Q084: Implement Polynomial Regression."""

from typing import Sequence


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(col + 1, n):
            fac = aug[r][col] / aug[col][col]
            for c in range(col, n + 1):
                aug[r][c] -= fac * aug[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (aug[r][n] - sum(aug[r][c] * x[c] for c in range(r + 1, n))) / aug[r][r]
    return x


class PolynomialRegression:
    """1D polynomial regression y = sum_{k=0..degree} c_k * x^k."""

    def __init__(self, degree: int = 2) -> None:
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = degree
        self.coeffs_: list[float] = []

    def _design(self, x: Sequence[float]) -> list[list[float]]:
        return [[xi ** d for d in range(self.degree + 1)] for xi in x]

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "PolynomialRegression":
        n = len(x)
        if n == 0 or n != len(y):
            raise ValueError("x and y must be non-empty and equal length")
        Phi = self._design(x)
        m = self.degree + 1
        ata = [[sum(Phi[i][r] * Phi[i][c] for i in range(n)) for c in range(m)] for r in range(m)]
        aty = [sum(Phi[i][r] * y[i] for i in range(n)) for r in range(m)]
        self.coeffs_ = _solve(ata, aty)
        return self

    def predict(self, x: Sequence[float]) -> list[float]:
        return [
            sum(c * (xi ** d) for d, c in enumerate(self.coeffs_))
            for xi in x
        ]


if __name__ == "__main__":
    # y = 2 - 3x + x^2
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    ys = [2.0 - 3.0 * x + x ** 2 for x in xs]
    poly = PolynomialRegression(degree=2).fit(xs, ys)
    for c, expected in zip(poly.coeffs_, [2.0, -3.0, 1.0]):
        assert abs(c - expected) < 1e-7
    assert abs(poly.predict([4.0])[0] - 6.0) < 1e-7
