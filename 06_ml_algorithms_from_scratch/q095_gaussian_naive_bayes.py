"""Q095: Implement Gaussian Naive Bayes."""

from collections import defaultdict
import math
from typing import Sequence


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier for continuous features."""

    def __init__(self, eps: float = 1e-9) -> None:
        self.eps = eps
        self.priors_: dict[int, float] = {}
        self.means_: dict[int, list[float]] = {}
        self.vars_: dict[int, list[float]] = {}

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "GaussianNaiveBayes":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        grouped: dict[int, list[Sequence[float]]] = defaultdict(list)
        for row, lbl in zip(X, y):
            grouped[lbl].append(row)

        for cls, rows in grouped.items():
            k = len(rows)
            self.priors_[cls] = math.log(k / n)
            means = [sum(r[j] for r in rows) / k for j in range(m)]
            variances = [
                sum((r[j] - means[j]) ** 2 for r in rows) / k + self.eps
                for j in range(m)
            ]
            self.means_[cls] = means
            self.vars_[cls] = variances
        return self

    def _log_likelihood(self, row: Sequence[float], cls: int) -> float:
        total = self.priors_[cls]
        for x, mean, var in zip(row, self.means_[cls], self.vars_[cls]):
            total += -0.5 * math.log(2.0 * math.pi * var) - ((x - mean) ** 2) / (2.0 * var)
        return total

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [max(self.priors_, key=lambda c: self._log_likelihood(row, c)) for row in X]


if __name__ == "__main__":
    X_tr = [[1.0, 1.1], [1.2, 0.9], [0.8, 1.0], [5.0, 5.1], [5.2, 4.9], [4.8, 5.0]]
    y_tr = [0, 0, 0, 1, 1, 1]
    gnb = GaussianNaiveBayes().fit(X_tr, y_tr)
    assert gnb.predict([[1.1, 1.0], [5.1, 5.0]]) == [0, 1]
