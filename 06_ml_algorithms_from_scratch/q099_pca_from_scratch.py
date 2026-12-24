"""Q099: Implement PCA from scratch."""

import math
from typing import Sequence


def _matvec(A: list[list[float]], v: list[float]) -> list[float]:
    return [sum(aij * vj for aij, vj in zip(row, v)) for row in A]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


class PCA:
    """Principal Component Analysis using covariance power iteration + deflation."""

    def __init__(self, n_components: int = 1) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.means_: list[float] = []
        self.components_: list[list[float]] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "PCA":
        n, m = len(X), len(X[0])
        if n < 2 or self.n_components > m:
            raise ValueError("need at least 2 samples and n_components <= n_features")
        self.means_ = [sum(r[j] for r in X) / n for j in range(m)]
        centered = [[r[j] - self.means_[j] for j in range(m)] for r in X]
        cov = [
            [sum(centered[i][r] * centered[i][c] for i in range(n)) / (n - 1) for c in range(m)]
            for r in range(m)
        ]

        self.components_ = []
        work = [row[:] for row in cov]
        for _ in range(self.n_components):
            v = [1.0 / math.sqrt(m)] * m
            for _ in range(200):
                av = _matvec(work, v)
                nrm = _norm(av)
                if nrm == 0.0:
                    break
                v = [x / nrm for x in av]
            eigval = sum(vi * avi for vi, avi in zip(v, _matvec(work, v)))
            self.components_.append(v)
            for r in range(m):
                for c in range(m):
                    work[r][c] -= eigval * v[r] * v[c]
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            [
                sum((row[j] - self.means_[j]) * comp[j] for j in range(len(row)))
                for comp in self.components_
            ]
            for row in X
        ]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


if __name__ == "__main__":
    # Strongly correlated 2D data along y = x
    X = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]
    pca = PCA(n_components=1).fit(X)
    c = pca.components_[0]
    assert abs(abs(c[0]) - abs(c[1])) < 1e-6
    proj = pca.transform(X)
    assert len(proj) == 4 and len(proj[0]) == 1
    assert abs(proj[0][0] + proj[3][0]) < 1e-6
