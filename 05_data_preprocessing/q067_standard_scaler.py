"""Q067: Implement StandardScaler from scratch."""

import math
from typing import Sequence


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.means_: list[float] = []
        self.stds_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "StandardScaler":
        if not X or not X[0]:
            raise ValueError("X must be a non-empty 2D sequence")
        n_rows, n_cols = len(X), len(X[0])
        self.means_ = [sum(row[j] for row in X) / n_rows for j in range(n_cols)]
        self.stds_ = [
            math.sqrt(
                sum((row[j] - self.means_[j]) ** 2 for row in X) / n_rows
            )
            for j in range(n_cols)
        ]
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            [
                (val - m) / s if s > 0.0 else 0.0
                for val, m, s in zip(row, self.means_, self.stds_)
            ]
            for row in X
        ]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


if __name__ == "__main__":
    data = [[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]]
    scaler = StandardScaler()
    res = scaler.fit_transform(data)
    assert abs(res[0][0] - (-math.sqrt(1.5))) < 1e-9
    assert abs(res[1][0]) < 1e-9
    assert abs(res[2][0] - math.sqrt(1.5)) < 1e-9
    assert all(r[1] == 0.0 for r in res)
