"""Q080: Implement a data preprocessing pipeline."""

import math
from typing import Protocol, Sequence


class Transformer(Protocol):
    def fit(self, X: list[list[float]]) -> "Transformer": ...
    def transform(self, X: list[list[float]]) -> list[list[float]]: ...


class MeanImputer:
    """Impute NaN values column-wise using training column means."""

    def __init__(self) -> None:
        self.means_: list[float] = []

    def fit(self, X: list[list[float]]) -> "MeanImputer":
        n_cols = len(X[0])
        self.means_ = []
        for j in range(n_cols):
            obs = [r[j] for r in X if not math.isnan(r[j])]
            self.means_.append(sum(obs) / len(obs) if obs else 0.0)
        return self

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        return [
            [self.means_[j] if math.isnan(v) else v for j, v in enumerate(r)]
            for r in X
        ]


class StandardScalerStep:
    """Standardize columns to zero mean and unit variance."""

    def __init__(self) -> None:
        self.means_: list[float] = []
        self.stds_: list[float] = []

    def fit(self, X: list[list[float]]) -> "StandardScalerStep":
        n, m = len(X), len(X[0])
        self.means_ = [sum(r[j] for r in X) / n for j in range(m)]
        self.stds_ = [
            math.sqrt(sum((r[j] - self.means_[j]) ** 2 for r in X) / n)
            for j in range(m)
        ]
        return self

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        return [
            [
                (v - self.means_[j]) / self.stds_[j] if self.stds_[j] > 0 else 0.0
                for j, v in enumerate(r)
            ]
            for r in X
        ]


class Pipeline:
    """Sequential data preprocessing pipeline."""

    def __init__(self, steps: Sequence[Transformer]) -> None:
        self.steps = list(steps)

    def fit_transform(self, X: list[list[float]]) -> list[list[float]]:
        curr = X
        for step in self.steps:
            curr = step.fit(curr).transform(curr)
        return curr

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        curr = X
        for step in self.steps:
            curr = step.transform(curr)
        return curr


if __name__ == "__main__":
    train = [[1.0, 10.0], [float("nan"), 20.0], [3.0, 30.0]]
    pipe = Pipeline([MeanImputer(), StandardScalerStep()])
    train_out = pipe.fit_transform(train)
    assert abs(train_out[1][0]) < 1e-9  # imputed with mean=2.0 -> z=0.0
    test_out = pipe.transform([[2.0, 20.0]])
    assert abs(test_out[0][0]) < 1e-9 and abs(test_out[0][1]) < 1e-9
