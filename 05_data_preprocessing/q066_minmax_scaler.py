"""Q066: Implement Min-Max scaling from scratch."""

from typing import Sequence


class MinMaxScaler:
    """Scale features independently to [feature_min, feature_max]."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.mins_: list[float] = []
        self.maxs_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "MinMaxScaler":
        if not X or not X[0]:
            raise ValueError("X must be a non-empty 2D sequence")
        n_cols = len(X[0])
        self.mins_ = [min(row[j] for row in X) for j in range(n_cols)]
        self.maxs_ = [max(row[j] for row in X) for j in range(n_cols)]
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        lo, hi = self.feature_range
        out: list[list[float]] = []
        for row in X:
            scaled: list[float] = []
            for val, mn, mx in zip(row, self.mins_, self.maxs_):
                if mx == mn:
                    scaled.append(lo)
                else:
                    scaled.append(lo + (val - mn) / (mx - mn) * (hi - lo))
            out.append(scaled)
        return out

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


if __name__ == "__main__":
    data = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    scaler = MinMaxScaler()
    res = scaler.fit_transform(data)
    assert res == [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
    assert scaler.transform([[2.0, 15.0]]) == [[0.5, 0.25]]
