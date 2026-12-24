"""Q087: Implement K-Nearest Neighbors (KNN)."""

from collections import Counter
import math
from typing import Sequence, TypeVar

T = TypeVar("T")


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


class KNNClassifier:
    """K-Nearest Neighbors classifier using Euclidean distance."""

    def __init__(self, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.X_train_: list[list[float]] = []
        self.y_train_: list[T] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[T]) -> "KNNClassifier":
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and equal length")
        self.X_train_ = [list(r) for r in X]
        self.y_train_ = list(y)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[T]:
        preds: list[T] = []
        for row in X:
            dists = sorted(
                ((_euclidean(row, xr), yr) for xr, yr in zip(self.X_train_, self.y_train_)),
                key=lambda pair: pair[0],
            )
            top_labels = [lbl for _, lbl in dists[: self.k]]
            preds.append(Counter(top_labels).most_common(1)[0][0])
        return preds


if __name__ == "__main__":
    X_tr = [[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.2, 4.9]]
    y_tr = ["A", "A", "B", "B"]
    knn = KNNClassifier(k=3).fit(X_tr, y_tr)
    assert knn.predict([[0.05, 0.1], [5.1, 5.1]]) == ["A", "B"]
