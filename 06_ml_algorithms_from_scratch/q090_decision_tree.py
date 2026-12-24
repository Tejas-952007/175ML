"""Q090: Implement Decision Tree classification."""

from collections import Counter
from dataclasses import dataclass
from typing import Sequence


@dataclass
class _Node:
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None
    value: int | None = None


def _gini(y: Sequence[int]) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    counts = Counter(y)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


class DecisionTreeClassifier:
    """CART binary decision tree classifier using Gini impurity."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root_: _Node | None = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "DecisionTreeClassifier":
        self.root_ = self._build(list(X), list(y), depth=0)
        return self

    def _build(self, X: list[Sequence[float]], y: list[int], depth: int) -> _Node:
        if len(set(y)) == 1 or depth >= self.max_depth or len(y) < self.min_samples_split:
            return _Node(value=Counter(y).most_common(1)[0][0])

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None
        parent_gini = _gini(y)
        n = len(y)
        n_features = len(X[0])

        for feat in range(n_features):
            thresholds = sorted(set(row[feat] for row in X))
            for t in thresholds:
                left_y = [yi for r, yi in zip(X, y) if r[feat] <= t]
                right_y = [yi for r, yi in zip(X, y) if r[feat] > t]
                if not left_y or not right_y:
                    continue
                gain = parent_gini - (
                    (len(left_y) / n) * _gini(left_y) + (len(right_y) / n) * _gini(right_y)
                )
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat, t

        if best_feat is None or best_thresh is None:
            return _Node(value=Counter(y).most_common(1)[0][0])

        left_idx = [i for i, r in enumerate(X) if r[best_feat] <= best_thresh]
        right_idx = [i for i, r in enumerate(X) if r[best_feat] > best_thresh]
        return _Node(
            feature=best_feat,
            threshold=best_thresh,
            left=self._build([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1),
            right=self._build([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1),
        )

    def _predict_one(self, row: Sequence[float], node: _Node) -> int:
        if node.value is not None:
            return node.value
        assert node.feature is not None and node.threshold is not None
        branch = node.left if row[node.feature] <= node.threshold else node.right
        assert branch is not None
        return self._predict_one(row, branch)

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        assert self.root_ is not None
        return [self._predict_one(row, self.root_) for row in X]


if __name__ == "__main__":
    # Axis-aligned 2D dataset requiring depth >= 2
    X = [[0, 0], [0, 5], [5, 0], [5, 5], [1, 1], [4, 4]]
    y = [0, 0, 0, 1, 0, 1]
    tree = DecisionTreeClassifier(max_depth=3).fit(X, y)
    assert tree.predict(X) == y
    assert tree.predict([[0.5, 4.5], [4.5, 4.5]]) == [0, 1]
