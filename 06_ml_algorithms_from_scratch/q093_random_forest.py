"""Q093: Implement Random Forest basics."""

from collections import Counter
import random
from typing import Sequence


class _StumpTree:
    """Simple depth-2 decision tree using a random subset of features."""

    def __init__(self, feature: int = 0, threshold: float = 0.0, left: int = 0, right: int = 1) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def predict_one(self, row: Sequence[float]) -> int:
        return self.left if row[self.feature] <= self.threshold else self.right


def _gini(y: Sequence[int]) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    return 1.0 - sum((c / n) ** 2 for c in Counter(y).values())


class RandomForestClassifier:
    """Ensemble of bagged decision stumps with random feature subsampling."""

    def __init__(self, n_estimators: int = 15, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.trees_: list[_StumpTree] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RandomForestClassifier":
        n, m = len(X), len(X[0])
        rng = random.Random(self.seed)
        k_feats = max(1, int(m ** 0.5))
        self.trees_ = []

        for _ in range(self.n_estimators):
            idxs = [rng.randrange(n) for _ in range(n)]
            Xb = [X[i] for i in idxs]
            yb = [y[i] for i in idxs]
            feats = rng.sample(range(m), k_feats)
            best = (float("inf"), feats[0], Xb[0][feats[0]], 0, 0)
            for f in feats:
                for t in set(r[f] for r in Xb):
                    ly = [yi for r, yi in zip(Xb, yb) if r[f] <= t]
                    ry = [yi for r, yi in zip(Xb, yb) if r[f] > t]
                    if not ly or not ry:
                        continue
                    score = (len(ly) * _gini(ly) + len(ry) * _gini(ry)) / n
                    if score < best[0]:
                        l_lbl = Counter(ly).most_common(1)[0][0]
                        r_lbl = Counter(ry).most_common(1)[0][0]
                        best = (score, f, t, l_lbl, r_lbl)
            self.trees_.append(_StumpTree(best[1], best[2], best[3], best[4]))
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [
            Counter(t.predict_one(row) for t in self.trees_).most_common(1)[0][0]
            for row in X
        ]


if __name__ == "__main__":
    X = [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [5.0, 5.0], [5.2, 4.8], [4.9, 5.1]]
    y = [0, 0, 0, 1, 1, 1]
    rf = RandomForestClassifier(n_estimators=15, seed=42).fit(X, y)
    assert rf.predict([[0.0, 0.2], [5.1, 5.0]]) == [0, 1]
