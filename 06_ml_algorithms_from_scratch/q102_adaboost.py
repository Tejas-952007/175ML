"""Q102: Implement AdaBoost basics."""

import math
from typing import Sequence


class _DecisionStump:
    def __init__(self) -> None:
        self.feature: int = 0
        self.threshold: float = 0.0
        self.polarity: int = 1
        self.alpha: float = 0.0

    def predict_one(self, row: Sequence[float]) -> int:
        pred = 1 if row[self.feature] >= self.threshold else -1
        return pred * self.polarity


class AdaBoost:
    """Binary AdaBoost classifier with decision stumps for labels in {0, 1}."""

    def __init__(self, n_estimators: int = 10) -> None:
        self.n_estimators = n_estimators
        self.stumps_: list[_DecisionStump] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "AdaBoost":
        n, m = len(X), len(X[0])
        y_signed = [1 if yi > 0 else -1 for yi in y]
        weights = [1.0 / n] * n
        self.stumps_ = []

        for _ in range(self.n_estimators):
            stump = _DecisionStump()
            min_err = float("inf")
            for feat in range(m):
                for thresh in sorted(set(r[feat] for r in X)):
                    for pol in (1, -1):
                        err = sum(
                            w
                            for w, r, yi in zip(weights, X, y_signed)
                            if (pol if r[feat] >= thresh else -pol) != yi
                        )
                        if err < min_err:
                            min_err = err
                            stump.feature, stump.threshold, stump.polarity = feat, thresh, pol

            eps = max(min_err, 1e-10)
            if eps >= 0.5:
                break
            stump.alpha = 0.5 * math.log((1.0 - eps) / eps)
            weights = [
                w * math.exp(-stump.alpha * yi * stump.predict_one(r))
                for w, r, yi in zip(weights, X, y_signed)
            ]
            total = sum(weights)
            weights = [w / total for w in weights]
            self.stumps_.append(stump)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        preds: list[int] = []
        for row in X:
            score = sum(s.alpha * s.predict_one(row) for s in self.stumps_)
            preds.append(1 if score >= 0.0 else 0)
        return preds


if __name__ == "__main__":
    X_tr = [[0.0, 0.0], [0.5, 0.2], [2.0, 2.0], [2.5, 1.8], [0.2, 2.2]]
    y_tr = [0, 0, 1, 1, 1]
    clf = AdaBoost(n_estimators=10).fit(X_tr, y_tr)
    assert clf.predict(X_tr) == y_tr
