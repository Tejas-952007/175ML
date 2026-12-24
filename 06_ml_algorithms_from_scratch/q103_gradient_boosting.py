"""Q103: Implement Gradient Boosting basics."""

from typing import Sequence


class _RegStump:
    def __init__(self, feature: int, threshold: float, left: float, right: float) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def predict_one(self, row: Sequence[float]) -> float:
        return self.left if row[self.feature] <= self.threshold else self.right


class GradientBoostingRegressor:
    """Gradient boosting for squared error regression using decision stumps."""

    def __init__(self, n_estimators: int = 30, lr: float = 0.2) -> None:
        self.n_estimators = n_estimators
        self.lr = lr
        self.init_pred_: float = 0.0
        self.stumps_: list[_RegStump] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "GradientBoostingRegressor":
        n, m = len(X), len(X[0])
        self.init_pred_ = sum(y) / n
        preds = [self.init_pred_] * n
        self.stumps_ = []

        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, preds)]
            best_sse = float("inf")
            best_stump: _RegStump | None = None

            for f in range(m):
                for t in sorted(set(r[f] for r in X)):
                    left_r = [res for r, res in zip(X, residuals) if r[f] <= t]
                    right_r = [res for r, res in zip(X, residuals) if r[f] > t]
                    if not left_r or not right_r:
                        continue
                    lm, rm = sum(left_r) / len(left_r), sum(right_r) / len(right_r)
                    sse = sum((v - lm) ** 2 for v in left_r) + sum((v - rm) ** 2 for v in right_r)
                    if sse < best_sse:
                        best_sse = sse
                        best_stump = _RegStump(f, t, lm, rm)

            if best_stump is None:
                break
            self.stumps_.append(best_stump)
            preds = [p + self.lr * best_stump.predict_one(r) for p, r in zip(preds, X)]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.init_pred_ + self.lr * sum(s.predict_one(r) for s in self.stumps_)
            for r in X
        ]


if __name__ == "__main__":
    X_tr = [[1.0], [2.0], [3.0], [4.0], [5.0]]
    y_tr = [2.0, 2.0, 5.0, 8.0, 8.0]
    gb = GradientBoostingRegressor(n_estimators=40, lr=0.2).fit(X_tr, y_tr)
    preds = gb.predict(X_tr)
    assert all(abs(p - y) < 0.1 for p, y in zip(preds, y_tr))
