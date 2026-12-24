"""Q096: Implement Multinomial Naive Bayes."""

from collections import defaultdict
import math
from typing import Sequence


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes for count/frequency feature vectors."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.class_log_priors_: dict[int, float] = {}
        self.feat_log_probs_: dict[int, list[float]] = {}

    def fit(self, X: Sequence[Sequence[int]], y: Sequence[int]) -> "MultinomialNaiveBayes":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        grouped: dict[int, list[Sequence[int]]] = defaultdict(list)
        for row, lbl in zip(X, y):
            grouped[lbl].append(row)

        for cls, rows in grouped.items():
            self.class_log_priors_[cls] = math.log(len(rows) / n)
            col_sums = [sum(r[j] for r in rows) for j in range(m)]
            total = sum(col_sums) + self.alpha * m
            self.feat_log_probs_[cls] = [
                math.log((c + self.alpha) / total) for c in col_sums
            ]
        return self

    def predict(self, X: Sequence[Sequence[int]]) -> list[int]:
        preds: list[int] = []
        for row in X:
            best = max(
                self.class_log_priors_,
                key=lambda c: self.class_log_priors_[c]
                + sum(cnt * lp for cnt, lp in zip(row, self.feat_log_probs_[c])),
            )
            preds.append(best)
        return preds


if __name__ == "__main__":
    # Bag-of-words counts: [free, win, meeting, project]
    X_tr = [[3, 2, 0, 0], [2, 1, 0, 0], [0, 0, 3, 2], [0, 0, 2, 3]]
    y_tr = [1, 1, 0, 0]
    mnb = MultinomialNaiveBayes(alpha=1.0).fit(X_tr, y_tr)
    assert mnb.predict([[2, 2, 0, 0], [0, 0, 2, 1]]) == [1, 0]
