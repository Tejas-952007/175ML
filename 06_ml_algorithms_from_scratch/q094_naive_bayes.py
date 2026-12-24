"""Q094: Implement Naive Bayes classification."""

from collections import Counter, defaultdict
import math
from typing import Sequence, TypeVar

T = TypeVar("T")


class CategoricalNaiveBayes:
    """Categorical Naive Bayes classifier with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.class_log_priors_: dict[T, float] = {}
        self.feat_log_probs_: dict[T, list[dict[str, float]]] = {}
        self.default_log_probs_: dict[T, list[float]] = {}

    def fit(self, X: Sequence[Sequence[str]], y: Sequence[T]) -> "CategoricalNaiveBayes":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        m = len(X[0])
        class_counts = Counter(y)
        vocab_per_col = [len(set(row[j] for row in X)) for j in range(m)]

        by_class: dict[T, list[Sequence[str]]] = defaultdict(list)
        for row, lbl in zip(X, y):
            by_class[lbl].append(row)

        for cls, rows in by_class.items():
            self.class_log_priors_[cls] = math.log(class_counts[cls] / n)
            self.feat_log_probs_[cls] = []
            self.default_log_probs_[cls] = []
            for j in range(m):
                col_counts = Counter(r[j] for r in rows)
                denom = len(rows) + self.alpha * vocab_per_col[j]
                self.feat_log_probs_[cls].append(
                    {val: math.log((cnt + self.alpha) / denom) for val, cnt in col_counts.items()}
                )
                self.default_log_probs_[cls].append(math.log(self.alpha / denom))
        return self

    def predict(self, X: Sequence[Sequence[str]]) -> list[T]:
        preds: list[T] = []
        for row in X:
            best_cls = max(
                self.class_log_priors_,
                key=lambda c: self.class_log_priors_[c]
                + sum(
                    self.feat_log_probs_[c][j].get(val, self.default_log_probs_[c][j])
                    for j, val in enumerate(row)
                ),
            )
            preds.append(best_cls)
        return preds


if __name__ == "__main__":
    X_tr = [["sunny", "hot"], ["sunny", "hot"], ["rainy", "cool"], ["rainy", "mild"]]
    y_tr = ["no", "no", "yes", "yes"]
    nb = CategoricalNaiveBayes().fit(X_tr, y_tr)
    assert nb.predict([["sunny", "hot"], ["rainy", "cool"]]) == ["no", "yes"]
