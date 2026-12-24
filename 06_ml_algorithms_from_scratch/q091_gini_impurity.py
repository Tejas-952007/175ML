"""Q091: Implement Gini Impurity."""

from collections import Counter
from typing import Sequence, TypeVar

T = TypeVar("T")


def gini_impurity(labels: Sequence[T]) -> float:
    """Return Gini impurity 1 - sum(p_i^2) for a sequence of class labels."""
    n = len(labels)
    if n == 0:
        raise ValueError("labels must not be empty")
    counts = Counter(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


if __name__ == "__main__":
    assert gini_impurity(["A", "A", "A"]) == 0.0
    assert abs(gini_impurity([0, 1]) - 0.5) < 1e-12
    assert abs(gini_impurity([0, 0, 1, 2]) - (1.0 - (0.5**2 + 0.25**2 + 0.25**2))) < 1e-12
