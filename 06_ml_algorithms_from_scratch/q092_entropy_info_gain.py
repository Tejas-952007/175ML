"""Q092: Implement Entropy and Information Gain."""

from collections import Counter
import math
from typing import Sequence, TypeVar

T = TypeVar("T")


def entropy(labels: Sequence[T]) -> float:
    """Return Shannon entropy in bits for a sequence of class labels."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def information_gain(
    parent: Sequence[T], left: Sequence[T], right: Sequence[T]
) -> float:
    """Return information gain from splitting parent into left and right."""
    n = len(parent)
    if n == 0:
        raise ValueError("parent must not be empty")
    weighted = (len(left) / n) * entropy(left) + (len(right) / n) * entropy(right)
    return entropy(parent) - weighted


if __name__ == "__main__":
    assert entropy([1, 1, 1, 1]) == 0.0
    assert abs(entropy([0, 1]) - 1.0) < 1e-12
    assert abs(information_gain([0, 0, 1, 1], [0, 0], [1, 1]) - 1.0) < 1e-12
    assert abs(information_gain([0, 0, 1, 1], [0, 1], [0, 1])) < 1e-12
