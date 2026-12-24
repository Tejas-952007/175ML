"""Q053: Calculate mode of a dataset."""

from collections import Counter
from typing import Sequence, TypeVar

T = TypeVar("T")


def mode(values: Sequence[T]) -> list[T]:
    """Return all most-frequent elements in values, preserving first-seen order."""
    if not values:
        raise ValueError("values must not be empty")
    counts = Counter(values)
    max_freq = max(counts.values())
    return [val for val, freq in counts.items() if freq == max_freq]


if __name__ == "__main__":
    assert mode([1, 2, 2, 3]) == [2]
    assert mode(["a", "b", "a", "b", "c"]) == ["a", "b"]
    assert mode([5]) == [5]
