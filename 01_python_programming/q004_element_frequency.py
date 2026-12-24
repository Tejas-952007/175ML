"""Q004: Count the frequency of each element using a dictionary."""

from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


def count_frequency(items: list[T]) -> dict[T, int]:
    """Return a dictionary mapping each element to its occurrence count."""
    freq: dict[T, int] = {}
    for item in items:
        freq[item] = freq.get(item, 0) + 1
    return freq


if __name__ == "__main__":
    assert count_frequency([1, 2, 2, 3, 1, 1]) == {1: 3, 2: 2, 3: 1}
    assert count_frequency([]) == {}
    assert count_frequency(["a", "b", "a"]) == {"a": 2, "b": 1}
