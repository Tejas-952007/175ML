"""Q007: Find common elements between two lists."""

from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


def common_elements(first: list[T], second: list[T]) -> list[T]:
    """Return unique elements present in both lists, preserving first-list order."""
    second_set = set(second)
    seen: set[T] = set()
    result: list[T] = []
    for item in first:
        if item in second_set and item not in seen:
            seen.add(item)
            result.append(item)
    return result


if __name__ == "__main__":
    assert common_elements([1, 2, 3, 2, 4], [2, 4, 6, 4]) == [2, 4]
    assert common_elements([1, 2], [3, 4]) == []
    assert common_elements([], [1, 2]) == []
