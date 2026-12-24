"""Q006: Remove duplicates while preserving order."""

from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


def remove_duplicates(items: list[T]) -> list[T]:
    """Return a new list with duplicates removed, preserving first-seen order."""
    seen: set[T] = set()
    result: list[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


if __name__ == "__main__":
    assert remove_duplicates([3, 1, 2, 1, 3, 4, 2]) == [3, 1, 2, 4]
    assert remove_duplicates([]) == []
    assert remove_duplicates(["x", "x", "y"]) == ["x", "y"]
