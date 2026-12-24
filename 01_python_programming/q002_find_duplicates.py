"""Q002: Find duplicate elements in a list."""

from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


def find_duplicates(items: list[T]) -> list[T]:
    """Return unique duplicate elements in the order their duplicates first appear."""
    seen: set[T] = set()
    added: set[T] = set()
    duplicates: list[T] = []
    for item in items:
        if item in seen and item not in added:
            duplicates.append(item)
            added.add(item)
        else:
            seen.add(item)
    return duplicates


if __name__ == "__main__":
    assert find_duplicates([1, 2, 3, 2, 4, 1, 5, 1]) == [2, 1]
    assert find_duplicates([1, 2, 3]) == []
    assert find_duplicates([]) == []
    assert find_duplicates(["a", "b", "a", "c", "b"]) == ["a", "b"]
