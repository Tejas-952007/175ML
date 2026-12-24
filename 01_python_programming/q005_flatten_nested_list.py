"""Q005: Flatten a nested list."""

from typing import Any


def flatten_list(nested: list[Any]) -> list[Any]:
    """Recursively flatten an arbitrarily nested list."""
    result: list[Any] = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result


if __name__ == "__main__":
    assert flatten_list([1, [2, [3, 4], 5], 6]) == [1, 2, 3, 4, 5, 6]
    assert flatten_list([[], [1, []], [[2]]]) == [1, 2]
    assert flatten_list([]) == []
    assert flatten_list([1, 2, 3]) == [1, 2, 3]
