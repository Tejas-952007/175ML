"""Q008: Sort a dictionary by its values."""

from typing import Any, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)


def sort_dict_by_values(data: dict[K, Any], reverse: bool = False) -> dict[K, Any]:
    """Return a new dictionary sorted by its values."""
    return dict(sorted(data.items(), key=lambda item: item[1], reverse=reverse))


if __name__ == "__main__":
    scores = {"alice": 85, "bob": 92, "carol": 78}
    assert list(sort_dict_by_values(scores).items()) == [
        ("carol", 78),
        ("alice", 85),
        ("bob", 92),
    ]
    assert list(sort_dict_by_values(scores, reverse=True).items()) == [
        ("bob", 92),
        ("alice", 85),
        ("carol", 78),
    ]
    assert sort_dict_by_values({}) == {}
