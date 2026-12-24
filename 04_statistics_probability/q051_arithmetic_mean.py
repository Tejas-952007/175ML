"""Q051: Calculate arithmetic mean from scratch."""

from typing import Sequence


def arithmetic_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence of numbers."""
    if not values:
        raise ValueError("values must not be empty")
    return sum(values) / len(values)


if __name__ == "__main__":
    assert arithmetic_mean([1, 2, 3, 4, 5]) == 3.0
    assert arithmetic_mean([-2.5, 2.5]) == 0.0
    assert abs(arithmetic_mean([10, 20, 33]) - 21.0) < 1e-9
    try:
        arithmetic_mean([])
        assert False, "Expected ValueError"
    except ValueError:
        pass
