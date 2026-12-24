"""Q054: Calculate variance from scratch."""

from typing import Sequence


def variance(values: Sequence[float], ddof: int = 0) -> float:
    """Return population (ddof=0) or sample (ddof=1) variance."""
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("len(values) must be greater than ddof")
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / (n - ddof)


if __name__ == "__main__":
    assert abs(variance([2, 4, 4, 4, 5, 5, 7, 9], ddof=0) - 4.0) < 1e-9
    assert abs(variance([2, 4, 4, 4, 5, 5, 7, 9], ddof=1) - 32.0 / 7.0) < 1e-9
    assert variance([5, 5, 5]) == 0.0
