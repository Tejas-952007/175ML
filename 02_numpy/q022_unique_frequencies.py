"""Q022: Find unique elements and their frequencies."""

import numpy as np


def unique_frequencies(arr: np.ndarray) -> dict[int | float | str, int]:
    """Return a dictionary mapping each unique element to its frequency."""
    values, counts = np.unique(arr, return_counts=True)
    return {val.item(): int(cnt) for val, cnt in zip(values, counts)}


if __name__ == "__main__":
    freq = unique_frequencies(np.array([3, 1, 2, 1, 3, 3]))
    assert freq == {1: 2, 2: 1, 3: 3}
    assert unique_frequencies(np.array([])) == {}
