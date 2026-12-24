"""Q012: Implement a generator for batch processing large datasets."""

from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def batch_generator(data: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    """Yield successive lists of up to batch_size items from data."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    batch: list[T] = []
    for item in data:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


if __name__ == "__main__":
    assert list(batch_generator(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    assert list(batch_generator([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]
    assert list(batch_generator([], 3)) == []
    try:
        list(batch_generator([1, 2], 0))
        assert False, "Expected ValueError"
    except ValueError:
        pass
