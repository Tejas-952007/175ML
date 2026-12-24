"""Q010: Implement a queue using collections.deque."""

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class Queue(Generic[T]):
    """FIFO queue backed by collections.deque."""

    def __init__(self) -> None:
        self._items: deque[T] = deque()

    def enqueue(self, item: T) -> None:
        """Add an item to the back of the queue."""
        self._items.append(item)

    def dequeue(self) -> T:
        """Remove and return the front item; raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("Dequeue from empty queue.")
        return self._items.popleft()

    def peek(self) -> T:
        """Return the front item without removing it; raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("Peek from empty queue.")
        return self._items[0]

    def is_empty(self) -> bool:
        """Return True if the queue has no items."""
        return len(self._items) == 0

    def __len__(self) -> int:
        return len(self._items)


if __name__ == "__main__":
    queue: Queue[str] = Queue()
    assert queue.is_empty()
    queue.enqueue("a")
    queue.enqueue("b")
    assert len(queue) == 2
    assert queue.peek() == "a"
    assert queue.dequeue() == "a"
    assert queue.dequeue() == "b"
    assert queue.is_empty()
    try:
        queue.dequeue()
        assert False, "Expected IndexError"
    except IndexError:
        pass
