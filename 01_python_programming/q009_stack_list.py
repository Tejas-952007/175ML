"""Q009: Implement a stack using a Python list."""

from typing import Generic, TypeVar

T = TypeVar("T")


class Stack(Generic[T]):
    """LIFO stack backed by a Python list."""

    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        """Push an item onto the top of the stack."""
        self._items.append(item)

    def pop(self) -> T:
        """Remove and return the top item; raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("Pop from empty stack.")
        return self._items.pop()

    def peek(self) -> T:
        """Return the top item without removing it; raise IndexError if empty."""
        if self.is_empty():
            raise IndexError("Peek from empty stack.")
        return self._items[-1]

    def is_empty(self) -> bool:
        """Return True if the stack has no items."""
        return len(self._items) == 0

    def __len__(self) -> int:
        return len(self._items)


if __name__ == "__main__":
    stack: Stack[int] = Stack()
    assert stack.is_empty()
    stack.push(10)
    stack.push(20)
    assert len(stack) == 2
    assert stack.peek() == 20
    assert stack.pop() == 20
    assert stack.pop() == 10
    assert stack.is_empty()
    try:
        stack.pop()
        assert False, "Expected IndexError"
    except IndexError:
        pass
