"""Q003: Find the second-largest number in an array."""


def second_largest(numbers: list[float]) -> float:
    """Return the second-largest distinct number in a list."""
    first = float("-inf")
    second = float("-inf")
    for num in numbers:
        if num > first:
            second = first
            first = num
        elif first > num > second:
            second = num
    if second == float("-inf"):
        raise ValueError("List must contain at least two distinct numbers.")
    return second


if __name__ == "__main__":
    assert second_largest([10, 20, 4, 45, 99]) == 45
    assert second_largest([5, 5, 4, 4]) == 4
    assert second_largest([-10, -20, -3]) == -10
    try:
        second_largest([7, 7, 7])
        assert False, "Expected ValueError"
    except ValueError:
        pass
