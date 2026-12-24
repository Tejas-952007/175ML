"""Q001: Reverse a string without using slicing."""


def reverse_string(text: str) -> str:
    """Return the reversed string without using slice notation."""
    chars: list[str] = []
    for idx in range(len(text) - 1, -1, -1):
        chars.append(text[idx])
    return "".join(chars)


if __name__ == "__main__":
    assert reverse_string("hello") == "olleh"
    assert reverse_string("") == ""
    assert reverse_string("a") == "a"
    assert reverse_string("racecar") == "racecar"
    assert reverse_string("123 45") == "54 321"
