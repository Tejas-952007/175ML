"""Q011: Write a function to detect an anagram."""


def is_anagram(first: str, second: str) -> bool:
    """Return True if two strings are anagrams (ignoring case and spaces)."""
    clean_first = [ch.lower() for ch in first if not ch.isspace()]
    clean_second = [ch.lower() for ch in second if not ch.isspace()]
    if len(clean_first) != len(clean_second):
        return False

    counts: dict[str, int] = {}
    for ch in clean_first:
        counts[ch] = counts.get(ch, 0) + 1
    for ch in clean_second:
        if counts.get(ch, 0) == 0:
            return False
        counts[ch] -= 1
    return True


if __name__ == "__main__":
    assert is_anagram("listen", "silent")
    assert is_anagram("Dormitory", "Dirty room")
    assert not is_anagram("hello", "world")
    assert not is_anagram("aab", "abb")
    assert is_anagram("", "")
