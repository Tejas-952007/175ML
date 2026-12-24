"""N-gram generation for word and character sequences."""

from __future__ import annotations

import re


def generate_word_ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    """Generate contiguous word n-grams from input text."""
    if n < 1:
        raise ValueError("n must be >= 1")
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def generate_char_ngrams(text: str, n: int) -> list[str]:
    """Generate contiguous character n-grams from input text."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(text) < n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


if __name__ == "__main__":
    sentence = "Natural language processing is fun"
    bigrams = generate_word_ngrams(sentence, 2)
    trigrams = generate_word_ngrams(sentence, 3)

    assert bigrams == [
        ("natural", "language"),
        ("language", "processing"),
        ("processing", "is"),
        ("is", "fun"),
    ]
    assert len(trigrams) == 3
    assert trigrams[0] == ("natural", "language", "processing")
    assert generate_char_ngrams("nlp", 2) == ["nl", "lp"]
    print(f"Q166 passed | Bigrams={len(bigrams)}, Trigrams={len(trigrams)}")
