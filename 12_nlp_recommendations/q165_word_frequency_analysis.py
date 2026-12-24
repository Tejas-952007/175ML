"""Word frequency analysis with stopword filtering and top-K ranking."""

from __future__ import annotations

import re
from collections import Counter

DEFAULT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
})


def analyze_word_frequency(
    text: str,
    top_k: int = 5,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
) -> tuple[Counter[str], list[tuple[str, int]]]:
    """Return full filtered word Counter and top_k most frequent words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [tok for tok in tokens if tok not in stopwords]
    counts = Counter(filtered)
    return counts, counts.most_common(top_k)


if __name__ == "__main__":
    sample_text = (
        "Data science and machine learning rely on clean data. "
        "Clean data powers reliable machine learning models and better data insights."
    )
    counts, top3 = analyze_word_frequency(sample_text, top_k=3)
    assert top3[0] == ("data", 4), f"Expected ('data', 4), got {top3[0]}"
    assert "and" not in counts and "on" not in counts
    assert counts["machine"] == 2 and counts["learning"] == 2
    print(f"Q165 passed | Top 3 words={top3}")
