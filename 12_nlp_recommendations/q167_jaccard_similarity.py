"""Jaccard similarity for sets and tokenized text documents."""

from __future__ import annotations

import math
import re


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute |A ∩ B| / |A ∪ B|; returns 1.0 if both sets are empty."""
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union)


def text_jaccard_similarity(doc_a: str, doc_b: str) -> float:
    """Compute Jaccard similarity over lowercased alphanumeric token sets."""
    tokens_a = set(re.findall(r"[a-z0-9]+", doc_a.lower()))
    tokens_b = set(re.findall(r"[a-z0-9]+", doc_b.lower()))
    return jaccard_similarity(tokens_a, tokens_b)


if __name__ == "__main__":
    assert jaccard_similarity(set(), set()) == 1.0
    assert jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0
    assert math.isclose(jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"}), 0.5)

    sim_high = text_jaccard_similarity("machine learning models", "machine learning algorithms")
    sim_low = text_jaccard_similarity("machine learning models", "banana bread recipe")
    assert sim_high > sim_low and math.isclose(sim_high, 0.5)
    print(f"Q167 passed | sim_high={sim_high:.3f}, sim_low={sim_low:.3f}")
