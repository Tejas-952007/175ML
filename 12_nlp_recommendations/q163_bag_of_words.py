"""Bag of Words (BoW) vectorizer implemented from scratch."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BagOfWords:
    """Simple Bag-of-Words count vectorizer."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def fit(self, corpus: list[str]) -> BagOfWords:
        """Build sorted vocabulary mapping token -> column index."""
        unique_tokens = sorted({tok for doc in corpus for tok in tokenize(doc)})
        self.vocab = {tok: idx for idx, tok in enumerate(unique_tokens)}
        return self

    def transform(self, corpus: list[str]) -> np.ndarray:
        """Convert documents into a (n_docs, vocab_size) term-count matrix."""
        matrix = np.zeros((len(corpus), len(self.vocab)), dtype=int)
        for row, doc in enumerate(corpus):
            for tok, count in Counter(tokenize(doc)).items():
                if tok in self.vocab:
                    matrix[row, self.vocab[tok]] = count
        return matrix

    def fit_transform(self, corpus: list[str]) -> np.ndarray:
        """Fit vocabulary on corpus and return count matrix."""
        return self.fit(corpus).transform(corpus)


if __name__ == "__main__":
    docs = [
        "Machine learning is fun",
        "Machine learning and deep learning",
    ]
    bow = BagOfWords()
    mat = bow.fit_transform(docs)
    assert mat.shape == (2, 6)
    assert mat[1, bow.vocab["learning"]] == 2
    assert mat[0, bow.vocab["deep"]] == 0
    print(f"Q163 passed | Vocab size={len(bow.vocab)}, Matrix shape={mat.shape}")
