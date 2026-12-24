"""TF-IDF vectorizer implemented from scratch."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfScratch:
    """Smooth IDF TF-IDF vectorizer with L2 row normalization."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([])

    def fit(self, corpus: list[str]) -> TfidfScratch:
        """Learn vocabulary and smooth IDF weights from corpus."""
        tokenized = [tokenize(doc) for doc in corpus]
        terms = sorted({tok for doc in tokenized for tok in doc})
        self.vocab = {term: idx for idx, term in enumerate(terms)}

        n_docs = len(corpus)
        df = np.zeros(len(self.vocab), dtype=float)
        for tokens in tokenized:
            for term in set(tokens):
                df[self.vocab[term]] += 1.0

        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        return self

    def transform(self, corpus: list[str]) -> np.ndarray:
        """Transform documents into L2-normalized TF-IDF matrix."""
        mat = np.zeros((len(corpus), len(self.vocab)), dtype=float)
        for row, doc in enumerate(corpus):
            tokens = tokenize(doc)
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, cnt in counts.items():
                if term in self.vocab:
                    mat[row, self.vocab[term]] = (cnt / len(tokens)) * self.idf[self.vocab[term]]
            norm = float(np.linalg.norm(mat[row]))
            if norm > 0:
                mat[row] /= norm
        return mat

    def fit_transform(self, corpus: list[str]) -> np.ndarray:
        """Fit on corpus and return TF-IDF matrix."""
        return self.fit(corpus).transform(corpus)


if __name__ == "__main__":
    corpus = [
        "python is great for machine learning",
        "python and data science",
        "machine learning uses statistics",
    ]
    vec = TfidfScratch()
    X = vec.fit_transform(corpus)
    assert X.shape == (3, len(vec.vocab))
    assert math.isclose(float(np.linalg.norm(X[0])), 1.0, rel_tol=1e-6)
    # Rare term "statistics" should have higher IDF than common term "python"
    assert vec.idf[vec.vocab["statistics"]] > vec.idf[vec.vocab["python"]]
    print(f"Q164 passed | TF-IDF shape={X.shape}")
