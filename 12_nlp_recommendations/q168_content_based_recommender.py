"""Content-based recommendation system using TF-IDF and cosine similarity."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """Recommend items based on textual metadata similarity."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.titles: list[str] = []
        self.sim_matrix = None

    def fit(self, items: list[tuple[str, str]]) -> ContentBasedRecommender:
        """Fit TF-IDF over item descriptions and precompute cosine similarity."""
        self.titles = [title for title, _ in items]
        descriptions = [desc for _, desc in items]
        tfidf = self.vectorizer.fit_transform(descriptions)
        self.sim_matrix = cosine_similarity(tfidf)
        return self

    def recommend(self, title: str, top_k: int = 2) -> list[tuple[str, float]]:
        """Return top_k most similar items to the given title."""
        idx = self.titles.index(title)
        scores = list(enumerate(self.sim_matrix[idx]))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            (self.titles[i], float(score))
            for i, score in scores
            if i != idx
        ][:top_k]


if __name__ == "__main__":
    catalog = [
        ("Deep Learning Book", "neural networks backpropagation deep learning pytorch"),
        ("ML Mastery", "supervised learning regression classification scikit-learn"),
        ("Neural Nets Guide", "deep learning convolutional neural networks transformers"),
        ("Italian Cooking", "pasta pizza tomato basil olive oil recipes"),
    ]
    rec = ContentBasedRecommender().fit(catalog)
    recs = rec.recommend("Deep Learning Book", top_k=2)
    assert recs[0][0] == "Neural Nets Guide", f"Expected Neural Nets Guide first, got {recs}"
    assert recs[0][1] > recs[1][1]
    assert "Italian Cooking" not in [t for t, _ in recs]
    print(f"Q168 passed | Recommendations={recs}")
