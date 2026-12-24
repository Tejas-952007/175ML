"""Simple text sentiment classifier using TF-IDF and Logistic Regression."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


POSITIVE = [
    "This product is amazing and works wonderfully",
    "Great quality fast shipping very happy",
    "Loved the experience excellent customer service",
    "Fantastic value highly recommend to everyone",
    "Super comfortable and durable five stars",
]

NEGATIVE = [
    "Terrible quality broke after one day",
    "Worst purchase ever complete waste of money",
    "Very disappointed slow delivery and damaged box",
    "Awful customer support would not recommend",
    "Cheap material and stopped working immediately",
]


def train_sentiment_model() -> Pipeline:
    """Train a binary sentiment classifier (1=positive, 0=negative)."""
    texts = POSITIVE * 3 + NEGATIVE * 3
    labels = [1] * (len(POSITIVE) * 3) + [0] * (len(NEGATIVE) * 3)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        ("clf", LogisticRegression(random_state=42)),
    ])
    return pipeline.fit(texts, labels)


if __name__ == "__main__":
    model = train_sentiment_model()
    pos_pred = model.predict(["Amazing quality and super fast shipping"])[0]
    neg_pred = model.predict(["Terrible product complete waste of money"])[0]
    assert pos_pred == 1
    assert neg_pred == 0
    print(f"Q170 passed | pos_pred={pos_pred}, neg_pred={neg_pred}")
