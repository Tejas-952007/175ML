"""Spam email classification system using TF-IDF and Multinomial Naive Bayes."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


SPAM_EXAMPLES = [
    "Win a free iPhone now click here to claim your prize",
    "Congratulations you won $10000 cash transfer urgently",
    "Limited time offer buy cheap meds online no prescription",
    "Urgent account verification required click link immediately",
    "Earn $5000 weekly working from home guaranteed income",
    "Exclusive deal 90 percent off luxury watches today only",
    "Claim your free lottery ticket reward before midnight",
    "Hot singles in your area waiting to chat now",
    "Free gift card waiting for you complete survey now",
    "Act fast double your crypto investment overnight guaranteed",
]

HAM_EXAMPLES = [
    "Hi team please find the quarterly financial report attached",
    "Can we reschedule our project sync to Thursday afternoon",
    "Reminder doctor appointment tomorrow at 10am downtown clinic",
    "Thanks for reviewing the pull request I updated the tests",
    "Mom called to ask if we are coming for dinner Sunday",
    "Your package from the bookstore has been shipped today",
    "Let me know when you finish the presentation slides",
    "Meeting notes from today's architecture review are in the wiki",
    "Happy birthday hope you have a wonderful celebration",
    "Invoice for March cloud hosting services is ready to view",
]


def build_spam_classifier() -> Pipeline:
    """Create TF-IDF + MultinomialNB spam classification pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.5)),
    ])


def train_spam_detector() -> tuple[Pipeline, float, float]:
    """Train and evaluate spam detector on synthetic email corpus."""
    texts = SPAM_EXAMPLES * 4 + HAM_EXAMPLES * 4
    labels = [1] * (len(SPAM_EXAMPLES) * 4) + [0] * (len(HAM_EXAMPLES) * 4)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=42
    )
    clf = build_spam_classifier()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    return clf, float(accuracy_score(y_test, preds)), float(precision_score(y_test, preds))


if __name__ == "__main__":
    model, acc, prec = train_spam_detector()
    assert acc >= 0.90, f"Expected accuracy >= 0.90, got {acc}"
    assert prec >= 0.90, f"Expected precision >= 0.90, got {prec}"

    test_msgs = [
        "Claim your free cash prize click here urgently",
        "Please review the attached meeting agenda for tomorrow",
    ]
    preds = model.predict(test_msgs)
    assert list(preds) == [1, 0], f"Unexpected predictions: {preds}"
    print(f"Q148 passed | Accuracy={acc:.3f}, Precision={prec:.3f}")
