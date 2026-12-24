"""Imbalanced dataset classification pipeline using class weighting and PR-AUC."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_imbalanced_classifier(
    weights: tuple[float, float] = (0.95, 0.05),
) -> dict[str, float]:
    """Compare unweighted vs class-weighted LogisticRegression on imbalanced data."""
    X, y = make_classification(
        n_samples=1500,
        n_features=12,
        n_informative=6,
        class_sep=1.5,
        weights=list(weights),
        flip_y=0.01,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ]).fit(X_train, y_train)

    balanced = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
    ]).fit(X_train, y_train)

    bal_probs = balanced.predict_proba(X_test)[:, 1]
    return {
        "baseline_recall": float(recall_score(y_test, baseline.predict(X_test))),
        "balanced_recall": float(recall_score(y_test, balanced.predict(X_test))),
        "balanced_pr_auc": float(average_precision_score(y_test, bal_probs)),
    }


if __name__ == "__main__":
    results = train_imbalanced_classifier()
    assert results["balanced_recall"] >= results["baseline_recall"], (
        f"Balanced recall ({results['balanced_recall']}) should >= baseline ({results['baseline_recall']})"
    )
    assert results["balanced_recall"] > 0.65
    assert results["balanced_pr_auc"] > 0.50
    print(
        f"Q150 passed | BaselineRecall={results['baseline_recall']:.3f}, "
        f"BalancedRecall={results['balanced_recall']:.3f}, PR-AUC={results['balanced_pr_auc']:.3f}"
    )
