"""Isolation Forest-based anomaly detection workflow."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def detect_anomalies(
    X_train: np.ndarray,
    X_eval: np.ndarray,
    contamination: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit IsolationForest on normal-rich data; return (preds [-1/1], anomaly_scores)."""
    detector = IsolationForest(contamination=contamination, random_state=42)
    detector.fit(X_train)
    preds = detector.predict(X_eval)
    scores = detector.decision_function(X_eval)
    return preds, scores


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X_normal = rng.normal(0.0, 1.0, size=(200, 2))
    X_outliers = np.array([[8.0, 8.0], [-7.5, 6.0], [9.0, -8.0]])
    X_eval = np.vstack([X_normal[:20], X_outliers])

    preds, scores = detect_anomalies(X_normal, X_eval, contamination=0.05)
    # All 3 injected extreme outliers should be flagged as -1
    assert np.all(preds[-3:] == -1), f"Expected outliers flagged -1, got {preds[-3:]}"
    assert np.mean(scores[:20]) > np.mean(scores[-3:])
    print(f"Q171 passed | Outlier flags={preds[-3:].tolist()}, Normal mean score={scores[:20].mean():.3f}")
