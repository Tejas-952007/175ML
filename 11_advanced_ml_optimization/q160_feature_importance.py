"""Permutation feature importance calculation from scratch."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def permutation_importance_scratch(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Compute mean R2 drop when each feature column is randomly shuffled."""
    rng = np.random.default_rng(seed)
    baseline = r2_score(y, model.predict(X))
    importances = np.zeros(X.shape[1], dtype=float)

    for col in range(X.shape[1]):
        drops = []
        X_perm = X.copy()
        for _ in range(n_repeats):
            X_perm[:, col] = rng.permutation(X[:, col])
            score = r2_score(y, model.predict(X_perm))
            drops.append(baseline - score)
        importances[col] = float(np.mean(drops))

    return importances


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 4))
    # Feature 0 is dominant, feature 2 is moderate, features 1 and 3 are noise
    y = 5.0 * X[:, 0] + 1.5 * X[:, 2] + rng.normal(0, 0.2, size=300)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    rf = RandomForestRegressor(n_estimators=60, random_state=42).fit(X_train, y_train)
    imps = permutation_importance_scratch(rf, X_test, y_test)

    assert np.argmax(imps) == 0, f"Expected feature 0 most important, got {imps}"
    assert imps[2] > imps[1] and imps[2] > imps[3]
    print(f"Q160 passed | Permutation importances={np.round(imps, 3)}")
