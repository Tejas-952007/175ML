"""Random search for hyperparameter tuning implemented from scratch."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold


def random_search_cv(
    estimator_cls: type,
    param_samplers: dict[str, Callable[[np.random.Generator], Any]],
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int = 10,
    cv_splits: int = 3,
    seed: int = 42,
) -> tuple[dict[str, Any], float, list[tuple[dict[str, Any], float]]]:
    """Sample n_iter hyperparameter sets and evaluate each with stratified k-fold CV."""
    rng = np.random.default_rng(seed)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    results: list[tuple[dict[str, Any], float]] = []
    best_params: dict[str, Any] = {}
    best_score = -1.0

    for _ in range(n_iter):
        params = {k: sampler(rng) for k, sampler in param_samplers.items()}
        scores = []
        for train_idx, val_idx in skf.split(X, y):
            model = estimator_cls(**params, random_state=seed)
            model.fit(X[train_idx], y[train_idx])
            scores.append(float(model.score(X[val_idx], y[val_idx])))
        mean_score = float(np.mean(scores))
        results.append((params, mean_score))
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params, best_score, results


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=250, n_features=10, n_informative=6, class_sep=1.2, random_state=42
    )
    samplers = {
        "n_estimators": lambda r: int(r.integers(20, 120)),
        "max_depth": lambda r: int(r.integers(2, 10)),
        "min_samples_split": lambda r: int(r.integers(2, 8)),
    }

    best_params, best_score, trials = random_search_cv(
        RandomForestClassifier, samplers, X, y, n_iter=10
    )
    assert len(trials) == 10
    assert best_score > 0.80, f"Expected best_score > 0.80, got {best_score}"
    print(f"Q159 passed | Best={best_params}, CV_Acc={best_score:.3f}")
