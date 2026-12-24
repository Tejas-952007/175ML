"""Grid search for hyperparameter tuning implemented from scratch with k-fold CV."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


def grid_search_cv(
    estimator_cls: type,
    param_grid: dict[str, list[Any]],
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: int = 4,
) -> tuple[dict[str, Any], float, list[tuple[dict[str, Any], float]]]:
    """Exhaustively evaluate all parameter combinations using stratified k-fold CV."""
    keys = list(param_grid.keys())
    combinations = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    results: list[tuple[dict[str, Any], float]] = []
    best_params: dict[str, Any] = {}
    best_score = -1.0

    for params in combinations:
        fold_scores = []
        for train_idx, val_idx in skf.split(X, y):
            model = estimator_cls(**params, random_state=42)
            model.fit(X[train_idx], y[train_idx])
            fold_scores.append(float(model.score(X[val_idx], y[val_idx])))
        mean_score = float(np.mean(fold_scores))
        results.append((params, mean_score))
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params, best_score, results


if __name__ == "__main__":
    X, y = make_classification(n_samples=200, n_features=8, n_informative=5, random_state=42)
    grid = {"C": [0.01, 0.1, 1.0, 10.0], "kernel": ["linear", "rbf"]}

    best_params, best_score, all_results = grid_search_cv(SVC, grid, X, y, cv_splits=4)
    assert len(all_results) == 8
    assert best_score > 0.80, f"Expected best_score > 0.80, got {best_score}"
    assert "C" in best_params and "kernel" in best_params
    print(f"Q158 passed | Best={best_params}, CV_Acc={best_score:.3f}")
