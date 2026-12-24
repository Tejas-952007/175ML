"""SMOTE-style synthetic minority oversampling implemented from scratch."""

from __future__ import annotations

import numpy as np


def smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    k_neighbors: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance binary dataset by interpolating synthetic minority samples."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("smote_oversample supports binary classification")

    minority_cls = classes[int(np.argmin(counts))]
    majority_count = int(np.max(counts))
    X_min = X[y == minority_cls]
    n_to_generate = majority_count - len(X_min)
    if n_to_generate <= 0:
        return X.copy(), y.copy()

    k = min(k_neighbors, len(X_min) - 1)
    if k < 1:
        raise ValueError("Need at least 2 minority samples for SMOTE")

    # Pairwise Euclidean distances among minority samples
    dists = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    nn_indices = np.argsort(dists, axis=1)[:, :k]

    synthetic = np.empty((n_to_generate, X.shape[1]), dtype=float)
    for idx in range(n_to_generate):
        anchor_i = int(rng.integers(0, len(X_min)))
        neighbor_i = int(rng.choice(nn_indices[anchor_i]))
        alpha = float(rng.random())
        synthetic[idx] = X_min[anchor_i] + alpha * (X_min[neighbor_i] - X_min[anchor_i])

    X_res = np.vstack([X, synthetic])
    y_res = np.concatenate([y, np.full(n_to_generate, minority_cls, dtype=y.dtype)])
    return X_res, y_res


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X_maj = rng.normal(0, 1, size=(100, 3))
    X_min = rng.normal(3, 0.5, size=(15, 3))
    X = np.vstack([X_maj, X_min])
    y = np.array([0] * 100 + [1] * 15)

    X_res, y_res = smote_oversample(X, y, k_neighbors=5)
    unique, counts = np.unique(y_res, return_counts=True)
    assert dict(zip(unique, counts)) == {0: 100, 1: 100}
    assert X_res.shape == (200, 3)
    print(f"Q162 passed | Balanced class counts={dict(zip(unique.tolist(), counts.tolist()))}")
