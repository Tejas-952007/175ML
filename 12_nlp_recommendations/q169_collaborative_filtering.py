"""User-based collaborative filtering recommender using cosine similarity."""

from __future__ import annotations

import numpy as np


def predict_user_ratings(
    ratings: np.ndarray,
    user_idx: int,
) -> np.ndarray:
    """Predict missing (0) item ratings for user_idx via user-user cosine similarity."""
    target = ratings[user_idx]
    norms = np.linalg.norm(ratings, axis=1)
    target_norm = norms[user_idx]

    sims = np.zeros(len(ratings), dtype=float)
    for i, row in enumerate(ratings):
        if i != user_idx and norms[i] > 0 and target_norm > 0:
            sims[i] = float(np.dot(target, row) / (target_norm * norms[i]))

    predicted = target.astype(float).copy()
    for item_idx in range(ratings.shape[1]):
        if target[item_idx] != 0:
            continue
        rated_mask = ratings[:, item_idx] > 0
        denom = float(np.sum(np.abs(sims[rated_mask])))
        if denom > 0:
            predicted[item_idx] = float(
                np.dot(sims[rated_mask], ratings[rated_mask, item_idx]) / denom
            )
    return predicted


def recommend_unseen(ratings: np.ndarray, user_idx: int, top_k: int = 2) -> list[tuple[int, float]]:
    """Return top_k unseen item indices and predicted scores for user_idx."""
    preds = predict_user_ratings(ratings, user_idx)
    unseen = [(i, float(preds[i])) for i in range(len(preds)) if ratings[user_idx, i] == 0]
    unseen.sort(key=lambda x: x[1], reverse=True)
    return unseen[:top_k]


if __name__ == "__main__":
    # Rows: users, Cols: items (0 = unrated)
    rating_matrix = np.array([
        [5, 4, 0, 1, 0],  # User 0 likes items 0,1, dislikes 3
        [5, 5, 4, 1, 1],  # User 1 very similar to User 0, likes item 2
        [1, 1, 1, 5, 5],  # User 2 opposite taste
    ], dtype=float)

    recs = recommend_unseen(rating_matrix, user_idx=0, top_k=2)
    assert recs[0][0] == 2, f"Expected item 2 recommended first, got {recs}"
    assert recs[0][1] > recs[1][1]
    print(f"Q169 passed | Unseen recommendations for user 0: {recs}")
