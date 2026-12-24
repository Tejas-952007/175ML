"""Item recommendation system using cosine similarity over feature vectors."""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def recommend_similar_items(
    item_index: int,
    item_features: np.ndarray,
    item_names: list[str],
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Return top_k most similar items to item_index excluding itself."""
    if not 0 <= item_index < len(item_names):
        raise IndexError(f"item_index {item_index} out of range")

    sims = cosine_similarity(item_features[item_index : item_index + 1], item_features).ravel()
    ranked_indices = np.argsort(sims)[::-1]
    recommendations: list[tuple[str, float]] = []
    for idx in ranked_indices:
        if idx == item_index:
            continue
        recommendations.append((item_names[idx], float(sims[idx])))
        if len(recommendations) == top_k:
            break
    return recommendations


if __name__ == "__main__":
    names = ["Sci-Fi Action", "Space Opera", "Romantic Comedy", "Cyberpunk Thriller", "Indie Drama"]
    # Features: [sci_fi, action, romance, drama]
    features = np.array([
        [1.0, 1.0, 0.0, 0.1],
        [0.95, 0.6, 0.1, 0.3],
        [0.0, 0.1, 1.0, 0.5],
        [0.9, 0.9, 0.0, 0.2],
        [0.0, 0.0, 0.4, 1.0],
    ])

    recs = recommend_similar_items(0, features, names, top_k=2)
    rec_names = [name for name, _ in recs]
    assert len(recs) == 2
    assert "Cyberpunk Thriller" in rec_names and "Space Opera" in rec_names
    assert recs[0][1] >= recs[1][1] > 0.8
    print(f"Q151 passed | Top recommendations for '{names[0]}': {recs}")
