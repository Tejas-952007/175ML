"""Customer segmentation system using K-Means clustering and silhouette scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def generate_customer_profiles(n_per_segment: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic customer RFM-style dataset with 3 distinct segments."""
    rng = np.random.default_rng(seed)
    low = np.column_stack([
        rng.normal(25, 6, n_per_segment),
        rng.normal(200, 50, n_per_segment),
    ])
    mid = np.column_stack([
        rng.normal(55, 8, n_per_segment),
        rng.normal(1200, 150, n_per_segment),
    ])
    vip = np.column_stack([
        rng.normal(85, 7, n_per_segment),
        rng.normal(4000, 350, n_per_segment),
    ])
    data = np.vstack([low, mid, vip])
    return pd.DataFrame(data, columns=["engagement_score", "annual_spend"])


def segment_customers(df: pd.DataFrame, k_range: range = range(2, 6)) -> tuple[int, np.ndarray, float]:
    """Select optimal K via silhouette score and return (best_k, labels, score)."""
    scaled = StandardScaler().fit_transform(df)
    best_k, best_score, best_labels = 2, -1.0, np.array([])

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(scaled)
        score = float(silhouette_score(scaled, labels))
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels

    return best_k, best_labels, best_score


if __name__ == "__main__":
    customers = generate_customer_profiles()
    best_k, labels, sil = segment_customers(customers)
    assert best_k == 3, f"Expected 3 segments, got {best_k}"
    assert sil > 0.65, f"Expected silhouette > 0.65, got {sil}"
    assert len(np.unique(labels)) == 3
    print(f"Q149 passed | Optimal K={best_k}, Silhouette={sil:.3f}")
