"""SHAP-style exact Shapley value feature contributions for a linear/general model."""

from __future__ import annotations

import itertools
import math
from typing import Callable

import numpy as np


def compute_shapley_values(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_instance: np.ndarray,
    background: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute exact Shapley values for a single instance using background expectation."""
    n_features = len(x_instance)
    base_value = float(np.mean(predict_fn(background)))
    shap_values = np.zeros(n_features, dtype=float)
    fact_n = math.factorial(n_features)

    all_features = list(range(n_features))
    for i in all_features:
        others = [j for j in all_features if j != i]
        for r in range(len(others) + 1):
            weight = math.factorial(r) * math.factorial(n_features - r - 1) / fact_n
            for subset in itertools.combinations(others, r):
                # Coalition without i
                X_without = background.copy()
                if subset:
                    X_without[:, list(subset)] = x_instance[list(subset)]
                val_without = float(np.mean(predict_fn(X_without)))

                # Coalition with i
                X_with = X_without.copy()
                X_with[:, i] = x_instance[i]
                val_with = float(np.mean(predict_fn(X_with)))

                shap_values[i] += weight * (val_with - val_without)

    return base_value, shap_values


if __name__ == "__main__":
    weights = np.array([3.0, -2.0, 0.5])
    bias = 1.0
    linear_model = lambda X: X @ weights + bias

    rng = np.random.default_rng(42)
    background = rng.normal(0, 1, size=(50, 3))
    x = np.array([2.0, -1.0, 4.0])

    base_val, shap_vals = compute_shapley_values(linear_model, x, background)
    pred = float(linear_model(x.reshape(1, -1))[0])

    # Efficiency axiom: base_value + sum(shap_values) == f(x)
    assert math.isclose(base_val + float(np.sum(shap_vals)), pred, rel_tol=1e-6)
    # For linear models, phi_i == w_i * (x_i - E[X_i])
    expected_shap = weights * (x - background.mean(axis=0))
    assert np.allclose(shap_vals, expected_shap, atol=1e-6)
    print(f"Q161 passed | Base={base_val:.3f}, SHAP={np.round(shap_vals, 3)}, Pred={pred:.3f}")
