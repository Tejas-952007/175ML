"""Calculate Root Mean Squared Error (RMSE) from scratch."""

import math
from collections.abc import Sequence


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Return the Root Mean Squared Error between true and predicted values."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    mse = sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)
    return math.sqrt(mse)


if __name__ == "__main__":
    assert abs(root_mean_squared_error([3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0]) - math.sqrt(0.375)) < 1e-12
    assert root_mean_squared_error([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    print("q108_rmse.py: all assertions passed.")
