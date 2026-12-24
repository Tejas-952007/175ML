"""Calculate Mean Squared Error (MSE) from scratch."""

from collections.abc import Sequence


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Return the Mean Squared Error between true and predicted values."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


if __name__ == "__main__":
    assert abs(mean_squared_error([3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0]) - 0.375) < 1e-12
    assert mean_squared_error([1.0, 2.0], [1.0, 2.0]) == 0.0
    print("q107_mse.py: all assertions passed.")
