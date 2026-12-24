"""Calculate R-squared (coefficient of determination) from scratch."""

from collections.abc import Sequence


def r_squared(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Return the R-squared score for regression predictions."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - (ss_res / ss_tot)


if __name__ == "__main__":
    assert abs(r_squared([3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0]) - 0.9486081370449679) < 1e-12
    assert r_squared([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert r_squared([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == 0.0
    print("q109_r_squared.py: all assertions passed.")
