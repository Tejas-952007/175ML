"""Calculate binary classification precision from scratch."""

from collections.abc import Sequence


def precision_score(
    y_true: Sequence[int], y_pred: Sequence[int], pos_label: int = 1
) -> float:
    """Return TP / (TP + FP), or 0.0 if no positive predictions exist."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


if __name__ == "__main__":
    # TP=2, FP=1 -> 2/3
    assert abs(precision_score([1, 0, 1, 0], [1, 1, 1, 0]) - (2 / 3)) < 1e-12
    assert precision_score([0, 0], [0, 0]) == 0.0
    print("q112_precision.py: all assertions passed.")
