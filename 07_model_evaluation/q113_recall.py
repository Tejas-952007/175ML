"""Calculate binary classification recall (sensitivity / TPR) from scratch."""

from collections.abc import Sequence


def recall_score(
    y_true: Sequence[int], y_pred: Sequence[int], pos_label: int = 1
) -> float:
    """Return TP / (TP + FN), or 0.0 if no actual positives exist."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p != pos_label)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


if __name__ == "__main__":
    # TP=2, FN=1 -> 2/3
    assert abs(recall_score([1, 1, 1, 0], [1, 0, 1, 0]) - (2 / 3)) < 1e-12
    assert recall_score([0, 0], [1, 0]) == 0.0
    print("q113_recall.py: all assertions passed.")
