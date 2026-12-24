"""Calculate binary classification F1-score from scratch."""

from collections.abc import Sequence


def f1_score(
    y_true: Sequence[int], y_pred: Sequence[int], pos_label: int = 1
) -> float:
    """Return the harmonic mean of precision and recall."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p != pos_label)
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom > 0 else 0.0


if __name__ == "__main__":
    # TP=2, FP=1, FN=1 -> 4 / 6 = 2/3
    assert abs(f1_score([1, 1, 1, 0], [1, 0, 1, 1]) - (2 / 3)) < 1e-12
    assert f1_score([0, 0], [0, 0]) == 0.0
    print("q114_f1_score.py: all assertions passed.")
