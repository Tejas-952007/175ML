"""Calculate binary classification specificity (True Negative Rate) from scratch."""

from collections.abc import Sequence


def specificity_score(
    y_true: Sequence[int], y_pred: Sequence[int], pos_label: int = 1
) -> float:
    """Return TN / (TN + FP), or 0.0 if no actual negatives exist."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p != pos_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


if __name__ == "__main__":
    # TN=2, FP=1 -> 2/3
    assert abs(specificity_score([0, 0, 0, 1], [0, 1, 0, 1]) - (2 / 3)) < 1e-12
    assert specificity_score([1, 1], [1, 0]) == 0.0
    print("q115_specificity.py: all assertions passed.")
