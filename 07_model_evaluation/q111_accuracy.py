"""Calculate classification accuracy from scratch."""

from collections.abc import Sequence


def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the fraction of predictions that match the ground truth."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


if __name__ == "__main__":
    assert accuracy_score([1, 0, 1, 1, 0], [1, 0, 0, 1, 0]) == 0.8
    assert accuracy_score([0, 1, 2], [0, 1, 2]) == 1.0
    print("q111_accuracy.py: all assertions passed.")
