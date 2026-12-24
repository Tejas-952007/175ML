"""Implement ROC curve (FPR, TPR, thresholds) calculations from scratch."""

from collections.abc import Sequence


def roc_curve(
    y_true: Sequence[int], y_scores: Sequence[float]
) -> tuple[list[float], list[float], list[float]]:
    """Compute (fpr, tpr, thresholds) for binary classification scores."""
    if not y_true or len(y_true) != len(y_scores):
        raise ValueError("Inputs must be non-empty and of equal length.")
    total_pos = sum(1 for y in y_true if y == 1)
    total_neg = len(y_true) - total_pos
    if total_pos == 0 or total_neg == 0:
        raise ValueError("y_true must contain both positive and negative classes.")

    thresholds = sorted(set(y_scores), reverse=True)
    fprs = [0.0]
    tprs = [0.0]
    used_thresholds = [float("inf")]

    for thresh in thresholds:
        tp = sum(1 for y, s in zip(y_true, y_scores) if y == 1 and s >= thresh)
        fp = sum(1 for y, s in zip(y_true, y_scores) if y == 0 and s >= thresh)
        fprs.append(fp / total_neg)
        tprs.append(tp / total_pos)
        used_thresholds.append(thresh)

    return fprs, tprs, used_thresholds


if __name__ == "__main__":
    y_true = [0, 0, 1, 1]
    y_scores = [0.1, 0.4, 0.35, 0.8]
    fpr, tpr, thresh = roc_curve(y_true, y_scores)
    assert fpr == [0.0, 0.0, 0.5, 0.5, 1.0]
    assert tpr == [0.0, 0.5, 0.5, 1.0, 1.0]
    assert thresh[1:] == [0.8, 0.4, 0.35, 0.1]
    print("q116_roc_curve.py: all assertions passed.")
