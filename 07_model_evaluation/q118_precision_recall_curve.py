"""Implement Precision-Recall curve calculations from scratch."""

from collections.abc import Sequence


def precision_recall_curve(
    y_true: Sequence[int], y_scores: Sequence[float]
) -> tuple[list[float], list[float], list[float]]:
    """Compute (precisions, recalls, thresholds) ordered by increasing threshold."""
    if not y_true or len(y_true) != len(y_scores):
        raise ValueError("Inputs must be non-empty and of equal length.")
    total_pos = sum(1 for y in y_true if y == 1)
    if total_pos == 0:
        raise ValueError("y_true must contain at least one positive sample.")

    thresholds = sorted(set(y_scores))
    precisions: list[float] = []
    recalls: list[float] = []

    for thresh in thresholds:
        tp = sum(1 for y, s in zip(y_true, y_scores) if y == 1 and s >= thresh)
        fp = sum(1 for y, s in zip(y_true, y_scores) if y == 0 and s >= thresh)
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
        recalls.append(tp / total_pos)

    precisions.append(1.0)
    recalls.append(0.0)
    return precisions, recalls, thresholds


if __name__ == "__main__":
    p, r, t = precision_recall_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert t == [0.1, 0.35, 0.4, 0.8]
    assert [round(v, 4) for v in p] == [0.5, 0.6667, 0.5, 1.0, 1.0]
    assert r == [1.0, 1.0, 0.5, 0.5, 0.0]
    print("q118_precision_recall_curve.py: all assertions passed.")
