"""Find the optimal classification threshold using Youden's J or F1-score."""

from collections.abc import Sequence


def find_optimal_threshold(
    y_true: Sequence[int], y_scores: Sequence[float], metric: str = "f1"
) -> tuple[float, float]:
    """Return (best_threshold, best_score) optimizing 'f1' or 'youden' (TPR - FPR)."""
    if not y_true or len(y_true) != len(y_scores):
        raise ValueError("Inputs must be non-empty and of equal length.")
    total_pos = sum(1 for y in y_true if y == 1)
    total_neg = len(y_true) - total_pos
    if total_pos == 0 or total_neg == 0:
        raise ValueError("y_true must contain both classes.")

    best_thresh = 0.5
    best_val = -1.0

    for thresh in sorted(set(y_scores)):
        tp = sum(1 for y, s in zip(y_true, y_scores) if y == 1 and s >= thresh)
        fp = sum(1 for y, s in zip(y_true, y_scores) if y == 0 and s >= thresh)
        fn = total_pos - tp

        if metric == "f1":
            denom = 2 * tp + fp + fn
            val = (2 * tp) / denom if denom > 0 else 0.0
        elif metric == "youden":
            val = (tp / total_pos) - (fp / total_neg)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        if val > best_val:
            best_val = val
            best_thresh = thresh

    return best_thresh, best_val


if __name__ == "__main__":
    y_true = [0, 0, 0, 1, 1, 1]
    y_scores = [0.1, 0.2, 0.35, 0.4, 0.7, 0.9]
    thresh_f1, score_f1 = find_optimal_threshold(y_true, y_scores, metric="f1")
    assert thresh_f1 == 0.4 and score_f1 == 1.0

    thresh_j, score_j = find_optimal_threshold(y_true, y_scores, metric="youden")
    assert thresh_j == 0.4 and score_j == 1.0
    print("q119_optimal_threshold.py: all assertions passed.")
