"""Calculate Area Under the Curve (AUC) via the trapezoidal rule."""

from collections.abc import Sequence


def auc(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute the area under a curve (x, y) using trapezoidal integration."""
    if len(x) < 2 or len(x) != len(y):
        raise ValueError("x and y must have equal length >= 2.")
    pairs = sorted(zip(x, y), key=lambda pt: pt[0])
    return sum(
        0.5 * (x1 - x0) * (y0 + y1)
        for (x0, y0), (x1, y1) in zip(pairs, pairs[1:])
    )


if __name__ == "__main__":
    # Perfect ROC curve: (0,0) -> (0,1) -> (1,1) => AUC = 1.0
    assert auc([0.0, 0.0, 1.0], [0.0, 1.0, 1.0]) == 1.0
    # Random ROC curve: (0,0) -> (1,1) => AUC = 0.5
    assert auc([0.0, 1.0], [0.0, 1.0]) == 0.5
    # Partial ROC from Q116: fpr=[0, 0, 0.5, 0.5, 1.0], tpr=[0, 0.5, 0.5, 1.0, 1.0] => 0.75
    assert abs(auc([0.0, 0.0, 0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0, 1.0]) - 0.75) < 1e-12
    print("q117_auc.py: all assertions passed.")
