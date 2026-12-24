"""Implement a confusion matrix for binary or multi-class classification."""

from collections.abc import Sequence


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> tuple[list[int], list[list[int]]]:
    """Return (sorted_labels, matrix) where matrix[i][j] counts true=labels[i], pred=labels[j]."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must be non-empty and of equal length.")
    classes = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    index = {label: i for i, label in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    for t, p in zip(y_true, y_pred):
        matrix[index[t]][index[p]] += 1
    return classes, matrix


if __name__ == "__main__":
    classes, cm = confusion_matrix([1, 0, 1, 1, 0, 1], [1, 0, 0, 1, 1, 1])
    assert classes == [0, 1]
    assert cm == [[1, 1], [1, 3]]  # TN=1, FP=1, FN=1, TP=3

    classes3, cm3 = confusion_matrix([0, 1, 2, 0, 1, 2], [0, 2, 2, 0, 1, 1])
    assert classes3 == [0, 1, 2]
    assert cm3 == [[2, 0, 0], [0, 1, 1], [0, 1, 1]]
    print("q110_confusion_matrix.py: all assertions passed.")
