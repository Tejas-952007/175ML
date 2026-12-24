"""Q025: Implement one-hot encoding using NumPy."""

import numpy as np


def one_hot_encode(labels: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """Convert 1D integer class labels into a 2D one-hot encoded float matrix."""
    labels_int = np.asarray(labels, dtype=int)
    if labels_int.ndim != 1:
        raise ValueError("Labels must be a 1D array.")
    if labels_int.size == 0:
        classes = 0 if num_classes is None else num_classes
        return np.empty((0, classes), dtype=float)
    if np.min(labels_int) < 0:
        raise ValueError("Labels must be non-negative.")

    classes = int(np.max(labels_int)) + 1 if num_classes is None else num_classes
    if np.max(labels_int) >= classes:
        raise ValueError("Label exceeds num_classes.")
    return np.eye(classes, dtype=float)[labels_int]


if __name__ == "__main__":
    encoded = one_hot_encode(np.array([0, 2, 1, 0]))
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    assert np.array_equal(encoded, expected)
    assert one_hot_encode(np.array([0, 1]), num_classes=4).shape == (2, 4)
