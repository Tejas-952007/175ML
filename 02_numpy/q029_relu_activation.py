"""Q029: Implement the ReLU activation function."""

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    """Apply Rectified Linear Unit activation element-wise: max(0, x)."""
    return np.maximum(0, x)


if __name__ == "__main__":
    x = np.array([[-2.5, 0.0, 3.5], [1.0, -0.1, 4.0]])
    expected = np.array([[0.0, 0.0, 3.5], [1.0, 0.0, 4.0]])
    assert np.allclose(relu(x), expected)
