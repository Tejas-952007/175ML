"""Q028: Implement stable Softmax."""

import numpy as np


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax by subtracting the max along axis."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


if __name__ == "__main__":
    probs = stable_softmax(np.array([1000.0, 1001.0, 1002.0]))
    assert np.all(np.isfinite(probs))
    assert np.isclose(np.sum(probs), 1.0)
    assert probs[2] > probs[1] > probs[0]

    batch = stable_softmax(np.array([[1.0, 1.0], [0.0, 0.0]]), axis=1)
    assert np.allclose(batch, np.array([[0.5, 0.5], [0.5, 0.5]]))
