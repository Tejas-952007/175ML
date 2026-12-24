"""Q086: Implement Sigmoid activation."""

import math
from typing import Sequence


def sigmoid(z: float) -> float:
    """Numerically stable scalar sigmoid function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def sigmoid_batch(zs: Sequence[float]) -> list[float]:
    """Apply sigmoid element-wise to a sequence of floats."""
    return [sigmoid(z) for z in zs]


if __name__ == "__main__":
    assert abs(sigmoid(0.0) - 0.5) < 1e-12
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    vals = sigmoid_batch([-2.0, 0.0, 2.0])
    assert abs(vals[0] + vals[2] - 1.0) < 1e-12
