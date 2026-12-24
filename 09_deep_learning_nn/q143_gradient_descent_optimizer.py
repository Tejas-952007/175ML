"""Implement a simple Gradient Descent optimizer."""

from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray


def gradient_descent(
    grad_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    init_params: NDArray[np.float64],
    lr: float = 0.1,
    steps: int = 100,
) -> NDArray[np.float64]:
    """Minimize a function by iteratively stepping opposite its gradient."""
    params = init_params.astype(np.float64).copy()
    for _ in range(steps):
        params -= lr * grad_fn(params)
    return params


if __name__ == "__main__":
    # Minimize f(x, y) = (x - 3)^2 + (y + 2)^2 => grad = [2*(x-3), 2*(y+2)]
    grad_fn = lambda p: np.array([2.0 * (p[0] - 3.0), 2.0 * (p[1] + 2.0)])
    opt = gradient_descent(grad_fn, np.array([0.0, 0.0]), lr=0.1, steps=100)
    assert np.allclose(opt, [3.0, -2.0], atol=1e-7)
    print("q143_gradient_descent_optimizer.py: all assertions passed.")
