"""Adam optimizer implemented from scratch."""

from __future__ import annotations

from typing import Callable

import numpy as np


class AdamOptimizer:
    """First-order gradient-based optimizer with bias-corrected moment estimates."""

    def __init__(
        self,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.t = 0

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        """Perform one Adam update step and return updated parameters."""
        if self.m is None or self.v is None:
            self.m = np.zeros_like(params, dtype=float)
            self.v = np.zeros_like(params, dtype=float)

        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grads ** 2)

        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def minimize_with_adam(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    init_params: np.ndarray,
    steps: int = 300,
    lr: float = 0.1,
) -> np.ndarray:
    """Minimize an objective given its gradient function using Adam."""
    opt = AdamOptimizer(lr=lr)
    params = init_params.astype(float).copy()
    for _ in range(steps):
        params = opt.step(params, grad_fn(params))
    return params


if __name__ == "__main__":
    # Minimize f(x, y) = (x - 3)^2 + (y + 2)^2
    target = np.array([3.0, -2.0])
    grad = lambda p: 2.0 * (p - target)

    result = minimize_with_adam(grad, np.array([-5.0, 6.0]), steps=300, lr=0.1)
    assert np.allclose(result, target, atol=1e-3), f"Expected {target}, got {result}"
    print(f"Q154 passed | Converged params={np.round(result, 4)}")
