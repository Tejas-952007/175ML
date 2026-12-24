"""Learning rate decay schedules (time-based, step, exponential, cosine)."""

from __future__ import annotations

import math


def time_based_decay(initial_lr: float, epoch: int, decay_rate: float = 0.1) -> float:
    """Compute time-based decayed learning rate: lr0 / (1 + decay * epoch)."""
    return initial_lr / (1.0 + decay_rate * epoch)


def step_decay(
    initial_lr: float, epoch: int, drop_factor: float = 0.5, epochs_drop: int = 10
) -> float:
    """Drop learning rate by drop_factor every epochs_drop epochs."""
    return initial_lr * (drop_factor ** (epoch // epochs_drop))


def exponential_decay(initial_lr: float, epoch: int, k: float = 0.05) -> float:
    """Compute exponential decay: lr0 * exp(-k * epoch)."""
    return initial_lr * math.exp(-k * epoch)


def cosine_annealing(
    initial_lr: float, epoch: int, total_epochs: int, min_lr: float = 0.0
) -> float:
    """Compute cosine annealing learning rate schedule."""
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive")
    progress = min(max(epoch / total_epochs, 0.0), 1.0)
    return min_lr + 0.5 * (initial_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


if __name__ == "__main__":
    lr0 = 0.1
    assert time_based_decay(lr0, 0) == lr0
    assert time_based_decay(lr0, 10, 0.1) < lr0

    assert step_decay(lr0, 9, 0.5, 10) == lr0
    assert math.isclose(step_decay(lr0, 10, 0.5, 10), 0.05)
    assert math.isclose(step_decay(lr0, 20, 0.5, 10), 0.025)

    assert exponential_decay(lr0, 0) == lr0
    assert exponential_decay(lr0, 20) < exponential_decay(lr0, 5)

    assert math.isclose(cosine_annealing(lr0, 0, 100), lr0)
    assert math.isclose(cosine_annealing(lr0, 100, 100, min_lr=1e-4), 1e-4)
    print("Q156 passed | All 4 learning rate decay schedules verified")
