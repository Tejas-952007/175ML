"""Q063: Implement bootstrap sampling."""

import random
from typing import Callable, Sequence


def bootstrap_means(
    data: Sequence[float],
    n_resamples: int = 1000,
    stat_fn: Callable[[Sequence[float]], float] | None = None,
    seed: int = 42,
) -> list[float]:
    """Generate n_resamples bootstrap statistics (default: mean) from data."""
    if not data or n_resamples <= 0:
        raise ValueError("data must be non-empty and n_resamples positive")

    fn = stat_fn or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    n = len(data)
    stats: list[float] = []
    for _ in range(n_resamples):
        resample = [data[rng.randrange(n)] for _ in range(n)]
        stats.append(fn(resample))
    return stats


if __name__ == "__main__":
    sample = [10.0, 12.0, 14.0, 16.0, 18.0]
    boots = bootstrap_means(sample, n_resamples=500, seed=7)
    assert len(boots) == 500
    boot_mean = sum(boots) / len(boots)
    assert abs(boot_mean - 14.0) < 0.5
