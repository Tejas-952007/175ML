"""Q064: Calculate confidence intervals using bootstrap."""

import random
from typing import Callable, Sequence


def bootstrap_ci(
    data: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = 2000,
    stat_fn: Callable[[Sequence[float]], float] | None = None,
    seed: int = 42,
) -> tuple[float, float]:
    """Return percentile bootstrap confidence interval (lower, upper)."""
    if not data or not 0.0 < confidence < 1.0:
        raise ValueError("data must be non-empty and confidence in (0, 1)")

    fn = stat_fn or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    n = len(data)
    stats = sorted(
        fn([data[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_resamples)
    )

    alpha = 1.0 - confidence
    lo_idx = int((alpha / 2.0) * (n_resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_resamples - 1))
    return stats[lo_idx], stats[hi_idx]


if __name__ == "__main__":
    data = [12, 15, 14, 10, 13, 16, 14, 15, 13, 14]
    lo, hi = bootstrap_ci(data, confidence=0.95, n_resamples=2000, seed=42)
    sample_mean = sum(data) / len(data)
    assert lo < sample_mean < hi
    assert 11.0 < lo < 13.5 and 14.0 < hi < 16.0
