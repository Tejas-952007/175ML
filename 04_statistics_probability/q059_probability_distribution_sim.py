"""Q059: Implement a probability distribution simulation."""

import math
import random


def sample_categorical(
    outcomes: list[str], probs: list[float], n_samples: int, seed: int = 42
) -> dict[str, int]:
    """Simulate n_samples draws from a discrete categorical distribution."""
    if len(outcomes) != len(probs) or not outcomes:
        raise ValueError("outcomes and probs must be non-empty and equal length")
    if not math.isclose(sum(probs), 1.0, rel_tol=1e-6):
        raise ValueError("probabilities must sum to 1")

    rng = random.Random(seed)
    cdf: list[float] = []
    running = 0.0
    for p in probs:
        running += p
        cdf.append(running)

    counts = {o: 0 for o in outcomes}
    for _ in range(n_samples):
        u = rng.random()
        for outcome, threshold in zip(outcomes, cdf):
            if u <= threshold:
                counts[outcome] += 1
                break
    return counts


if __name__ == "__main__":
    counts = sample_categorical(["A", "B", "C"], [0.2, 0.5, 0.3], 10_000, seed=7)
    assert sum(counts.values()) == 10_000
    assert abs(counts["A"] / 10_000 - 0.2) < 0.02
    assert abs(counts["B"] / 10_000 - 0.5) < 0.02
    assert abs(counts["C"] / 10_000 - 0.3) < 0.02
