"""Q061: Simulate dice rolling and calculate probabilities."""

from collections import Counter
import random


def dice_sum_probabilities(
    n_rolls: int, n_dice: int = 2, sides: int = 6, seed: int = 42
) -> dict[int, float]:
    """Simulate n_rolls of n_dice and return empirical probability of each sum."""
    if n_rolls <= 0 or n_dice <= 0 or sides <= 0:
        raise ValueError("n_rolls, n_dice, and sides must be positive")

    rng = random.Random(seed)
    counts: Counter[int] = Counter()
    for _ in range(n_rolls):
        total = sum(rng.randint(1, sides) for _ in range(n_dice))
        counts[total] += 1
    return {s: counts[s] / n_rolls for s in sorted(counts)}


if __name__ == "__main__":
    probs = dice_sum_probabilities(50_000, n_dice=2, sides=6, seed=99)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    # Theoretical P(sum=7) = 6/36 = 1/6; P(sum=2) = 1/36
    assert abs(probs[7] - 1.0 / 6.0) < 0.01
    assert abs(probs[2] - 1.0 / 36.0) < 0.005
