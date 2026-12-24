"""Q060: Simulate coin tosses using Monte Carlo."""

import random


def simulate_coin_tosses(
    n_tosses: int, p_heads: float = 0.5, seed: int = 42
) -> float:
    """Return estimated probability of heads over n_tosses Monte Carlo trials."""
    if n_tosses <= 0:
        raise ValueError("n_tosses must be positive")
    if not 0.0 <= p_heads <= 1.0:
        raise ValueError("p_heads must be in [0, 1]")

    rng = random.Random(seed)
    heads = sum(1 for _ in range(n_tosses) if rng.random() < p_heads)
    return heads / n_tosses


if __name__ == "__main__":
    est_fair = simulate_coin_tosses(20_000, p_heads=0.5, seed=123)
    assert abs(est_fair - 0.5) < 0.02
    est_biased = simulate_coin_tosses(20_000, p_heads=0.75, seed=123)
    assert abs(est_biased - 0.75) < 0.02
