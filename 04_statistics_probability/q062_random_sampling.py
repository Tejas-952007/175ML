"""Q062: Implement random sampling."""

import random
from typing import Sequence, TypeVar

T = TypeVar("T")


def random_sample(
    population: Sequence[T],
    k: int,
    replace: bool = False,
    seed: int | None = None,
) -> list[T]:
    """Draw k random elements with or without replacement."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if not replace and k > len(population):
        raise ValueError("k cannot exceed population size when replace=False")

    rng = random.Random(seed)
    if replace:
        return [population[rng.randrange(len(population))] for _ in range(k)]

    pool = list(population)
    for i in range(k):
        j = rng.randrange(i, len(pool))
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:k]


if __name__ == "__main__":
    pop = list(range(20))
    s_no_rep = random_sample(pop, 5, replace=False, seed=42)
    assert len(s_no_rep) == 5 and len(set(s_no_rep)) == 5
    s_rep = random_sample([1, 2, 3], 10, replace=True, seed=42)
    assert len(s_rep) == 10 and set(s_rep).issubset({1, 2, 3})
