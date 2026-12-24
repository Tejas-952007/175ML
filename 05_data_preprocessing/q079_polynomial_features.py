"""Q079: Implement polynomial feature generation."""

from itertools import combinations_with_replacement
import math
from typing import Sequence


def polynomial_features(
    X: Sequence[Sequence[float]], degree: int = 2, include_bias: bool = True
) -> list[list[float]]:
    """Generate polynomial and interaction features up to given degree."""
    if degree < 1:
        raise ValueError("degree must be >= 1")
    if not X:
        return []

    n_features = len(X[0])
    start_deg = 0 if include_bias else 1
    out: list[list[float]] = []
    for row in X:
        feats: list[float] = []
        for d in range(start_deg, degree + 1):
            for idxs in combinations_with_replacement(range(n_features), d):
                feats.append(math.prod(row[i] for i in idxs))
        out.append(feats)
    return out


if __name__ == "__main__":
    # For [a, b] with degree=2, include_bias=True -> [1, a, b, a^2, a*b, b^2]
    res = polynomial_features([[2.0, 3.0]], degree=2, include_bias=True)
    assert res == [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]]
    res_no_bias = polynomial_features([[2.0, 3.0]], degree=2, include_bias=False)
    assert res_no_bias == [[2.0, 3.0, 4.0, 6.0, 9.0]]
