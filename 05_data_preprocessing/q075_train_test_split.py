"""Q075: Implement train-test splitting."""

import random
from typing import Sequence, TypeVar

X_T = TypeVar("X_T")
Y_T = TypeVar("Y_T")


def train_test_split(
    X: Sequence[X_T],
    y: Sequence[Y_T],
    test_size: float = 0.2,
    shuffle: bool = True,
    seed: int | None = 42,
) -> tuple[list[X_T], list[X_T], list[Y_T], list[Y_T]]:
    """Split X and y into train and test subsets."""
    n = len(X)
    if n != len(y) or n < 2:
        raise ValueError("X and y must have equal length >= 2")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")

    indices = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(indices)

    n_test = max(1, round(n * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return (
        [X[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in train_idx],
        [y[i] for i in test_idx],
    )


if __name__ == "__main__":
    X = list(range(10))
    y = [i * 2 for i in X]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, seed=42)
    assert len(X_tr) == 7 and len(X_te) == 3
    assert all(yt == 2 * xt for xt, yt in zip(X_tr + X_te, y_tr + y_te))
    assert set(X_tr) | set(X_te) == set(X)
