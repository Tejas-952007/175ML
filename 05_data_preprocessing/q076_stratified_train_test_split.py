"""Q076: Implement stratified train-test splitting."""

from collections import defaultdict
import random
from typing import Sequence, TypeVar

X_T = TypeVar("X_T")
Y_T = TypeVar("Y_T")


def stratified_train_test_split(
    X: Sequence[X_T],
    y: Sequence[Y_T],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[X_T], list[X_T], list[Y_T], list[Y_T]]:
    """Split X and y while preserving class proportions from y."""
    if len(X) != len(y) or not X:
        raise ValueError("X and y must be non-empty and equal length")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")

    rng = random.Random(seed)
    by_class: dict[Y_T, list[int]] = defaultdict(list)
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    train_idx: list[int] = []
    test_idx: list[int] = []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n_test = max(1, round(len(idxs) * test_size)) if len(idxs) > 1 else 0
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])

    return (
        [X[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in train_idx],
        [y[i] for i in test_idx],
    )


if __name__ == "__main__":
    X = list(range(100))
    y = [0] * 80 + [1] * 20
    X_tr, X_te, y_tr, y_te = stratified_train_test_split(X, y, test_size=0.2, seed=7)
    assert len(X_tr) == 80 and len(X_te) == 20
    assert y_te.count(0) == 16 and y_te.count(1) == 4
    assert y_tr.count(0) == 64 and y_tr.count(1) == 16
