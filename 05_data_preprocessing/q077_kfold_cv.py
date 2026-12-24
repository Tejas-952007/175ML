"""Q077: Implement k-fold cross-validation."""

import random


def kfold_indices(
    n_samples: int, k: int = 5, shuffle: bool = True, seed: int = 42
) -> list[tuple[list[int], list[int]]]:
    """Generate (train_indices, val_indices) pairs for k-fold cross-validation."""
    if k < 2 or k > n_samples:
        raise ValueError("k must satisfy 2 <= k <= n_samples")

    indices = list(range(n_samples))
    if shuffle:
        random.Random(seed).shuffle(indices)

    base, rem = divmod(n_samples, k)
    folds: list[list[int]] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        folds.append(indices[start : start + size])
        start += size

    splits: list[tuple[list[int], list[int]]] = []
    for i in range(k):
        val = folds[i]
        train = [idx for j, fold in enumerate(folds) if j != i for idx in fold]
        splits.append((train, val))
    return splits


if __name__ == "__main__":
    splits = kfold_indices(10, k=3, shuffle=True, seed=1)
    assert len(splits) == 3
    all_val: list[int] = []
    for tr, va in splits:
        assert len(tr) + len(va) == 10
        assert set(tr).isdisjoint(va)
        all_val.extend(va)
    assert sorted(all_val) == list(range(10))
