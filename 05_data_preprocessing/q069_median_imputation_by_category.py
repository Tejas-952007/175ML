"""Q069: Implement median imputation by category."""

from collections import defaultdict
from typing import Sequence


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def impute_median_by_category(
    categories: Sequence[str], values: Sequence[float | None]
) -> list[float]:
    """Impute None in values with the median of its corresponding category."""
    if len(categories) != len(values):
        raise ValueError("categories and values must have the same length")

    grouped: dict[str, list[float]] = defaultdict(list)
    all_obs: list[float] = []
    for cat, val in zip(categories, values):
        if val is not None:
            grouped[cat].append(val)
            all_obs.append(val)

    if not all_obs:
        raise ValueError("no observed values available for imputation")

    global_med = _median(all_obs)
    cat_meds = {cat: _median(vals) for cat, vals in grouped.items()}
    return [
        float(val) if val is not None else cat_meds.get(cat, global_med)
        for cat, val in zip(categories, values)
    ]


if __name__ == "__main__":
    cats = ["A", "A", "A", "B", "B", "C"]
    vals: list[float | None] = [10.0, None, 30.0, 100.0, None, None]
    out = impute_median_by_category(cats, vals)
    assert out == [10.0, 20.0, 30.0, 100.0, 100.0, 30.0]
