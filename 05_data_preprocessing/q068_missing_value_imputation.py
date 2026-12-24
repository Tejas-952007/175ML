"""Q068: Implement missing-value imputation."""

from collections import Counter
from typing import Literal, Sequence


def impute_missing(
    values: Sequence[float | None],
    strategy: Literal["mean", "median", "mode"] = "mean",
) -> list[float]:
    """Replace None values using mean, median, or mode of observed values."""
    observed = [v for v in values if v is not None]
    if not observed:
        raise ValueError("at least one non-missing value is required")

    if strategy == "mean":
        fill = sum(observed) / len(observed)
    elif strategy == "median":
        s = sorted(observed)
        mid = len(s) // 2
        fill = float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0
    elif strategy == "mode":
        fill = float(Counter(observed).most_common(1)[0][0])
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    return [float(v) if v is not None else fill for v in values]


if __name__ == "__main__":
    raw: list[float | None] = [1.0, None, 3.0, 3.0, None, 5.0]
    assert impute_missing(raw, "mean") == [1.0, 3.0, 3.0, 3.0, 3.0, 5.0]
    assert impute_missing([1.0, None, 10.0, 2.0], "median") == [1.0, 2.0, 10.0, 2.0]
    assert impute_missing(raw, "mode") == [1.0, 3.0, 3.0, 3.0, 3.0, 5.0]
