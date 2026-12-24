"""Q048: Apply a custom function to a DataFrame."""

from collections.abc import Callable
from typing import Any
import pandas as pd


def apply_custom_function(
    df: pd.DataFrame, col: str, func: Callable[[Any], Any], new_col: str
) -> pd.DataFrame:
    """Apply a custom function element-wise to col and store the result in new_col."""
    result = df.copy()
    result[new_col] = result[col].apply(func)
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"score": [45, 72, 91]})
    graded = apply_custom_function(
        sample,
        "score",
        lambda s: "pass" if s >= 60 else "fail",
        new_col="status",
    )
    assert graded["status"].tolist() == ["fail", "pass", "pass"]
