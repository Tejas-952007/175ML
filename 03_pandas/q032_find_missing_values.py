"""Q032: Find missing values in every column."""

import pandas as pd


def count_missing_per_column(df: pd.DataFrame) -> pd.Series:
    """Return a Series with the count of missing (NaN/None) values per column."""
    return df.isna().sum()


if __name__ == "__main__":
    sample = pd.DataFrame({"a": [1, None, 3], "b": [None, None, "x"], "c": [10, 20, 30]})
    missing = count_missing_per_column(sample)
    assert missing.to_dict() == {"a": 1, "b": 2, "c": 0}
