"""Q035: Replace missing values with median."""

import pandas as pd


def impute_missing_with_median(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with missing numerical values filled by column median."""
    result = df.copy()
    num_cols = result.select_dtypes(include="number").columns
    result[num_cols] = result[num_cols].fillna(result[num_cols].median())
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"x": [1.0, 2.0, None, 100.0], "tag": ["a", None, "b", "c"]})
    filled = impute_missing_with_median(sample)
    assert filled.loc[2, "x"] == 2.0
    assert pd.isna(filled.loc[1, "tag"])
