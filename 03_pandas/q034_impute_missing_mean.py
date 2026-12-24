"""Q034: Replace missing numerical values with mean."""

import pandas as pd


def impute_missing_with_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with missing numerical values filled by column mean."""
    result = df.copy()
    num_cols = result.select_dtypes(include="number").columns
    result[num_cols] = result[num_cols].fillna(result[num_cols].mean())
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"x": [1.0, 2.0, None, 5.0], "y": [10.0, None, 30.0, 20.0], "tag": ["a", None, "b", "c"]})
    filled = impute_missing_with_mean(sample)
    assert filled["x"].isna().sum() == 0
    assert filled.loc[2, "x"] == 8.0 / 3.0
    assert filled.loc[1, "y"] == 20.0
    assert pd.isna(filled.loc[1, "tag"])
