"""Q039: Calculate multiple aggregations using groupby()."""

import pandas as pd


def group_multiple_aggs(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
    """Compute count, sum, mean, min, and max of value_col per group."""
    return df.groupby(group_col, as_index=False)[value_col].agg(
        ["count", "sum", "mean", "min", "max"]
    )


if __name__ == "__main__":
    sample = pd.DataFrame({"cat": ["A", "A", "B"], "val": [10, 20, 5]})
    agg_df = group_multiple_aggs(sample, "cat", "val").set_index("cat")
    assert agg_df.loc["A", "count"] == 2
    assert agg_df.loc["A", "sum"] == 30
    assert agg_df.loc["A", "mean"] == 15.0
    assert agg_df.loc["B", "min"] == 5
    assert agg_df.loc["B", "max"] == 5
