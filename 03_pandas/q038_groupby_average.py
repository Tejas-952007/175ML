"""Q038: Group data and calculate average values."""

import pandas as pd


def group_average(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
    """Group by group_col and return mean of value_col."""
    return df.groupby(group_col, as_index=False)[value_col].mean()


if __name__ == "__main__":
    sample = pd.DataFrame({"dept": ["Eng", "Eng", "HR", "HR"], "salary": [100.0, 140.0, 80.0, 100.0]})
    avg_df = group_average(sample, "dept", "salary")
    result = dict(zip(avg_df["dept"], avg_df["salary"]))
    assert result == {"Eng": 120.0, "HR": 90.0}
