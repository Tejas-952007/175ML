"""Q037: Sort a DataFrame by multiple columns."""

import pandas as pd


def sort_by_columns(
    df: pd.DataFrame, by: list[str], ascending: list[bool] | bool = True
) -> pd.DataFrame:
    """Return a DataFrame sorted by the given columns and sort directions."""
    return df.sort_values(by=by, ascending=ascending).reset_index(drop=True)


if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "dept": ["Eng", "Sales", "Eng", "Sales"],
            "salary": [100, 90, 120, 110],
        }
    )
    sorted_df = sort_by_columns(sample, by=["dept", "salary"], ascending=[True, False])
    assert sorted_df["dept"].tolist() == ["Eng", "Eng", "Sales", "Sales"]
    assert sorted_df["salary"].tolist() == [120, 100, 110, 90]
