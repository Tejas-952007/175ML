"""Q041: Find unmatched records between two DataFrames."""

import pandas as pd


def find_unmatched_records(left: pd.DataFrame, right: pd.DataFrame, on: str) -> pd.DataFrame:
    """Return rows from left or right that do not have a matching key in the other."""
    merged = pd.merge(left, right, on=on, how="outer", indicator=True)
    return merged.loc[merged["_merge"] != "both"].drop(columns=["_merge"]).reset_index(drop=True)


if __name__ == "__main__":
    left = pd.DataFrame({"id": [1, 2, 3], "lval": ["a", "b", "c"]})
    right = pd.DataFrame({"id": [2, 3, 4], "rval": ["x", "y", "z"]})
    unmatched = find_unmatched_records(left, right, on="id")
    assert unmatched["id"].tolist() == [1, 4]
