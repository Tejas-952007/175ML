"""Q040: Merge two DataFrames using a common column."""

import pandas as pd


def merge_on_key(left: pd.DataFrame, right: pd.DataFrame, on: str, how: str = "inner") -> pd.DataFrame:
    """Merge two DataFrames on a shared key column."""
    return pd.merge(left, right, on=on, how=how)


if __name__ == "__main__":
    users = pd.DataFrame({"user_id": [1, 2, 3], "name": ["Alice", "Bob", "Carol"]})
    orders = pd.DataFrame({"order_id": [10, 11], "user_id": [1, 3], "amount": [50, 75]})
    merged = merge_on_key(users, orders, on="user_id", how="inner")
    assert len(merged) == 2
    assert merged["name"].tolist() == ["Alice", "Carol"]
    assert merged["amount"].tolist() == [50, 75]
