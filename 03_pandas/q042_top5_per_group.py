"""Q042: Find the top 5 records in each group."""

import pandas as pd


def top_n_per_group(
    df: pd.DataFrame, group_col: str, sort_col: str, n: int = 5
) -> pd.DataFrame:
    """Return the top n records per group ordered by sort_col descending."""
    return (
        df.sort_values(sort_col, ascending=False)
        .groupby(group_col, group_keys=False)
        .head(n)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    rows = [{"group": "A", "score": i} for i in range(1, 8)] + [
        {"group": "B", "score": i * 10} for i in range(1, 7)
    ]
    sample = pd.DataFrame(rows)
    top5 = top_n_per_group(sample, "group", "score", n=5)
    assert len(top5[top5["group"] == "A"]) == 5
    assert len(top5[top5["group"] == "B"]) == 5
    assert top5[top5["group"] == "A"]["score"].tolist() == [7, 6, 5, 4, 3]
    assert top5[top5["group"] == "B"]["score"].tolist() == [60, 50, 40, 30, 20]
