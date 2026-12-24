"""Q033: Remove duplicate rows."""

import pandas as pd


def remove_duplicate_rows(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Return a DataFrame with duplicate rows removed and a reset index."""
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


if __name__ == "__main__":
    sample = pd.DataFrame({"id": [1, 2, 2, 3], "val": ["a", "b", "b", "c"]})
    deduped = remove_duplicate_rows(sample)
    assert len(deduped) == 3
    assert deduped["id"].tolist() == [1, 2, 3]
