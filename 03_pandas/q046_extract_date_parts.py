"""Q046: Extract year, month and day from dates."""

import pandas as pd


def extract_date_parts(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Return a copy of df with 'year', 'month', and 'day' integer columns extracted."""
    result = df.copy()
    dt = pd.to_datetime(result[date_col])
    result["year"] = dt.dt.year
    result["month"] = dt.dt.month
    result["day"] = dt.dt.day
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"date": ["2024-03-09", "2025-12-25"]})
    out = extract_date_parts(sample, "date")
    assert out["year"].tolist() == [2024, 2025]
    assert out["month"].tolist() == [3, 12]
    assert out["day"].tolist() == [9, 25]
