"""Q045: Convert string dates into datetime format."""

import pandas as pd


def convert_to_datetime(df: pd.DataFrame, col: str, fmt: str | None = None) -> pd.DataFrame:
    """Return a copy of df with col converted to pandas datetime64."""
    result = df.copy()
    result[col] = pd.to_datetime(result[col], format=fmt)
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"date": ["2025-01-15", "2025-02-20"]})
    converted = convert_to_datetime(sample, "date", fmt="%Y-%m-%d")
    assert pd.api.types.is_datetime64_any_dtype(converted["date"])
    assert converted.loc[0, "date"] == pd.Timestamp("2025-01-15")
