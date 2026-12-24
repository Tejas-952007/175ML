"""Q050: Detect outliers using the IQR method."""

import pandas as pd


def detect_iqr_outliers(df: pd.DataFrame, col: str, factor: float = 1.5) -> pd.DataFrame:
    """Return rows where col falls outside [Q1 - factor * IQR, Q3 + factor * IQR]."""
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    mask = (df[col] < lower) | (df[col] > upper)
    return df.loc[mask].reset_index(drop=True)


if __name__ == "__main__":
    sample = pd.DataFrame({"val": [10, 12, 11, 13, 12, 14, 11, 100, -50]})
    outliers = detect_iqr_outliers(sample, "val")
    assert set(outliers["val"].tolist()) == {100, -50}
