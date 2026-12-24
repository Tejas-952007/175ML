"""Q047: Calculate rolling averages."""

import pandas as pd


def rolling_average(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    """Calculate the rolling mean of col over the specified window size."""
    if window <= 0:
        raise ValueError("window must be positive.")
    return df[col].rolling(window=window).mean()


if __name__ == "__main__":
    sample = pd.DataFrame({"val": [10.0, 20.0, 30.0, 40.0]})
    roll = rolling_average(sample, "val", window=2)
    assert pd.isna(roll.iloc[0])
    assert roll.iloc[1:].tolist() == [15.0, 25.0, 35.0]
