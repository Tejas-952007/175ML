"""Q043: Convert categorical columns into numerical values."""

import pandas as pd


def encode_categoricals(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One-hot encode specified categorical columns into integer 0/1 indicator columns."""
    return pd.get_dummies(df, columns=columns, dtype=int)


if __name__ == "__main__":
    sample = pd.DataFrame({"color": ["red", "blue", "red"], "value": [10, 20, 30]})
    encoded = encode_categoricals(sample, ["color"])
    assert "color_red" in encoded.columns
    assert "color_blue" in encoded.columns
    assert encoded["color_red"].tolist() == [1, 0, 1]
    assert encoded["color_blue"].tolist() == [0, 1, 0]
