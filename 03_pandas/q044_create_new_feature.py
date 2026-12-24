"""Q044: Create a new feature using existing columns."""

import pandas as pd


def add_bmi_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a new 'bmi' column: weight_kg / (height_m ** 2)."""
    result = df.copy()
    result["bmi"] = result["weight_kg"] / (result["height_m"] ** 2)
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({"weight_kg": [70.0, 80.0], "height_m": [1.75, 2.0]})
    out = add_bmi_feature(sample)
    assert "bmi" in out.columns
    assert abs(out.loc[0, "bmi"] - 22.857142857) < 1e-6
    assert out.loc[1, "bmi"] == 20.0
