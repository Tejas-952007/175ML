"""Q031: Load a CSV file into a DataFrame."""

import io
import pandas as pd


def load_csv(source: str | io.StringIO) -> pd.DataFrame:
    """Load CSV data from a file path or StringIO buffer into a DataFrame."""
    return pd.read_csv(source)


if __name__ == "__main__":
    csv_text = "id,name,score\n1,Alice,95\n2,Bob,88\n"
    df = load_csv(io.StringIO(csv_text))
    assert df.shape == (2, 3)
    assert list(df.columns) == ["id", "name", "score"]
    assert df.loc[0, "name"] == "Alice"
    assert df.loc[1, "score"] == 88
