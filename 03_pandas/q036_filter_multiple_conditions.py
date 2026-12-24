"""Q036: Filter rows based on multiple conditions."""

import pandas as pd


def filter_adults_high_score(df: pd.DataFrame, min_age: int, min_score: float) -> pd.DataFrame:
    """Return rows where age >= min_age and score >= min_score."""
    mask = (df["age"] >= min_age) & (df["score"] >= min_score)
    return df.loc[mask].reset_index(drop=True)


if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Carol", "Dave"],
            "age": [25, 17, 30, 22],
            "score": [90.0, 95.0, 70.0, 85.0],
        }
    )
    filtered = filter_adults_high_score(sample, min_age=18, min_score=80.0)
    assert filtered["name"].tolist() == ["Alice", "Dave"]
