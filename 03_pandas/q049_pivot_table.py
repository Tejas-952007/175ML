"""Q049: Create a pivot table."""

import pandas as pd


def create_pivot_table(
    df: pd.DataFrame, index: str, columns: str, values: str, aggfunc: str = "sum"
) -> pd.DataFrame:
    """Create a pivot table aggregating values by index and columns."""
    return pd.pivot_table(
        df, index=index, columns=columns, values=values, aggfunc=aggfunc, fill_value=0
    )


if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "region": ["North", "North", "South", "South"],
            "product": ["A", "B", "A", "A"],
            "sales": [100, 150, 200, 50],
        }
    )
    pivot = create_pivot_table(sample, index="region", columns="product", values="sales")
    assert pivot.loc["North", "A"] == 100
    assert pivot.loc["North", "B"] == 150
    assert pivot.loc["South", "A"] == 250
    assert pivot.loc["South", "B"] == 0
