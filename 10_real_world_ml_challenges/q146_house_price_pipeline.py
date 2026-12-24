"""End-to-end house price prediction pipeline using scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_house_data(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic housing dataset with numerical and categorical features."""
    rng = np.random.default_rng(seed)
    sqft = rng.normal(1800, 450, n_samples).clip(600, 4500)
    bedrooms = rng.integers(1, 6, n_samples)
    age = rng.integers(0, 60, n_samples)
    neighborhood = rng.choice(["Urban", "Suburban", "Rural"], size=n_samples)

    neighborhood_bonus = pd.Series(neighborhood).map(
        {"Urban": 75_000, "Suburban": 40_000, "Rural": 0}
    ).to_numpy()
    price = (
        50_000
        + sqft * 180
        + bedrooms * 15_000
        - age * 900
        + neighborhood_bonus
        + rng.normal(0, 15_000, n_samples)
    )

    df = pd.DataFrame({
        "sqft": sqft,
        "bedrooms": bedrooms.astype(float),
        "age": age.astype(float),
        "neighborhood": neighborhood,
        "price": price,
    })
    df.loc[rng.choice(n_samples, 10, replace=False), "sqft"] = np.nan
    return df


def build_house_price_pipeline() -> Pipeline:
    """Construct preprocessing and regression pipeline for house prices."""
    num_features = ["sqft", "bedrooms", "age"]
    cat_features = ["neighborhood"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(random_state=42)),
    ])


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Train the house price pipeline and return fitted model and evaluation metrics."""
    X = df.drop(columns=["price"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_house_price_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }
    return pipeline, metrics


if __name__ == "__main__":
    data = generate_house_data()
    model, metrics = train_and_evaluate(data)
    assert metrics["r2"] > 0.85, f"Expected R2 > 0.85, got {metrics['r2']}"
    assert metrics["mae"] < 30_000, f"Expected MAE < 30000, got {metrics['mae']}"

    sample = pd.DataFrame({
        "sqft": [2200.0],
        "bedrooms": [4.0],
        "age": [5.0],
        "neighborhood": ["Urban"],
    })
    pred = model.predict(sample)
    assert pred.shape == (1,) and pred[0] > 300_000
    print(f"Q146 passed | R2={metrics['r2']:.3f}, MAE=${metrics['mae']:,.0f}, Sample=${pred[0]:,.0f}")
