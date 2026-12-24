"""Customer churn prediction pipeline with preprocessing and classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_churn_data(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic telecom/subscription customer churn dataset."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n_samples)
    monthly_charge = rng.uniform(20, 120, n_samples)
    support_calls = rng.poisson(1.8, n_samples)
    contract = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], n_samples, p=[0.5, 0.3, 0.2])

    logit = (
        -1.2
        - 0.04 * tenure
        + 0.025 * monthly_charge
        + 0.55 * support_calls
        + pd.Series(contract).map({"Month-to-Month": 1.1, "One-Year": 0.0, "Two-Year": -1.0}).to_numpy()
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame({
        "tenure": tenure,
        "monthly_charge": monthly_charge,
        "support_calls": support_calls,
        "contract": contract,
        "churn": churn,
    })


def build_churn_pipeline() -> Pipeline:
    """Build preprocessing + RandomForest classification pipeline."""
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ["tenure", "monthly_charge", "support_calls"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract"]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])


def evaluate_churn_model(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Fit churn pipeline and compute ROC-AUC and F1 score."""
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    pipeline = build_churn_pipeline()
    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return pipeline, {
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "f1": float(f1_score(y_test, preds)),
    }


if __name__ == "__main__":
    df = generate_churn_data()
    model, metrics = evaluate_churn_model(df)
    assert metrics["roc_auc"] > 0.70, f"Expected ROC-AUC > 0.70, got {metrics['roc_auc']}"

    high_risk = pd.DataFrame({
        "tenure": [2],
        "monthly_charge": [110.0],
        "support_calls": [6],
        "contract": ["Month-to-Month"],
    })
    risk_prob = model.predict_proba(high_risk)[0, 1]
    assert risk_prob > 0.5, f"Expected high-risk churn prob > 0.5, got {risk_prob}"
    print(f"Q147 passed | ROC-AUC={metrics['roc_auc']:.3f}, F1={metrics['f1']:.3f}, RiskProb={risk_prob:.3f}")
