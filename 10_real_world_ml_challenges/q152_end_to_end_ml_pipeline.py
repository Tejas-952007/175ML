"""Complete ML pipeline with preprocessing, training, evaluation, and prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_loan_dataset(n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """Create synthetic loan approval dataset with missing values and mixed types."""
    rng = np.random.default_rng(seed)
    income = rng.normal(65_000, 20_000, n_samples).clip(20_000, 180_000)
    credit_score = rng.normal(680, 60, n_samples).clip(450, 850)
    emp_type = rng.choice(["Salaried", "Self-Employed", "Contractor"], n_samples)

    score = (income - 55_000) / 20_000 + (credit_score - 650) / 50
    approved = (score + rng.normal(0, 0.5, n_samples) > 0).astype(int)

    df = pd.DataFrame({
        "income": income,
        "credit_score": credit_score,
        "employment_type": emp_type,
        "approved": approved,
    })
    df.loc[rng.choice(n_samples, 12, replace=False), "income"] = np.nan
    return df


def build_pipeline() -> Pipeline:
    """Create preprocessing + LogisticRegression pipeline."""
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), ["income", "credit_score"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["employment_type"]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(random_state=42)),
    ])


def run_workflow(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Run CV, fit on train split, evaluate on holdout test split."""
    X = df.drop(columns=["approved"])
    y = df["approved"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = float(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc").mean())

    pipeline.fit(X_train, y_train)
    test_preds = pipeline.predict(X_test)
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    return pipeline, {
        "cv_auc": cv_auc,
        "test_accuracy": float(accuracy_score(y_test, test_preds)),
        "test_auc": float(roc_auc_score(y_test, test_probs)),
    }


if __name__ == "__main__":
    df = create_loan_dataset()
    fitted_pipe, metrics = run_workflow(df)
    assert metrics["cv_auc"] > 0.85
    assert metrics["test_accuracy"] > 0.80

    new_applicant = pd.DataFrame({
        "income": [110_000.0],
        "credit_score": [780.0],
        "employment_type": ["Salaried"],
    })
    assert fitted_pipe.predict(new_applicant)[0] == 1
    print(f"Q152 passed | CV_AUC={metrics['cv_auc']:.3f}, TestAcc={metrics['test_accuracy']:.3f}")
