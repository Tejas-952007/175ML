"""Model serialization and loading workflow using Joblib."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def save_model(model: object, path: Path) -> Path:
    """Serialize a scikit-learn model/pipeline to disk via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: Path) -> object:
    """Load a serialized model from disk via joblib."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=30, random_state=42)),
    ]).fit(X, y)

    expected_preds = pipe.predict(X[:10])
    expected_probs = pipe.predict_proba(X[:10])

    with tempfile.TemporaryDirectory() as tmpdir:
        artifact_path = Path(tmpdir) / "iris_rf.joblib"
        save_model(pipe, artifact_path)
        assert artifact_path.exists() and artifact_path.stat().st_size > 0

        loaded = load_model(artifact_path)
        assert np.array_equal(loaded.predict(X[:10]), expected_preds)
        assert np.allclose(loaded.predict_proba(X[:10]), expected_probs)

    print("Q174 passed | Joblib save/load round-trip predictions identical")
