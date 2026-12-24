"""End-to-end ML inference API using FastAPI (with standalone ModelService fallback)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class PredictRequest:
    """Input schema for inference requests."""

    features: list[float]


@dataclass
class PredictResponse:
    """Output schema for inference responses."""

    predicted_class: int
    confidence: float
    probabilities: list[float]


class ModelService:
    """Encapsulates model training/loading and validated inference."""

    def __init__(self, expected_features: int = 4) -> None:
        self.expected_features = expected_features
        X, y = load_iris(return_X_y=True)
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=42)),
        ]).fit(X, y)

    def predict(self, req: PredictRequest) -> PredictResponse:
        """Validate input dimensions and return predicted class and probabilities."""
        if len(req.features) != self.expected_features:
            raise ValueError(
                f"Expected {self.expected_features} features, got {len(req.features)}"
            )
        arr = np.asarray(req.features, dtype=float).reshape(1, -1)
        probs = self.pipeline.predict_proba(arr)[0]
        pred_cls = int(np.argmax(probs))
        return PredictResponse(
            predicted_class=pred_cls,
            confidence=float(probs[pred_cls]),
            probabilities=[float(p) for p in probs],
        )


service = ModelService()

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class APIPredictRequest(BaseModel):
        features: list[float]

    app = FastAPI(title="Iris ML Inference API", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    def predict_endpoint(payload: APIPredictRequest) -> dict[str, object]:
        try:
            res = service.predict(PredictRequest(features=payload.features))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "predicted_class": res.predicted_class,
            "confidence": res.confidence,
            "probabilities": res.probabilities,
        }

except ImportError:
    app = None  # FastAPI optional; ModelService remains directly testable


if __name__ == "__main__":
    resp = service.predict(PredictRequest(features=[5.1, 3.5, 1.4, 0.2]))
    assert resp.predicted_class == 0
    assert resp.confidence > 0.85
    assert abs(sum(resp.probabilities) - 1.0) < 1e-6

    try:
        service.predict(PredictRequest(features=[1.0, 2.0]))
        raise AssertionError("Expected ValueError for wrong feature count")
    except ValueError:
        pass

    print(
        f"Q175 passed | PredClass={resp.predicted_class}, "
        f"Confidence={resp.confidence:.3f}, FastAPI_loaded={app is not None}"
    )
