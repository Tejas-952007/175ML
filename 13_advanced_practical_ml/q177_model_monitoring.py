"""Model monitoring with rolling prediction accuracy, latency, and alert thresholds."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PredictionLog:
    """Single logged prediction event."""

    y_true: int
    y_pred: int
    confidence: float
    latency_ms: float


@dataclass
class ModelMonitor:
    """Track rolling prediction metrics and trigger degradation alerts."""

    min_accuracy: float = 0.80
    max_p95_latency_ms: float = 100.0
    logs: list[PredictionLog] = field(default_factory=list)

    def record(self, y_true: int, y_pred: int, confidence: float, latency_ms: float) -> None:
        """Append a prediction observation."""
        self.logs.append(PredictionLog(y_true, y_pred, confidence, latency_ms))

    def summary(self) -> dict[str, float | int | list[str]]:
        """Compute rolling accuracy, mean confidence, p95 latency, and active alerts."""
        if not self.logs:
            return {"count": 0, "accuracy": 0.0, "mean_confidence": 0.0, "p95_latency_ms": 0.0, "alerts": []}

        acc = float(np.mean([log.y_true == log.y_pred for log in self.logs]))
        mean_conf = float(np.mean([log.confidence for log in self.logs]))
        p95_lat = float(np.percentile([log.latency_ms for log in self.logs], 95))

        alerts: list[str] = []
        if acc < self.min_accuracy:
            alerts.append(f"Accuracy {acc:.2f} below {self.min_accuracy:.2f}")
        if p95_lat > self.max_p95_latency_ms:
            alerts.append(f"p95 latency {p95_lat:.1f}ms above {self.max_p95_latency_ms:.1f}ms")

        return {
            "count": len(self.logs),
            "accuracy": acc,
            "mean_confidence": mean_conf,
            "p95_latency_ms": p95_lat,
            "alerts": alerts,
        }


if __name__ == "__main__":
    healthy = ModelMonitor(min_accuracy=0.80, max_p95_latency_ms=50.0)
    for i in range(20):
        healthy.record(y_true=i % 2, y_pred=i % 2, confidence=0.92, latency_ms=15.0 + i * 0.5)
    h_report = healthy.summary()
    assert h_report["accuracy"] == 1.0
    assert h_report["alerts"] == []

    degraded = ModelMonitor(min_accuracy=0.80, max_p95_latency_ms=50.0)
    for i in range(10):
        degraded.record(y_true=1, y_pred=0 if i < 4 else 1, confidence=0.55, latency_ms=80.0)
    d_report = degraded.summary()
    assert d_report["accuracy"] == 0.6
    assert len(d_report["alerts"]) == 2
    print(f"Q177 passed | Healthy alerts={h_report['alerts']}, Degraded alerts={d_report['alerts']}")
