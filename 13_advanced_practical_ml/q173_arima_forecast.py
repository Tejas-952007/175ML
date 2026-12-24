"""ARIMA(1,1,1) time-series forecasting workflow implemented with NumPy and SciPy."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class SimpleARIMA111:
    """Minimal ARIMA(1, 1, 1) model fitted via conditional sum of squares."""

    def __init__(self) -> None:
        self.c = 0.0
        self.phi = 0.0
        self.theta = 0.0
        self.last_value = 0.0
        self.last_diff = 0.0
        self.last_error = 0.0

    @staticmethod
    def _css_loss(params: np.ndarray, diff_y: np.ndarray) -> float:
        c, phi, theta = params
        if abs(phi) >= 0.99 or abs(theta) >= 0.99:
            return 1e12
        errors = np.zeros(len(diff_y), dtype=float)
        for t in range(1, len(diff_y)):
            pred = c + phi * diff_y[t - 1] + theta * errors[t - 1]
            errors[t] = diff_y[t] - pred
        return float(np.sum(errors[1:] ** 2))

    def fit(self, series: np.ndarray) -> SimpleARIMA111:
        """Difference series once (d=1) and estimate (c, phi, theta)."""
        y = np.asarray(series, dtype=float)
        if len(y) < 10:
            raise ValueError("Series too short for ARIMA(1,1,1)")
        diff_y = np.diff(y)

        res = minimize(
            self._css_loss,
            x0=np.array([float(np.mean(diff_y)), 0.3, 0.2]),
            args=(diff_y,),
            method="Nelder-Mead",
        )
        self.c, self.phi, self.theta = [float(v) for v in res.x]

        # Recover final residual for forecasting
        err = 0.0
        for t in range(1, len(diff_y)):
            pred = self.c + self.phi * diff_y[t - 1] + self.theta * err
            err = float(diff_y[t] - pred)

        self.last_value = float(y[-1])
        self.last_diff = float(diff_y[-1])
        self.last_error = err
        return self

    def forecast(self, steps: int = 5) -> np.ndarray:
        """Forecast `steps` ahead on original (undifferenced) scale."""
        preds = []
        level = self.last_value
        prev_diff = self.last_diff
        prev_err = self.last_error

        for _ in range(steps):
            next_diff = self.c + self.phi * prev_diff + self.theta * prev_err
            level += next_diff
            preds.append(level)
            prev_diff = next_diff
            prev_err = 0.0  # Future innovations have zero expectation

        return np.array(preds)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    # Generate synthetic upward-trending I(1) series
    n = 80
    eps = rng.normal(0, 0.3, n)
    diff = np.zeros(n)
    for t in range(1, n):
        diff[t] = 0.8 + 0.4 * diff[t - 1] + eps[t] + 0.3 * eps[t - 1]
    series = np.cumsum(diff) + 20.0

    train, test = series[:-5], series[-5:]
    model = SimpleARIMA111().fit(train)
    fc = model.forecast(steps=5)
    mae = float(np.mean(np.abs(fc - test)))

    assert fc.shape == (5,)
    assert fc[-1] > train[-1], "Forecast should capture upward trend"
    assert mae < 5.0, f"Expected MAE < 5.0, got {mae}"
    print(f"Q173 passed | MAE={mae:.3f}, Forecast={np.round(fc, 2)}")
