"""Time-series Simple Moving Average (SMA) and Exponential Moving Average (EMA) forecasting."""

from __future__ import annotations

import numpy as np


def moving_average_forecast(series: np.ndarray, window: int, horizon: int) -> np.ndarray:
    """Iteratively forecast `horizon` steps ahead using trailing `window` SMA."""
    if window < 1 or window > len(series):
        raise ValueError("window must be in [1, len(series)]")
    buf = list(series.astype(float))
    preds = []
    for _ in range(horizon):
        next_val = float(np.mean(buf[-window:]))
        preds.append(next_val)
        buf.append(next_val)
    return np.array(preds)


def exponential_smoothing_forecast(series: np.ndarray, alpha: float = 0.3, horizon: int = 3) -> np.ndarray:
    """Simple exponential smoothing (level-only) forecast."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    level = float(series[0])
    for val in series[1:]:
        level = alpha * float(val) + (1.0 - alpha) * level
    return np.full(horizon, level, dtype=float)


if __name__ == "__main__":
    ts = np.array([10, 12, 11, 13, 12, 14, 13, 15], dtype=float)
    sma_fc = moving_average_forecast(ts, window=3, horizon=2)
    assert sma_fc.shape == (2,)
    assert np.isclose(sma_fc[0], (14 + 13 + 15) / 3.0)

    ema_fc = exponential_smoothing_forecast(ts, alpha=0.4, horizon=3)
    assert ema_fc.shape == (3,)
    assert 12.0 < ema_fc[0] < 15.0
    print(f"Q172 passed | SMA forecast={np.round(sma_fc, 2)}, EMA forecast={np.round(ema_fc, 2)}")
