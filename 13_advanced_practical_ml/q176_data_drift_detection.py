"""Data drift detection using Population Stability Index (PSI) and KS-test."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(reference, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / len(reference), eps, None)
    cur_pct = np.clip(cur_counts / len(current), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_drift(
    reference: np.ndarray,
    current: np.ndarray,
    psi_threshold: float = 0.2,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """Detect covariate drift using both PSI and two-sample Kolmogorov-Smirnov test."""
    psi = compute_psi(reference, current)
    ks_stat, p_value = ks_2samp(reference, current)
    return {
        "psi": psi,
        "ks_stat": float(ks_stat),
        "p_value": float(p_value),
        "drift_detected": bool(psi >= psi_threshold or p_value < alpha),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=500)
    same_dist = rng.normal(0.0, 1.0, size=500)
    shifted_dist = rng.normal(1.2, 1.3, size=500)

    no_drift = detect_drift(ref, same_dist)
    with_drift = detect_drift(ref, shifted_dist)

    assert no_drift["drift_detected"] is False, f"False positive drift: {no_drift}"
    assert with_drift["drift_detected"] is True, f"Missed drift: {with_drift}"
    assert with_drift["psi"] > 0.2
    print(f"Q176 passed | NoDrift PSI={no_drift['psi']:.3f}, Drift PSI={with_drift['psi']:.3f}")
