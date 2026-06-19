from __future__ import annotations

import numpy as np


def coverage_cv_pct(density: np.ndarray, mask: np.ndarray | None = None) -> float:
    data = density if mask is None else density[mask]
    data = data[np.isfinite(data) & (data > 0)]
    if data.size == 0:
        return float("inf")
    return float(np.std(data) / np.mean(data) * 100.0)


def seam_stripe_score(density: np.ndarray) -> float:
    g = np.gradient(density.astype(np.float64))
    if isinstance(g, tuple):
        mag = np.hypot(g[0], g[1])
    else:
        mag = np.abs(g)
    return float(np.mean(mag) / (np.mean(np.abs(density)) + 1e-9))


def targeting_rms_mm(errors_mm: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors_mm))))


def motion_tracking_rms_mm(residuals_mm: np.ndarray) -> float:
    return targeting_rms_mm(residuals_mm)


def compare_feathered_vs_naive(naive_cv: float, feathered_cv: float) -> dict[str, float]:
    return {
        "naive_cv_pct": naive_cv,
        "feathered_cv_pct": feathered_cv,
        "improvement_pct": naive_cv - feathered_cv,
        "feathered_wins": feathered_cv < naive_cv,
    }
