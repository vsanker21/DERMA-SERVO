from __future__ import annotations

import numpy as np


def temperature_scale(logits: np.ndarray, temperature: float = 1.5) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    exp = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def entropy_confidence(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-9, 1.0)
    ent = -np.sum(p * np.log(p))
    max_ent = np.log(len(p))
    return float(1.0 - ent / max(max_ent, 1e-9))


def mc_dropout_uncertainty(
    predict_fn,
    x,
    n_samples: int = 10,
) -> tuple[np.ndarray, float]:
    """Run stochastic forward passes if model has dropout enabled."""
    preds = [predict_fn(x) for _ in range(n_samples)]
    mean = np.mean(preds, axis=0)
    variance = float(np.mean(np.var(preds, axis=0)))
    confidence = 1.0 / (1.0 + variance)
    return mean, confidence


def should_exclude_low_confidence(confidence: float, threshold: float = 0.85) -> bool:
    return confidence < threshold
