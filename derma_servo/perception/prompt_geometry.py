from __future__ import annotations

import numpy as np


def mask_bounding_box(mask: np.ndarray, pad_px: int = 8) -> np.ndarray | None:
    """XYXY box in pixel coords, or None if mask empty."""
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    h, w = mask.shape[:2]
    x0 = max(0, x0 - pad_px)
    y0 = max(0, y0 - pad_px)
    x1 = min(w - 1, x1 + pad_px)
    y1 = min(h - 1, y1 + pad_px)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def jitter_box(box: np.ndarray, img_hw: tuple[int, int], scale: float = 0.1) -> np.ndarray:
    """Expand/shrink box slightly for prompt robustness during training."""
    h, w = img_hw
    x0, y0, x1, y1 = box.astype(float)
    bw, bh = x1 - x0, y1 - y0
    dx, dy = bw * scale * np.random.uniform(-1, 1), bh * scale * np.random.uniform(-1, 1)
    x0 = np.clip(x0 - dx, 0, w - 1)
    y0 = np.clip(y0 - dy, 0, h - 1)
    x1 = np.clip(x1 + dx, 0, w - 1)
    y1 = np.clip(y1 + dy, 0, h - 1)
    if x1 <= x0:
        x1 = min(w - 1, x0 + 1)
    if y1 <= y0:
        y1 = min(h - 1, y0 + 1)
    return np.array([x0, y0, x1, y1], dtype=np.float32)
