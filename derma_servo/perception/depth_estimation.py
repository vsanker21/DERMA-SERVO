from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def load_or_estimate_depth(
    rgb: Image.Image,
    depth_path: Path | None = None,
    target_size: int = 512,
) -> np.ndarray:
    """
    RGB-D inference channel: load synthetic depth if available, else monocular proxy.

    Proxy rationale: boundary-sensitive lesions on curved skin benefit from geometric cue;
    until structured-light depth is wired, we use intensity+gradient pseudo-depth normalized [0,1].
    """
    if depth_path and depth_path.exists():
        if depth_path.suffix == ".npy":
            depth = np.load(depth_path).astype(np.float32)
        else:
            depth = np.array(Image.open(depth_path).convert("F"), dtype=np.float32)
        depth = cv2.resize(depth, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        dmin, dmax = float(depth.min()), float(depth.max())
        if dmax > dmin:
            depth = (depth - dmin) / (dmax - dmin)
        return depth

    gray = np.array(rgb.convert("L").resize((target_size, target_size)), dtype=np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = grad / (grad.max() + 1e-6)
    # Pseudo-depth: smooth intensity minus edge emphasis (lesion boundaries)
    blur = cv2.GaussianBlur(gray, (0, 0), 3.0)
    depth = np.clip(blur - 0.35 * grad, 0, 1)
    return depth.astype(np.float32)


def rgbd_tensor_from_rgb(
    rgb: Image.Image,
    depth_path: Path | None = None,
    target_size: int = 512,
) -> np.ndarray:
    """Return (4, H, W) numpy array for model input."""
    rgb_r = rgb.convert("RGB").resize((target_size, target_size))
    rgb_np = np.array(rgb_r, dtype=np.float32).transpose(2, 0, 1) / 255.0
    depth = load_or_estimate_depth(rgb, depth_path, target_size)
    return np.concatenate([rgb_np, depth[None, ...]], axis=0)
