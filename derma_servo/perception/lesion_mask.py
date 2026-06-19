from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def grabcut_lesion_mask(rgb: Image.Image, iterations: int = 5) -> Image.Image:
    """Compute lesion mask via GrabCut (fallback when no API/HF mask exists)."""
    arr = np.array(rgb.convert("RGB"))
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # Central rectangle seed — lesion usually central in dermoscopy
    rect = (int(w * 0.15), int(h * 0.15), int(w * 0.7), int(h * 0.7))
    cv2.grabCut(arr, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return Image.fromarray(binary)


def load_mask_for_image(
    img_path: Path,
    public_root: Path,
    prefer_real: bool = True,
) -> tuple[Image.Image, str]:
    """
    Resolve mask for an image path. Priority:
    1. Real segmentation PNG (HF / API cached)
    2. GrabCut computed lesion mask
    3. Central ellipse field proxy
    """
    stem = img_path.stem
    mask_candidates = [
        public_root / "isic" / "masks" / f"{stem}_segmentation.png",
        public_root / "isic" / "masks" / f"{stem}.png",
        public_root / "ham10000" / "masks" / f"{stem}_segmentation.png",
    ]
    if prefer_real:
        for mp in mask_candidates:
            if mp.exists():
                return Image.open(mp).convert("L"), "real"

    rgb = Image.open(img_path).convert("RGB")
    try:
        return grabcut_lesion_mask(rgb), "grabcut"
    except Exception as e:
        logger.debug("GrabCut failed for %s: %s", img_path, e)
        from derma_servo.perception.datasets import _ellipse_field_mask

        return _ellipse_field_mask(rgb.size), "ellipse"
