from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)

DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-tiny"


@lru_cache(maxsize=2)
def _load_predictor(model_id: str, device: str):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
    return predictor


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


def refine_mask_with_sam2(
    rgb: Image.Image,
    prompt_mask: np.ndarray,
    *,
    model_id: str = DEFAULT_SAM2_MODEL,
    device: str | None = None,
    pad_px: int = 12,
    predictor=None,
) -> dict:
    """
    Refine a coarse nnU-Net mask using SAM2 box + centroid point prompts.

    Returns binary mask at original image resolution (resized to prompt_mask shape).
    """
    device = resolve_device(device)
    prompt_mask = (prompt_mask > 0).astype(np.uint8)
    h, w = prompt_mask.shape[:2]

    rgb_np = np.array(rgb.convert("RGB"))
    if rgb_np.shape[0] != h or rgb_np.shape[1] != w:
        rgb_np = np.array(rgb.convert("RGB").resize((w, h), Image.BILINEAR))

    box = mask_bounding_box(prompt_mask, pad_px=pad_px)
    if box is None:
        return {
            "mask": prompt_mask,
            "sam2_applied": False,
            "sam2_iou": 0.0,
            "reason": "empty_prompt",
        }

    if predictor is None:
        predictor = _load_predictor(model_id, device)

    centroid = mask_centroid(prompt_mask)
    point_coords = np.array([[centroid[0], centroid[1]]], dtype=np.float32)
    point_labels = np.array([1], dtype=np.int32)

    predictor.set_image(rgb_np)
    masks, iou_preds, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=box,
        multimask_output=True,
    )

    best_idx = int(np.argmax(iou_preds))
    refined = masks[best_idx].astype(np.uint8)
    sam_iou = float(iou_preds[best_idx])

    overlap = float((refined & prompt_mask).sum() / max(prompt_mask.sum(), 1))
    if overlap < 0.15:
        refined = prompt_mask
        sam_iou = overlap
        reason = "low_overlap_fallback"
    else:
        reason = "sam2_refined"

    return {
        "mask": refined,
        "sam2_applied": reason == "sam2_refined",
        "sam2_iou": sam_iou,
        "prompt_overlap": overlap,
        "reason": reason,
    }
