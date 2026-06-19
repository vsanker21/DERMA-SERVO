from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def compute_pixels_per_mm(field_of_view_mm: float, image_size_px: int) -> float:
    return float(image_size_px / max(field_of_view_mm, 1e-6))


def compute_safety_margin_mm(
    hd95_budget_mm: float,
    registration_error_mm: float,
    motion_budget_mm: float = 0.2,
) -> float:
    """Conservative erosion margin from calibration + HD95 budget."""
    return float(hd95_budget_mm + registration_error_mm + motion_budget_mm)


def estimate_lesion_diameter_mm(field_mask: np.ndarray, pixels_per_mm: float) -> float:
    area_px = float(np.asarray(field_mask).astype(bool).sum())
    if area_px <= 0:
        return 0.0
    diameter_px = 2.0 * np.sqrt(area_px / np.pi)
    return float(diameter_px / pixels_per_mm)


def compute_adaptive_margin_mm(
    field_mask: np.ndarray,
    pixels_per_mm: float,
    base_margin_mm: float,
    min_post_erosion_diameter_mm: float = 4.0,
) -> tuple[float, dict]:
    """
    Reduce erosion on small lesions so the conservative field is not fully eliminated.
    Keeps at least min_post_erosion_diameter_mm of treatable diameter when possible.
    """
    diameter_mm = estimate_lesion_diameter_mm(field_mask, pixels_per_mm)
    if diameter_mm <= 0:
        return base_margin_mm, {
            "adaptive_applied": False,
            "lesion_diameter_mm": 0.0,
            "base_margin_mm": base_margin_mm,
            "adaptive_margin_mm": base_margin_mm,
        }

    max_allowed = max(0.0, (diameter_mm - min_post_erosion_diameter_mm) / 2.0)
    adaptive = min(base_margin_mm, max_allowed)
    return adaptive, {
        "adaptive_applied": adaptive < base_margin_mm - 1e-6,
        "lesion_diameter_mm": diameter_mm,
        "base_margin_mm": base_margin_mm,
        "adaptive_margin_mm": adaptive,
        "min_post_erosion_diameter_mm": min_post_erosion_diameter_mm,
    }


def erode_mask_by_mm(
    mask: np.ndarray,
    margin_mm: float,
    pixels_per_mm: float,
) -> np.ndarray:
    """Erode binary mask inward by margin_mm for conservative treatment field."""
    if margin_mm <= 0:
        return mask.astype(np.uint8)
    radius_px = max(1, int(np.ceil(margin_mm * pixels_per_mm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return (eroded > 0).astype(np.uint8)


def apply_conservative_field(
    field_mask: np.ndarray,
    *,
    field_of_view_mm: float = 20.0,
    image_size_px: int = 256,
    pixels_per_mm: float | None = None,
    hd95_budget_mm: float = 2.0,
    registration_error_mm: float = 0.5,
    motion_budget_mm: float = 0.2,
    adaptive_margin: bool = False,
    min_post_erosion_diameter_mm: float = 4.0,
) -> tuple[np.ndarray, dict]:
    """Shrink predicted lesion field by safety margin derived from HD95 budget."""
    ppm = pixels_per_mm if pixels_per_mm else compute_pixels_per_mm(field_of_view_mm, image_size_px)
    base_margin = compute_safety_margin_mm(hd95_budget_mm, registration_error_mm, motion_budget_mm)

    margin_mm = base_margin
    adaptive_meta: dict = {"adaptive_applied": False}
    if adaptive_margin:
        margin_mm, adaptive_meta = compute_adaptive_margin_mm(
            field_mask, ppm, base_margin, min_post_erosion_diameter_mm
        )

    conservative = erode_mask_by_mm(field_mask, margin_mm, ppm)
    meta = {
        "pixels_per_mm": ppm,
        "safety_margin_mm": margin_mm,
        "base_margin_mm": base_margin,
        "pixels_eroded": int(margin_mm * ppm),
        "original_area_px": int(field_mask.sum()),
        "conservative_area_px": int(conservative.sum()),
        "adaptive_margin": adaptive_margin,
        **adaptive_meta,
    }
    return conservative, meta


def mask_to_pil(mask: np.ndarray) -> Image.Image:
    return Image.fromarray((mask.astype(np.uint8) * 255))
