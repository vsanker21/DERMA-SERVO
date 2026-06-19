from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from derma_servo.perception.field_margin import compute_pixels_per_mm
from derma_servo.perception.metrics_boundary import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    pixels_to_mm,
)

logger = logging.getLogger(__name__)


def extract_delivered_tattoo_mask(
    post_treatment_rgb: np.ndarray,
    *,
    planned_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Image-based delivered boundary from tattoo/ink darkening (physical phantom proxy).

    Uses LAB color thresholding within planned ROI when available.
    """
    img = post_treatment_rgb
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # Tattoo ink / laser darkening: low L, elevated a*
    dark = (l < 120).astype(np.uint8)
    if planned_mask is not None:
        roi = planned_mask.astype(bool)
        if roi.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
            dark = dark & planned_mask.astype(np.uint8)
    return dark.astype(np.uint8)


def analyze_physical_tattoo_phantom(
    post_image_path: Path,
    planned_mask: np.ndarray,
    output_dir: Path | None = None,
    *,
    field_of_view_mm: float = 20.0,
    pixels_per_mm: float | None = None,
    boundary_hd95_max_mm: float = 3.0,
) -> dict:
    """Measure delivered vs planned boundary from post-treatment phantom photo."""
    img = np.array(Image.open(post_image_path).convert("RGB"))
    h, w = planned_mask.shape
    img = cv2.resize(img, (w, h))
    delivered = extract_delivered_tattoo_mask(img, planned_mask=planned_mask)
    ppm = pixels_per_mm or compute_pixels_per_mm(field_of_view_mm, w)

    hd95_px = hausdorff_distance_95(delivered, planned_mask.astype(np.uint8))
    assd_px = average_symmetric_surface_distance(delivered, planned_mask.astype(np.uint8))
    hd95_mm = pixels_to_mm(hd95_px, ppm)
    assd_mm = pixels_to_mm(assd_px, ppm)

    report = {
        "post_image": str(post_image_path),
        "boundary_hd95_mm": hd95_mm,
        "boundary_assd_mm": assd_mm,
        "planned_area_px": int(planned_mask.sum()),
        "delivered_area_px": int(delivered.sum()),
        "pass_boundary": hd95_mm <= boundary_hd95_max_mm if np.isfinite(hd95_mm) else False,
        "method": "image_tattoo_threshold",
        "pixels_per_mm": ppm,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_dir / "delivered_tattoo_mask.png"), delivered * 255)
        cv2.imwrite(str(output_dir / "planned_mask.png"), planned_mask.astype(np.uint8) * 255)

    logger.info("Physical tattoo QA HD95=%.2fmm pass=%s", hd95_mm, report["pass_boundary"])
    return report
