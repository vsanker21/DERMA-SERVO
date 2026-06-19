from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from derma_servo.perception.field_margin import apply_conservative_field, compute_pixels_per_mm
from derma_servo.perception.metrics_boundary import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    pixels_to_mm,
)
from derma_servo.telemetry.schema import PulseRecord
from derma_servo.telemetry.fluence_reconstruction import reconstruct_fluence_map_1d

logger = logging.getLogger(__name__)


def _synthetic_tattoo_phantom(
    size: int = 256,
    lesion_radius_px: int = 40,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth tattooed lesion on flat phantom surface."""
    rng = np.random.default_rng(seed)
    rgb = np.ones((size, size, 3), dtype=np.uint8) * 220
    gt = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2 + int(rng.integers(-10, 10)), size // 2 + int(rng.integers(-10, 10))
    cv2.circle(gt, (cx, cy), lesion_radius_px, 1, -1)
    rgb[gt > 0] = (80, 40, 40)
    noise = rng.normal(0, 3, rgb.shape).astype(np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return rgb, gt


def simulate_delivered_boundary_from_fluence(
    fluence_map: np.ndarray,
    threshold_frac: float = 0.5,
) -> np.ndarray:
    """Binary delivered field from accumulated fluence map."""
    f = fluence_map.astype(np.float64)
    if f.max() <= 0:
        return np.zeros_like(f, dtype=np.uint8)
    thr = threshold_frac * f.max()
    delivered = (f >= thr).astype(np.uint8)
    # Expand 1D fluence strip to 2D band for boundary comparison
    h = len(delivered)
    img = np.tile(delivered, (h, 1))
    return img


def run_phantom_boundary_study(
    output_dir: Path,
    planned_mask: np.ndarray,
    delivered_mask: np.ndarray,
    field_of_view_mm: float = 20.0,
    image_size_px: int = 256,
) -> dict:
    """
    Compare planned vs delivered treatment boundary on tattoo phantom (mm).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ppm = compute_pixels_per_mm(field_of_view_mm, image_size_px)

    hd95_px = hausdorff_distance_95(delivered_mask, planned_mask)
    assd_px = average_symmetric_surface_distance(delivered_mask, planned_mask)
    hd95_mm = pixels_to_mm(hd95_px, ppm)
    assd_mm = pixels_to_mm(assd_px, ppm)

    report = {
        "boundary_hd95_mm": hd95_mm,
        "boundary_assd_mm": assd_mm,
        "planned_area_px": int(planned_mask.sum()),
        "delivered_area_px": int(delivered_mask.sum()),
        "field_of_view_mm": field_of_view_mm,
        "pass_boundary_3mm": hd95_mm <= 3.0 if np.isfinite(hd95_mm) else False,
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(planned_mask, cmap="Greens")
    axes[0].set_title("Planned field")
    axes[1].imshow(delivered_mask, cmap="Oranges")
    axes[1].set_title("Delivered (fluence)")
    axes[2].imshow(np.stack([planned_mask, delivered_mask, np.zeros_like(planned_mask)], axis=-1))
    axes[2].set_title(f"Overlay HD95={hd95_mm:.2f}mm")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "phantom_boundary_study.png", dpi=150)
    plt.close(fig)

    with (output_dir / "phantom_boundary_study.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Phantom boundary HD95=%.2f mm ASSD=%.2f mm pass=%s", hd95_mm, assd_mm, report["pass_boundary_3mm"])
    return report


def run_synthetic_tattoo_demo(
    output_dir: Path,
    predicted_mask: np.ndarray | None = None,
    field_of_view_mm: float = 20.0,
    hd95_budget_mm: float = 2.0,
) -> dict:
    """Full demo: tattoo GT → conservative plan → simulated delivery → boundary error."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb, gt = _synthetic_tattoo_phantom()
    pred = predicted_mask if predicted_mask is not None else gt.copy()
    # Simulate moderate segmentation error
    if predicted_mask is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        pred = cv2.dilate(pred, kernel, iterations=1)

    conservative, margin_meta = apply_conservative_field(
        pred,
        field_of_view_mm=field_of_view_mm,
        hd95_budget_mm=hd95_budget_mm,
    )

    # Simulate fluence delivery along 1D galvo raster matching planned extent
    n_active = max(int(conservative.sum() / conservative.shape[1]), 8)
    fake_pulses = []
    for i in range(n_active * 32):
        gx = -1.0 + 2.0 * (i / max(n_active * 32 - 1, 1))
        fake_pulses.append(
            PulseRecord(
                timestamp_ms=float(i),
                galvo_x=gx,
                galvo_y=0.0,
                energy_cmd_j=0.25,
                energy_measured_j=0.25,
                standoff_mm=150.0,
                incidence_deg=0.0,
                surface_element_id=i,
            )
        )
    fluence = reconstruct_fluence_map_1d(fake_pulses, grid_size=conservative.shape[1])
    thr = 0.5 * fluence.max() if fluence.max() > 0 else 0.0
    fluence_band = (fluence >= thr).astype(np.uint8)

    h, w = conservative.shape
    delivered_2d = np.zeros_like(conservative)
    active_rows = np.where(conservative.any(axis=1))[0]
    if active_rows.size:
        cy = int(active_rows.mean())
        half = max(4, int(active_rows.size * 0.45))
        y0, y1 = max(0, cy - half), min(h, cy + half)
        for y in range(y0, y1):
            delivered_2d[y, :] = fluence_band
        delivered_2d &= conservative

    planned_band = conservative.copy()

    Image.fromarray(rgb).save(output_dir / "tattoo_phantom_rgb.png")
    boundary = run_phantom_boundary_study(output_dir, planned_band, delivered_2d, field_of_view_mm)
    boundary["gt_tattoo"] = True
    boundary["margin_meta"] = margin_meta
    return boundary
