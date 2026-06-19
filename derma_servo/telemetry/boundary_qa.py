from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from derma_servo.perception.field_margin import compute_pixels_per_mm
from derma_servo.perception.metrics_boundary import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    pixels_to_mm,
)
from derma_servo.sim.phantom_boundary_study import run_phantom_boundary_study
from derma_servo.telemetry.fluence_reconstruction import reconstruct_from_session
from derma_servo.telemetry.schema import SessionTelemetry

logger = logging.getLogger(__name__)


def delivered_mask_from_fluence(
    fluence_1d: np.ndarray,
    planned_mask: np.ndarray,
    threshold_frac: float = 0.5,
) -> np.ndarray:
    """Map 1D fluence raster to 2D delivered field aligned with planned mask."""
    h, w = planned_mask.shape
    if fluence_1d.size != w:
        idx = np.linspace(0, fluence_1d.size - 1, w).astype(int)
        fluence_1d = fluence_1d[idx]

    fmax = float(fluence_1d.max())
    if fmax <= 0:
        return np.zeros_like(planned_mask, dtype=np.uint8)

    thr = threshold_frac * fmax
    fluence_band = (fluence_1d >= thr).astype(np.uint8)

    delivered = np.zeros((h, w), dtype=np.uint8)
    active_rows = np.where(planned_mask.any(axis=1))[0]
    if active_rows.size:
        cy = int(active_rows.mean())
        half = max(4, int(active_rows.size * 0.45))
        y0, y1 = max(0, cy - half), min(h, cy + half)
        for y in range(y0, y1):
            delivered[y, :] = fluence_band
        delivered &= planned_mask.astype(np.uint8)

    return delivered


def qa_session_boundary(
    session_path: Path,
    planned_mask: np.ndarray,
    output_dir: Path | None = None,
    *,
    field_of_view_mm: float = 20.0,
    image_size_px: int = 256,
    pixels_per_mm: float | None = None,
    boundary_hd95_max_mm: float = 3.0,
) -> dict:
    """Compare planned conservative field vs fluence-reconstructed delivery (mm)."""
    session = SessionTelemetry.load(session_path)
    grid_w = planned_mask.shape[1]
    fluence = reconstruct_from_session(session, grid_size=grid_w)
    delivered = delivered_mask_from_fluence(fluence, planned_mask)

    ppm = pixels_per_mm or compute_pixels_per_mm(field_of_view_mm, image_size_px)
    hd95_px = hausdorff_distance_95(delivered, planned_mask.astype(np.uint8))
    assd_px = average_symmetric_surface_distance(delivered, planned_mask.astype(np.uint8))

    report = {
        "session_id": session.session_id,
        "plan_hash": session.plan_hash,
        "boundary_hd95_mm": pixels_to_mm(hd95_px, ppm),
        "boundary_assd_mm": pixels_to_mm(assd_px, ppm),
        "planned_area_px": int(planned_mask.sum()),
        "delivered_area_px": int(delivered.sum()),
        "pass_boundary": pixels_to_mm(hd95_px, ppm) <= boundary_hd95_max_mm,
        "boundary_hd95_max_mm": boundary_hd95_max_mm,
        "pixels_per_mm": ppm,
    }

    if output_dir:
        run_phantom_boundary_study(
            Path(output_dir),
            planned_mask.astype(np.uint8),
            delivered,
            field_of_view_mm=field_of_view_mm,
            image_size_px=image_size_px,
        )

    logger.info(
        "Session boundary QA %s: HD95=%.2fmm ASSD=%.2fmm pass=%s",
        session.session_id,
        report["boundary_hd95_mm"],
        report["boundary_assd_mm"],
        report["pass_boundary"],
    )
    return report
