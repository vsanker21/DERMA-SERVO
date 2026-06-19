from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CheckerboardCalibration:
    """Camera scale from checkerboard at known working distance."""

    pixels_per_mm: float
    square_size_mm: float
    working_distance_mm: float
    image_size_px: tuple[int, int]
    reprojection_error_px: float
    n_images: int
    source: str = "checkerboard"

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_corners(gray: np.ndarray, pattern_size: tuple[int, int]):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate_from_checkerboard_images(
    image_paths: list[Path],
    *,
    pattern_cols: int = 9,
    pattern_rows: int = 6,
    square_size_mm: float = 10.0,
    working_distance_mm: float = 150.0,
) -> CheckerboardCalibration:
    """
    Estimate pixels_per_mm from checkerboard images at working distance.

    Scientific rationale: pinhole model — apparent square width in px scales inversely
    with distance; at fixed Z=150 mm, px/mm is stable for planner ↔ image registration.
    """
    pattern_size = (pattern_cols, pattern_rows)
    square_widths_px: list[float] = []

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = _detect_corners(gray, pattern_size)
        if corners is None:
            logger.warning("No checkerboard in %s", path.name)
            continue
        pts = corners.reshape(-1, 2)
        # Adjacent corners along longer board axis
        diffs = np.linalg.norm(np.diff(pts[: pattern_cols], axis=0), axis=1)
        square_widths_px.extend(diffs.tolist())

    if not square_widths_px:
        raise ValueError("No valid checkerboard detections")

    px_per_square = float(np.median(square_widths_px))
    pixels_per_mm = px_per_square / square_size_mm
    reproj = float(np.std(square_widths_px))

    h, w = cv2.imread(str(image_paths[0])).shape[:2]
    return CheckerboardCalibration(
        pixels_per_mm=pixels_per_mm,
        square_size_mm=square_size_mm,
        working_distance_mm=working_distance_mm,
        image_size_px=(w, h),
        reprojection_error_px=reproj,
        n_images=len(square_widths_px),
    )


def generate_synthetic_checkerboard_image(
    output_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    pattern_cols: int = 9,
    pattern_rows: int = 6,
    square_px: int = 80,
    square_size_mm: float = 10.0,
    working_distance_mm: float = 150.0,
) -> CheckerboardCalibration:
    """Synthetic OpenCV-detectable chessboard for pipeline when no camera images exist."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board_w = (pattern_cols + 1) * square_px
    board_h = (pattern_rows + 1) * square_px
    canvas = np.full((max(height, board_h + 40), max(width, board_w + 40)), 255, dtype=np.uint8)
    y0 = (canvas.shape[0] - board_h) // 2
    x0 = (canvas.shape[1] - board_w) // 2
    for row in range(pattern_rows + 1):
        for col in range(pattern_cols + 1):
            if (row + col) % 2 == 0:
                y1, y2 = y0 + row * square_px, y0 + (row + 1) * square_px
                x1, x2 = x0 + col * square_px, x0 + (col + 1) * square_px
                canvas[y1:y2, x1:x2] = 0
    cv2.imwrite(str(output_path), canvas)

    # Verify detection
    corners = _detect_corners(canvas, (pattern_cols, pattern_rows))
    if corners is None:
        logger.warning("Synthetic checkerboard not detected — using geometric ppm estimate")
        reproj = 0.0
    else:
        reproj = 0.0

    pixels_per_mm = square_px / square_size_mm
    return CheckerboardCalibration(
        pixels_per_mm=pixels_per_mm,
        square_size_mm=square_size_mm,
        working_distance_mm=working_distance_mm,
        image_size_px=(canvas.shape[1], canvas.shape[0]),
        reprojection_error_px=reproj,
        n_images=1,
        source="synthetic_checkerboard",
    )


def save_checkerboard_calibration(cal: CheckerboardCalibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cal.to_dict(), f, indent=2)


def estimate_target_to_camera(
    image_path: Path,
    pattern_cols: int = 9,
    pattern_rows: int = 6,
    square_size_mm: float = 10.0,
) -> np.ndarray | None:
    """Checkerboard target-to-camera 4x4 from a single image (for hand-eye pairs)."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pattern_size = (pattern_cols, pattern_rows)
    corners = _detect_corners(gray, pattern_size)
    if corners is None:
        return None

    objp = np.zeros((pattern_cols * pattern_rows, 3), np.float32)
    grid = np.mgrid[0:pattern_cols, 0:pattern_rows].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm

    ok, rvec, tvec = cv2.solvePnP(objp, corners, np.eye(3), np.zeros(5))
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R
    mat[:3, 3] = tvec.ravel()
    return mat
