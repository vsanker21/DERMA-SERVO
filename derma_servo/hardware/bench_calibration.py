from __future__ import annotations

import json
import logging
from pathlib import Path

from derma_servo.calibration.checkerboard import (
    CheckerboardCalibration,
    calibrate_from_checkerboard_images,
    generate_synthetic_checkerboard_image,
    save_checkerboard_calibration,
)
from derma_servo.calibration.hand_eye import (
    HandEyeCalibration,
    calibrate_hand_eye_from_manifest,
    calibrate_hand_eye_sim,
    save_hand_eye,
)

logger = logging.getLogger(__name__)


def _resolve_checkerboard_dir(cfg: dict, p17_out: Path) -> Path:
    p17 = cfg.get("p17", {})
    p12 = cfg.get("p12", {})
    candidates = [
        Path(p17.get("checkerboard_dir", "")),
        Path(cfg.get("calibration", {}).get("checkerboard_dir", "")),
        Path("data/calibration/checkerboard_images"),
        p17_out / "checkerboard_images",
    ]
    for path in candidates:
        if path.exists() and (any(path.glob("*.png")) or any(path.glob("*.jpg"))):
            return path
    return p17_out / "checkerboard_images"


def run_hardware_bench_calibration(
    cfg: dict,
    output_dir: Path,
) -> dict:
    """
    Real checkerboard scale + hand-eye when hardware assets exist; sim fallback otherwise.

    Writes merged planner calibration to config calibration.file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    p17 = cfg.get("p17", {})
    p12 = cfg.get("p12", {})
    cal_cfg = cfg.get("calibration", {})
    cal_file = Path(cal_cfg.get("file", "data/calibration/camera_calibration.json"))

    cb_dir = _resolve_checkerboard_dir(cfg, output_dir)
    images = sorted(cb_dir.glob("*.png")) + sorted(cb_dir.glob("*.jpg"))
    square_mm = float(p17.get("checkerboard_square_mm", p12.get("checkerboard_square_mm", 10.0)))
    working_mm = float(p17.get("working_distance_mm", cal_cfg.get("working_distance_mm", 150.0)))
    img_px = int(p17.get("image_size_px", p12.get("image_size_px", 512)))

    cb: CheckerboardCalibration | None = None
    cb_source = "none"
    if images:
        try:
            cb = calibrate_from_checkerboard_images(
                images,
                square_size_mm=square_mm,
                working_distance_mm=working_mm,
            )
            cb_source = "hardware_checkerboard"
            logger.info("Checkerboard from %d images ppm=%.3f", len(images), cb.pixels_per_mm)
        except ValueError as exc:
            logger.warning("Hardware checkerboard failed (%s)", exc)

    if cb is None:
        synth = cb_dir / "synthetic_checkerboard.png"
        cb_dir.mkdir(parents=True, exist_ok=True)
        cb = generate_synthetic_checkerboard_image(
            synth,
            square_px=int(p12.get("synthetic_square_px", 128)),
            square_size_mm=square_mm,
            working_distance_mm=working_mm,
        )
        cb_source = "synthetic_fallback"
        logger.info("Using synthetic checkerboard ppm=%.3f", cb.pixels_per_mm)

    save_checkerboard_calibration(cb, cal_file.parent / "checkerboard_calibration.json")

    manifest = Path(p17.get("hand_eye_manifest", cal_file.parent / "hand_eye_manifest.json"))
    he: HandEyeCalibration
    he_source = "sim"
    if manifest.exists():
        try:
            he = calibrate_hand_eye_from_manifest(manifest, images_root=manifest.parent)
            he_source = "hardware_manifest"
            logger.info("Hand-eye from manifest n=%d residual=%.3f mm", he.n_poses, he.residual_mm)
        except Exception as exc:
            logger.warning("Hardware hand-eye failed (%s) — sim fallback", exc)
            he = calibrate_hand_eye_sim(n_poses=int(p17.get("hand_eye_poses", 8)))
    else:
        he = calibrate_hand_eye_sim(n_poses=int(p17.get("hand_eye_poses", 8)))
        logger.info("No hand-eye manifest at %s — sim poses", manifest)

    save_hand_eye(he, cal_file.parent / "hand_eye_calibration.json")

    reg_err = float(he.residual_mm)
    if reg_err > 5.0:
        reg_err = float(cal_cfg.get("registration_error_mm", 0.5))
        logger.warning("Hand-eye residual capped to %.2f mm for planner", reg_err)

    merged = {
        "source": f"p17_{cb_source}_{he_source}",
        "field_of_view_mm": float(cal_cfg.get("field_of_view_mm", 20.0)),
        "image_size_px": img_px,
        "working_distance_mm": working_mm,
        "pixels_per_mm": cb.pixels_per_mm,
        "registration_error_mm": reg_err,
        "checkerboard_reproj_px": cb.reprojection_error_px,
        "hand_eye_residual_mm": he.residual_mm,
        "camera_to_base": he.camera_to_base,
        "checkerboard_n_images": cb.n_images,
        "hand_eye_n_poses": he.n_poses,
    }
    cal_file.parent.mkdir(parents=True, exist_ok=True)
    with cal_file.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    return merged
