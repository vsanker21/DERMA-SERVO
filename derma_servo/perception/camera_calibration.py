from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CameraCalibration:
    """
    Image-to-mm registration for boundary metrics and planner erosion.

    Prefer measured values from checkerboard / known phantom geometry.
    Falls back to field-of-view estimate when no calibration file exists.
    """

    field_of_view_mm: float = 20.0
    image_size_px: int = 256
    working_distance_mm: float | None = None
    pixels_per_mm: float | None = None
    registration_error_mm: float = 0.5
    source: str = "fov_estimate"

    def resolved_pixels_per_mm(self) -> float:
        if self.pixels_per_mm and self.pixels_per_mm > 0:
            return float(self.pixels_per_mm)
        return float(self.image_size_px / max(self.field_of_view_mm, 1e-6))

    def to_planner_dict(self) -> dict:
        return {
            "field_of_view_mm": self.field_of_view_mm,
            "image_size_px": self.image_size_px,
            "registration_error_mm": self.registration_error_mm,
            "pixels_per_mm": self.resolved_pixels_per_mm(),
            "calibration_source": self.source,
        }


def load_calibration(config: dict, calibration_file: Path | None = None) -> CameraCalibration:
    """Load calibration from optional JSON file, else config.yaml calibration section."""
    cal_cfg = config.get("calibration", {})
    file_path = calibration_file
    if file_path is None:
        raw = cal_cfg.get("file")
        file_path = Path(raw) if raw else None

    if file_path is not None and file_path.exists():
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)
        cal = CameraCalibration(
            field_of_view_mm=float(data.get("field_of_view_mm", cal_cfg.get("field_of_view_mm", 20.0))),
            image_size_px=int(data.get("image_size_px", cal_cfg.get("image_size_px", 256))),
            working_distance_mm=data.get("working_distance_mm"),
            pixels_per_mm=data.get("pixels_per_mm"),
            registration_error_mm=float(
                data.get("registration_error_mm", cal_cfg.get("registration_error_mm", 0.5))
            ),
            source=data.get("source", "calibration_file"),
        )
        logger.info(
            "Loaded camera calibration from %s (ppm=%.2f, source=%s)",
            file_path,
            cal.resolved_pixels_per_mm(),
            cal.source,
        )
        return cal

    return CameraCalibration(
        field_of_view_mm=float(cal_cfg.get("field_of_view_mm", 20.0)),
        image_size_px=int(cal_cfg.get("image_size_px", 256)),
        working_distance_mm=cal_cfg.get("working_distance_mm"),
        pixels_per_mm=cal_cfg.get("pixels_per_mm"),
        registration_error_mm=float(cal_cfg.get("registration_error_mm", 0.5)),
        source="fov_estimate",
    )


def write_calibration_template(path: Path) -> Path:
    """Write a template calibration file for measured camera registration."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template = {
        "source": "measured",
        "description": "Replace pixels_per_mm with checkerboard or phantom measurement",
        "field_of_view_mm": 20.0,
        "image_size_px": 256,
        "working_distance_mm": 150.0,
        "pixels_per_mm": 12.8,
        "registration_error_mm": 0.5,
        "measurement_notes": "pixels_per_mm = image_width_px / measured_width_mm at working distance",
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(template, f, indent=2)
    logger.info("Wrote calibration template to %s", path)
    return path


def calibration_summary(cal: CameraCalibration) -> dict:
    return {
        **asdict(cal),
        "resolved_pixels_per_mm": cal.resolved_pixels_per_mm(),
        "mm_per_pixel": 1.0 / cal.resolved_pixels_per_mm(),
    }
