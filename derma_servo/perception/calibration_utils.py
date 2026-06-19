from __future__ import annotations

from typing import Any

from derma_servo.perception.camera_calibration import load_calibration


def planner_calibration_from_config(cfg: dict[str, Any]) -> dict:
    """Merge config calibration + measured camera file for planner/eval."""
    cal_obj = load_calibration(cfg)
    cal_cfg = cfg.get("calibration", {})
    planner = cal_obj.to_planner_dict()
    planner["hd95_budget_mm"] = float(cal_cfg.get("hd95_budget_mm", 2.0))
    planner["motion_budget_mm"] = float(cal_cfg.get("motion_budget_mm", 0.2))
    planner["adaptive_margin"] = bool(cal_cfg.get("adaptive_margin", False))
    planner["min_post_erosion_diameter_mm"] = float(cal_cfg.get("min_post_erosion_diameter_mm", 4.0))
    return planner
