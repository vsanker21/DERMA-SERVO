#!/usr/bin/env python3
"""P1 bench: visual servo + firing gate on sim or UR cobot backend."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.control.visual_servo_controller import create_visual_servo_controller
from derma_servo.hardware.cobot_adapter import Pose6D
from derma_servo.sim.mesh_utils import generate_curved_surface
from derma_servo.sim.planner import plan_tiles_on_surface

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_p1_bench(config_path: Path | None = None, backend: str | None = None) -> dict:
    cfg = load_config(config_path)
    hw = cfg.get("hardware", {})
    backend_name = backend or hw.get("backend", "sim")
    out_dir = Path(cfg["paths"]["outputs"]) / "p1_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    nominal = float(hw.get("nominal_standoff_mm", cfg["dosimetry"]["nominal_standoff_mm"]))
    controller = create_visual_servo_controller(
        backend_name=backend_name,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=nominal,
        standoff_tol_mm=cfg["dosimetry"]["standoff_tolerance_mm"],
        incidence_tol_deg=cfg["dosimetry"]["incidence_tolerance_deg"],
        confidence_threshold=cfg["safety"]["perception_confidence_threshold"],
    )

    x, y, z, kappa = generate_curved_surface()
    plan = plan_tiles_on_surface(x, y, z, kappa, nominal_standoff_mm=nominal)
    tiles = plan.tiles[:12]

    targets = [
        Pose6D(
            x_mm=t.center_xy[0],
            y_mm=t.center_xy[1],
            z_mm=nominal,
            rz_deg=t.incidence_deg,
        )
        for t in tiles
    ]

    t = np.linspace(0, 2.0, len(targets))
    motion = 0.4 * np.sin(2 * np.pi * 0.5 * t)

    result = controller.run_bench_sequence(targets, motion_profile=motion.tolist())
    log_path = out_dir / f"bench_{backend_name}.json"
    controller.save_log(log_path)

    fire_during_high_motion = sum(
        1
        for r, m in zip(result["log"], motion)
        if r["fire_authorized"] and abs(m) > 0.35
    )
    summary = {
        **result,
        "backend": backend_name,
        "fire_during_high_motion": fire_during_high_motion,
        "pass_zero_fire_under_stress": fire_during_high_motion == 0,
        "log_path": str(log_path),
    }
    summary.pop("log", None)

    with (out_dir / f"summary_{backend_name}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "P1 bench (%s): %d/%d authorized, high-motion fires=%d pass=%s",
        backend_name,
        result["n_authorized_fires"],
        result["n_targets"],
        fire_during_high_motion,
        summary["pass_zero_fire_under_stress"],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="P1 bench visual servo")
    parser.add_argument("--backend", choices=["sim", "ur"], default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    summary = run_p1_bench(args.config, args.backend)
    return 0 if summary.get("pass_zero_fire_under_stress") else 1


if __name__ == "__main__":
    sys.exit(main())
