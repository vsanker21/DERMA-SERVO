#!/usr/bin/env python3
"""Operator-facing session: one image → plan → optional bench + phantom."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.model_paths import resolve_active_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO operator session")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--gt-mask", type=Path, default=None)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--phantom", action="store_true")
    parser.add_argument("--backend", choices=["sim", "ur"], default=None)
    args = parser.parse_args()

    cfg = load_config()
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    unc = cfg.get("uncertainty", {})
    planner_cal = planner_calibration_from_config(cfg)
    models = Path(cfg["paths"]["models"])
    out = Path(cfg["paths"]["outputs"]) / "operator_sessions"
    ckpt = resolve_active_checkpoint(models)
    backend = args.backend or hw.get("backend", "sim")

    result = run_integrated_session(
        args.image,
        ckpt,
        out,
        device=cfg["training"].get("device", "auto"),
        gt_mask_path=args.gt_mask,
        backend=backend,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
        pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
        patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
        confidence_threshold=float(unc.get("confidence_threshold", cfg["safety"]["perception_confidence_threshold"])),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
        calibration=planner_cal,
        use_ensemble=bool(unc.get("use_ensemble_gate", True)),
        execute_bench=args.bench or args.phantom,
        execute_phantom=args.phantom,
    )

    print(json.dumps(result, indent=2))
    return 0 if result.get("fire_authorized") or result.get("status") == "blocked" else 1


if __name__ == "__main__":
    sys.exit(main())
