#!/usr/bin/env python3
"""Phantom telemetry capture: plan → galvo → fluence map."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.telemetry.capture_rig import PhantomCaptureRig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Phantom telemetry capture rig")
    parser.add_argument("--backend", choices=["sim", "ur"], default=None)
    parser.add_argument("--n-tiles", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config()
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    out_dir = Path(cfg["paths"]["outputs"]) / "phantom_capture"
    backend = args.backend or hw.get("backend", "sim")

    rig = PhantomCaptureRig(
        out_dir,
        backend=backend,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
    )
    session_path = rig.run_phantom_session(
        n_tiles=args.n_tiles,
        pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
        patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
    )
    logger.info("Session saved: %s", session_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
