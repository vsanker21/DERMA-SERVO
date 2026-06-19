#!/usr/bin/env python3
"""Test UR cobot connectivity via ur-rtde (run when hardware is on-network)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.hardware.cobot_adapter import Pose6D, create_backend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_ur_connectivity_test(
    robot_ip: str | None = None,
    nominal_standoff_mm: float = 150.0,
    output_dir: Path | None = None,
) -> dict:
    cfg = load_config()
    hw = cfg.get("hardware", {})
    ip = robot_ip or hw.get("ur_ip", "192.168.0.10")
    nominal = nominal_standoff_mm or float(hw.get("nominal_standoff_mm", 150.0))
    out = output_dir or Path(cfg["paths"]["outputs"]) / "ur_bench"
    out.mkdir(parents=True, exist_ok=True)

    backend = create_backend("ur", robot_ip=ip, nominal_standoff_mm=nominal)
    result: dict = {"robot_ip": ip, "backend": "ur", "connected": False}

    try:
        backend.connect()
        pose = backend.get_pose()
        reading = backend.read_standoff()
        result.update(
            {
                "connected": True,
                "tcp_pose": asdict(pose),
                "standoff_reading": asdict(reading),
            }
        )
        # Hold at current pose — no motion during connectivity test
        backend.stop()
        backend.disconnect()
        logger.info("UR connectivity OK at %s pose z=%.1f mm", ip, pose.z_mm)
    except ImportError as e:
        result["error"] = str(e)
        result["hint"] = "pip install ur-rtde"
        logger.error("ur-rtde not installed: %s", e)
    except Exception as e:
        result["error"] = str(e)
        result["hint"] = "Check robot IP, network, and teach pendant remote mode"
        logger.error("UR connection failed: %s", e)

    with (out / "ur_connectivity.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(description="UR cobot connectivity test")
    parser.add_argument("--ip", type=str, default=None)
    args = parser.parse_args()
    result = run_ur_connectivity_test(robot_ip=args.ip)
    return 0 if result.get("connected") else 1


if __name__ == "__main__":
    sys.exit(main())
