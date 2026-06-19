#!/usr/bin/env python3
"""Motion stress test: pause-fire policy under induced patient motion."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions
from derma_servo.control.visual_servo_sim import VisualServoSimulator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_motion_stress_test(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    out_dir = Path(cfg["paths"]["outputs"]) / "p2_motion"
    out_dir.mkdir(parents=True, exist_ok=True)

    servo = VisualServoSimulator(
        nominal_standoff_mm=cfg["dosimetry"]["nominal_standoff_mm"],
        standoff_tol_mm=cfg["dosimetry"]["standoff_tolerance_mm"],
        incidence_tol_deg=cfg["dosimetry"]["incidence_tolerance_deg"],
    )
    gate = FiringAuthorizationGate(
        confidence_threshold=cfg["safety"]["perception_confidence_threshold"]
    )

    t = np.linspace(0, 20, 2000)
    motion = 0.4 * np.sin(2 * np.pi * 0.5 * t) + 0.15 * np.sin(2 * np.pi * 2.5 * t)
    measured = 150.0 + motion + np.random.default_rng(1).normal(0, 0.03, len(t))

    fired = []
    paused = []
    standoff_err = []

    for i in range(len(t)):
        m = float(motion[i])
        servo.step(float(measured[i]), float(abs(m) * 3), patient_motion_mm=m)
        pause = servo.should_pause_fire(m, bandwidth_mm=0.35)
        in_tol = servo.in_tolerance() and not pause
        ok = gate.evaluate(
            FiringConditions(
                surgeon_deadman=True,
                plan_approved=True,
                standoff_in_tol=in_tol,
                incidence_in_tol=abs(servo.current.incidence_deg) <= 5.0,
                inside_treatment_field=True,
                outside_no_fire_geofence=True,
                perception_confidence=0.92 if not pause else 0.5,
            )
        )
        fired.append(1 if ok else 0)
        paused.append(1 if pause else 0)
        standoff_err.append(abs(servo.current.standoff_mm - 150.0))

    fired = np.array(fired)
    paused = np.array(paused)
    fire_during_motion = int(np.sum(fired * (np.abs(motion) > 0.35)))

    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, motion, label="patient motion (mm)")
    ax[0].axhline(0.35, color="r", ls="--", label="pause threshold")
    ax[0].legend()
    ax[0].set_ylabel("Motion")
    ax[1].plot(t, standoff_err, label="standoff error")
    ax[1].set_ylabel("Standoff err (mm)")
    ax[2].fill_between(t, 0, fired, alpha=0.4, label="emission permitted")
    ax[2].fill_between(t, 0, paused, alpha=0.3, label="pause-fire")
    ax[2].set_xlabel("Time (s)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "motion_stress_test.png", dpi=150)
    plt.close(fig)

    results = {
        "fire_fraction": float(fired.mean()),
        "pause_fraction": float(paused.mean()),
        "fire_during_high_motion": fire_during_motion,
        "pass_zero_fire_under_stress": fire_during_motion == 0,
        "standoff_rms_mm": float(np.sqrt(np.mean(np.square(standoff_err)))),
    }
    with (out_dir / "motion_stress_report.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Motion stress pass=%s report=%s", results["pass_zero_fire_under_stress"], out_dir)
    return results


if __name__ == "__main__":
    run_motion_stress_test()
