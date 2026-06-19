from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions
from derma_servo.hardware.cobot_adapter import CobotBackend, Pose6D, SimulatedCobotBackend, create_backend

logger = logging.getLogger(__name__)


class VisualServoController:
    """
    P1 bench integration: visual servo loop on cobot backend with firing gate.
    Uses sim backend today; swap config hardware.backend to 'ur' when hardware arrives.
    """

    def __init__(
        self,
        backend: CobotBackend,
        nominal_standoff_mm: float = 150.0,
        standoff_tol_mm: float = 0.5,
        incidence_tol_deg: float = 5.0,
        confidence_threshold: float = 0.85,
        variance_threshold: float = 0.02,
        pause_motion_bandwidth_mm: float = 0.35,
    ):
        self.backend = backend
        self.nominal = nominal_standoff_mm
        self.standoff_tol = standoff_tol_mm
        self.incidence_tol = incidence_tol_deg
        self.pause_bandwidth = pause_motion_bandwidth_mm
        self.gate = FiringAuthorizationGate(
            confidence_threshold=confidence_threshold,
            variance_threshold=variance_threshold,
        )
        self._patient_motion = 0.0
        self._log: list[dict] = []

    def set_patient_motion_mm(self, motion_mm: float) -> None:
        self._patient_motion = motion_mm
        if isinstance(self.backend, SimulatedCobotBackend):
            self.backend.set_patient_motion_mm(motion_mm)

    def step_tile(
        self,
        target: Pose6D,
        plan_approved: bool = True,
        perception_confidence: float = 0.92,
        perception_variance: float = 0.01,
        inside_field: bool = True,
    ) -> dict:
        self.backend.move_to_pose(target)
        reading = self.backend.read_standoff()
        pause = abs(self._patient_motion) > self.pause_bandwidth

        standoff_ok = (
            reading.valid
            and abs(reading.standoff_mm - self.nominal) <= self.standoff_tol
            and not pause
        )
        incidence_ok = reading.incidence_deg <= self.incidence_tol

        fire_ok = self.gate.evaluate(
            FiringConditions(
                surgeon_deadman=True,
                plan_approved=plan_approved,
                standoff_in_tol=standoff_ok,
                incidence_in_tol=incidence_ok,
                inside_treatment_field=inside_field,
                outside_no_fire_geofence=True,
                perception_confidence=perception_confidence if not pause else 0.5,
                perception_variance=perception_variance if not pause else 1.0,
            )
        )

        record = {
            "target": asdict(target),
            "standoff_mm": reading.standoff_mm,
            "incidence_deg": reading.incidence_deg,
            "patient_motion_mm": self._patient_motion,
            "pause_fire": pause,
            "fire_authorized": fire_ok,
        }
        self._log.append(record)
        return record

    def run_bench_sequence(
        self,
        targets: list[Pose6D],
        motion_profile: list[float] | None = None,
        perception_confidence: float = 0.92,
        perception_variance: float = 0.01,
    ) -> dict:
        self.backend.connect()
        motion_profile = motion_profile or [0.0] * len(targets)
        fires = 0
        for i, (target, motion) in enumerate(zip(targets, motion_profile)):
            self.set_patient_motion_mm(motion)
            rec = self.step_tile(
                target,
                perception_confidence=perception_confidence,
                perception_variance=perception_variance,
            )
            if rec["fire_authorized"]:
                fires += 1
            time.sleep(0.001)

        self.backend.stop()
        self.backend.disconnect()

        return {
            "n_targets": len(targets),
            "n_authorized_fires": fires,
            "n_paused": sum(1 for r in self._log if r["pause_fire"]),
            "log": self._log,
        }

    def save_log(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._log, f, indent=2)


def create_visual_servo_controller(
    backend_name: str = "sim",
    robot_ip: str = "192.168.0.10",
    nominal_standoff_mm: float = 150.0,
    **kwargs,
) -> VisualServoController:
    backend = create_backend(
        backend_name,
        robot_ip=robot_ip,
        nominal_standoff_mm=nominal_standoff_mm,
    )
    return VisualServoController(backend, nominal_standoff_mm=nominal_standoff_mm, **kwargs)
