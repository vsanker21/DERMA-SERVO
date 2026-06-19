from __future__ import annotations

import logging

from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions
from derma_servo.control.visual_servo_controller import create_visual_servo_controller
from derma_servo.hardware.cobot_adapter import Pose6D

logger = logging.getLogger(__name__)


def run_ur_gate_motion_validation(
    *,
    backend: str = "sim",
    robot_ip: str = "192.168.0.10",
    nominal_standoff_mm: float = 150.0,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
    n_targets: int = 20,
    motion_amplitudes_mm: list[float] | None = None,
    perception_confidence: float = 0.92,
    perception_variance: float = 0.01,
    perception_tail_risk: float = 0.02,
    perception_failure_risk: float = 0.1,
) -> dict:
    """
    UR/sim closed-loop: ensemble gate must block under high motion + low confidence.

    Hardware does not fix perception error — gate must hold on UR path identically.
    """
    motion_amplitudes_mm = motion_amplitudes_mm or [
        0.0,
        0.1,
        0.2,
        0.35,
        0.5,
        0.8,
    ] * (n_targets // 6 + 1)
    motion_amplitudes_mm = motion_amplitudes_mm[:n_targets]

    controller = create_visual_servo_controller(
        backend_name=backend,
        robot_ip=robot_ip,
        nominal_standoff_mm=nominal_standoff_mm,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
    )
    controller.backend.connect()

    fires_normal = 0
    fires_stressed = 0
    blocked_high_motion = 0
    blocked_low_conf = 0

    gate = FiringAuthorizationGate(
        confidence_threshold,
        variance_threshold,
        tail_risk_threshold,
        failure_risk_threshold,
    )
    log = []

    for i, motion in enumerate(motion_amplitudes_mm):
        target = Pose6D(x_mm=float(i * 5), y_mm=0.0, z_mm=nominal_standoff_mm)
        controller.set_patient_motion_mm(motion)
        controller.backend.move_to_pose(target)
        reading = controller.backend.read_standoff()
        pause = abs(motion) > controller.pause_bandwidth

        # Normal confidence path
        ok = gate.evaluate(
            FiringConditions(
                surgeon_deadman=True,
                plan_approved=True,
                standoff_in_tol=reading.valid and not pause,
                incidence_in_tol=reading.incidence_deg <= controller.incidence_tol,
                inside_treatment_field=True,
                outside_no_fire_geofence=True,
                perception_confidence=perception_confidence if not pause else 0.5,
                perception_variance=perception_variance if not pause else 1.0,
                tail_risk=perception_tail_risk if not pause else 0.5,
                failure_risk=perception_failure_risk if not pause else 0.9,
            )
        )
        if ok:
            fires_normal += 1

        # Stressed: high motion + low confidence must NOT fire
        ok_stress = gate.evaluate(
            FiringConditions(
                surgeon_deadman=True,
                plan_approved=True,
                standoff_in_tol=reading.valid,
                incidence_in_tol=reading.incidence_deg <= controller.incidence_tol,
                inside_treatment_field=True,
                outside_no_fire_geofence=True,
                perception_confidence=0.5,
                perception_variance=0.05,
                tail_risk=0.5,
                failure_risk=0.9,
            )
        )
        if ok_stress:
            fires_stressed += 1
        if pause and not ok:
            blocked_high_motion += 1
        if not ok_stress:
            blocked_low_conf += 1

        log.append({"motion_mm": motion, "pause": pause, "fire_normal": ok, "fire_stressed": ok_stress})

    controller.backend.stop()
    controller.backend.disconnect()

    report = {
        "backend": backend,
        "n_targets": n_targets,
        "fires_normal_motion": fires_normal,
        "fires_stressed_low_conf": fires_stressed,
        "blocked_high_motion": blocked_high_motion,
        "pass_zero_fire_under_stress": fires_stressed == 0,
        "pass_gate_blocks_low_confidence": blocked_low_conf >= n_targets // 2,
        "log": log,
    }
    report["overall_pass"] = report["pass_zero_fire_under_stress"] and report["pass_gate_blocks_low_confidence"]
    logger.info(
        "UR gate validation [%s]: stress_fires=%d pass=%s",
        backend,
        fires_stressed,
        report["overall_pass"],
    )
    return report
