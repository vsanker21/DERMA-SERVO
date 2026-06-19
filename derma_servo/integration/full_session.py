from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from derma_servo.control.visual_servo_controller import create_visual_servo_controller
from derma_servo.hardware.cobot_adapter import Pose6D
from derma_servo.integration.perception_plan import infer_treatment_plan
from derma_servo.telemetry.boundary_qa import qa_session_boundary
from derma_servo.telemetry.capture_rig import PhantomCaptureRig
from derma_servo.telemetry.schema import plan_hash_from_tiles
from derma_servo.telemetry.session_qa import qa_phantom_session

logger = logging.getLogger(__name__)


def run_integrated_session(
    image_path: Path,
    checkpoint: Path,
    output_dir: Path,
    *,
    device: str | None = None,
    gt_mask_path: Path | None = None,
    backend: str = "sim",
    robot_ip: str = "192.168.0.10",
    nominal_standoff_mm: float = 150.0,
    pulses_per_tile: int = 32,
    patient_motion_amplitude_mm: float = 0.2,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
    failure_gate_bundle: dict | None = None,
    calibration: dict | None = None,
    use_ensemble: bool = True,
    refine_backend: str | None = None,
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
    execute_bench: bool = True,
    execute_phantom: bool = True,
    boundary_hd95_max_mm: float = 3.0,
) -> dict:
    """
    Full pre-clinical session: perception → firing gate → bench servo → phantom capture → QA.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan_result = infer_treatment_plan(
        image_path,
        checkpoint,
        device=device,
        gt_mask_path=gt_mask_path,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
        tail_risk_threshold=tail_risk_threshold,
        failure_risk_threshold=failure_risk_threshold,
        failure_gate_bundle=failure_gate_bundle,
        calibration=calibration,
        use_ensemble=use_ensemble,
        refine_backend=refine_backend,
        medsam_checkpoint=medsam_checkpoint,
        medsam_base_checkpoint=medsam_base_checkpoint,
    )

    report = {
        "image": str(image_path),
        "perception_confidence": plan_result["perception_confidence"],
        "ensemble_variance": plan_result.get("ensemble_variance"),
        "tail_risk": plan_result.get("tail_risk"),
        "failure_risk": plan_result.get("failure_risk"),
        "conservative_margin_mm": plan_result.get("conservative_margin_mm"),
        "gt_dice": plan_result["gt_dice"],
        "n_active_tiles": plan_result["n_active_tiles"],
        "fire_authorized": plan_result["fire_authorized"],
        "status": "blocked" if not plan_result["fire_authorized"] else "executed",
    }

    if not plan_result["fire_authorized"]:
        logger.warning("Session blocked by firing gate for %s", image_path.name)
        with (output_dir / f"{image_path.stem}_integrated.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report

    safe_field = plan_result.get("safe_field")
    if safe_field is not None:
        np.save(output_dir / f"{image_path.stem}_planned_field.npy", safe_field.astype(np.uint8))

    if not execute_bench and not execute_phantom:
        report["status"] = "planned"
        with (output_dir / f"{image_path.stem}_integrated.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report

    active_tiles = plan_result["active_tiles"]
    centers = [t.center_xy for t in active_tiles]
    plan_hash = plan_hash_from_tiles(centers)

    controller = create_visual_servo_controller(
        backend_name=backend,
        robot_ip=robot_ip,
        nominal_standoff_mm=nominal_standoff_mm,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
    )
    targets = [
        Pose6D(
            x_mm=t.center_xy[0],
            y_mm=t.center_xy[1],
            z_mm=nominal_standoff_mm,
            rz_deg=t.incidence_deg,
        )
        for t in active_tiles
    ]
    motion = [patient_motion_amplitude_mm * (i % 3 - 1) * 0.3 for i in range(len(targets))]
    bench = {"n_authorized_fires": 0, "n_targets": len(targets)}
    if execute_bench:
        bench = controller.run_bench_sequence(
            targets,
            motion_profile=motion,
            perception_confidence=plan_result["perception_confidence"],
            perception_variance=plan_result.get("ensemble_variance", 0.01),
        )
        bench_path = output_dir / f"{image_path.stem}_bench.json"
        controller.save_log(bench_path)

    qa = None
    boundary = None
    session_path = None
    if execute_phantom:
        rig = PhantomCaptureRig(
            output_dir / "phantom",
            backend=backend,
            robot_ip=robot_ip,
            nominal_standoff_mm=nominal_standoff_mm,
        )
        session_path = rig.run_phantom_session(
            n_tiles=plan_result["n_active_tiles"],
            pulses_per_tile=pulses_per_tile,
            patient_motion_amplitude_mm=patient_motion_amplitude_mm,
            extra_metadata={
                "source_image": str(image_path),
                "perception_confidence": plan_result["perception_confidence"],
                "plan_hash": plan_hash,
                "backend": backend,
            },
        )
        qa = qa_phantom_session(session_path)
        cal = calibration or {}
        boundary = qa_session_boundary(
            session_path,
            safe_field,
            output_dir / "boundary_qa",
            field_of_view_mm=float(cal.get("field_of_view_mm", 20.0)),
            image_size_px=int(cal.get("image_size_px", 256)),
            pixels_per_mm=cal.get("pixels_per_mm"),
            boundary_hd95_max_mm=boundary_hd95_max_mm,
        )

    report.update(
        {
            "plan_hash": plan_hash,
            "bench_authorized_fires": bench["n_authorized_fires"],
            "bench_targets": bench["n_targets"],
            "backend": backend,
            "session_path": str(session_path) if session_path else None,
            "phantom_qa": qa,
            "boundary_qa": boundary if execute_phantom and session_path else None,
            "status": "executed",
        }
    )
    with (output_dir / f"{image_path.stem}_integrated.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    extra = ""
    if qa:
        extra += f" fluence_cv={qa['fluence_cv_pct']:.2f}%"
    if boundary:
        extra += f" boundary_hd95={boundary['boundary_hd95_mm']:.2f}mm"
    logger.info(
        "Integrated session %s [%s]: tiles=%d bench_fires=%d%s",
        image_path.name,
        backend,
        plan_result["n_active_tiles"],
        bench["n_authorized_fires"],
        extra,
    )
    return report
