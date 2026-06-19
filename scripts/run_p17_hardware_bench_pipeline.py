#!/usr/bin/env python3
"""
Phase 17: Hardware bench — real checkerboard, UR cobot, physical phantom QA.

Closes sim-ready → lab-ready by validating P16 clinical gates on hardware path.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.clinical.failure_gate import load_failure_gate
from derma_servo.config import load_config
from derma_servo.hardware.bench_calibration import run_hardware_bench_calibration
from derma_servo.integration.hardware_bench import (
    run_hardware_bench_campaign,
    run_physical_phantom_qa_batch,
)
from derma_servo.integration.ur_gate_validation import run_ur_gate_motion_validation
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE
from derma_servo.readiness.report import build_readiness_report
from run_ur_connectivity_test import run_ur_connectivity_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P17 hardware bench pipeline")
    parser.add_argument("--test-ur", action="store_true", help="Run UR connectivity even if backend=sim")
    parser.add_argument("--backend", choices=("sim", "ur"), default=None)
    parser.add_argument("--max-sessions", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    outputs = Path(cfg["paths"]["outputs"])
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    hw = cfg.get("hardware", {})
    unc = cfg.get("uncertainty", {})
    tel = cfg.get("telemetry", {})
    p17 = cfg.get("p17", {})
    p15 = cfg.get("p15", {})
    p16_out = outputs / "p16"
    p17_out = outputs / "p17"
    p17_out.mkdir(parents=True, exist_ok=True)

    backend = args.backend or hw.get("backend", "sim")
    expert_nnu = models / "segmentation_expert_best.pt"
    expert_medsam = models / "medsam_expert_best.pt"
    sam_base = models / p15.get("sam_base_checkpoint", DEFAULT_MEDSAM_BASE)
    failure_gate_path = models / unc.get("failure_gate_model", "failure_gate.pkl")

    if not expert_nnu.exists():
        raise FileNotFoundError("segmentation_expert_best.pt missing — run P15 first")

    report: dict = {"phase": "P17", "hardware_backend": backend, "rationale": p17.get("rationale", {})}

    logger.info("Step 1/6: Hardware checkerboard + hand-eye calibration")
    report["calibration"] = run_hardware_bench_calibration(cfg, p17_out / "calibration")

    planner_cal = planner_calibration_from_config(cfg)
    planner_cal["pixels_per_mm"] = report["calibration"]["pixels_per_mm"]
    planner_cal["registration_error_mm"] = report["calibration"]["registration_error_mm"]
    planner_cal["image_size_px"] = int(report["calibration"]["image_size_px"])

    if backend == "ur" or args.test_ur:
        logger.info("Step 2/6: UR connectivity preflight")
        report["ur_connectivity"] = run_ur_connectivity_test(output_dir=p17_out / "ur_preflight")
    else:
        logger.info("Step 2/6: UR preflight skipped (backend=%s)", backend)
        report["ur_connectivity"] = {"skipped": True, "backend": backend}

    conf_t = float(p17.get("confidence_threshold", unc.get("confidence_threshold", 0.85)))
    var_t = float(p17.get("variance_threshold", unc.get("variance_threshold", 0.02)))
    tail_t = float(p17.get("tail_risk_threshold", unc.get("tail_risk_threshold", 0.05)))
    fail_t = float(p17.get("failure_risk_threshold", unc.get("failure_risk_threshold", 1.0)))

    gate_bundle = None
    if failure_gate_path.exists():
        gate_bundle = load_failure_gate(failure_gate_path)
        logger.info("Loaded failure gate from %s threshold=%.2f", failure_gate_path, fail_t)

    logger.info("Step 3/6: UR/sim gate validation (P16 thresholds)")
    report["ur_gate"] = run_ur_gate_motion_validation(
        backend=backend,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_risk_threshold=fail_t,
    )

    cohort_rows = p16_out / "cohort" / "cohort_rows.json"
    if not cohort_rows.exists():
        cohort_rows = outputs / "p15" / "cohort" / "cohort_rows.json"
    max_sessions = args.max_sessions if args.max_sessions is not None else int(p17.get("max_sessions", 10))

    logger.info("Step 4/6: Hardware phantom campaign (%d sessions, backend=%s)", max_sessions, backend)
    report["phantom_campaign"] = run_hardware_bench_campaign(
        expert_nnu,
        public,
        p17_out / "campaign",
        cohort_rows_path=cohort_rows if cohort_rows.exists() else None,
        device=cfg["training"].get("device", "auto"),
        backend=backend,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
        pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
        patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_risk_threshold=fail_t,
        failure_gate_bundle=gate_bundle,
        calibration=planner_cal,
        use_ensemble=True,
        refine_backend="medsam",
        medsam_checkpoint=expert_medsam if expert_medsam.exists() else None,
        medsam_base_checkpoint=sam_base,
        max_sessions=max_sessions,
        boundary_hd95_max_mm=float(p17.get("boundary_hd95_max_mm", 3.0)),
    )

    logger.info("Step 5/6: Physical phantom tattoo QA")
    report["physical_phantom"] = run_physical_phantom_qa_batch(
        p17_out / "campaign",
        field_of_view_mm=float(planner_cal.get("field_of_view_mm", 20.0)),
        pixels_per_mm=float(planner_cal["pixels_per_mm"]),
        boundary_hd95_max_mm=float(p17.get("boundary_hd95_max_mm", 3.0)),
        sim_fallback=bool(p17.get("sim_phantom_fallback", True)),
    )

    logger.info("Step 6/6: Readiness rollup")
    report["readiness"] = build_readiness_report(outputs, models)

    pc = report["phantom_campaign"]
    pp = report["physical_phantom"]
    cal_hw = report["calibration"]["source"].endswith("hardware_checkerboard_hardware_manifest") or "hardware" in report["calibration"]["source"]

    report["acceptance"] = {
        "calibration_hardware": cal_hw,
        "pixels_per_mm": report["calibration"]["pixels_per_mm"],
        "hand_eye_residual_mm": report["calibration"]["hand_eye_residual_mm"],
        "ur_connected": report["ur_connectivity"].get("connected"),
        "ur_gate_pass": report["ur_gate"]["overall_pass"],
        "n_phantom_executed": pc["n_executed"],
        "phantom_boundary_pass_rate": pc["boundary_pass_rate"],
        "physical_phantom_pass_rate": pp["pass_rate"],
        "mean_physical_hd95_mm": pp["mean_boundary_hd95_mm"],
    }
    report["overall_pass"] = bool(
        report["ur_gate"]["overall_pass"]
        and pc["n_executed"] >= max(1, max_sessions // 3)
        and pc["boundary_pass_rate"] >= float(p17.get("min_boundary_pass_rate", 0.7))
        and pp["pass_rate"] >= float(p17.get("min_physical_pass_rate", 0.7))
    )

    with (p17_out / "p17_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P17 complete [%s] cal=%s executed=%d boundary=%.0f%% physical=%.0f%% pass=%s",
        backend,
        report["calibration"]["source"],
        pc["n_executed"],
        100 * pc["boundary_pass_rate"],
        100 * pp["pass_rate"],
        report["overall_pass"],
    )
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
