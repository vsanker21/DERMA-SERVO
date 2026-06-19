#!/usr/bin/env python3
"""Phase 10: adaptive margin validation, deploy verify, operator + phantom preclinical run."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.integration.margin_compare import compare_margin_modes
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs, evaluate_real_mask_holdout
from derma_servo.perception.export_model import export_torchscript, verify_export
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.readiness.report import build_readiness_report
from derma_servo.sim.phantom_boundary_study import run_synthetic_tattoo_demo
from run_p0_acceptance import run_p0_acceptance
from run_ur_connectivity_test import run_ur_connectivity_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P10 preclinical validation")
    parser.add_argument("--cohort-size", type=int, default=500)
    parser.add_argument("--operator-demos", type=int, default=5)
    parser.add_argument("--test-ur", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])
    p10_out = outputs / "p10"
    p10_out.mkdir(parents=True, exist_ok=True)

    unc = cfg.get("uncertainty", {})
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    p10 = cfg.get("p10", {})
    backend = hw.get("backend", "sim")
    ckpt = resolve_active_checkpoint(models)
    deploy_path = models / ("segmentation_nnu_deploy.pt" if "nnu" in ckpt.name else "segmentation_deploy.pt")
    planner_cal = planner_calibration_from_config(cfg)

    report: dict = {"phase": "P10", "hardware_backend": backend, "checkpoint": str(ckpt)}

    if backend == "ur" or args.test_ur:
        logger.info("Step 1/7: UR connectivity (same gate on hardware)")
        report["ur_connectivity"] = run_ur_connectivity_test()

    logger.info("Step 2/7: Deploy export verify")
    report["export"] = verify_export(
        export_torchscript(ckpt, deploy_path, device="cpu"),
        ckpt,
        device="cpu",
    )

    cal = cfg.get("calibration", {})
    logger.info("Step 3/7: Boundary eval with calibrated ppm")
    report["boundary_eval"] = evaluate_real_mask_holdout(
        ckpt,
        public,
        p10_out,
        device=cfg["training"].get("device", "auto"),
        max_samples=args.cohort_size,
        field_of_view_mm=float(cal.get("field_of_view_mm", 20.0)),
        image_size_px=int(cal.get("image_size_px", 256)),
        pixels_per_mm=planner_cal.get("pixels_per_mm"),
    )

    logger.info("Step 4/7: Fixed vs adaptive margin cohort compare")
    report["margin_compare"] = compare_margin_modes(
        ckpt,
        public,
        p10_out / "margin_compare",
        device=cfg["training"].get("device", "auto"),
        confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
        max_samples=args.cohort_size,
        calibration_base=planner_cal,
    )

    # Use adaptive margin for final cohort if it improves auth rate
    use_adaptive = report["margin_compare"]["recommendation"] == "adaptive"
    final_cal = {**planner_cal, "adaptive_margin": use_adaptive}
    logger.info("Step 5/7: Final cohort (adaptive_margin=%s)", use_adaptive)
    from derma_servo.integration.cohort_eval import run_isic_cohort_eval

    report["cohort"] = run_isic_cohort_eval(
        ckpt,
        public,
        p10_out,
        device=cfg["training"].get("device", "auto"),
        confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
        max_samples=args.cohort_size,
        calibration=final_cal,
    )
    report["blocked_analysis"] = analyze_cohort_rows(
        p10_out / "cohort_rows.json",
        confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
    )
    with (p10_out / "blocked_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(report["blocked_analysis"], f, indent=2)

    if p10.get("phantom_boundary", True):
        logger.info("Step 6/7: Phantom tattoo boundary study")
        report["phantom_boundary"] = run_synthetic_tattoo_demo(
            p10_out / "phantom_tattoo",
            field_of_view_mm=float(cal.get("field_of_view_mm", 20.0)),
            hd95_budget_mm=float(cal.get("hd95_budget_mm", 2.0)),
        )

    logger.info("Step 7/7: Operator demos (%d) + P0 regression", args.operator_demos)
    pairs = _isic_real_mask_pairs(public)[: args.operator_demos]
    demos = []
    for ip, mp in pairs:
        demos.append(
            run_integrated_session(
                ip,
                ckpt,
                p10_out / "operator",
                device=cfg["training"].get("device", "auto"),
                gt_mask_path=mp,
                backend=backend,
                robot_ip=hw.get("ur_ip", "192.168.0.10"),
                nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
                pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
                confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
                variance_threshold=float(unc.get("variance_threshold", 0.02)),
                calibration=final_cal,
                use_ensemble=bool(unc.get("use_ensemble_gate", True)),
                execute_bench=True,
                execute_phantom=bool(p10.get("operator_phantom", False)),
            )
        )
    report["operator_demos"] = demos
    report["p0"] = run_p0_acceptance()

    report["readiness"] = build_readiness_report(outputs, models)
    with (p10_out / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)
    with (outputs / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)

    be = report["boundary_eval"]
    co = report["cohort"]
    mc = report["margin_compare"]
    report["acceptance"] = {
        "adaptive_margin_enabled": use_adaptive,
        "fixed_auth_rate": mc["fixed_margin"]["authorization_rate"],
        "adaptive_auth_rate": mc["adaptive_margin"]["authorization_rate"],
        "final_auth_rate": co["authorization_rate"],
        "mean_hd95_mm": be["mean_hd95_mm"],
        "export_verify_pass": report["export"]["verify_pass"],
        "p0_pass": report["p0"].get("overall_pass", False),
    }
    report["overall_pass"] = (
        report["export"]["verify_pass"]
        and be["mean_dice"] >= 0.85
        and co["authorization_rate"] >= 0.85
        and report["p0"].get("overall_pass", False)
    )

    with (p10_out / "p10_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P10 complete. fixed=%.1f%% adaptive=%.1f%% final=%.1f%% pass=%s",
        100 * mc["fixed_margin"]["authorization_rate"],
        100 * mc["adaptive_margin"]["authorization_rate"],
        100 * co["authorization_rate"],
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
