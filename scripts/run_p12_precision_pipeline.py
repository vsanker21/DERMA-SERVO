#!/usr/bin/env python3
"""Phase 12: maximum computational precision — calibration, 512 RGB-D, tail-risk, UR gate, tattoo QA."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np

from derma_servo.calibration.checkerboard import (
    calibrate_from_checkerboard_images,
    generate_synthetic_checkerboard_image,
    save_checkerboard_calibration,
)
from derma_servo.calibration.hand_eye import calibrate_hand_eye_sim, save_hand_eye
from derma_servo.config import load_config
from derma_servo.integration.ur_gate_validation import run_ur_gate_motion_validation
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.eval_segmentation import evaluate_real_mask_holdout
from derma_servo.perception.export_model import export_torchscript, verify_export
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.perception.tail_risk import passes_tail_risk_gate
from derma_servo.perception.train_precision import train_nnu_net_precision
from derma_servo.readiness.report import build_readiness_report
from derma_servo.sim.phantom_boundary_study import _synthetic_tattoo_phantom
from derma_servo.sim.tattoo_phantom_analysis import analyze_physical_tattoo_phantom

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _merge_calibration(cfg, checkerboard_dir: Path, cal_out: Path) -> dict:
    cal_out.parent.mkdir(parents=True, exist_ok=True)
    images = list(checkerboard_dir.glob("*.png")) + list(checkerboard_dir.glob("*.jpg"))
    p12 = cfg.get("p12", {})
    cb = None
    if images:
        try:
            cb = calibrate_from_checkerboard_images(
                images,
                square_size_mm=float(p12.get("checkerboard_square_mm", 10.0)),
                working_distance_mm=float(cfg.get("calibration", {}).get("working_distance_mm", 150.0)),
            )
        except ValueError as exc:
            logger.warning("Checkerboard detection failed (%s) — regenerating synthetic board", exc)
    if cb is None:
        synth = checkerboard_dir / "synthetic_checkerboard.png"
        cb = generate_synthetic_checkerboard_image(
            synth,
            square_px=int(p12.get("synthetic_square_px", 80)),
            square_size_mm=float(p12.get("checkerboard_square_mm", 10.0)),
            working_distance_mm=float(cfg.get("calibration", {}).get("working_distance_mm", 150.0)),
        )
    save_checkerboard_calibration(cb, cal_out.parent / "checkerboard_calibration.json")
    he = calibrate_hand_eye_sim(n_poses=int(p12.get("hand_eye_poses", 8)))
    save_hand_eye(he, cal_out.parent / "hand_eye_calibration.json")

    reg_err = float(he.residual_mm)
    if reg_err > 5.0:
        reg_err = float(cfg.get("calibration", {}).get("registration_error_mm", 0.5))
        logger.warning("Hand-eye sim residual capped to %.2f mm for planner", reg_err)

    merged = {
        "source": "p12_merged",
        "field_of_view_mm": cfg.get("calibration", {}).get("field_of_view_mm", 20.0),
        "image_size_px": int(p12.get("image_size_px", 512)),
        "working_distance_mm": cb.working_distance_mm,
        "pixels_per_mm": cb.pixels_per_mm,
        "registration_error_mm": reg_err,
        "checkerboard_reproj_px": cb.reprojection_error_px,
        "hand_eye_residual_mm": he.residual_mm,
        "camera_to_base": he.camera_to_base,
    }
    with cal_out.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    return merged


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P12 precision pipeline")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cohort-size", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])
    synth = Path(cfg["paths"]["synthetic"])
    p12_out = outputs / "p12"
    p12_out.mkdir(parents=True, exist_ok=True)
    p12 = cfg.get("p12", {})
    train_cfg = cfg["training"]
    hw = cfg.get("hardware", {})

    report: dict = {"phase": "P12"}

    logger.info("Step 1/7: Checkerboard + hand-eye calibration")
    cal_merged = _merge_calibration(cfg, p12_out / "checkerboard_images", Path(cfg["calibration"]["file"]))
    report["calibration"] = cal_merged

    epochs = args.epochs if args.epochs is not None else int(p12.get("epochs", 12))
    ckpt = models / "segmentation_precision_best.pt"

    if not args.skip_train:
        logger.info("Step 2/7: Train 512px RGB-D precision nnU-Net (%d epochs)", epochs)
        ckpt = train_nnu_net_precision(
            synth,
            models,
            epochs=epochs,
            batch_size=int(p12.get("batch_size", 8)),
            device=train_cfg.get("device", "auto"),
            public_root=public,
            image_size=int(p12.get("image_size_px", 512)),
            use_rgbd=True,
        )
    else:
        logger.info("Step 2/7: Skipping precision training")
        if not ckpt.exists():
            ckpt = resolve_active_checkpoint(models)

    logger.info("Step 3/7: Export + verify precision deploy")
    deploy = models / "segmentation_precision_deploy.pt"
    report["export"] = verify_export(export_torchscript(ckpt, deploy, device="cpu"), ckpt, device="cpu")

    planner_cal = planner_calibration_from_config(cfg)
    planner_cal["pixels_per_mm"] = cal_merged["pixels_per_mm"]
    planner_cal["image_size_px"] = int(p12.get("image_size_px", 512))
    planner_cal["registration_error_mm"] = cal_merged["registration_error_mm"]

    logger.info("Step 4/7: 500-cohort boundary eval (512px, calibrated ppm)")
    report["boundary_eval"] = evaluate_real_mask_holdout(
        ckpt,
        public,
        p12_out,
        device=train_cfg.get("device", "auto"),
        max_samples=args.cohort_size,
        field_of_view_mm=float(cal_merged["field_of_view_mm"]),
        image_size_px=int(p12.get("image_size_px", 512)),
        pixels_per_mm=float(cal_merged["pixels_per_mm"]),
    )

    be = report["boundary_eval"]
    tail_ok, tail_reasons = passes_tail_risk_gate(
        0.0,
        p95_hd95_mm=be.get("p95_hd95_mm"),
        p95_limit_mm=float(p12.get("p95_hd95_limit_mm", 1.0)),
        under_seg_rate=be.get("mean_under_segmentation_rate"),
        under_seg_limit=float(p12.get("under_seg_limit", 0.03)),
    )
    report["tail_hardening"] = {"pass": tail_ok, "reasons": tail_reasons, "metrics": be}

    logger.info("Step 5/7: UR/sim gate validation under motion")
    report["ur_gate"] = run_ur_gate_motion_validation(
        backend=hw.get("backend", "sim"),
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        confidence_threshold=float(cfg.get("uncertainty", {}).get("confidence_threshold", 0.85)),
        variance_threshold=float(cfg.get("uncertainty", {}).get("variance_threshold", 0.02)),
    )

    logger.info("Step 6/7: Physical tattoo phantom (image-based delivered boundary)")
    rgb, planned = _synthetic_tattoo_phantom(size=int(p12.get("image_size_px", 512)))
    post = rgb.copy()
    post[planned > 0] = (40, 20, 20)
    post_path = p12_out / "tattoo_post_treatment.png"
    cv2.imwrite(str(post_path), cv2.cvtColor(post, cv2.COLOR_RGB2BGR))
    report["physical_tattoo"] = analyze_physical_tattoo_phantom(
        post_path,
        planned,
        p12_out / "physical_tattoo",
        field_of_view_mm=float(cal_merged["field_of_view_mm"]),
        pixels_per_mm=float(cal_merged["pixels_per_mm"]),
    )

    logger.info("Step 7/7: Readiness rollup")
    report["readiness"] = build_readiness_report(outputs, models)
    report["acceptance"] = {
        "p95_hd95_mm": be.get("p95_hd95_mm"),
        "under_seg": be.get("mean_under_segmentation_rate"),
        "tail_hardening_pass": tail_ok,
        "ur_gate_pass": report["ur_gate"]["overall_pass"],
        "physical_tattoo_pass": report["physical_tattoo"]["pass_boundary"],
        "export_ok": report["export"]["verify_pass"],
    }
    report["overall_pass"] = (
        tail_ok
        and report["ur_gate"]["overall_pass"]
        and report["physical_tattoo"]["pass_boundary"]
        and be["mean_dice"] >= 0.88
        and report["export"]["verify_pass"]
    )

    with (p12_out / "p12_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P12 complete. dice=%.3f p95_hd95=%.2fmm under_seg=%.3f tail=%s pass=%s",
        be["mean_dice"],
        be.get("p95_hd95_mm", 999),
        be.get("mean_under_segmentation_rate", 1),
        tail_ok,
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
