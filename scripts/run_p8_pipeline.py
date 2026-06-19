#!/usr/bin/env python3
"""Phase 8: boundary metrics, nnU-Net training, conservative planner, ensemble gate, phantom tattoo study."""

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
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs, evaluate_real_mask_holdout
from derma_servo.perception.nnu_net_train import train_nnu_net
from derma_servo.sim.phantom_boundary_study import run_synthetic_tattoo_demo
from run_ur_connectivity_test import run_ur_connectivity_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P8 pipeline")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cohort-size", type=int, default=500)
    parser.add_argument("--integrated-sample", type=int, default=5)
    parser.add_argument("--test-ur", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p8_out = outputs / "p8"
    p8_out.mkdir(parents=True, exist_ok=True)

    train_cfg = cfg["training"]
    cal = cfg.get("calibration", {})
    unc = cfg.get("uncertainty", {})
    p8 = cfg.get("p8", {})
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    backend = hw.get("backend", "sim")

    report: dict = {"phase": "P8", "hardware_backend": backend}

    if backend == "ur" or args.test_ur:
        logger.info("UR connectivity + same ensemble gate (hardware does not fix perception error)")
        report["ur_connectivity"] = run_ur_connectivity_test()

    ckpt = models / "segmentation_nnu_best.pt"
    epochs = args.epochs if args.epochs is not None else cfg.get("perception", {}).get("nnu_epochs", 8)

    if not args.skip_train:
        logger.info("Step 1/6: Train nnU-Net-lite on 500 ISIC + 1000 HAM + 256 synthetic RGB-D")
        train_nnu_net(
            synth,
            models,
            epochs=epochs,
            batch_size=cfg.get("perception", {}).get("nnu_batch_size", 16),
            lr=train_cfg.get("lr", 1e-3),
            device=train_cfg.get("device", "auto"),
            public_root=public,
            val_split=train_cfg.get("val_split", 0.15),
            num_workers=train_cfg.get("num_workers", 0),
        )
    else:
        logger.info("Step 1/6: Skipping nnU-Net training")
        if not ckpt.exists():
            ckpt = models / "segmentation_best.pt"
            logger.warning("nnU-Net checkpoint missing — falling back to %s", ckpt)

    logger.info("Step 2/6: 500-cohort boundary eval (HD95, ASSD, under-segmentation rate)")
    report["boundary_eval"] = evaluate_real_mask_holdout(
        ckpt,
        public,
        p8_out,
        device=train_cfg.get("device", "auto"),
        max_samples=args.cohort_size or p8.get("eval_cohort", 500),
        field_of_view_mm=float(cal.get("field_of_view_mm", 20.0)),
        image_size_px=int(cal.get("image_size_px", 256)),
    )

    logger.info("Step 3/6: Cohort with conservative margin + uncertainty-calibrated gate")
    report["cohort"] = run_isic_cohort_eval(
        ckpt,
        public,
        p8_out,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=float(unc.get("confidence_threshold", cfg["safety"]["perception_confidence_threshold"])),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
        max_samples=args.cohort_size,
        calibration=cal,
        use_ensemble=bool(unc.get("use_ensemble_gate", True)),
    )

    if p8.get("phantom_boundary", True):
        logger.info("Step 4/6: Tattoo phantom — planned vs delivered boundary (mm)")
        report["phantom_boundary"] = run_synthetic_tattoo_demo(
            p8_out / "phantom_tattoo",
            field_of_view_mm=float(cal.get("field_of_view_mm", 20.0)),
            hd95_budget_mm=float(cal.get("hd95_budget_mm", 2.0)),
        )
    else:
        logger.info("Step 4/6: Skipping phantom boundary study")

    logger.info("Step 5/6: Integrated sessions (%d) with UR/sim backend + same gate", args.integrated_sample)
    pairs = _isic_real_mask_pairs(public)[: args.integrated_sample]
    integrated = []
    for ip, mp in pairs:
        integrated.append(
            run_integrated_session(
                ip,
                ckpt,
                p8_out / "integrated",
                device=train_cfg.get("device", "auto"),
                gt_mask_path=mp,
                backend=backend,
                robot_ip=hw.get("ur_ip", "192.168.0.10"),
                nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
                pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
                confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
                variance_threshold=float(unc.get("variance_threshold", 0.02)),
                calibration=cal,
                use_ensemble=bool(unc.get("use_ensemble_gate", True)),
                execute_bench=True,
                execute_phantom=False,
            )
        )
    report["integrated_sessions"] = integrated

    logger.info("Step 6/6: P8 acceptance criteria")
    be = report["boundary_eval"]
    report["acceptance"] = {
        "mean_hd95_mm": be["mean_hd95_mm"],
        "mean_assd_mm": be["mean_assd_mm"],
        "mean_under_segmentation_rate": be["mean_under_segmentation_rate"],
        "authorization_rate": report["cohort"]["authorization_rate"],
        "conservative_margin_mm": cal.get("hd95_budget_mm", 2.0)
        + cal.get("registration_error_mm", 0.5)
        + cal.get("motion_budget_mm", 0.2),
        "phantom_boundary_pass": report.get("phantom_boundary", {}).get("pass_boundary_3mm"),
    }
    report["overall_pass"] = (
        be["mean_dice"] >= 0.85
        and be["mean_hd95_mm"] <= 5.0
        and be["mean_under_segmentation_rate"] <= 0.15
        and report["cohort"]["authorization_rate"] >= 0.85
    )

    with (p8_out / "p8_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P8 complete. dice=%.3f hd95=%.2fmm assd=%.2fmm under_seg=%.3f auth=%.1f%% pass=%s",
        be["mean_dice"],
        be["mean_hd95_mm"],
        be["mean_assd_mm"],
        be["mean_under_segmentation_rate"],
        100 * report["cohort"]["authorization_rate"],
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
