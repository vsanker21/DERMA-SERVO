#!/usr/bin/env python3
"""Phase 14: MedSAM dermatology fine-tune + tail-gated hybrid eval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.gated_boundary_eval import evaluate_hybrid_gated_holdout
from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE
from derma_servo.perception.medsam_train import train_medsam_derm
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.readiness.report import build_readiness_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P14 MedSAM pipeline")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cohort-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p14 = cfg.get("p14", {})
    p12 = cfg.get("p12", {})
    p13 = cfg.get("p13", {})
    unc = cfg.get("uncertainty", {})
    train_cfg = cfg["training"]
    p14_out = outputs / "p14"
    p14_out.mkdir(parents=True, exist_ok=True)

    nnu_ckpt = resolve_active_checkpoint(models)
    sam_base = models / p14.get("sam_base_checkpoint", DEFAULT_MEDSAM_BASE)
    medsam_ckpt = models / "medsam_derm_best.pt"

    report: dict = {"phase": "P14", "nnu_checkpoint": str(nnu_ckpt)}

    epochs = args.epochs if args.epochs is not None else int(p14.get("epochs", 6))
    if not args.skip_train:
        if not sam_base.exists():
            raise FileNotFoundError(f"SAM base checkpoint missing: {sam_base}")
        logger.info("Step 1/3: MedSAM dermatology fine-tune (%d epochs)", epochs)
        report["training"] = {
            "checkpoint": str(
                train_medsam_derm(
                    synth,
                    public,
                    models,
                    base_checkpoint=sam_base,
                    epochs=epochs,
                    batch_size=int(p14.get("batch_size", 2)),
                    device=train_cfg.get("device", "auto"),
                    img_size=int(p14.get("img_size", 1024)),
                    train_image_encoder=bool(p14.get("train_image_encoder", False)),
                    max_train_samples=p14.get("max_train_samples"),
                )
            )
        }
    else:
        logger.info("Step 1/3: Skipping MedSAM training")
        if not medsam_ckpt.exists():
            raise FileNotFoundError(f"MedSAM checkpoint not found: {medsam_ckpt}")

    planner_cal = planner_calibration_from_config(cfg)
    cal_file = Path(cfg["calibration"]["file"])
    if cal_file.exists():
        with cal_file.open(encoding="utf-8") as f:
            cal_merged = json.load(f)
        planner_cal["pixels_per_mm"] = cal_merged.get("pixels_per_mm", planner_cal.get("pixels_per_mm"))
        reg = float(cal_merged.get("registration_error_mm", 0.5))
        planner_cal["registration_error_mm"] = reg if reg <= 5.0 else 0.5

    img_px = int(p12.get("image_size_px", 512))
    ppm = float(planner_cal.get("pixels_per_mm") or (img_px / 20.0))
    cohort_size = args.cohort_size if args.cohort_size is not None else int(p14.get("cohort_size", 500))
    conf_t = float(p14.get("confidence_threshold", p13.get("confidence_threshold", 0.85)))
    var_t = float(p14.get("variance_threshold", p13.get("variance_threshold", 0.02)))

    logger.info("Step 2/3: MedSAM hybrid + tail gate eval (n=%d)", cohort_size)
    hybrid = evaluate_hybrid_gated_holdout(
        nnu_ckpt,
        public,
        p14_out,
        device=train_cfg.get("device", "auto"),
        max_samples=cohort_size,
        field_of_view_mm=float(planner_cal.get("field_of_view_mm", 20.0)),
        image_size_px=img_px,
        pixels_per_mm=ppm,
        refine_backend="medsam",
        medsam_checkpoint=medsam_ckpt,
        medsam_base_checkpoint=sam_base,
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        calibrate_tail=bool(p14.get("calibrate_tail_gate", True)),
        p95_limit_mm=float(p14.get("p95_hd95_limit_mm", 1.0)),
        under_seg_limit=float(p14.get("under_seg_limit", 0.03)),
        min_auth_rate=float(p14.get("min_auth_rate", 0.85)),
        calibration=planner_cal,
    )
    report["hybrid_eval"] = hybrid
    op_tail = hybrid["operating_point"]["tail_risk_threshold"]

    logger.info("Step 3/3: Cohort authorization + readiness")
    cohort_dir = p14_out / "cohort"
    report["cohort"] = run_isic_cohort_eval(
        nnu_ckpt,
        public,
        cohort_dir,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=op_tail,
        max_samples=cohort_size,
        calibration=planner_cal,
        use_ensemble=True,
        use_sam2=False,
    )
    report["blocked_analysis"] = analyze_cohort_rows(
        cohort_dir / "cohort_rows.json",
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=op_tail,
    )
    report["readiness"] = build_readiness_report(outputs, models)

    auth = hybrid["authorized_subset"]
    report["acceptance"] = {
        "refine_backend": "medsam",
        "medsam_checkpoint": str(medsam_ckpt),
        "tail_risk_threshold": op_tail,
        "authorized_p95_hd95_mm": auth["p95_hd95_mm"],
        "authorized_under_seg": auth["mean_under_seg"],
        "authorization_rate": auth["authorization_rate"],
        "tail_acceptance": hybrid["tail_acceptance"],
    }
    report["overall_pass"] = bool(
        hybrid["tail_acceptance"]
        and auth["authorization_rate"] >= float(p14.get("min_auth_rate", 0.85))
        and (auth["mean_dice"] or 0.0) >= 0.88
    )

    out_json = p14_out / "p14_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P14 complete. auth_p95=%.2fmm auth_rate=%.1f%% tail_pass=%s overall=%s",
        auth["p95_hd95_mm"] or 0.0,
        100 * auth["authorization_rate"],
        hybrid["tail_acceptance"],
        report["overall_pass"],
    )
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
