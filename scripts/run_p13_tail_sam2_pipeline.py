#!/usr/bin/env python3
"""Phase 13: SAM2 boundary refinement + calibrated tail-risk gate (compute-only)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows, gate_threshold_sensitivity
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.gated_boundary_eval import evaluate_hybrid_gated_holdout
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.readiness.report import build_readiness_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _load_p12_calibration(outputs: Path) -> dict | None:
    cal_file = outputs / "p12" / "checkerboard_images"
    merged = Path(load_config()["calibration"]["file"])
    if merged.exists():
        with merged.open(encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P13 SAM2 + tail gate pipeline")
    parser.add_argument("--cohort-size", type=int, default=None)
    parser.add_argument("--no-sam2", action="store_true")
    parser.add_argument("--tail-threshold", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])
    p13 = cfg.get("p13", {})
    p12 = cfg.get("p12", {})
    unc = cfg.get("uncertainty", {})
    train_cfg = cfg["training"]
    p13_out = outputs / "p13"
    p13_out.mkdir(parents=True, exist_ok=True)

    ckpt = models / "segmentation_precision_best.pt"
    if not ckpt.exists():
        ckpt = resolve_active_checkpoint(models)

    cohort_size = args.cohort_size if args.cohort_size is not None else int(p13.get("cohort_size", 500))
    use_sam2 = not args.no_sam2 and bool(p13.get("use_sam2", True))

    planner_cal = planner_calibration_from_config(cfg)
    cal_merged = _load_p12_calibration(outputs)
    if cal_merged:
        planner_cal["pixels_per_mm"] = cal_merged.get("pixels_per_mm", planner_cal.get("pixels_per_mm"))
        planner_cal["image_size_px"] = int(p12.get("image_size_px", 512))
        reg = float(cal_merged.get("registration_error_mm", 0.5))
        planner_cal["registration_error_mm"] = reg if reg <= 5.0 else 0.5

    img_px = int(p12.get("image_size_px", 512))
    ppm = float(planner_cal.get("pixels_per_mm") or (img_px / 20.0))
    conf_t = float(p13.get("confidence_threshold", unc.get("confidence_threshold", 0.85)))
    var_t = float(p13.get("variance_threshold", unc.get("variance_threshold", 0.02)))

    report: dict = {"phase": "P13", "checkpoint": str(ckpt)}

    logger.info("Step 1/3: Hybrid SAM2 + gated boundary eval (n=%d, sam2=%s)", cohort_size, use_sam2)
    hybrid = evaluate_hybrid_gated_holdout(
        ckpt,
        public,
        p13_out,
        device=train_cfg.get("device", "auto"),
        max_samples=cohort_size,
        field_of_view_mm=float(planner_cal.get("field_of_view_mm", 20.0)),
        image_size_px=img_px,
        pixels_per_mm=ppm,
        use_sam2=use_sam2,
        sam2_model_id=str(p13.get("sam2_model_id", "facebook/sam2.1-hiera-tiny")),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=args.tail_threshold,
        calibrate_tail=bool(p13.get("calibrate_tail_gate", True)),
        p95_limit_mm=float(p13.get("p95_hd95_limit_mm", 1.0)),
        under_seg_limit=float(p13.get("under_seg_limit", 0.03)),
        min_auth_rate=float(p13.get("min_auth_rate", 0.85)),
        calibration=planner_cal,
    )
    report["hybrid_eval"] = hybrid

    op_tail = hybrid["operating_point"]["tail_risk_threshold"]
    if args.tail_threshold is not None:
        op_tail = args.tail_threshold

    logger.info("Step 2/3: Cohort authorization at tail_threshold=%.2f", op_tail)
    cohort_dir = p13_out / "cohort"
    report["cohort"] = run_isic_cohort_eval(
        ckpt,
        public,
        cohort_dir,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=op_tail,
        max_samples=cohort_size,
        calibration=planner_cal,
        use_ensemble=True,
        use_sam2=use_sam2,
        sam2_model_id=str(p13.get("sam2_model_id", "facebook/sam2.1-hiera-tiny")),
    )

    rows_path = cohort_dir / "cohort_rows.json"
    report["blocked_analysis"] = analyze_cohort_rows(
        rows_path,
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=op_tail,
    )
    report["gate_sensitivity"] = gate_threshold_sensitivity(rows_path)

    logger.info("Step 3/3: Readiness rollup + acceptance")
    report["readiness"] = build_readiness_report(outputs, models)
    auth = hybrid["authorized_subset"]
    report["acceptance"] = {
        "sam2_enabled": use_sam2,
        "tail_risk_threshold": op_tail,
        "full_p95_hd95_mm": hybrid["full_cohort"]["p95_hd95_mm"],
        "authorized_p95_hd95_mm": auth["p95_hd95_mm"],
        "authorized_under_seg": auth["mean_under_seg"],
        "authorization_rate": auth["authorization_rate"],
        "tail_acceptance": hybrid["tail_acceptance"],
    }
    report["overall_pass"] = bool(
        hybrid["tail_acceptance"]
        and auth["authorization_rate"] >= float(p13.get("min_auth_rate", 0.85))
        and (auth["mean_dice"] or 0.0) >= 0.88
    )

    out_json = p13_out / "p13_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cfg_update = {
        "uncertainty": {
            **unc,
            "tail_risk_threshold": op_tail,
        },
        "p13_applied": {
            "tail_risk_threshold": op_tail,
            "use_sam2": use_sam2,
        },
    }
    with (p13_out / "recommended_config_patch.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_update, f, indent=2)

    logger.info(
        "P13 complete. auth_p95=%.2fmm auth_rate=%.1f%% tail_pass=%s overall=%s",
        auth["p95_hd95_mm"] or 0.0,
        100 * auth["authorization_rate"],
        hybrid["tail_acceptance"],
        report["overall_pass"],
    )
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
